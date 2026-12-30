"""The NNUE network: a small evaluation function for alpha-beta search.

    38 pieces, my view ----> feature transformer --> 256 numbers --+
                             (shared weights)                      +--> 512
    38 pieces, enemy view -> feature transformer --> 256 numbers --+     |
                                                                         v
                                       score <-- 1 <-- 32 <-- 32 <-- (layers)

NNUE means "Efficiently Updatable Neural Network" (written backwards). The
trick is in the first layer. Its inputs are almost all 0, and a move changes
only one or two of them, so an engine just subtracts the old piece's weights
and adds the new one's instead of computing everything again. The rest is
tiny. That is why an NNUE evaluates about a million positions per second on
a normal CPU, while our ResNet manages far fewer.

The engine computes with small integers. Training uses ordinary decimal
numbers, but must stay within what those integers can hold:

- activations are limited to 0..1 (``ClippedReLU``), stored as 0..127;
- weights are limited after every training step (``clip_weights``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import INPUT_SIZE, NUM_BONA_PIECES, NUM_SQUARES

# --- Conversion between decimal numbers and the engine's integers ---------
ACTIVATION_SCALE = 127  # activation 1.0 is stored as 127
WEIGHT_SCALE = 64       # hidden layer weight 1.0 is stored as 64
FV_SCALE = 16           # YaneuraOu divides the final number by this (its default)
SCORE_UNIT = 600        # network output 1.0 means a score of 600
OUTPUT_WEIGHT_SCALE = SCORE_UNIT * FV_SCALE / ACTIVATION_SCALE

HIDDEN = 32  # fixed by YaneuraOu's "256x2-32-32" layout


class NnueModel(nn.Module):
    """See the module docstring.

    Args:
        feature_set: ``"kp"`` (about 1 MB) or ``"halfkp"`` (about 64 MB).
        width: Outputs of the feature transformer per view. The standard
            YaneuraOu builds need 256.
    """

    def __init__(self, feature_set: str = "kp", width: int = 256):
        super().__init__()
        if feature_set not in INPUT_SIZE:
            raise ValueError(f"feature_set must be one of {sorted(INPUT_SIZE)}")
        self.feature_set, self.width = feature_set, width
        self.transformer = nn.EmbeddingBag(INPUT_SIZE[feature_set], width, mode="sum")
        self.transformer_bias = nn.Parameter(torch.full((width,), 0.5))
        # HalfKP has 81 separate weights for each piece, one per king square,
        # and many are seen rarely. While training we add a part shared by
        # all king squares ("factorization"), so rare cases learn from common
        # ones. Exporting adds the two together; the engine never sees this.
        self.shared = None
        if feature_set == "halfkp":
            self.shared = nn.EmbeddingBag(NUM_BONA_PIECES, width, mode="sum")
            nn.init.uniform_(self.shared.weight, -0.07, 0.07)
            nn.init.zeros_(self.transformer.weight)
        else:
            nn.init.uniform_(self.transformer.weight, -0.07, 0.07)
        self.hidden1 = nn.Linear(2 * width, HIDDEN)
        self.hidden2 = nn.Linear(HIDDEN, HIDDEN)
        self.output = nn.Linear(HIDDEN, 1)
        nn.init.zeros_(self.output.bias)

    def forward(self, pieces: torch.Tensor, kings: torch.Tensor) -> torch.Tensor:
        """Evaluate positions; multiply by ``SCORE_UNIT`` for engine points.

        Args:
            pieces: ``(B, 2, 38)``; ``kings``: ``(B, 2)``, see
                ``native.decode_records``.

        Returns:
            ``(B,)``, positive when the side to move is better.
        """
        batch = len(pieces)
        pieces, kings = pieces.int(), kings.int()
        if self.feature_set == "halfkp":
            inputs = kings.unsqueeze(-1) * NUM_BONA_PIECES + pieces
        else:
            my_king = NUM_BONA_PIECES + kings
            # The other king is stored as its owner sees it; turn it around.
            enemy_king = NUM_BONA_PIECES + NUM_SQUARES + 80 - kings.flip(1)
            inputs = torch.cat([pieces, torch.stack([my_king, enemy_king], -1)], -1)
        x = self.transformer(inputs.flatten(0, 1))
        if self.shared is not None:
            x = x + self.shared(pieces.flatten(0, 1))
        x = (x + self.transformer_bias).clamp(0, 1).view(batch, 2 * self.width)
        x = self.hidden1(x).clamp(0, 1)
        x = self.hidden2(x).clamp(0, 1)
        return self.output(x).squeeze(-1)

    @torch.no_grad()
    def clip_weights(self) -> None:
        """Keep the layer weights inside the engine's 8-bit range (-127..127)."""
        self.hidden1.weight.clamp_(-127 / WEIGHT_SCALE, 127 / WEIGHT_SCALE)
        self.hidden2.weight.clamp_(-127 / WEIGHT_SCALE, 127 / WEIGHT_SCALE)
        limit = 127 / OUTPUT_WEIGHT_SCALE
        self.output.weight.clamp_(-limit, limit)

    @torch.no_grad()
    def transformer_weights(self) -> torch.Tensor:
        """The first layer as the engine needs it, shared part included."""
        weights = self.transformer.weight.detach()
        if self.shared is not None:
            weights = weights + self.shared.weight.repeat(NUM_SQUARES, 1)
        return weights


def training_loss(output: torch.Tensor, scores: torch.Tensor, results: torch.Tensor,
                  result_weight: float, score_scale: float) -> torch.Tensor:
    """How wrong the network's *winning chances* are (mean squared error).

    Scores are first turned into winning chances, 0 to 1. The difference
    between +100 and +300 matters a lot; between +3000 and +3200 it does not.

    The target mixes two teachers: the engine's score, and who really won
    (``result_weight`` is the share of the latter).
    """
    target = torch.sigmoid(scores.float() / score_scale)
    if result_weight:
        target = target + result_weight * ((results.float() + 1) / 2 - target)
    return F.mse_loss(torch.sigmoid(output * SCORE_UNIT / score_scale), target)
