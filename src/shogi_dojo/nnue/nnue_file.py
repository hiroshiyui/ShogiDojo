"""Reading and writing YaneuraOu's ``nn.bin``, and evaluating it exactly.

File layout (all numbers little-endian):

    version, checksum, length of the description, description text
    checksum, first layer:  bias (int16), weights (int16)
    checksum, three layers: bias (int32), weights (int8) each

The "checksums" only identify the network's shape, so an engine built for
another shape refuses the file.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .features import INPUT_SIZE, NUM_BONA_PIECES, NUM_SQUARES
from .model import (
    ACTIVATION_SCALE,
    FV_SCALE,
    HIDDEN,
    OUTPUT_WEIGHT_SCALE,
    SCORE_UNIT,
    WEIGHT_SCALE,
    NnueModel,
)

VERSION = 0x7AF32F16
_MASK = 0xFFFFFFFF
_K_HASH, _P_HASH = 0xD3CEE169, 0x764CFB4B
_FEATURE_HASH = {
    "halfkp": 0x5D69D5B9 ^ 1,
    "kp": _K_HASH ^ (_P_HASH << 1 & _MASK) ^ (_P_HASH >> 31),
}
_FEATURE_NAME = {"halfkp": "HalfKP(Friend)", "kp": "K+P"}


def _hashes(feature_set: str, width: int) -> tuple[int, int]:
    """Checksums of the first layer and of the other layers."""
    def affine(previous: int, outputs: int) -> int:
        return (0xCC03DAE4 + outputs) ^ (previous >> 1) ^ (previous << 31 & _MASK)

    value = 0xEC42E90D ^ (2 * width)
    for _ in range(2):
        value = (0x538D24C7 + affine(value, HIDDEN)) & _MASK
    return _FEATURE_HASH[feature_set] ^ (2 * width), affine(value, 1)


def _description(feature_set: str, width: int) -> str:
    n, h = 2 * width, HIDDEN
    return (f"Features={_FEATURE_NAME[feature_set]}[{INPUT_SIZE[feature_set]}->{width}x2],"
            f"Network=AffineTransform[1<-{h}](ClippedReLU[{h}](AffineTransform[{h}<-{h}]"
            f"(ClippedReLU[{h}](AffineTransform[{h}<-{n}](InputSlice[{n}(0:{n})])))))")


@dataclass
class IntegerNetwork:
    """A network in the engine's integer form."""

    feature_set: str
    width: int
    transformer_bias: np.ndarray     # (width,) int16
    transformer_weights: np.ndarray  # (inputs, width) int16
    layers: list[tuple[np.ndarray, np.ndarray]]  # (bias int32, weights int8)

    def evaluate_raw(self, pieces: np.ndarray, kings: np.ndarray) -> np.ndarray:
        """The engine's exact arithmetic, before dividing by ``FV_SCALE``."""
        pieces, kings = pieces.astype(np.int64), kings.astype(np.int64)
        if self.feature_set == "halfkp":
            inputs = kings[..., None] * NUM_BONA_PIECES + pieces
        else:
            enemy = NUM_BONA_PIECES + NUM_SQUARES + 80 - kings[:, ::-1]
            inputs = np.concatenate(
                [pieces, np.stack([NUM_BONA_PIECES + kings, enemy], -1)], -1)
        x = self.transformer_weights[inputs].sum(axis=2, dtype=np.int64) + self.transformer_bias
        x = x.clip(0, 127).reshape(len(pieces), -1)
        for bias, weights in self.layers[:-1]:
            # ">> 6" divides by WEIGHT_SCALE (64), rounding down.
            x = ((x @ weights.T.astype(np.int64) + bias) >> 6).clip(0, 127)
        bias, weights = self.layers[-1]
        return (x @ weights.T.astype(np.int64) + bias)[:, 0]


def from_model(model: NnueModel) -> IntegerNetwork:
    """Round a trained model to integers."""
    def rounded(tensor: torch.Tensor, scale: float, dtype) -> np.ndarray:
        values = (tensor.detach().double().cpu() * scale).round().numpy()
        info = np.iinfo(dtype)
        if values.min() < info.min or values.max() > info.max:
            raise ValueError(f"a weight does not fit into {np.dtype(dtype)}")
        return values.astype(dtype)

    hidden_bias = WEIGHT_SCALE * ACTIVATION_SCALE
    layers = [
        (rounded(layer.bias, hidden_bias, np.int32), rounded(layer.weight, WEIGHT_SCALE, np.int8))
        for layer in (model.hidden1, model.hidden2)
    ]
    layers.append((rounded(model.output.bias, SCORE_UNIT * FV_SCALE, np.int32),
                   rounded(model.output.weight, OUTPUT_WEIGHT_SCALE, np.int8)))
    return IntegerNetwork(
        model.feature_set, model.width,
        rounded(model.transformer_bias, ACTIVATION_SCALE, np.int16),
        rounded(model.transformer_weights(), ACTIVATION_SCALE, np.int16), layers)


@torch.no_grad()
def to_model(network: IntegerNetwork) -> NnueModel:
    """The reverse of :func:`from_model`, e.g. to look at another engine's network."""
    model = NnueModel(network.feature_set, network.width)
    model.transformer_bias.copy_(torch.from_numpy(network.transformer_bias / ACTIVATION_SCALE))
    model.transformer.weight.copy_(
        torch.from_numpy(network.transformer_weights.astype(np.float32) / ACTIVATION_SCALE))
    if model.shared is not None:
        model.shared.weight.zero_()
    hidden_bias = WEIGHT_SCALE * ACTIVATION_SCALE
    scales = [(hidden_bias, WEIGHT_SCALE)] * 2 + [(SCORE_UNIT * FV_SCALE, OUTPUT_WEIGHT_SCALE)]
    for layer, (bias, weights), (bias_scale, weight_scale) in zip(
            (model.hidden1, model.hidden2, model.output), network.layers, scales):
        layer.bias.copy_(torch.from_numpy(bias / bias_scale))
        layer.weight.copy_(torch.from_numpy(weights / weight_scale))
    return model


def write_nnue(network: IntegerNetwork, path: str | Path) -> None:
    """Write an ``nn.bin`` for YaneuraOu."""
    first, rest = _hashes(network.feature_set, network.width)
    text = _description(network.feature_set, network.width).encode()
    with open(path, "wb") as file:
        file.write(struct.pack("<III", VERSION, first ^ rest, len(text)) + text)
        file.write(struct.pack("<I", first))
        file.write(network.transformer_bias.astype("<i2").tobytes())
        file.write(network.transformer_weights.astype("<i2").tobytes())
        file.write(struct.pack("<I", rest))
        for bias, weights in network.layers:
            file.write(bias.astype("<i4").tobytes() + weights.astype(np.int8).tobytes())


def read_nnue(path: str | Path) -> IntegerNetwork:
    """Read an ``nn.bin`` with the K-P or HalfKP 256x2-32-32 shape."""
    data = Path(path).read_bytes()
    version, file_hash, length = struct.unpack_from("<III", data)
    if version != VERSION:
        raise ValueError(f"{path} is not a supported NNUE file")
    width = 256
    for feature_set in INPUT_SIZE:
        first, rest = _hashes(feature_set, width)
        if file_hash == first ^ rest:
            break
    else:
        text = data[12:12 + length].decode(errors="replace")
        raise ValueError(f"unsupported network shape: {text}")
    offset = 12 + length

    def take(dtype: str, *shape: int) -> np.ndarray:
        nonlocal offset
        count = int(np.prod(shape))
        array = np.frombuffer(data, dtype, count, offset).reshape(shape)
        offset += array.nbytes
        return array

    if take("<u4", 1)[0] != first:
        raise ValueError(f"{path} is damaged (first layer)")
    bias = take("<i2", width)
    weights = take("<i2", INPUT_SIZE[feature_set], width)
    if take("<u4", 1)[0] != rest:
        raise ValueError(f"{path} is damaged (layers)")
    layers = []
    for inputs, outputs in ((2 * width, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, 1)):
        layer_bias = take("<i4", outputs)
        layers.append((layer_bias, take("i1", outputs, inputs)))
    if offset != len(data):
        raise ValueError(f"{path} has unexpected extra data")
    return IntegerNetwork(feature_set, width, bias, weights, layers)
