"""python-shogi adapter: the four MCTS callables for real Shogi.

This module is the bridge between :mod:`shogi_dojo.bonanza.mcts` — a
deliberately game-agnostic search algorithm — and actual Shogi rules
supplied by the `python-shogi <https://pypi.org/project/python-shogi/>`_
package.

The MCTS search takes four callables ``(evaluate_fn, legal_moves_fn,
apply_fn, is_terminal_fn)`` whose ``state`` type is opaque to the
algorithm. We use ``shogi.Board`` directly as that state (rather than
our :class:`shogi_dojo.bonanza.encoding.Position` dataclass), for
three reasons:

1. ``shogi.Board`` already knows how to generate legal moves, apply
   them, and detect terminal conditions.
2. Converting to :class:`Position` eagerly at every tree node would be
   wasteful — we only need the tensor form at evaluation time.
3. ``shogi.Board.push`` / ``pop`` is destructive; we pay a modest
   SFEN-round-trip cost in ``apply_fn`` to maintain pure-functional
   semantics (MCTS expects ``apply_fn`` not to mutate its input).

Conventions confirmed to match between python-shogi and this package:

- Square indexing is 0..80, row-major from the top-left. Square 0 is
  "9a" (file 9, rank a = White's back rank on the left from Black's
  view); square 80 is "1i" (file 1, rank i = Black's back rank on the
  right).
- Colors: ``shogi.BLACK == 0``, ``shogi.WHITE == 1``, matching
  :mod:`shogi_dojo.bonanza.constants`.
- Move number starts at 1.

The one convention that *does not* match is piece type IDs:

- ``shogi.PAWN == 1``, ``shogi.LANCE == 2``, ... ``shogi.KING == 8``,
  ``shogi.PROM_PAWN == 9`` ... ``shogi.PROM_ROOK == 14``.
- Our :mod:`shogi_dojo.bonanza.constants` starts at 0 and places promoted
  pieces at 7..12, with KING at 13.

The ``_PIECE_TYPE_FROM_SHOGI`` / ``_PIECE_TYPE_TO_SHOGI`` dicts below
translate in both directions.
"""

from __future__ import annotations

from typing import Callable, Optional

import shogi
import torch

from shogi_dojo.bonanza.encoding import (
    Move,
    Position,
    encode_move,
    encode_position,
    legal_move_mask,
)
from shogi_dojo.bonanza.network import masked_log_softmax
from shogi_dojo.bonanza.constants import (
    BISHOP,
    BLACK,
    DRAGON,
    GOLD,
    HAND_PIECE_TYPES,
    HORSE,
    KING,
    KNIGHT,
    LANCE,
    NUM_SQUARES,
    PAWN,
    PRO_KNIGHT,
    PRO_LANCE,
    PRO_PAWN,
    PRO_SILVER,
    ROOK,
    SILVER,
    WHITE,
)


# ============================================================================
# Piece-type translation
# ============================================================================

_PIECE_TYPE_FROM_SHOGI: dict[int, int] = {
    shogi.PAWN: PAWN,
    shogi.LANCE: LANCE,
    shogi.KNIGHT: KNIGHT,
    shogi.SILVER: SILVER,
    shogi.GOLD: GOLD,
    shogi.BISHOP: BISHOP,
    shogi.ROOK: ROOK,
    shogi.KING: KING,
    shogi.PROM_PAWN: PRO_PAWN,
    shogi.PROM_LANCE: PRO_LANCE,
    shogi.PROM_KNIGHT: PRO_KNIGHT,
    shogi.PROM_SILVER: PRO_SILVER,
    shogi.PROM_BISHOP: HORSE,
    shogi.PROM_ROOK: DRAGON,
}
_PIECE_TYPE_TO_SHOGI: dict[int, int] = {v: k for k, v in _PIECE_TYPE_FROM_SHOGI.items()}


# ============================================================================
# Board / Move translation
# ============================================================================


def board_to_position(board: shogi.Board, repetition_count: int = 0) -> Position:
    """Convert a :class:`shogi.Board` into our :class:`Position`.

    The conversion is straightforward because the square indexing and
    color conventions match; only piece type IDs need translation.

    Args:
        board: A python-shogi board.
        repetition_count: How many times the current position has
            occurred earlier in the game. The caller is responsible
            for tracking this (python-shogi exposes
            ``board.is_fourfold_repetition()`` but not a repetition
            *count*). Defaults to 0.

    Returns:
        A :class:`Position` suitable for passing to
        :func:`shogi_dojo.bonanza.encoding.encode_position`.
    """
    pieces: list[tuple[int, int, int]] = []
    for sq in range(NUM_SQUARES):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        pt = _PIECE_TYPE_FROM_SHOGI[piece.piece_type]
        color = BLACK if piece.color == shogi.BLACK else WHITE
        pieces.append((pt, color, sq))

    # Hand: python-shogi exposes Counter-like dicts keyed by shogi piece type.
    # Our Position uses a parallel list ordered by HAND_PIECE_TYPES.
    hand_black = tuple(
        board.pieces_in_hand[shogi.BLACK].get(_PIECE_TYPE_TO_SHOGI[pt], 0)
        for pt in HAND_PIECE_TYPES
    )
    hand_white = tuple(
        board.pieces_in_hand[shogi.WHITE].get(_PIECE_TYPE_TO_SHOGI[pt], 0)
        for pt in HAND_PIECE_TYPES
    )

    return Position(
        pieces=tuple(pieces),
        side_to_move=BLACK if board.turn == shogi.BLACK else WHITE,
        hand=(hand_black, hand_white),
        move_number=board.move_number,
        repetition_count=repetition_count,
    )


def shogi_move_to_move(shogi_move: shogi.Move) -> Move:
    """Convert a :class:`shogi.Move` into our :class:`Move`."""
    if shogi_move.drop_piece_type is not None:
        return Move(
            from_square=None,
            to_square=shogi_move.to_square,
            drop_piece=_PIECE_TYPE_FROM_SHOGI[shogi_move.drop_piece_type],
            promote=False,
        )
    return Move(
        from_square=shogi_move.from_square,
        to_square=shogi_move.to_square,
        drop_piece=None,
        promote=bool(shogi_move.promotion),
    )


def move_to_shogi_move(move: Move) -> shogi.Move:
    """Convert our :class:`Move` into a :class:`shogi.Move`."""
    if move.is_drop():
        return shogi.Move(
            from_square=None,
            to_square=move.to_square,
            drop_piece_type=_PIECE_TYPE_TO_SHOGI[move.drop_piece],
        )
    return shogi.Move(
        from_square=move.from_square,
        to_square=move.to_square,
        promotion=move.promote,
    )


# ============================================================================
# MCTS-compatible callables
# ============================================================================


# Legal moves of the most recent positions, ``{sfen: moves}``, oldest first.
# See :func:`legal_moves_fn`. It must hold at least one MCTS batch.
_recent_legal_moves: dict[str, tuple[shogi.Move, ...]] = {}
_RECENT_LIMIT = 256


def legal_moves_fn(board: shogi.Board) -> list[shogi.Move]:
    """Enumerate all legal moves at ``board``.

    Returns a plain list (rather than the generator
    ``board.legal_moves`` returns) so that MCTS can index into it
    repeatedly without re-running move generation.

    Move generation is the slowest part of a search in pure Python, so
    two things here avoid repeating it:

    - **We remember the latest positions' moves.** MCTS needs them twice
      per new node: in ``evaluate_fn`` (to mask the policy) and again
      when creating the edges. The position's SFEN is the lookup key. It
      fully determines the legal moves, so the result stays correct even
      if the caller changes ``board`` in place between calls.
    - **We loop instead of calling** ``list(board.legal_moves)``.
      ``list()`` first asks for the length, which python-shogi answers
      by generating every move once just to count them.
    """
    sfen = board.sfen()
    moves = _recent_legal_moves.get(sfen)
    if moves is None:
        moves = tuple([move for move in board.legal_moves])  # noqa: C416
        if len(_recent_legal_moves) >= _RECENT_LIMIT:
            del _recent_legal_moves[next(iter(_recent_legal_moves))]   # the oldest
        _recent_legal_moves[sfen] = moves
    return list(moves)   # a fresh list, so callers may modify it


# One entry per position of a game: (position hash, is the side to move in
# check?). The hash covers the pieces, the hands and the side to move, which
# is exactly what must match for a repetition; it ignores the move number.
PositionHistory = tuple[tuple[int, bool], ...]

# Name of the attribute that :func:`apply_fn` sets on the boards it creates.
_HISTORY_ATTR = "_shogi_dojo_earlier_history"


def position_history(board: shogi.Board) -> PositionHistory:
    """List every position of the game up to ``board``, oldest first.

    A board knows the moves pushed onto it (``board.move_stack``) but not
    what happened before it was created. :func:`apply_fn` creates a new
    board for every move, so it attaches the earlier positions as an
    extra attribute. We join the two parts here, which also makes the
    result correct for boards that were changed with ``push`` / ``pop``.

    The board is rewound and replayed along the way, and is back in its
    original state on return.
    """
    pushed: list[tuple[int, bool]] = []
    moves: list[shogi.Move] = []
    while board.move_stack:
        pushed.append((board.zobrist_hash(), board.is_check()))
        moves.append(board.pop())
    # The board is now as it was created. Its own position is already the
    # last entry of the attached history, if there is one.
    earlier = getattr(board, _HISTORY_ATTR, None)
    if earlier is None:
        earlier = ((board.zobrist_hash(), board.is_check()),)
    for move in reversed(moves):
        board.push(move)
    return earlier + tuple(reversed(pushed))


def repetition_outcome(history: PositionHistory) -> Optional[float]:
    """Apply the fourfold-repetition rule to the last position.

    When a position occurs for the fourth time, the game ends:

    - Normally it is a draw (sennichite, 千日手).
    - If one side gave check with *every* move since the first of the
      four occurrences, that side loses (perpetual check, 連続王手の千日手).

    Returns:
        ``None`` if the position has not occurred four times. Otherwise
        the result for the side to move: ``0.0`` for a draw, ``+1.0`` if
        the opponent gave perpetual check, ``-1.0`` if the side to move
        did.
    """
    current_hash = history[-1][0]
    occurrences = [i for i, (h, _) in enumerate(history) if h == current_hash]
    if len(occurrences) < 4:
        return None

    # Every position after the first of the four occurrences, newest first.
    # The side to move alternates, so even indices are the positions where
    # the current side to move was to play, odd ones where the opponent was.
    in_check = [check for _, check in reversed(history[occurrences[-4] + 1:])]
    opponent_always_checked = all(in_check[0::2])
    we_always_checked = all(in_check[1::2])
    if opponent_always_checked and not we_always_checked:
        return 1.0
    if we_always_checked and not opponent_always_checked:
        return -1.0
    return 0.0


def apply_fn(board: shogi.Board, move: shogi.Move) -> shogi.Board:
    """Return a new board with ``move`` applied. Does not mutate input.

    python-shogi does not expose a ``.copy()`` method, so we round-trip
    through SFEN. This is ~1–2 μs per call at didactic scale, which is
    negligible compared to a ~10 ms network evaluation.

    SFEN describes a single position, not how the game got there. We
    therefore carry the earlier positions over separately; without them
    :func:`is_terminal_fn` could never see a repetition.
    """
    new_board = shogi.Board(board.sfen())
    setattr(new_board, _HISTORY_ATTR, position_history(board))
    new_board.push(move)
    return new_board


# A ply limit sentinel used by :func:`is_terminal_fn` to cap runaway
# games. AlphaZero (and self-play engines in general) use a limit in
# the low hundreds; the classical 512 is a safe default.
DEFAULT_MOVE_LIMIT = 512


def is_terminal_fn(
    board: shogi.Board,
    move_limit: int = DEFAULT_MOVE_LIMIT,
) -> tuple[bool, Optional[float]]:
    """Decide whether ``board`` is terminal and return the outcome.

    Outcome is expressed from the side-to-move's perspective:

    - ``-1.0`` — the side-to-move has lost (checkmate, stalemate). In
      Shogi, stalemate counts as a loss for the stalemated side, not a
      draw as in chess.
      It is also the result if the side-to-move caused a fourfold
      repetition by perpetual check.
    - ``0.0``  — draw: an ordinary fourfold repetition (sennichite), or
      the move limit.
    - ``+1.0`` — win for the side-to-move. This happens only when the
      *opponent* caused a fourfold repetition by perpetual check, which
      loses the game. See :func:`repetition_outcome`.

    Args:
        board: The position to check.
        move_limit: Ply cap. Games past this limit are treated as
            draws. Defaults to 512.

    Returns:
        ``(is_terminal, value)``. When ``is_terminal`` is ``False``,
        ``value`` is ``None``.
    """
    # Fourfold repetition: a draw, or a loss for a perpetual checker.
    # (``board.is_fourfold_repetition()`` only knows moves pushed onto
    # this very board object, so it misses boards made by apply_fn.)
    repetition = repetition_outcome(position_history(board))
    if repetition is not None:
        return True, repetition
    # Checkmate or stalemate: STM loses.
    if board.is_checkmate() or board.is_stalemate():
        return True, -1.0
    # Move limit: treat as draw.
    if board.move_number > move_limit:
        return True, 0.0
    return False, None


# ============================================================================
# Network → evaluate_fn bridge
# ============================================================================


def make_evaluate_fn(
    network: torch.nn.Module,
    device: torch.device | str = "cpu",
) -> Callable[[shogi.Board], tuple[dict[shogi.Move, float], float]]:
    """Build an ``evaluate_fn`` that feeds ``board`` through ``network``.

    The returned callable is suitable for passing to
    :class:`shogi_dojo.bonanza.mcts.MCTS`. Each call:

    1. Converts the board to a 45-channel input tensor via
       :func:`encode_position`.
    2. Runs one forward pass through ``network`` (under ``no_grad``).
    3. Applies the legal-move mask and log-softmax to get a probability
       distribution over legal moves.
    4. Returns ``(prior_dict, value)`` where ``prior_dict`` is keyed by
       the original ``shogi.Move`` objects (so the caller can feed them
       back into :func:`apply_fn` directly without re-translating).

    Args:
        network: An :class:`AlphaZeroNetwork` (or any compatible
            module that returns ``(policy_logits, value)`` with shape
            ``(1, 139, 9, 9)`` and ``(1, 1)``).
        device: Where to run inference. Defaults to CPU for the
            survey's laptop-scale runs.

    Returns:
        An evaluate_fn compatible with :class:`MCTS`. Its attribute
        ``batch`` does the same for a list of boards with one forward pass.
    """
    device = torch.device(device)
    network = network.to(device)

    def evaluate_batch(
        boards: list[shogi.Board],
    ) -> list[tuple[dict[shogi.Move, float], float]]:
        positions = [board_to_position(board) for board in boards]
        legal = [legal_moves_fn(board) for board in boards]
        # Translate once so we can both build the mask and key the
        # returned prior by the original shogi.Move objects.
        our_moves = [[shogi_move_to_move(m) for m in moves] for moves in legal]
        inputs = torch.stack([encode_position(p) for p in positions]).to(device)
        masks = torch.stack([
            legal_move_mask(moves, p.side_to_move) for moves, p in zip(our_moves, positions)
        ]).to(device)

        was_training = network.training
        network.eval()
        try:
            with torch.no_grad():
                policy_logits, values = network(inputs)
                probs = masked_log_softmax(policy_logits, masks).exp()
        finally:
            network.train(was_training)

        # One transfer from the GPU for the whole batch.
        probs = probs.reshape(len(boards), -1).cpu()
        values = values.reshape(-1).tolist()

        results = []
        for i, position in enumerate(positions):
            if not legal[i]:
                # Not expected on a non-terminal board; MCTS should have
                # caught terminality in is_terminal_fn first. Defensive
                # fallback: value 0, empty prior.
                results.append(({}, 0.0))
                continue
            index = [encode_move(m, position.side_to_move) for m in our_moves[i]]
            results.append((dict(zip(legal[i], probs[i, index].tolist())), values[i]))
        return results

    def evaluate_fn(board: shogi.Board) -> tuple[dict[shogi.Move, float], float]:
        return evaluate_batch([board])[0]

    # MCTS looks for this attribute when its batch_size is above 1.
    evaluate_fn.batch = evaluate_batch
    return evaluate_fn
