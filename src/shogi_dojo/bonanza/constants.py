"""Shogi board and piece constants shared by the whole package.

=== Background: What is Shogi? ===

Shogi (Japanese Chess) is played on a 9x9 board. Key differences from chess:
  - Captured pieces can be "dropped" back onto the board as your own pieces.
    This means pieces are never truly removed from the game.
  - Most pieces can "promote" when reaching the opponent's territory
    (the furthest 3 ranks), gaining new movement abilities.
  - The game has two players: Black (Sente, moves first) and White (Gote).

=== Piece Types ===

Shogi has 8 base piece types. All except King and Gold can promote:
  Pawn (歩)    → promotes to Tokin (と)     — moves like Gold
  Lance (香)   → promotes to ProLance (成香)  — moves like Gold
  Knight (桂)  → promotes to ProKnight (成桂) — moves like Gold
  Silver (銀)  → promotes to ProSilver (成銀) — moves like Gold
  Gold (金)    → cannot promote
  Bishop (角)  → promotes to Horse (馬)      — Bishop + King movement
  Rook (飛)    → promotes to Dragon (龍)     — Rook + King movement
  King (玉/王) → cannot promote
"""

# ============================================================================
# Board Dimensions
# ============================================================================

NUM_RANKS = 9   # Rows: numbered 1-9, top (White's side) to bottom (Black's side)
NUM_FILES = 9   # Columns: numbered 9-1, right to left from Black's perspective
NUM_SQUARES = NUM_RANKS * NUM_FILES  # 81 total squares

# Square indexing: squares are numbered 0-80, row by row from top-left.
#
#   File:  9  8  7  6  5  4  3  2  1     (traditional Shogi notation)
#   Index: 0  1  2  3  4  5  6  7  8     Rank 1 (White's back rank)
#          9  10 11 12 13 14 15 16 17    Rank 2
#          ...
#          72 73 74 75 76 77 78 79 80    Rank 9 (Black's back rank)

# ============================================================================
# Piece Type IDs
# ============================================================================
# These integer IDs are used throughout the codebase to identify piece types.
# They are not the plane numbers of the network input; encoding.py maps them
# with ALL_PIECE_TYPES_ORDERED.

PAWN = 0
LANCE = 1
KNIGHT = 2
SILVER = 3
GOLD = 4
BISHOP = 5
ROOK = 6
PRO_PAWN = 7      # Tokin (と) — promoted Pawn
PRO_LANCE = 8     # Nari-Kyo (成香) — promoted Lance
PRO_KNIGHT = 9    # Nari-Kei (成桂) — promoted Knight
PRO_SILVER = 10   # Nari-Gin (成銀) — promoted Silver
HORSE = 11        # Uma (馬) — promoted Bishop (Bishop + King movement)
DRAGON = 12       # Ryu (龍) — promoted Rook (Rook + King movement)
KING = 13

# ============================================================================
# Colors (Players)
# ============================================================================

NUM_COLORS = 2
BLACK = 0  # Sente (先手) — the player who moves first (like White in chess)
WHITE = 1  # Gote (後手) — the player who moves second (like Black in chess)

# ============================================================================
# SFEN Character Mapping
# ============================================================================
# SFEN (Shogi Forsyth-Edwards Notation) uses single characters for pieces.
# Uppercase = Black's pieces, lowercase = White's pieces.
# Promoted pieces are prefixed with '+' (e.g., "+P" = promoted Pawn).
#
# Example SFEN for the starting position:
#   "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
#    ^-- White's pieces (lowercase)         ^-- Black's pieces (uppercase)
#
# The four fields are: board / side_to_move / hand_pieces / move_number

SFEN_PIECE_MAP = {
    'P': PAWN, 'L': LANCE, 'N': KNIGHT, 'S': SILVER,
    'G': GOLD, 'B': BISHOP, 'R': ROOK, 'K': KING,
}
SFEN_PROMOTED_MAP = {
    'P': PRO_PAWN, 'L': PRO_LANCE, 'N': PRO_KNIGHT,
    'S': PRO_SILVER, 'B': HORSE, 'R': DRAGON,
}

# ============================================================================
# Hand Pieces (持ち駒)
# ============================================================================
# In Shogi, captured pieces go to your "hand" and can be dropped back onto
# the board on a future turn. Only unpromoted pieces can be in hand (promoted
# pieces revert to their base form when captured).
#
# Gold cannot be promoted, so it's just "Gold" in hand.
# King can never be captured, so it's never in hand.

HAND_PIECE_TYPES = [PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK]

# Maximum possible count of each piece type in hand.
# These are determined by the total number of each piece in a Shogi set:
#   Pawns: 18 (9 per side), Lance: 4 (2 per side), etc.
HAND_PIECE_MAX = {
    PAWN: 18, LANCE: 4, KNIGHT: 4, SILVER: 4,
    GOLD: 4, BISHOP: 2, ROOK: 2,
}
