//! Players, pieces, squares and moves.

/// A player. Black (先手) moves first and plays *up* the board, towards rank 1 (一段目).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Color {
    Black = 0,
    White = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::Black, Color::White];

    pub const fn other(self) -> Color {
        match self {
            Color::Black => Color::White,
            Color::White => Color::Black,
        }
    }
}

/// A kind of piece. A promoted kind has the number of its base kind plus 8.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Kind {
    Pawn = 0,
    Lance = 1,
    Knight = 2,
    Silver = 3,
    Bishop = 4,
    Rook = 5,
    Gold = 6,
    King = 7,
    ProPawn = 8,
    ProLance = 9,
    ProKnight = 10,
    ProSilver = 11,
    /// Promoted bishop (馬)
    Horse = 12,
    /// Promoted rook (龍)
    Dragon = 13,
}

impl Kind {
    pub const COUNT: usize = 14;
    pub const ALL: [Kind; Kind::COUNT] = [
        Kind::Pawn,
        Kind::Lance,
        Kind::Knight,
        Kind::Silver,
        Kind::Bishop,
        Kind::Rook,
        Kind::Gold,
        Kind::King,
        Kind::ProPawn,
        Kind::ProLance,
        Kind::ProKnight,
        Kind::ProSilver,
        Kind::Horse,
        Kind::Dragon,
    ];
    /// The kinds that can be held in hand, as an index into [`Kind::ALL`].
    pub const HAND_COUNT: usize = 7;

    /// The promoted kind, or `None` for gold, king and promoted pieces.
    pub const fn promoted(self) -> Option<Kind> {
        match self {
            Kind::Pawn => Some(Kind::ProPawn),
            Kind::Lance => Some(Kind::ProLance),
            Kind::Knight => Some(Kind::ProKnight),
            Kind::Silver => Some(Kind::ProSilver),
            Kind::Bishop => Some(Kind::Horse),
            Kind::Rook => Some(Kind::Dragon),
            _ => None,
        }
    }

    /// The unpromoted kind: what a captured piece becomes in hand.
    pub const fn base(self) -> Kind {
        let index = self as usize;
        if index >= 8 { Kind::ALL[index - 8] } else { self }
    }

    pub const fn is_promoted(self) -> bool {
        self as u8 >= 8
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Piece {
    pub kind: Kind,
    pub color: Color,
}

/// One of the 81 squares, numbered down each file, starting from file 1:
/// 0 is 1a (１一), 1 is 1b (１二), 9 is 2a (２一), 80 is 9i (９九).
///
/// This is the numbering of YaneuraOu and of our NNUE training data.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Square(u8);

impl Square {
    pub const COUNT: usize = 81;

    /// # Panics
    /// If `index` is above 80.
    pub const fn new(index: usize) -> Square {
        assert!(index < Square::COUNT);
        Square(index as u8)
    }

    /// `file` 0 is file 1 (１筋); `rank` 0 is rank a (一段目).
    pub const fn at(file: usize, rank: usize) -> Square {
        assert!(file < 9 && rank < 9);
        Square((file * 9 + rank) as u8)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub const fn file(self) -> usize {
        self.0 as usize / 9
    }

    pub const fn rank(self) -> usize {
        self.0 as usize % 9
    }

    /// The rank counted from `color`'s far side: 0 to 2 is the promotion zone.
    pub const fn rank_for(self, color: Color) -> usize {
        match color {
            Color::Black => self.rank(),
            Color::White => 8 - self.rank(),
        }
    }

    pub fn all() -> impl Iterator<Item = Square> {
        (0..Square::COUNT).map(Square::new)
    }
}

/// A move in 16 bits, laid out like YaneuraOu's:
/// bits 0-6 the target, bits 7-13 the origin (or the kind dropped),
/// bit 14 = drop, bit 15 = promotion.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Move(u16);

impl Move {
    const DROP: u16 = 1 << 14;
    const PROMOTE: u16 = 1 << 15;
    /// A placeholder that is never a legal move (it goes from 1a to 1a).
    pub const NONE: Move = Move(0);

    pub const fn board(from: Square, to: Square, promote: bool) -> Move {
        Move(to.0 as u16 | (from.0 as u16) << 7 | if promote { Move::PROMOTE } else { 0 })
    }

    pub const fn drop(kind: Kind, to: Square) -> Move {
        Move(to.0 as u16 | (kind as u16) << 7 | Move::DROP)
    }

    pub const fn to(self) -> Square {
        Square((self.0 & 127) as u8)
    }

    /// Where the piece comes from; `None` for a drop.
    pub const fn from(self) -> Option<Square> {
        if self.0 & Move::DROP != 0 { None } else { Some(Square((self.0 >> 7 & 127) as u8)) }
    }

    /// The kind that is dropped; `None` for a move on the board.
    pub const fn dropped(self) -> Option<Kind> {
        if self.0 & Move::DROP == 0 { None } else { Some(Kind::ALL[(self.0 >> 7 & 127) as usize]) }
    }

    /// The 16 bits, to store a move compactly.
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }

    /// The reverse of [`bits`](Move::bits).
    pub(crate) const fn from_bits(bits: u16) -> Move {
        Move(bits)
    }

    pub const fn is_promotion(self) -> bool {
        self.0 & Move::PROMOTE != 0
    }
}
