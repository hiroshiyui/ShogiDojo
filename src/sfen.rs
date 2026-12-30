//! Positions and moves as text.
//!
//! **SFEN** describes a position:
//! `lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1`,
//! that is the board from rank a to rank i, the side to move, the pieces in
//! hand and the move number. Capital letters are Black's pieces, `+` marks a
//! promoted piece, and a number is that many empty squares.
//!
//! **USI** describes a move: `7g7f`, `8h2b+` (promotion), `P*5e` (drop).

use crate::movegen::{allowed_squares, legal_moves};
use crate::position::Position;
use crate::types::{Color, Kind, Move, Piece, Square};
use std::fmt;
use std::str::FromStr;

pub const START: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// Letters of the unpromoted kinds, in the order of [`Kind::ALL`].
const LETTERS: [char; 8] = ['P', 'L', 'N', 'S', 'B', 'R', 'G', 'K'];
/// How many of each there are in a set.
const SET: [usize; 8] = [18, 4, 4, 4, 2, 2, 4, 2];
/// The usual order for pieces in hand.
const HAND_ORDER: [Kind; 7] =
    [Kind::Rook, Kind::Bishop, Kind::Gold, Kind::Silver, Kind::Knight, Kind::Lance, Kind::Pawn];

/// Why a text is not a valid position or move.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError(String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseError {}

fn error<T>(message: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(message.into()))
}

fn piece_from_letter(letter: char) -> Option<Piece> {
    let index = LETTERS.iter().position(|&l| l == letter.to_ascii_uppercase())?;
    let color = if letter.is_ascii_uppercase() { Color::Black } else { Color::White };
    Some(Piece { kind: Kind::ALL[index], color })
}

fn letter(kind: Kind, color: Color) -> char {
    let letter = LETTERS[kind.base() as usize];
    if color == Color::Black { letter } else { letter.to_ascii_lowercase() }
}

impl Position {
    /// The normal starting position.
    pub fn start() -> Position {
        START.parse().expect("the starting position is valid")
    }

    /// Read what follows `position` in the USI protocol:
    /// `startpos`, `startpos moves 7g7f 3c3d` or `sfen <SFEN> moves ...`.
    pub fn from_usi(text: &str) -> Result<Position, ParseError> {
        let (setup, moves) = match text.split_once("moves") {
            Some((setup, moves)) => (setup.trim(), moves),
            None => (text.trim(), ""),
        };
        let mut position = if setup == "startpos" {
            Position::start()
        } else if let Some(sfen) = setup.strip_prefix("sfen ") {
            sfen.parse()?
        } else {
            return error(format!("expected 'startpos' or 'sfen', got '{setup}'"));
        };
        for text in moves.split_whitespace() {
            let mv = position.parse_move(text)?;
            position.play(mv);
        }
        Ok(position)
    }

    /// Read a USI move and check that it is legal here.
    pub fn parse_move(&self, text: &str) -> Result<Move, ParseError> {
        let mv: Move = text.parse()?;
        if legal_moves(self).contains(&mv) {
            Ok(mv)
        } else {
            error(format!("'{text}' is not a legal move in {self}"))
        }
    }
}

impl FromStr for Position {
    type Err = ParseError;

    fn from_str(sfen: &str) -> Result<Position, ParseError> {
        let fields: Vec<&str> = sfen.split_whitespace().collect();
        let (rows, side, hands, ply) = match fields[..] {
            [rows, side, hands] => (rows, side, hands, "1"),
            [rows, side, hands, ply] => (rows, side, hands, ply),
            _ => return error("an SFEN needs 3 or 4 parts"),
        };
        let board = parse_board(rows)?;
        let side = match side {
            "b" => Color::Black,
            "w" => Color::White,
            _ => return error(format!("side to move must be b or w, not '{side}'")),
        };
        let hands = parse_hands(hands)?;
        let ply = match ply.parse() {
            Ok(ply) if ply >= 1 => ply,
            _ => return error(format!("invalid move number '{ply}'")),
        };
        check_pieces(&board, &hands)?;
        let position = Position::from_parts(board, hands, side, ply);
        let waiting = side.other();
        let king = position.king(waiting);
        if !position.attackers_to(king, side, position.occupied()).is_empty() {
            return error("the player who just moved is still in check");
        }
        Ok(position)
    }
}

fn parse_board(text: &str) -> Result<[Option<Piece>; 81], ParseError> {
    let mut board = [None; 81];
    let rows: Vec<&str> = text.split('/').collect();
    if rows.len() != 9 {
        return error(format!("the board needs 9 ranks, got {}", rows.len()));
    }
    for (rank, row) in rows.iter().enumerate() {
        let mut column = 0; // from the left: 0 is file 9
        let mut promoted = false;
        for symbol in row.chars() {
            if let Some(empty) = symbol.to_digit(10) {
                if promoted || empty == 0 {
                    return error(format!("unexpected '{symbol}' in rank {}", rank + 1));
                }
                column += empty as usize;
            } else if symbol == '+' && !promoted {
                promoted = true;
            } else if let Some(mut piece) = piece_from_letter(symbol) {
                if promoted {
                    piece.kind = match piece.kind.promoted() {
                        Some(kind) => kind,
                        None => return error(format!("'+{symbol}' cannot be promoted")),
                    };
                    promoted = false;
                }
                if column >= 9 {
                    return error(format!("rank {} is too long", rank + 1));
                }
                board[Square::at(8 - column, rank).index()] = Some(piece);
                column += 1;
            } else {
                return error(format!("unexpected '{symbol}' in rank {}", rank + 1));
            }
        }
        if column != 9 || promoted {
            return error(format!("rank {} does not describe 9 squares", rank + 1));
        }
    }
    Ok(board)
}

fn parse_hands(text: &str) -> Result<[[u8; Kind::HAND_COUNT]; 2], ParseError> {
    let mut hands = [[0; Kind::HAND_COUNT]; 2];
    if text == "-" {
        return Ok(hands);
    }
    let mut count: Option<usize> = None;
    for symbol in text.chars() {
        if let Some(digit) = symbol.to_digit(10) {
            let value = count.unwrap_or(0) * 10 + digit as usize;
            if value == 0 || value > 18 {
                return error("invalid number of pieces in hand");
            }
            count = Some(value);
            continue;
        }
        match piece_from_letter(symbol) {
            Some(piece) if piece.kind != Kind::King => {
                let held = &mut hands[piece.color as usize][piece.kind as usize];
                if *held != 0 {
                    return error(format!("'{symbol}' is listed twice in hand"));
                }
                *held = count.take().unwrap_or(1) as u8;
            }
            _ => return error(format!("unexpected '{symbol}' in hand")),
        }
    }
    if count.is_some() {
        return error("a number without a piece in hand");
    }
    Ok(hands)
}

fn check_pieces(
    board: &[Option<Piece>; 81],
    hands: &[[u8; Kind::HAND_COUNT]; 2],
) -> Result<(), ParseError> {
    let mut counts = [0; 8];
    let mut kings = [0; 2];
    let mut pawns = [[0; 9]; 2];
    for square in Square::all() {
        let Some(piece) = board[square.index()] else { continue };
        counts[piece.kind.base() as usize] += 1;
        if piece.kind == Kind::King {
            kings[piece.color as usize] += 1;
        }
        if piece.kind == Kind::Pawn {
            pawns[piece.color as usize][square.file()] += 1;
        }
        if !allowed_squares(piece.kind, piece.color).contains(square) {
            return error(format!("the {:?} on {square} could never move", piece.kind));
        }
    }
    if kings != [1, 1] {
        return error("each player needs exactly one king");
    }
    if pawns.iter().flatten().any(|&n| n > 1) {
        return error("two pawns of one player on the same file");
    }
    for (kind, &limit) in SET.iter().enumerate() {
        let held: usize = hands.iter().map(|h| h.get(kind).map_or(0, |&n| n as usize)).sum();
        if counts[kind] + held > limit {
            return error(format!("too many pieces of kind {:?}", Kind::ALL[kind]));
        }
    }
    Ok(())
}

/// Writes the position as SFEN.
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in 0..9 {
            if rank > 0 {
                f.write_str("/")?;
            }
            let mut empty = 0;
            for file in (0..9).rev() {
                let Some(piece) = self.piece_on(Square::at(file, rank)) else {
                    empty += 1;
                    continue;
                };
                if empty > 0 {
                    write!(f, "{empty}")?;
                    empty = 0;
                }
                if piece.kind.is_promoted() {
                    f.write_str("+")?;
                }
                write!(f, "{}", letter(piece.kind, piece.color))?;
            }
            if empty > 0 {
                write!(f, "{empty}")?;
            }
        }
        f.write_str(if self.side_to_move() == Color::Black { " b " } else { " w " })?;
        let mut nothing = true;
        for color in Color::ALL {
            for kind in HAND_ORDER {
                let count = self.hand(color, kind);
                if count > 1 {
                    write!(f, "{count}")?;
                }
                if count > 0 {
                    write!(f, "{}", letter(kind, color))?;
                    nothing = false;
                }
            }
        }
        if nothing {
            f.write_str("-")?;
        }
        write!(f, " {}", self.ply())
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.file() + 1, (b'a' + self.rank() as u8) as char)
    }
}

impl FromStr for Square {
    type Err = ParseError;

    fn from_str(text: &str) -> Result<Square, ParseError> {
        match text.as_bytes() {
            [file @ b'1'..=b'9', rank @ b'a'..=b'i'] => {
                Ok(Square::at((file - b'1') as usize, (rank - b'a') as usize))
            }
            _ => error(format!("'{text}' is not a square")),
        }
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.from(), self.dropped()) {
            (Some(from), _) => write!(f, "{from}{}", self.to())?,
            (None, Some(kind)) => write!(f, "{}*{}", letter(kind, Color::Black), self.to())?,
            (None, None) => unreachable!("a move is either on the board or a drop"),
        }
        f.write_str(if self.is_promotion() { "+" } else { "" })
    }
}

/// Reads the notation only; use [`Position::parse_move`] to check legality.
impl FromStr for Move {
    type Err = ParseError;

    fn from_str(text: &str) -> Result<Move, ParseError> {
        let invalid = || ParseError(format!("'{text}' is not a USI move"));
        if !text.is_ascii() || text.len() < 4 {
            return Err(invalid());
        }
        let to = text[2..4].parse()?;
        if let Some(name) = text[..2].strip_suffix('*') {
            let letter = name.chars().next().filter(char::is_ascii_uppercase);
            return match letter.and_then(piece_from_letter) {
                Some(piece) if piece.kind != Kind::King && text.len() == 4 => {
                    Ok(Move::drop(piece.kind, to))
                }
                _ => Err(invalid()),
            };
        }
        let from = text[..2].parse()?;
        match &text[4..] {
            "" => Ok(Move::board(from, to, false)),
            "+" => Ok(Move::board(from, to, true)),
            _ => Err(invalid()),
        }
    }
}
