//! The board, and playing and taking back moves.

use crate::attacks::{between, bishop_attacks, lance_attacks, rook_attacks, step_attacks};
use crate::bitboard::Bitboard;
use crate::types::{Color, Kind, Move, Piece, Square};
use crate::zobrist;

/// What must be remembered for each position of the game so far.
#[derive(Clone, Debug)]
pub(crate) struct State {
    pub key: u64,
    /// Enemy pieces that give check to the side to move.
    pub checkers: Bitboard,
    /// How many checks in a row each player has given up to here.
    pub check_run: [u16; 2],
    /// The move that led here, and what it captured (needed to take it back).
    played: Move,
    captured: Option<Kind>,
}

/// A position together with the game that led to it.
#[derive(Clone, Debug)]
pub struct Position {
    board: [Option<Piece>; 81],
    by_color: [Bitboard; 2],
    by_kind: [Bitboard; Kind::COUNT],
    kings: [Square; 2],
    hands: [[u8; Kind::HAND_COUNT]; 2],
    side: Color,
    /// The move number shown in SFEN; 1 at the start.
    first_ply: u32,
    pub(crate) states: Vec<State>,
}

impl Position {
    /// Build a position. The caller ([`crate::sfen`]) must have checked that it is
    /// possible, in particular that each side has exactly one king.
    pub(crate) fn from_parts(
        board: [Option<Piece>; 81],
        hands: [[u8; Kind::HAND_COUNT]; 2],
        side: Color,
        first_ply: u32,
    ) -> Position {
        let mut position = Position {
            board,
            by_color: [Bitboard::EMPTY; 2],
            by_kind: [Bitboard::EMPTY; Kind::COUNT],
            kings: [Square::new(0); 2],
            hands,
            side,
            first_ply,
            states: Vec::with_capacity(512),
        };
        let mut key = if side == Color::White { zobrist::WHITE_TO_MOVE } else { 0 };
        for square in Square::all() {
            if let Some(piece) = board[square.index()] {
                let here = Bitboard::of(square);
                position.by_color[piece.color as usize] |= here;
                position.by_kind[piece.kind as usize] |= here;
                if piece.kind == Kind::King {
                    position.kings[piece.color as usize] = square;
                }
                key ^= zobrist::board(piece.color, piece.kind, square);
            }
        }
        for color in Color::ALL {
            for (kind, &count) in hands[color as usize].iter().enumerate() {
                key ^= zobrist::hand(color, Kind::ALL[kind], count as usize);
            }
        }
        let checkers =
            position.attackers_to(position.king(side), side.other(), position.occupied());
        position.states.push(State {
            key,
            checkers,
            check_run: [0; 2],
            played: Move::NONE,
            captured: None,
        });
        position
    }

    pub fn side_to_move(&self) -> Color {
        self.side
    }

    pub fn piece_on(&self, square: Square) -> Option<Piece> {
        self.board[square.index()]
    }

    /// How many pieces of a kind a player holds. `kind` must be unpromoted.
    pub fn hand(&self, color: Color, kind: Kind) -> usize {
        self.hands[color as usize][kind as usize] as usize
    }

    pub fn king(&self, color: Color) -> Square {
        self.kings[color as usize]
    }

    pub fn pieces(&self, color: Color) -> Bitboard {
        self.by_color[color as usize]
    }

    pub fn pieces_of(&self, color: Color, kind: Kind) -> Bitboard {
        self.by_color[color as usize] & self.by_kind[kind as usize]
    }

    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    /// A number that identifies this position: board, hands and side to move.
    pub fn key(&self) -> u64 {
        self.state().key
    }

    /// Enemy pieces that give check to the side to move.
    pub fn checkers(&self) -> Bitboard {
        self.state().checkers
    }

    /// The move that led here; `Move::NONE` after a pass and at the start.
    pub fn last_move(&self) -> Move {
        self.state().played
    }

    pub fn in_check(&self) -> bool {
        !self.checkers().is_empty()
    }

    /// The number of the next move; 1 at the start of a game.
    pub fn ply(&self) -> u32 {
        self.first_ply + (self.states.len() - 1) as u32
    }

    pub(crate) fn state(&self) -> &State {
        self.states.last().expect("there is always a current state")
    }

    /// Pieces of `color` that attack `square`, as if `occupied` were the
    /// occupied squares.
    ///
    /// Trick: if a black silver on X attacks Y, then a white silver on Y
    /// attacks X. So we look *from* the square with the other color's moves.
    pub fn attackers_to(&self, square: Square, color: Color, occupied: Bitboard) -> Bitboard {
        let from_here = color.other();
        let of = |kind: Kind| self.by_kind[kind as usize];
        let golds = of(Kind::Gold)
            | of(Kind::ProPawn)
            | of(Kind::ProLance)
            | of(Kind::ProKnight)
            | of(Kind::ProSilver);
        let step = |kind: Kind| step_attacks(kind, from_here, square);
        let mut found = step(Kind::Pawn) & of(Kind::Pawn)
            | step(Kind::Knight) & of(Kind::Knight)
            | step(Kind::Silver) & of(Kind::Silver)
            | step(Kind::Gold) & golds
            | step(Kind::King) & (of(Kind::King) | of(Kind::Horse) | of(Kind::Dragon));
        let ours = self.by_color[color as usize];
        let diagonal = (of(Kind::Bishop) | of(Kind::Horse)) & ours;
        if !diagonal.is_empty() {
            found |= bishop_attacks(square, occupied) & diagonal;
        }
        let straight = (of(Kind::Rook) | of(Kind::Dragon)) & ours;
        if !straight.is_empty() {
            found |= rook_attacks(square, occupied) & straight;
        }
        let lances = of(Kind::Lance) & ours;
        if !lances.is_empty() {
            found |= lance_attacks(from_here, square, occupied) & lances;
        }
        found & ours
    }

    /// All pieces of both sides that attack a square. Cheaper than asking for
    /// each side separately with [`attackers_to`](Position::attackers_to).
    pub fn all_attackers_to(&self, square: Square, occupied: Bitboard) -> Bitboard {
        let of = |kind: Kind| self.by_kind[kind as usize];
        let golds = of(Kind::Gold)
            | of(Kind::ProPawn)
            | of(Kind::ProLance)
            | of(Kind::ProKnight)
            | of(Kind::ProSilver);
        let mut found = self.sliders_to(square, occupied)
            | step_attacks(Kind::King, Color::Black, square)
                & (of(Kind::King) | of(Kind::Horse) | of(Kind::Dragon));
        for color in Color::ALL {
            let step = |kind: Kind| step_attacks(kind, color.other(), square);
            found |= self.pieces(color)
                & (step(Kind::Pawn) & of(Kind::Pawn)
                    | step(Kind::Knight) & of(Kind::Knight)
                    | step(Kind::Silver) & of(Kind::Silver)
                    | step(Kind::Gold) & golds);
        }
        found
    }

    /// The rooks, bishops and lances of both sides (also promoted) that attack a
    /// square from a distance.
    pub fn sliders_to(&self, square: Square, occupied: Bitboard) -> Bitboard {
        let of = |kind: Kind| self.by_kind[kind as usize];
        let lances = |color: Color| {
            lance_attacks(color.other(), square, occupied) & self.pieces_of(color, Kind::Lance)
        };
        bishop_attacks(square, occupied) & (of(Kind::Bishop) | of(Kind::Horse))
            | rook_attacks(square, occupied) & (of(Kind::Rook) | of(Kind::Dragon))
            | lances(Color::Black)
            | lances(Color::White)
    }

    /// Pieces of `color` that may only move along the line to their own king,
    /// because leaving it would expose the king to a sliding piece ("pinned").
    pub fn pinned(&self, color: Color, occupied: Bitboard) -> Bitboard {
        self.shields(color, occupied) & self.pieces(color)
    }

    /// Pieces of either side that alone stand between the king of `color` and
    /// a sliding piece attacking it. One of the king's own side is pinned; one
    /// of the attacker's side gives check by moving away ("discovered check").
    pub fn shields(&self, color: Color, occupied: Bitboard) -> Bitboard {
        let king = self.king(color);
        let enemy = color.other();
        let of = |kind: Kind| self.pieces_of(enemy, kind);
        // Enemy sliders that would attack the king on an empty board.
        let snipers = rook_attacks(king, Bitboard::EMPTY) & (of(Kind::Rook) | of(Kind::Dragon))
            | bishop_attacks(king, Bitboard::EMPTY) & (of(Kind::Bishop) | of(Kind::Horse))
            | lance_attacks(color, king, Bitboard::EMPTY) & of(Kind::Lance);
        let mut shields = Bitboard::EMPTY;
        for sniper in snipers {
            let blockers = between(king, sniper) & occupied;
            if !blockers.has_many() {
                shields |= blockers;
            }
        }
        shields
    }

    fn put(&mut self, piece: Piece, square: Square) {
        let here = Bitboard::of(square);
        self.board[square.index()] = Some(piece);
        self.by_color[piece.color as usize] |= here;
        self.by_kind[piece.kind as usize] |= here;
    }

    fn take(&mut self, square: Square) -> Piece {
        let here = Bitboard::of(square);
        let piece = self.board[square.index()].take().expect("a piece on this square");
        self.by_color[piece.color as usize] ^= here;
        self.by_kind[piece.kind as usize] ^= here;
        piece
    }

    /// Play a move. It must be legal (see [`crate::legal_moves`]).
    pub fn play(&mut self, mv: Move) {
        self.play_knowing(mv, None);
    }

    /// Like [`play`](Position::play), but faster if it is known already whether
    /// the move gives check.
    pub fn play_knowing(&mut self, mv: Move, gives_check: Option<bool>) {
        let us = self.side;
        let to = mv.to();
        let mut key = self.key() ^ zobrist::WHITE_TO_MOVE;
        let mut captured = None;
        let placed = match (mv.from(), mv.dropped()) {
            (Some(from), _) => {
                if self.board[to.index()].is_some() {
                    let victim = self.take(to);
                    key ^= zobrist::board(victim.color, victim.kind, to);
                    let base = victim.kind.base();
                    let count = self.hand(us, base);
                    key ^= zobrist::hand(us, base, count) ^ zobrist::hand(us, base, count + 1);
                    self.hands[us as usize][base as usize] += 1;
                    captured = Some(victim.kind);
                }
                let mut piece = self.take(from);
                key ^= zobrist::board(us, piece.kind, from);
                if mv.is_promotion() {
                    piece.kind = piece.kind.promoted().expect("a piece that can promote");
                }
                if piece.kind == Kind::King {
                    self.kings[us as usize] = to;
                }
                piece
            }
            (None, Some(kind)) => {
                let count = self.hand(us, kind);
                key ^= zobrist::hand(us, kind, count) ^ zobrist::hand(us, kind, count - 1);
                self.hands[us as usize][kind as usize] -= 1;
                Piece { kind, color: us }
            }
            (None, None) => unreachable!("a move is either on the board or a drop"),
        };
        self.put(placed, to);
        key ^= zobrist::board(us, placed.kind, to);
        self.side = us.other();

        let find = || self.attackers_to(self.king(self.side), us, self.occupied());
        let checkers = if gives_check == Some(false) { Bitboard::EMPTY } else { find() };
        debug_assert!(gives_check.is_none_or(|known| known != find().is_empty()));
        let mut check_run = self.state().check_run;
        check_run[us as usize] = if checkers.is_empty() { 0 } else { check_run[us as usize] + 1 };
        self.states.push(State { key, checkers, check_run, played: mv, captured });
    }

    /// Let the side to move pass. This is not a legal move; a search uses it to
    /// ask how good a position is even without moving. Undone by
    /// [`undo`](Position::undo).
    ///
    /// # Panics
    /// If the side to move is in check.
    pub fn pass(&mut self) {
        assert!(!self.in_check(), "passing would leave the king in check");
        let us = self.side;
        let key = self.key() ^ zobrist::WHITE_TO_MOVE;
        let mut check_run = self.state().check_run;
        check_run[us as usize] = 0;
        self.side = us.other();
        let checkers = Bitboard::EMPTY;
        self.states.push(State { key, checkers, check_run, played: Move::NONE, captured: None });
    }

    /// Take back the last move or pass.
    ///
    /// # Panics
    /// If no move has been played.
    pub fn undo(&mut self) {
        assert!(self.states.len() > 1, "there is no move to take back");
        let state = self.states.pop().expect("checked above");
        let us = self.side.other();
        self.side = us;
        if state.played == Move::NONE {
            return; // it was a pass
        }
        let to = state.played.to();
        let mut piece = self.take(to);
        match state.played.from() {
            Some(from) => {
                if state.played.is_promotion() {
                    piece.kind = piece.kind.base();
                }
                if piece.kind == Kind::King {
                    self.kings[us as usize] = from;
                }
                self.put(piece, from);
                if let Some(kind) = state.captured {
                    self.hands[us as usize][kind.base() as usize] -= 1;
                    self.put(Piece { kind, color: us.other() }, to);
                }
            }
            None => self.hands[us as usize][piece.kind as usize] += 1,
        }
    }
}
