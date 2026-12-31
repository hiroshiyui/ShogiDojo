//! The smallest useful program: let the engine choose a move.
//!
//! ```bash
//! cargo run --release --example choose_move -- ../nnue_kp256.nnue 1000
//! ```
//!
//! An app does the same, see `doc/nnue/Deployment.md`.

use std::sync::atomic::AtomicBool;
use std::time::Duration;

use dojo_engine::nnue::Network;
use dojo_engine::search::table::Table;
use dojo_engine::search::time::Budget;
use dojo_engine::search::{Decision, Limits, Profile, search};
use dojo_engine::{Position, legal_moves};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let file = arguments.next().ok_or("usage: choose_move NN.BIN [MILLISECONDS]")?;
    let milliseconds = arguments.next().map_or(Ok(1000), |text| text.parse())?;

    // Once, when the app starts. Both can be used for many games.
    let network = Network::from_bytes(&std::fs::read(file)?)?;
    let table = Table::new(64); // MB; call `table.clear()` before each new game

    // The game so far. Play the moves instead of starting from a later position:
    // the engine needs them to notice repetitions (千日手).
    let mut position = Position::start();
    for text in ["7g7f", "3c3d", "2g2f", "8c8d"] {
        let mv = position.parse_move(text)?; // an error if the move is illegal
        position.play(mv);
    }

    let limits = Limits {
        time: Some(Budget::fixed(Duration::from_millis(milliseconds))),
        threads: 2, // not more than the phone has fast cores
        profile: Profile::Yaneuraou,
        ..Limits::default()
    };
    // Set this to `true` from another thread to get the answer at once.
    let stop = AtomicBool::new(false);
    let (decision, report) = search(&position, &network, &table, limits, &stop, &mut |report| {
        println!("depth {:2}, score {:5}", report.depth, report.score);
    });

    match decision {
        Decision::Play(mv) => {
            assert!(legal_moves(&position).contains(&mv));
            println!("{mv}, after {} positions", report.nodes);
        }
        Decision::Resign => println!("no legal move: the game is lost"),
        Decision::DeclareWin => println!("won by the entering-king rule (入玉宣言)"),
    }
    Ok(())
}
