//! Counts move sequences, to test and time the move generator.
//!
//!     cargo run --release --bin perft -- 5
//!     cargo run --release --bin perft -- 4 "sfen <SFEN>"

use dojo_engine::{Position, perft};
use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let depth: u32 = match arguments.next().map(|text| text.parse()) {
        Some(Ok(depth)) => depth,
        _ => {
            eprintln!("usage: perft DEPTH [\"startpos moves ...\" | \"sfen ...\"]");
            std::process::exit(2);
        }
    };
    let setup = arguments.next().unwrap_or_else(|| "startpos".into());
    let mut position = Position::from_usi(&setup).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    let start = Instant::now();
    let nodes = perft(&mut position, depth);
    let seconds = start.elapsed().as_secs_f64();
    println!("{nodes} nodes, {seconds:.2} s, {:.1} million/s", nodes as f64 / seconds / 1e6);
}
