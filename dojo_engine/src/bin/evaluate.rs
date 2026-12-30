//! Evaluates positions with a network, to compare with other programs.
//!
//!     cargo run --release --bin evaluate -- nn.bin < positions.txt
//!     cargo run --release --bin evaluate -- nn.bin --fv-scale 1 < positions.txt
//!     cargo run --release --bin evaluate -- nn.bin --speed
//!
//! Reads one SFEN per line (anything after `|` is ignored) and prints one
//! score per line. `--speed` measures evaluations per second instead.

use dojo_engine::nnue::{Backend, Evaluator, Network};
use dojo_engine::{Position, legal_moves};
use std::io::BufRead;
use std::time::Instant;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let path = arguments.next().ok_or("usage: evaluate NN_BIN [--fv-scale N] [--speed]")?;
    let mut network = Network::from_bytes(&std::fs::read(path)?)?;
    let mut speed = false;
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--speed" => speed = true,
            "--fv-scale" => {
                let scale: i32 = arguments.next().ok_or("--fv-scale needs a number")?.parse()?;
                if scale <= 0 {
                    return Err("--fv-scale must be positive".into());
                }
                network.set_fv_scale(scale);
            }
            _ => return Err(format!("unknown argument {argument}").into()),
        }
    }
    if speed {
        for backend in Backend::ALL {
            if network.set_backend(backend) {
                measure(&network, backend)?;
            }
        }
        return Ok(());
    }
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let position: Position = line.split('|').next().unwrap_or("").parse()?;
        println!("{}", Evaluator::new(&network).evaluate(&position));
    }
    Ok(())
}

/// Evaluate every position two moves away from a middle game, as a search
/// would: play, evaluate, take back.
fn measure(network: &Network, backend: Backend) -> Result<(), Box<dyn std::error::Error>> {
    let sfen = "l2sgk1nl/1r2gs1b1/p1n1ppppp/2pp5/1p5P1/2P1P4/PPSP1PP1P/1BGS3R1/LN1K1G1NL b - 25";
    let mut position: Position = sfen.parse()?;
    let mut evaluator = Evaluator::new(network);
    let start = Instant::now();
    let (mut count, mut total) = (0_u64, 0_i64);
    while start.elapsed().as_secs_f64() < 1.0 {
        for &first in legal_moves(&position).iter() {
            evaluator.play(&position, first);
            position.play(first);
            for &second in legal_moves(&position).iter() {
                evaluator.play(&position, second);
                position.play(second);
                total += evaluator.evaluate(&position) as i64;
                count += 1;
                position.undo();
                evaluator.undo();
            }
            position.undo();
            evaluator.undo();
        }
    }
    let rate = count as f64 / start.elapsed().as_secs_f64();
    let mean = total as f64 / count as f64;
    println!("{backend:?}: {:.2} million evaluations/s (mean score {mean:.3})", rate / 1e6);
    Ok(())
}
