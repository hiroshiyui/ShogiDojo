//! Plays two USI engines against each other: is the new version stronger?
//!
//!     cargo run --release --bin dojo_match -- \
//!         --new target/release/dojo_usi --old /path/to/older/dojo_usi \
//!         --option EvalFile=/path/to/nn.bin --go "movetime 100" --jobs 6
//!
//! Every opening is played twice, with colours swapped, so an opening that
//! favours one side favours nobody. The match stops by itself as soon as the
//! result is clear (see `Tally::verdict`), or after `--games`.
//!
//! Give both engines the same *time*, not the same number of positions: most
//! improvements change how fast the engine is.

use dojo_engine::rules::{Outcome, can_declare_win, outcome};
use dojo_engine::{Color, Position, legal_moves};
use std::io::{BufRead, BufReader, Lines, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

type Error = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "usage: dojo_match --new ENGINE --old ENGINE
    [--option NAME=VALUE]      for both engines; may be repeated
    [--new-option NAME=VALUE]  for one engine; also --old-option
    [--go LIMIT]               per move (default: movetime 100)
    [--openings FILE]          one SFEN per line (default: tools/openings.txt)
    [--games N]                at most this many (default: 2000)
    [--jobs N]                 games at the same time (default: 1)
    [--elo N]                  the improvement to look for (default: 20)";

/// Longer games are draws.
const MOVE_LIMIT: u32 = 320;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

struct Settings {
    engines: [String; 2],
    options: [Vec<String>; 2],
    go: String,
    openings: Vec<String>,
    pairs: usize,
    jobs: usize,
    elo: f64,
}

fn parse_arguments() -> Result<Settings, Error> {
    let mut engines = [String::new(), String::new()];
    let mut options = [Vec::new(), Vec::new()];
    let mut go = "movetime 100".to_string();
    let mut file = concat!(env!("CARGO_MANIFEST_DIR"), "/tools/openings.txt").to_string();
    let (mut games, mut jobs, mut elo) = (2000, 1, 20.0);
    let mut arguments = std::env::args().skip(1);
    while let Some(name) = arguments.next() {
        let value = arguments.next().ok_or(USAGE)?;
        match name.as_str() {
            "--new" => engines[0] = value,
            "--old" => engines[1] = value,
            "--option" => options.iter_mut().for_each(|list| list.push(value.clone())),
            "--new-option" => options[0].push(value),
            "--old-option" => options[1].push(value),
            "--go" => go = value,
            "--openings" => file = value,
            "--games" => games = value.parse()?,
            "--jobs" => jobs = value.parse()?,
            "--elo" => elo = value.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    if engines.iter().any(String::is_empty) || jobs == 0 || elo <= 0.0 {
        return Err(USAGE.into());
    }
    let text = std::fs::read_to_string(&file).map_err(|error| format!("{file}: {error}"))?;
    let openings: Vec<String> = text.lines().map(str::to_string).collect();
    let pairs = usize::div_ceil(games, 2);
    if openings.len() < pairs {
        // Repeated openings would give the same games again and look like more
        // evidence than there is.
        let count = openings.len();
        return Err(format!("{file} has {count} openings, too few for {games} games").into());
    }
    Ok(Settings { engines, options, go, openings, pairs, jobs, elo })
}

fn run() -> Result<(), Error> {
    let settings = parse_arguments()?;
    let next = Mutex::new(0);
    let tally = Mutex::new(Tally::default());
    std::thread::scope(|scope| {
        let work = || -> Result<(), Error> {
            let start =
                |side: usize| Engine::start(&settings.engines[side], &settings.options[side]);
            let mut engines = [start(0)?, start(1)?];
            loop {
                let index = {
                    let mut next = next.lock().unwrap();
                    *next += 1;
                    *next - 1
                };
                if index >= settings.pairs || tally.lock().unwrap().verdict(settings.elo).is_some()
                {
                    return Ok(());
                }
                let opening = &settings.openings[index];
                let mut points = 0;
                for new_side in Color::ALL {
                    points += match play(&mut engines, new_side, opening, &settings.go)? {
                        Outcome::Draw => 1,
                        Outcome::Win(winner) => 2 * (winner == new_side) as usize,
                    };
                }
                let mut tally = tally.lock().unwrap();
                tally.pairs[points] += 1;
                if tally.count().is_multiple_of(10) {
                    println!("{}", tally.describe());
                }
            }
        };
        let threads: Vec<_> = (0..settings.jobs).map(|_| scope.spawn(work)).collect();
        // One broken engine makes the whole result doubtful, so report it.
        threads.into_iter().try_for_each(|thread| thread.join().expect("no panic"))
    })?;
    let tally = tally.into_inner().unwrap();
    println!("\nFinal: {}", tally.describe());
    println!(
        "{}",
        match tally.verdict(settings.elo) {
            Some(true) => "The new version is stronger.",
            Some(false) => "The new version is not (clearly) stronger.",
            None => "Not decided: more games are needed.",
        }
    );
    Ok(())
}

/// One game. `engines[0]` is the new version and plays `new_side`.
fn play(
    engines: &mut [Engine; 2],
    new_side: Color,
    opening: &str,
    go: &str,
) -> Result<Outcome, Error> {
    for engine in engines.iter_mut() {
        engine.send("usinewgame")?;
        engine.send("isready")?;
        engine.wait_for("readyok")?;
    }
    let mut position: Position = opening.parse()?;
    let mut command = format!("position sfen {opening} moves");
    for _ in 0..MOVE_LIMIT {
        if let Some(result) = outcome(&position) {
            return Ok(result);
        }
        let us = position.side_to_move();
        let engine = &mut engines[(us != new_side) as usize];
        engine.send(&command)?;
        engine.send(&format!("go {go}"))?;
        let answer = engine.wait_for("bestmove ")?;
        let text = answer.split_whitespace().nth(1).unwrap_or("");
        match text {
            "resign" => return Ok(Outcome::Win(us.other())),
            "win" if can_declare_win(&position) => return Ok(Outcome::Win(us)),
            _ => {}
        }
        let mv = position.parse_move(text).ok().filter(|mv| legal_moves(&position).contains(mv));
        let mv = mv.ok_or_else(|| {
            format!("{} played the illegal move '{text}' after: {command}", engine.name)
        })?;
        position.play(mv);
        command.push(' ');
        command.push_str(text);
    }
    Ok(Outcome::Draw)
}

/// A running USI engine.
struct Engine {
    name: String,
    process: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

impl Engine {
    fn start(name: &str, options: &[String]) -> Result<Engine, Error> {
        let mut process = Command::new(name)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|error| format!("cannot start {name}: {error}"))?;
        let input = process.stdin.take().expect("a pipe");
        let output = BufReader::new(process.stdout.take().expect("a pipe")).lines();
        let mut engine = Engine { name: name.into(), process, input, output };
        engine.send("usi")?;
        engine.wait_for("usiok")?;
        for option in options {
            let (name, value) = option.split_once('=').ok_or("options look like NAME=VALUE")?;
            engine.send(&format!("setoption name {name} value {value}"))?;
        }
        Ok(engine)
    }

    fn send(&mut self, text: &str) -> Result<(), Error> {
        writeln!(self.input, "{text}").map_err(|_| format!("{} has stopped", self.name).into())
    }

    fn wait_for(&mut self, start: &str) -> Result<String, Error> {
        for line in self.output.by_ref() {
            let line = line?;
            if line.starts_with(start) {
                return Ok(line);
            }
            if line.starts_with("info string error") {
                return Err(format!("{}: {line}", self.name).into());
            }
        }
        Err(format!("{} has stopped", self.name).into())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.process.wait();
    }
}

/// The results so far. Pairs of games are counted, not single games: the two
/// games of a pair share their opening and are not independent.
#[derive(Default)]
struct Tally {
    /// Number of pairs in which the new version got 0, 1, 2, 3 or 4 half points.
    pairs: [u32; 5],
}

impl Tally {
    fn count(&self) -> u32 {
        self.pairs.iter().sum()
    }

    /// Average score per game (0 to 1), and the variance of one pair's average.
    fn mean_and_variance(&self) -> (f64, f64) {
        let average = |value: &dyn Fn(f64) -> f64| {
            let sum: f64 = (0..5).map(|i| self.pairs[i] as f64 * value(i as f64 / 4.0)).sum();
            sum / self.count() as f64
        };
        let mean = average(&|score| score);
        (mean, average(&|score| (score - mean).powi(2)))
    }

    /// Some(true): stronger. Some(false): not stronger. None: not clear yet.
    ///
    /// Looking again and again and stopping at a lucky moment would fool us.
    /// The *sequential probability ratio test* (SPRT) allows it: it compares
    /// how well the results fit "`elo` stronger" and "equally strong", and
    /// stops when one fits 19 times better. It is then wrong in about 5% of
    /// cases.
    fn verdict(&self, elo: f64) -> Option<bool> {
        if self.count() < 20 {
            return None; // the variance is not known well enough
        }
        let (mean, variance) = self.mean_and_variance();
        let (equal, stronger) = (0.5, expected_score(elo));
        let ratio = self.count() as f64 * (stronger - equal) * (2.0 * mean - equal - stronger)
            / (2.0 * variance.max(0.001));
        let limit = 19_f64.ln();
        if ratio >= limit {
            Some(true)
        } else if ratio <= -limit {
            Some(false)
        } else {
            None
        }
    }

    fn describe(&self) -> String {
        let (mean, variance) = self.mean_and_variance();
        let margin = 1.96 * (variance / self.count() as f64).sqrt();
        format!(
            "{} games, score {:.1}%, Elo {:+.0} ({:+.0} to {:+.0})",
            2 * self.count(),
            100.0 * mean,
            elo_difference(mean),
            elo_difference(mean - margin),
            elo_difference(mean + margin),
        )
    }
}

fn expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10_f64.powf(-elo / 400.0))
}

fn elo_difference(score: f64) -> f64 {
    let score = score.clamp(0.001, 0.999); // 0% and 100% would be infinite
    -400.0 * (1.0 / score - 1.0).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elo_and_score_belong_together() {
        assert_eq!(elo_difference(0.5), 0.0);
        assert!((elo_difference(0.75) - 190.8).abs() < 0.1);
        assert!((elo_difference(expected_score(33.0)) - 33.0).abs() < 1e-9);
    }

    #[test]
    fn decides_only_when_the_result_is_clear() {
        assert_eq!(Tally { pairs: [0, 0, 0, 0, 10] }.verdict(20.0), None, "too few games");
        assert_eq!(Tally { pairs: [10, 20, 45, 22, 13] }.verdict(20.0), None);
        assert_eq!(Tally { pairs: [5, 15, 40, 40, 20] }.verdict(20.0), Some(true));
        assert_eq!(Tally { pairs: [20, 40, 40, 15, 5] }.verdict(20.0), Some(false));
    }

    #[test]
    fn describes_the_result() {
        let text = Tally { pairs: [0, 0, 10, 0, 10] }.describe();
        assert!(text.starts_with("40 games, score 75.0%, Elo +191"), "{text}");
    }
}
