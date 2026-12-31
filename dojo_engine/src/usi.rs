//! USI (Universal Shogi Interface): the text protocol between a Shogi app and
//! an engine.
//!
//! The app sends a line such as `position startpos moves 7g7f` and then
//! `go byoyomi 1000`; the engine answers `bestmove 3c3d`. The search runs in
//! its own thread, so that `stop` works at any time.

use crate::nnue::Network;
use crate::position::Position;
use crate::search::policy::Policy;
use crate::search::simple_policy::SimplePolicy;
use crate::search::table::Table;
use crate::search::temperature::{Dice, search_loosely};
use crate::search::time::{Budget, Clock};
use crate::search::{Decision, Limits, MATE, MATE_LIMIT, Profile, Report};
use crate::types::Color;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub struct Engine<W: Write + Send + 'static> {
    output: Arc<Mutex<W>>,
    position: Position,
    eval_file: PathBuf,
    fv_scale: i32,
    hash_megabytes: usize,
    threads: usize,
    profile: Profile,
    /// Other numbers for the profile, for experiments: `name=value,name=value`.
    policy: String,
    /// The numbers to play with. Read from `policy` when the engine gets ready,
    /// because only then the profile is certain.
    numbers: (Policy, SimplePolicy),
    /// How loosely to play, in hundredths of a pawn; 0 is the best move, and
    /// `None` leaves it to the profile.
    temperature: Option<usize>,
    /// Time kept back for delays between the app and the engine.
    margin: Duration,
    /// Loaded at `isready`, which is when an app expects to wait.
    ready: Option<(Arc<Network>, Arc<Table>)>,
    stop: Arc<AtomicBool>,
    thinking: Option<JoinHandle<()>>,
}

impl<W: Write + Send + 'static> Engine<W> {
    pub fn new(output: W) -> Engine<W> {
        Engine {
            output: Arc::new(Mutex::new(output)),
            position: Position::start(),
            eval_file: "nn.bin".into(),
            fv_scale: crate::nnue::network::FV_SCALE,
            hash_megabytes: 64,
            threads: 1,
            profile: Profile::default(),
            policy: String::new(),
            numbers: Default::default(),
            temperature: None,
            margin: Duration::from_millis(100),
            ready: None,
            stop: Arc::new(AtomicBool::new(false)),
            thinking: None,
        }
    }

    /// Answer commands until `quit` or the end of the input.
    pub fn run(&mut self, input: impl BufRead) {
        for line in input.lines() {
            let Ok(line) = line else { break };
            if line.trim() == "quit" {
                break;
            }
            if let Err(message) = self.handle(line.trim()) {
                self.say(&format!("info string error: {message}"));
            }
        }
        self.stop_thinking();
    }

    fn say(&self, text: &str) {
        say(&self.output, text);
    }

    fn handle(&mut self, line: &str) -> Result<(), String> {
        let (command, rest) = line.split_once(' ').unwrap_or((line, ""));
        match command {
            "usi" => {
                self.say(concat!("id name dojo_engine ", env!("CARGO_PKG_VERSION")));
                self.say("id author Shogi Dojo");
                self.say("option name USI_Hash type spin default 64 min 1 max 4096");
                self.say("option name Threads type spin default 1 min 1 max 64");
                self.say(
                    "option name Profile type combo default dojo var dojo var yaneuraou var simple",
                );
                self.say("option name Policy type string default <empty>");
                self.say("option name TemperaturePercent type spin default -1 min -1 max 200");
                self.say("option name EvalFile type filename default nn.bin");
                self.say("option name FV_SCALE type spin default 16 min 1 max 128");
                self.say("option name NetworkDelay type spin default 100 min 0 max 10000");
                self.say("usiok");
            }
            "setoption" => self.set_option(rest)?,
            "isready" => {
                self.stop_thinking();
                self.load()?;
                self.say("readyok");
            }
            "usinewgame" => {
                self.stop_thinking();
                if let Some((_, table)) = &self.ready {
                    table.clear();
                }
            }
            "position" => {
                self.stop_thinking();
                self.position = Position::from_usi(rest).map_err(|error| error.to_string())?;
            }
            // Tsume-shogi search: apps wait for this answer.
            "go" if rest.starts_with("mate") => self.say("checkmate notimplemented"),
            "go" => self.go(rest)?,
            "stop" | "gameover" => self.stop_thinking(),
            // The protocol says to ignore what one does not know.
            _ => {}
        }
        Ok(())
    }

    /// `name <NAME> value <VALUE>`
    fn set_option(&mut self, text: &str) -> Result<(), String> {
        let (name, value) = text
            .strip_prefix("name ")
            .and_then(|text| text.split_once(" value "))
            .ok_or_else(|| format!("cannot read the option '{text}'"))?;
        let number = |low: usize, high: usize| match value.trim().parse() {
            Ok(number) if (low..=high).contains(&number) => Ok(number),
            _ => Err(format!("{name} must be a number from {low} to {high}")),
        };
        match name.trim() {
            "USI_Hash" => self.hash_megabytes = number(1, 4096)?,
            "Threads" => {
                self.threads = number(1, 64)?;
                return Ok(()); // takes effect with the next search
            }
            "TemperaturePercent" => {
                self.temperature = if value.trim() == "-1" { None } else { Some(number(0, 200)?) };
                return Ok(());
            }
            "Profile" => {
                self.profile = match value.trim() {
                    "dojo" => Profile::Dojo,
                    "yaneuraou" => Profile::Yaneuraou,
                    "simple" => Profile::Simple,
                    _ => return Err("Profile must be dojo, yaneuraou or simple".into()),
                };
            }
            // Apps send "<empty>" for a text without content.
            "Policy" if value.trim() == "<empty>" => self.policy.clear(),
            "Policy" => self.policy = value.trim().into(),
            "EvalFile" => self.eval_file = value.trim().into(),
            "FV_SCALE" => self.fv_scale = number(1, 128)? as i32,
            "NetworkDelay" => self.margin = Duration::from_millis(number(0, 10_000)? as u64),
            _ => return Ok(()), // apps also send options that we do not have
        }
        if name.trim() != "NetworkDelay" {
            self.stop_thinking();
            self.ready = None; // load again with the new setting
        }
        Ok(())
    }

    fn load(&mut self) -> Result<(), String> {
        if self.ready.is_some() {
            return Ok(());
        }
        self.numbers = self.read_policy()?;
        let name = self.eval_file.display();
        let data = std::fs::read(&self.eval_file).map_err(|error| format!("{name}: {error}"))?;
        let mut network = Network::from_bytes(&data).map_err(|error| format!("{name}: {error}"))?;
        network.set_fv_scale(self.fv_scale);
        self.ready = Some((Arc::new(network), Arc::new(Table::new(self.hash_megabytes))));
        Ok(())
    }

    fn read_policy(&self) -> Result<(Policy, SimplePolicy), String> {
        let mut numbers = <(Policy, SimplePolicy)>::default();
        match self.profile {
            Profile::Dojo => numbers.0 = self.policy.parse()?,
            Profile::Simple => numbers.1 = self.policy.parse()?,
            Profile::Yaneuraou if self.policy.is_empty() => {}
            Profile::Yaneuraou => return Err("only dojo and simple have a Policy".into()),
        }
        Ok(numbers)
    }

    fn stop_thinking(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thinking.take() {
            thread.join().expect("the search does not panic");
        }
    }

    fn go(&mut self, text: &str) -> Result<(), String> {
        self.stop_thinking();
        let (mut limits, wait) = parse_go(text, self.position.side_to_move(), self.margin)?;
        limits.threads = self.threads;
        limits.profile = self.profile;
        self.load()?;
        (limits.policy, limits.simple) = self.numbers;
        let (network, table) = self.ready.clone().expect("just loaded");
        let position = self.position.clone();
        let output = self.output.clone();
        let temperature = match self.temperature {
            Some(percent) => percent as f64 / 100.0,
            None => limits.temperature(),
        };
        self.stop = Arc::new(AtomicBool::new(false));
        let stop = self.stop.clone();
        self.thinking = Some(std::thread::spawn(move || {
            let mut report = |report: &Report| say(&output, &info(report, &table));
            let mut dice = Dice::random();
            let (decision, _) = search_loosely(
                &position,
                &network,
                &table,
                limits,
                temperature,
                &mut dice,
                &stop,
                &mut report,
            );
            // After `go infinite` the answer may only come after `stop`.
            while wait && !stop.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(5));
            }
            say(
                &output,
                &match decision {
                    Decision::Play(mv) => format!("bestmove {mv}"),
                    Decision::Resign => "bestmove resign".into(),
                    Decision::DeclareWin => "bestmove win".into(),
                },
            );
        }));
        Ok(())
    }
}

impl<W: Write + Send + 'static> Drop for Engine<W> {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

fn say<W: Write>(output: &Mutex<W>, text: &str) {
    let mut output = output.lock().expect("no writer panics");
    // If the app is gone there is nobody to tell; `run` ends with the input.
    let _ = writeln!(output, "{text}").and_then(|()| output.flush());
}

fn info(report: &Report, table: &Table) -> String {
    let score = if report.score >= MATE_LIMIT {
        format!("mate {}", MATE - report.score)
    } else if report.score <= -MATE_LIMIT {
        format!("mate -{}", MATE + report.score)
    } else {
        format!("cp {}", report.score)
    };
    let speed = (report.nodes as f64 / report.time.as_secs_f64().max(1e-6)) as u64;
    let line: Vec<String> = report.line.iter().map(|mv| mv.to_string()).collect();
    format!(
        "info depth {} score {score} nodes {} nps {speed} time {} hashfull {} pv {}",
        report.depth,
        report.nodes,
        report.time.as_millis(),
        table.permille_used(),
        line.join(" ")
    )
}

/// Read the limits after `go`. The second value says whether the answer must
/// wait for `stop`.
fn parse_go(text: &str, us: Color, margin: Duration) -> Result<(Limits, bool), String> {
    let mut limits = Limits::default();
    let mut clock = None;
    let mut wait = false;
    let mut words = text.split_whitespace();
    while let Some(word) = words.next() {
        if matches!(word, "infinite" | "ponder") {
            wait = true;
            continue;
        }
        let value: u64 = match words.next().map(|value| value.parse()) {
            Some(Ok(value)) => value,
            _ => return Err(format!("'go {word}' needs a number")),
        };
        let time = Duration::from_millis(value);
        let black = us == Color::Black;
        match word {
            "depth" => limits.depth = Some(value.min(1000) as i32),
            "nodes" => limits.nodes = Some(value),
            "movetime" => limits.time = Some(Budget::fixed(time)),
            "byoyomi" => clock.get_or_insert_with(Clock::default).byoyomi = time,
            "btime" | "wtime" => {
                let clock = clock.get_or_insert_with(Clock::default);
                if (word == "btime") == black {
                    clock.remaining = time;
                }
            }
            "binc" | "winc" => {
                let clock = clock.get_or_insert_with(Clock::default);
                if (word == "binc") == black {
                    clock.increment = time;
                }
            }
            _ => return Err(format!("'go {word}' is not supported")),
        }
    }
    if wait {
        limits = Limits::default(); // think until told to stop
    } else if let Some(clock) = clock {
        limits.time = limits.time.or(Some(Budget::from_clock(clock, margin)));
    }
    Ok((limits, wait))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn go(text: &str, us: Color) -> (Limits, bool) {
        parse_go(text, us, Duration::from_millis(100)).unwrap()
    }

    #[test]
    fn takes_the_number_of_cores() {
        let mut engine = Engine::new(Vec::new());
        assert_eq!(engine.threads, 1);
        engine.handle("setoption name Threads value 4").unwrap();
        assert_eq!(engine.threads, 4);
        for wrong in ["0", "65", "many"] {
            assert!(engine.handle(&format!("setoption name Threads value {wrong}")).is_err());
        }
        assert_eq!(engine.threads, 4);
    }

    #[test]
    fn takes_the_temperature() {
        let mut engine = Engine::new(Vec::new());
        assert_eq!(engine.temperature, None); // up to the profile
        engine.handle("setoption name TemperaturePercent value 60").unwrap();
        assert!(engine.handle("setoption name TemperaturePercent value 201").is_err());
        assert_eq!(engine.temperature, Some(60));
        engine.handle("setoption name TemperaturePercent value -1").unwrap();
        assert_eq!(engine.temperature, None);
    }

    #[test]
    fn takes_the_policy() {
        let mut engine = Engine::new(Vec::new());
        engine.handle("setoption name Policy value window=25,late_moves_base=4").unwrap();
        let (dojo, simple) = engine.read_policy().unwrap();
        assert_eq!(dojo, Policy { window: 25, late_moves_base: 4, ..Policy::default() });
        assert_eq!(simple, SimplePolicy::default());
        // The numbers belong to the profile, whichever is set first.
        engine.handle("setoption name Profile value simple").unwrap();
        assert_eq!(engine.read_policy().unwrap().1.late_moves_base, 4);
        engine.handle("setoption name Profile value yaneuraou").unwrap();
        assert!(engine.read_policy().is_err()); // its numbers are fixed
        // An app sends this if the user has not changed the option.
        engine.handle("setoption name Policy value <empty>").unwrap();
        assert!(engine.read_policy().is_ok());
        // A mistake is reported before the game starts.
        engine.handle("setoption name Profile value dojo").unwrap();
        engine.handle("setoption name Policy value windw=25").unwrap();
        assert!(engine.handle("isready").unwrap_err().contains("windw"));
    }

    #[test]
    fn reads_go() {
        let (limits, wait) = go("btime 0 wtime 60000 byoyomi 1000", Color::Black);
        assert_eq!(limits.time, Some(Budget::fixed(Duration::from_millis(900))));
        assert!(!wait);
        let (limits, _) = go("btime 0 wtime 60000 byoyomi 1000", Color::White);
        assert!(limits.time.unwrap().hard > Duration::from_millis(1000));
        assert_eq!(go("nodes 5000", Color::Black).0.nodes, Some(5000));
        assert_eq!(go("depth 7", Color::Black).0.depth, Some(7));
        let (limits, wait) = go("infinite", Color::Black);
        assert!(wait && limits.time.is_none());
        for text in ["depth", "depth x", "mate 1000"] {
            assert!(parse_go(text, Color::Black, Duration::ZERO).is_err());
        }
    }
}
