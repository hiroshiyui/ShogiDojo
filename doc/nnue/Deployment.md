# Using dojo_engine in an app

This guide is for developers of an app that wants to play Shogi with our engine,
for example on Android. It covers the setup that we recommend and have tested on a
phone:

| Part | Choice |
|---|---|
| Engine | `dojo_engine/` (Rust, no dependencies) |
| Search profile | `yaneuraou` |
| Network | `nnue_kp256.nnue` (K-P, 0.9 MB) in the root of this repository |
| CPU cores | 2, the fast ones |
| Thinking time | up to about 14 seconds per move for full strength |

The older Bonanza networks (`.onnx`) work in a different way. They have their own
guide: [Bonanza deployment](../bonanza/Deployment.md).

## 1. Two ways to connect the engine

| | As a Rust library | As a USI program |
|---|---|---|
| How | the app calls `dojo_engine::search::search` | the app starts `dojo_usi` and exchanges lines of text |
| Good for | an app that is partly written in Rust | existing Shogi apps with USI support |

Prefer the library inside a phone app. It needs no second process, and mistakes
show up when compiling. USI is described in
[the engine's README](../../dojo_engine/README.md#search).

## 2. The library in a few lines

[`dojo_engine/examples/choose_move.rs`](../../dojo_engine/examples/choose_move.rs)
is a complete program. Try it on a PC first:

```bash
cd dojo_engine
cargo run --release --example choose_move -- ../nnue_kp256.nnue 1000
```

An app follows the same steps:

1. **Once, at the start:** read the network with `Network::from_bytes` and create
   the table of known positions with `Table::new(64)` (in MB). `from_bytes` takes
   bytes, not a file name, so the network may come from the app's own resources.
2. **Before each new game:** call `table.clear()`.
3. **For each move of the engine:** call `search` with the position, the limits
   and a `stop` flag.
4. **Look at the answer**, a `Decision`:

| `Decision` | Meaning |
|---|---|
| `Play(mv)` | Play this move. `mv.to_string()` gives USI notation, e.g. `7g7f` or `P*5e`. |
| `Resign` | There is no legal move: the engine is mated. |
| `DeclareWin` | The engine wins by the entering-king rule (入玉宣言, 27 points). |

The engine never resigns early. If the app should resign in hopeless positions,
use the score in the `Report`: it is for the side to move, and about 100 is a pawn.

## 3. Rules that are easy to miss

- **Play all moves of the game from its start.** A position made from a later SFEN
  has no history, so the engine cannot notice repetition (千日手) or perpetual
  check. `Position::from_usi("startpos moves 7g7f 3c3d")` does this for you.
- **`search` blocks until it has an answer.** Call it on a separate thread, never on
  the one that draws the screen.
- **To move at once, set `stop` to `true`** from another thread. The engine then
  answers with the best move so far. Do this too when the user leaves the game.
- **Keep the same `Table` during a game.** The profile `yaneuraou` also stores there
  what it has learned about good moves.
- **Run only one search at a time.** A second one would compete for the same two cores.
- **Choose the profile yourself.** `Profile::Yaneuraou` always keeps the same numbers.
  The default, `Profile::Dojo`, has our own numbers, which we go on changing.

## 4. Settings

| Setting | Recommended | Why |
|---|---|---|
| `threads` | 2 | A Nokia G50 has two fast cores and six slow ones. **Using all cores can freeze the phone.** Never use more than the number of fast cores. |
| `profile` | `Profile::Yaneuraou` | This is what beat ぴよ将棋 Lv40. It won 97.6% of 42 games against `Profile::Simple`. |
| `Table::new` | 64 MB | Tested. A smaller table saves memory, but we did not measure what it costs. |
| `time` | `Budget::fixed(...)` | A fixed time per move. `Budget::from_clock` divides the time of a game clock. |
| `nodes` | none | Limits the number of positions instead of the time. The strength then does not depend on the device. |

For weaker levels, lower `nodes`. The section
[Levels of different strength](#levels-of-different-strength) has measured values.

For opponents that vary their play or make human-like mistakes, use
`search_loosely` instead of `search`:

```rust
use dojo_engine::search::temperature::{Dice, search_loosely};

let mut dice = Dice::random(); // or `Dice::from_seed(7)` to repeat a game
let (decision, report) = search_loosely(
    &position, &network, &table, limits, 0.6, &mut dice, &stop, &mut |_| (),
);
```

`0.6` is the temperature in pawns: a move that is this much worse than the best is
played about a third as often. At 0 it is the same as `search`. Half of the time or
of the `nodes` goes into the other moves (a quarter with `Profile::Dojo`), so also a
very small temperature makes the engine weaker.

The profile `dojo` is meant to play like a human and has a temperature of its own.
Pass `limits.temperature()` to use it; for the other profiles this is 0. Plain
`search` never plays loosely, whatever the profile.

Write `..Limits::default()` at the end of your `Limits { ... }`, as in section 2.
Then your app still compiles when `Limits` gets a new field.

### Levels of different strength

The app [SeiShinGakuen_ShougiBu](https://github.com/hiroshiyui/SeiShinGakuen_ShougiBu)
has eight opponents that use this engine with the profile `yaneuraou`. Lv 1–7 use
`search_loosely` with these values (measured on 2027-01-01):

| Level | `nodes` | Temperature | Wins against the level below (120 games) |
|---|---|---|---|
| 1 | 650 | 1.2 | – |
| 2 | 1,900 | 1.0 | 80% |
| 3 | 8,000 | 0.8 | 87% |
| 4 | 21,000 | 0.6 | 82% |
| 5 | 32,000 | 0.4 | 85% |
| 6 | 68,000 | 0.2 | 84% |
| 7 | 170,000 | 0.1 | 82% |

- **Lv 7 is about as strong as ぴよ将棋 Lv36** (六段, R2330): it won 6 of 12 games,
  with 122,000 to 262,000 `nodes`. ぴよ将棋 ran on a Nokia G50, our engine on a PC. With
  so few games, the value that is exactly even could be anywhere from 100,000 to
  280,000.
- Each percentage is uncertain by about 7 points.
- These values were measured with the engine at commit `bd462e2`. Since then,
  `search_loosely` takes a second look at a move before it plays something worse than
  the best, so the same values may now give stronger opponents.
- The table shows the usual values. For 25–40% of their moves, Lv 1–6 play less
  loosely, and Lv 1–3 then also search more positions. With the values of the table
  alone, they would be a little weaker.

What we learned:

- **Use both dials: fewer `nodes` and a higher temperature.** Fewer `nodes` alone make
  an opponent weaker, but it still plays nearly the same game every time.
- **Limit the `nodes`, not the time.** Then a level is as strong on a fast phone as on
  a slow one.
- **Set the levels by games between neighbours**, from the strongest down. Measure
  again after changing the temperature, the profile or the version of the engine.
- **Use `search_loosely` instead of your own random choice.** Our first version
  treated all winning moves as equal, so the opponents often missed a mate in one.

### Memory

With these settings, the engine uses **about 254 MB while it plays**, also between its
moves. `Table::new(16)` would save 50 MB, and one thread less 91 MB; we have not
measured what that costs in strength. When the app goes to the background,
`table.clear()` gives back 181 MB, and dropping the `Table` nearly everything.

[Memory_Usage.md](Memory_Usage.md) explains where the memory goes and how to measure
it.

### Which cores does Android use?

In our tests, the command `taskset` kept the engine on the two fast cores. The
library does not do that itself. An app must either set the CPU affinity of its
search threads or leave the choice to Android. **We have not tested the second way.**
Check the speed there first: it should be close to the numbers in section 6.

## 5. Building for Android

```bash
rustup target add aarch64-linux-android
```

- The engine is in a subfolder of this repository. In `Cargo.toml`, use a path
  (`dojo_engine = { path = "../ShogiDojo/dojo_engine" }`) or this repository as a
  `git` dependency.
- **Compile it with optimization, also while developing.** Without it, the engine
  is many times slower. Cargo ignores the profile settings of a dependency, so put
  this into the app's own `Cargo.toml`:

  ```toml
  [profile.dev.package.dojo_engine]
  opt-level = 3

  [profile.release]
  lto = true
  codegen-units = 1
  ```

- The engine chooses the best processor instructions while running. One build works
  for all 64-bit ARM phones.
- `dojo_engine/tools/phone.sh` runs the tests, or a program, on a phone connected
  over USB.

## 6. What to expect on a phone

Measured on a Nokia G50 (Snapdragon 480, 5.6 GB of memory) with the recommended
settings, on its two fast cores (2026-12-31):

| | Result |
|---|---|
| Tests of the engine | all pass |
| Same moves and scores as on a PC | yes, in 8 of 8 positions (one thread, 400,000 positions each) |
| Speed | about 660,000 positions per second in three test positions |
| Speed after 10 minutes without a break | 659,000, at the start 662,000: heat does not slow it down |
| Battery temperature during these 10 minutes | from 28.7 to 29.9 °C |
| Memory while thinking | 254 MB |
| **A whole game against ぴよ将棋 Lv40, both on the phone** | **won by checkmate** after 125 moves |

In that game the engine had 14 seconds per move and used 12.2 on average, because it
answers at once when it has found a mate. Lv40 used 15.5 by its own clock. A PC only
passed the moves between the two programs.

**Strength:** with these settings and 9.1 million positions per move, about 14.5
seconds on this phone, the engine won 10–0 against ぴよ将棋 Lv40. For that match the
engine ran on a PC, limited to this number of positions; see
[Search_Techniques.md](Search_Techniques.md#the-same-opponent-with-the-profile-yaneuraou).

**Not tested yet:** the battery consumption and other phones.

## 7. License

`dojo_engine` is published under the GPL, version 3 or later. An app that contains it
must be published under compatible terms, with its source code. The profile
`yaneuraou` follows YaneuraOu and Stockfish: name them as [NOTICE.md](../../NOTICE.md)
does.
