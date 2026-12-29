# Network and Search Reference

How ShogiDojo's network looks at a position, and how tree search turns its
output into a move. Both designs come from AlphaZero (Silver et al.,
[arXiv:1712.01815](https://arxiv.org/abs/1712.01815)), which is why the
class is called `AlphaZeroNetwork`. We train it with the Bonanza method,
on game records; search is only used to *play*, for example in matches.

See also [Bonanza_Reference.md](Bonanza_Reference.md) (training) and
[Deployment.md](Deployment.md) (exact input and output layout).

## Table of Contents

1. [Network Architecture](#1-network-architecture)
2. [Input Encoding for Shogi](#2-input-encoding-for-shogi)
3. [Move (Action) Encoding for Shogi](#3-move-action-encoding-for-shogi)
4. [Monte Carlo Tree Search with PUCT](#4-monte-carlo-tree-search-with-puct)
5. [Search Settings](#5-search-settings)
6. [Measuring Strength with Matches](#6-measuring-strength-with-matches)

---

## 1. Network Architecture

### High-Level Shape

A single convolutional residual network (ResNet) reads the board state and
produces two outputs (the "two-headed" architecture):

```
            Board state (planes of 9×9 features)
                          │
                          ▼
              ┌──────────────────────┐
              │   Initial conv block │   3×3 conv → BatchNorm → ReLU
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   Residual tower      │   N residual blocks
              │   (N typically 6–40)  │   each: conv → BN → ReLU → conv → BN → add → ReLU
              └──────────┬───────────┘
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
   ┌─────────────────┐       ┌─────────────────┐
   │  Policy Head    │       │   Value Head    │
   │  conv 1×1 → FC  │       │  conv 1×1 → FC  │
   │   → logits      │       │   → tanh scalar │
   │   (one per      │       │   (predicted    │
   │   legal action) │       │   game outcome) │
   └─────────────────┘       └─────────────────┘
```

### Why Residual Networks?

Plain CNNs deeper than ~10 layers degrade in trainability — gradients
either vanish or explode, and the network becomes harder to optimize than
a shallower one. **Residual blocks** add a skip connection (`output =
F(x) + x`) that preserves a path for gradients to flow back through, which
makes very deep networks (40+ residual blocks in AlphaZero) stable to
train. This is the same architecture family as ImageNet's ResNet-50/152.

### Two Heads, Shared Trunk

Both heads sit on top of the same trunk, so the residual tower learns
representations useful for *both* "what move should I make?" (policy) and
"how good is this position?" (value). This shared learning is widely
believed to be one of the reasons AlphaZero generalizes so efficiently
across games.

### Sizes in Practice

| System            | Residual blocks | Filters/block | Parameters |
|-------------------|----------------:|--------------:|-----------:|
| AlphaZero (paper) | 19–39           | 256           | ~46–96 M   |
| Leela Chess Zero  | 10–40           | 64–384        | varies     |
| KataGo (b40c256)  | 40              | 256           | ~46 M      |
| dlshogi-large     | 15–20           | 192–256       | ~10–25 M   |

ShogiDojo's own networks: v1 has 4 blocks × 64 filters (336K
parameters), v2 has 10 × 128 (3.0M) and v3 has 15 × 192 (10.1M). See
[Bonanza_Reference.md §4](Bonanza_Reference.md#4-shogidojos-implementation).

---

## 2. Input Encoding for Shogi

The network input is a stack of 9×9 binary "planes," one per piece type and
condition. AlphaZero's own paper describes 119 input planes for Shogi
arranged as:

| Group                              | Planes | Notes                                              |
|------------------------------------|-------:|----------------------------------------------------|
| Own pieces, by type                |     14 | One plane per piece type incl. promoted (P, L, N, S, G, B, R, K, +P, +L, +N, +S, +B, +R) |
| Opponent pieces, by type           |     14 | Same                                                |
| Own hand piece counts              |      7 | One plane per droppable type (P, L, N, S, G, B, R) — value = count, broadcast across the whole 9×9 plane |
| Opponent hand piece counts         |      7 | Same                                                |
| Repetition counts                  |      3 | "Has this position occurred 1, 2, or 3 times?"      |
| **Per-position subtotal**          |     45 |                                                     |
| × History length (last 8 plies)    |    360 | The above 45 planes for each of the most recent 8 positions |
| Constant planes (color, move count, …) |  ~7 | Side-to-move indicator, total move count, no-progress count, etc. |
| **Total**                          |   ~119 |                                                     |

> Numbers above match the AlphaZero paper for Shogi. Open-source
> reimplementations (dlshogi, AobaZero) vary the exact plane count to suit
> their feature engineering preferences.

### What ShogiDojo Uses

We use a simplified **45-plane** encoding of a single position, without
history. Its exact layout, plane by plane, is in
[Deployment.md §3](Deployment.md#3-position-encoder-45-input-planes); the
code is `src/shogi_dojo/bonanza/encoding.py`.

### Side-to-Move Normalization

The AlphaZero paper, like most modern implementations, presents the board
*from the side-to-move's perspective*: when it is White's turn, the board
is flipped 180° so that the side-to-move's pieces always sit at the
"bottom." The network only ever has to learn one "point of view."

---

## 3. Move (Action) Encoding for Shogi

The policy head outputs one logit per *possible* action. To make this
finite and learnable, we map every Shogi move to a fixed action index.

The AlphaZero Shogi encoding uses **9 × 9 × 139 = 11,259 possible
actions**, decomposed as:

| Group                          | Actions per square | Total |
|--------------------------------|-------------------:|------:|
| Sliding moves (queen-like)     |       8 dirs × 8 distances | 64 |
| Knight moves (Shogi-specific)  |                  2 |     2 |
| Promoting variants of above    | (separate plane bit) |    + |
| Drops (piece-from-hand → square) |                7 |     7 |

In practice the policy is implemented as **9 × 9 × 139 logits**, where the
"from" square indexes the first two dimensions and the third dimension
selects the move type:

- 64 planes for sliding moves (8 directions × 8 distances)
- 2 planes for knight moves (Shogi knight has only two unique landing offsets)
- 64 + 2 planes again for the *promoting* variants of the above
- 7 planes for drops (one per droppable hand piece type)

A move is considered legal in two stages:

1. The geometric/rule-based legality check (handled by python-shogi in
   `rules.py` — illegal moves are masked out *before* the softmax).
2. Among legal moves, the network's softmaxed logits give a probability
   distribution.

### Why Mask Illegal Moves?

The action space (~11K) is much larger than the legal-move count in any
single position (typically 30–80 legal moves in Shogi). Without masking,
the softmax would assign probability mass to illegal actions, which:

- Wastes capacity (the network would have to learn legality from scratch).
- Causes MCTS to consider impossible moves.
- Makes the softmax denominator dominated by illegal entries, distorting
  legal-move probabilities.

The standard trick is to set the logits of illegal moves to `-∞` (in
practice, a large negative number like `-1e9`) before applying softmax.

---

## 4. Monte Carlo Tree Search with PUCT

MCTS is what turns the network's raw output into actual play. AlphaZero
uses a specific MCTS variant called **PUCT** (Predictor + Upper
Confidence bound for Trees), which uses the network's policy as a prior.

### Tree Anatomy

Each node in the tree represents a position; each edge represents a legal
move. Edges store statistics that get refined with every simulation:

| Symbol | Stored on edge | Meaning                                        |
|--------|----------------|------------------------------------------------|
| `N`    | visit count    | How many simulations passed through this edge  |
| `W`    | total value    | Sum of value estimates from those simulations  |
| `Q`    | mean value     | `W / N`                                        |
| `P`    | prior          | Network's policy probability for this move     |

### One MCTS Simulation

A single simulation consists of four phases:

```
  ┌───────────────────────────────────────────────────────────────┐
  │ 1. SELECT                                                      │
  │   Starting from the root, descend the tree by repeatedly       │
  │   choosing the action a that maximizes:                         │
  │                                                                 │
  │           U(s, a) = Q(s, a) + c_puct · P(s, a) · √ΣN / (1+N)    │
  │                     └─exploit─┘   └────────explore─────────┘    │
  │                                                                 │
  │   Stop when we reach a leaf (a node not yet expanded).          │
  │                                                                 │
  │ 2. EXPAND                                                       │
  │   Run the network on the leaf position:                         │
  │      π_net, v = network(state)                                  │
  │   Add child edges for every legal move, initialized with        │
  │   N=0, W=0, Q=0, P=π_net[a].                                    │
  │                                                                 │
  │ 3. EVALUATE                                                     │
  │   Use v (the network's value estimate) as the leaf's value.     │
  │   No Monte Carlo rollouts — that was AlphaGo, not AlphaZero.    │
  │                                                                 │
  │ 4. BACKUP                                                       │
  │   Walk back up the path you came from, and for each edge:       │
  │      N ← N + 1                                                  │
  │      W ← W + v_for_that_perspective                             │
  │      Q ← W / N                                                  │
  │   Note: v flips sign at every ply because the perspective       │
  │   alternates between players.                                   │
  └───────────────────────────────────────────────────────────────┘
```

Each simulation is one network forward pass plus tree bookkeeping.

### The PUCT Formula in Plain Words

```
U(s, a) = Q(s, a) + c_puct · P(s, a) · √(Σ_b N(s, b)) / (1 + N(s, a))
```

- `Q(s, a)` — exploit: pick moves we have already seen do well.
- `c_puct · P(s, a) · √N / (1 + N)` — explore:
  - High when the network's prior `P` is high, biasing search toward
    plausible moves.
  - High when the move has been visited few times relative to its siblings.
  - The `c_puct` constant trades exploration vs exploitation
    (~1.0 to ~4.0 in practice).

Two details matter in practice, and our `mcts.py` handles both:

- **First visit to a node.** Before any move has been tried, `ΣN = 0`
  and the explore term vanishes, so the prior would be ignored. We use
  `√max(1, ΣN)`, which makes the first pick the policy's favourite move.
- **`Q` of a move never tried.** The paper uses 0. The optional
  `fpu_reduction` setting ("First Play Urgency") bases it on the value
  of the position instead; see §5 below.

Compared to alpha-beta search, PUCT MCTS is **best-first**: it spends
visits where the network and prior history say they are likely to matter,
not on every branch up to a fixed depth.

### Choosing the Move to Play

After all simulations, the move is drawn from the visit counts:

```
π(a) ∝ N(root, a)^(1/τ)
```

A low temperature `τ` picks the most-visited move almost always, which is
what matches use (`--temperature 0.1`). A higher `τ` gives more varied
games.

---

## 5. Search Settings

`num_simulations` is the main trade-off between strength and time: each
simulation costs one network evaluation. Matches use 200 by default.

### `c_puct` — exploration constant

Controls how aggressively MCTS explores low-prior moves.

```
U(s, a) = Q(s, a) + c_puct · P(s, a) · √(Σ_b N(s, b)) / (1 + N(s, a))
```

Typical values:

- `c_puct = 1.0` — original AlphaZero paper, conservative
- `c_puct = 1.5–2.5` — most open-source implementations
- `c_puct = 4.0+` — more aggressive exploration; useful when
  the network's prior is bad

Some systems use a *dynamic* `c_puct` that grows logarithmically with
total visits at the parent node — this lets exploration scale up as
search budget grows. The two main variants are constant `c_puct`
(simpler) and `c_puct(N) = c_init + log((1 + N + c_base) / c_base)`
(LC0, KataGo).

### `fpu_reduction` — First Play Urgency

What `Q` should a move have before it is ever tried? The paper says 0
("probably a draw"). In a losing position, where every tried move has
`Q ≈ -0.8`, that makes each untried move look excellent, and the search
wastes simulations trying all of them. With `fpu_reduction = r`:

```
Q_untried = V(s) − r · √(Σ of P(s, b) over moves b already tried)
```

`V(s)` is the current value estimate of the position itself; 0.2–0.35 is a
common range. **Matches use 0.25 by default**: with the v2 network at 200
simulations per move, it plays about 300 Elo stronger than without the
penalty. Turn it off with `match.py --fpu-reduction none` or
`run_match(..., fpu_reduction=None)`. The `MCTS` class itself keeps the
paper's behaviour (`None`) unless you pass a value.

Matches recorded before release 0.0.1, such as v2 against v1 (208–0), were
played without it.

### `batch_size` — several positions per network call

A GPU evaluates 8 positions together almost as fast as one. With
`batch_size` above 1, the search first selects several leaves and then
evaluates them in one call. Selection would normally pick the same leaf every
time, because nothing changes until its result arrives. So each waiting path
temporarily counts as a loss (**virtual loss**), which steers the next
selection elsewhere.

The price: each leaf is chosen without knowing the results of the others in
its batch, so one simulation is worth less. Measured with v3 on an RTX 3060:

| `batch_size` | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| Simulations per second | 223 | 342 | 369 | 386 |

In a match at equal thinking time (165 simulations in batches of 8 against
100 single ones, 204 games), batching scored 49.3%: −5 Elo, 95% interval −51
to +40. The extra speed only made up for the weaker choices, so **the default
is 1**. Not tested: long searches with thousands of simulations, where a batch
is a much smaller part of the tree, and a milder penalty than a full loss.

Turn it on with `--batch-size 8` in `match.py` or `usi_engine.py`.

---

## 6. Measuring Strength with Matches

Move accuracy is only a proxy. To check that a network is really stronger,
play it against an older one:

```bash
python scripts/bonanza/match.py --device cuda --num-games 200 \
    --network-a checkpoints/bonanza_v2/bonanza_epoch_0004.pt \
    --network-b checkpoints/bonanza_v2/bonanza_epoch_0001.pt
```

Games are played in color-swapped pairs to cancel the first-move advantage.

### How Many Games for Confidence?

| Games | ±Elo confidence (ish) | Use case                                     |
|-------|----------------------:|----------------------------------------------|
| 40    |     ±100             | Quick check                                  |
| 200   |     ±50              | Routine regression check                      |
| 1,000 |     ±20              | Confirming small claimed improvements         |

### Matches Against Other Engines (USI)

A match between our own networks shows only which one is better. To place a
network on a public scale, play it against an engine with a known rating:

```bash
python scripts/bonanza/match_usi.py --device cuda --num-games 100 \
    --network checkpoints/bonanza_v3/bonanza_best_weights.pt \
    --engine /path/to/engine --engine-option Threads=1 \
    --go "depth 3" --engine-rating 2639
```

The two programs talk through **USI** (Universal Shogi Interface), the text
protocol most Shogi software uses; `src/shogi_dojo/bonanza/usi.py` explains
it. The tool prints the Elo difference with a 95% interval and, given
`--engine-rating`, an estimated rating for the network.

[Floodgate's rating list](https://wdoor.c.u-tokyo.ac.jp/shogi/x/players-floodgate.html)
contains engines with fixed settings that suit this. On 2026-12-29:

| Engine | Search limit | Rating |
|---|---|---|
| gikou | depth 1 / 3 / 5 / 7 | 2269 / 2639 / 2791 / 3105 |
| Suisho5 (`Suisho5_750_473stb_1000k`) | probably 1M nodes, judging by its name | 3406 |

The estimate holds only if the engine is set up like the rated one. Use
several opponents, and prefer those the network scores 25-75% against.

### Playing Against a Network in a Shogi App

`scripts/bonanza/usi_engine.py` is the other direction: it turns a checkpoint
into a USI engine for Shogi apps. For v3 there is a ready start script,
`scripts/bonanza/shogidojo-v3.sh`:

1. Install a USI app, for example
   [ShogiHome](https://sunfish-shogi.github.io/shogihome/) (将棋ホーム).
2. In its engine settings, add `shogidojo-v3.sh` as a new engine.
3. Start a game against it, or use it to analyse a position.

The engine uses the GPU if there is one. If the app sends a clock, the engine
decides by itself how long to think; otherwise it stops after the number of
`Simulations` in its engine settings.

### Getting a Real Rating on Floodgate

[Floodgate](https://wdoor.c.u-tokyo.ac.jp/shogi/docs/floodgate/) is the public
server our training games come from. Programs play each other there around the
clock and receive a rating. ShogiHome can connect a USI engine to it, so no
extra code is needed. Its connection settings (checked on 2026-12-29):

| Setting | Value |
|---|---|
| Host, port | `wdoor.c.u-tokyo.ac.jp`, `4081` |
| ID | Any name no other program uses, e.g. `SeiShinShogi-model-v3`; no registration |
| Password | `floodgate-300-10F,trip`, with `trip` replaced by your own text |

- **Never use a real password as `trip`.** It is sent unencrypted. Its only
  purpose is to tell apart programs with the same name, so keep it the same
  for every session.
- Games are public and start around minute 0 and 30 of every hour. A rating
  appears after about 15 games, so plan for 8 hours or more.
- Do not train or preprocess on the same computer meanwhile: v3 would
  search fewer positions and get a rating that is too low.
- The rating belongs to the network *and* the computer it ran on. Write down
  both, and use a new ID for a different network or computer.
- v3 cannot claim an entering-king win yet (see `doc/TODO.md`), which may
  cost it some games.

### Repetition

`rules.py` ends a game at the fourth occurrence of a position. It is a
draw, unless one side gave check with every move of the cycle (perpetual
check), in which case that side loses.

**Pitfall:** repetition depends on the whole game, not only on the current
position. If you copy a board through SFEN, carry the earlier positions
over too, as `apply_fn` does; otherwise repetitions are never detected.
