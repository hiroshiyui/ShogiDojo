# TODO

## Open — Training and strength

Suggested order: improve the search, then expert iteration (see "Beyond
Bonanza" below).

- [ ] **Finite Elo estimate for v2.** v2 beat v1 208–0, so v1 is too
  weak a reference to measure v2 (only a lower bound of ~+735 Elo).
  Re-run against a closer opponent (v3, or a v2 checkpoint from epoch
  1) and/or at `--temperature 0.5` so games differ, and report Elo with
  a confidence interval.
- [ ] **Get a Floodgate rating for v3.** Let it play there through ShogiHome
  and `shogidojo-v3.sh` (steps in `doc/bonanza/Network_and_Search.md`
  section 6). Alternative without the server: `match_usi.py` against an
  engine with a known rating, e.g. gikou at depths 1 to 7.
- [ ] **Do engine evaluations improve play?** *(uncertain)* With
  `eval_weight` at 0.5 or 1.0, v2 predicted results *worse* (see "Engine
  evaluations in the value target" below), so expect little. Still unknown:
  playing strength, which only matches can show, and weights below 0.5.
- [ ] **Improve the search.** Tune the exploration settings (`c_puct`,
  `fpu_reduction`), add a mate solver (詰み探索), and speed up legal move
  generation. Helps every network without retraining.
- [ ] **Make batched search pay off.** `--batch-size 8` is 1.65× faster but
  not stronger in short searches (see `doc/bonanza/Network_and_Search.md`
  section 5), so it is off by default. Try a milder virtual loss and long
  searches. Expert iteration needs the speed.
- [ ] **Train with the newer 2026 games.** `--packed` accepts several
  folders, so `wdoor_2026b` can be added to `wdoor_all_v2` while keeping
  v3's validation games. It adds only ~7% more games, so combine it with
  another change. Fine-tuning v3 on them alone did not make it stronger (see
  "v3 follow-ups" below).
- [ ] **Filter training games by player rating** *(low priority)*. Version
  2 shards store the ratings and `train_bonanza.py --min-rating N`
  filters by them; what is missing is a training run that measures the
  effect. v2's move accuracy is similar for movers rated 1500 to 4000+,
  so little gain is expected.
- [ ] **Investigate data augmentation.** A left-right mirror doubles
  the data, but Shogi's starting position is not mirror-symmetric
  (rook and bishop swap sides), so mirrored games are legal but come
  from a different opening. Measure whether it helps before adopting.

## Open — Beyond Bonanza

- [ ] **Expert iteration (AlphaZero-style), starting from v3.** v3 plays
  itself using search; a new network then learns the search's move choices
  and the results; repeat. Unlike learning from records, this can go
  beyond the recorded games, and it is far cheaper than starting from
  random play. Needs the batched search above first.
- [ ] **NNUE with alpha-beta search** *(in progress)*. A small network
  that is very fast on a CPU, so it may suit phones best. The trainer
  exists (`train_nnue.py`, `doc/nnue/NNUE_Training.md`), and so does our own
  engine in Rust (`dojo_engine/`). On a PC, with as many positions as each
  can search in 10 seconds on a Nokia G50, it beat v3 21–3.
  - [x] Rules, evaluation and a basic search (2026-12-30)
  - [ ] Stronger search, one tested technique at a time: results in
    `dojo_engine/README.md`, next steps in `doc/nnue/Search_Techniques.md`
  - [x] A second search profile that imitates YaneuraOu (2026-12-31), to compare
    with our own and learn from: with equal positions it scores 45% against
    the original
  - [x] As strong as ぴよ将棋 Lv40 (2026-12-31): the profile `yaneuraou` with
    `nnue_kp256.nnue` won 10–0, on a PC with as many positions as a Nokia G50
    searches in the same time, see `doc/nnue/Search_Techniques.md`. It also won a
    game on the G50 itself
  - [ ] Use the engine in an app: start with `doc/nnue/Deployment.md`
  - [x] Main training run on 4 billion positions (2026-12-31): the network is
    `nnue_kp256.nnue`, results in `doc/nnue/NNUE_Training.md`
  - [x] Use several CPU cores (2026-12-31): +200 Elo with 4 cores on a PC;
    twice the speed with the 2 fast cores of a Nokia G50
  - [ ] Match against v3 on the phone itself, at equal thinking time
- [ ] **Transformer trunk** *(research idea)*. Replace the convolutional
  trunk with attention over board squares and hand pieces. Drops fit
  attention naturally, since a piece in hand can go almost anywhere.

## Open — Shogi rule coverage gaps

Both matter only for matches; `rules.py` lets such games run on to the
move limit, where they count as draws:

- [ ] **Entering-king declaration (入玉宣言勝ち)** — a player whose king has
  entered the promotion zone and who meets the point count can claim a win.
- [ ] **Impasse / 持将棋 (jishōgi)** — when both kings have entered and
  neither can be mated, the game is decided by point count.

---

## Completed

### Bonanza pipeline and v1 network — Done (2026-04-16)

CSA parser, map-style and streaming datasets, supervised trainer, match
tool, and the 4×64 v1 network. See `doc/bonanza/Bonanza_Reference.md`.

### Bonanza v2: full-archive training — Done (2026-10-23)

Trained a 10×128 network (3.04M params) on all 16 shogi-server wdoor
archives (2011–2026: 1,571,095 games, 188.4M positions) in 24 h 17 min
on one RTX 3060, reaching 54.33% top-1 move accuracy on held-out games
(v1: 44.46% on training data) and beating v1 208–0. Enabled by packed
preprocessing (`packed.py` + `scripts/bonanza/preprocess_kifu.py`:
compact memory-mapped shards, ~90K positions/s loading instead of
~2.2K, crash-tolerant multi-process build) and trainer options in
`configs/bonanza/v2.yaml` (mixed precision, AdamW, warmup + cosine LR,
game-level validation split with best-model tracking). `match.py` now
detects each checkpoint's architecture, so differently-sized networks
can play each other. Artifacts committed as `bonanza_v2.onnx` and
`checkpoints/bonanza_v2/`; results in `doc/bonanza/Bonanza_Reference.md`
"v2 results".

### Bonanza v3: larger network — Done (2026-12-27)

Trained a 15×192 network (10.1M params) with the v2 recipe on the same
games, in ~71 h on one RTX 3060. It reached 56.43% top-1 move accuracy on
held-out games, 2.10 points above v2, without harmful overfitting.
Exported in half precision as `bonanza_v3.onnx` (20 MB); results in
`doc/bonanza/Bonanza_Reference.md` "v3 results".

### Shard format version 2 — Done (2026-12-22)

Packed shards also store engine evaluations and player ratings, and take
results from the server's summary line. The full archive was upgraded with
`scripts/bonanza/upgrade_packed.py` in 51 minutes (30 of 1,591 shards had
to be replayed). See `doc/bonanza/Bonanza_Reference.md`.

### Bonanza-only repository — Done (2026-12-22)

Removed the NNUE and AlphaZero self-play pipelines to focus on Bonanza.
The network, encoding, rules, search and match code that Bonanza uses
moved into `src/shogi_dojo/bonanza/`.

### Engine evaluations in the value target — Done, not adopted (2026-12-22)

Engine evaluations predict held-out results better than v2's value head
from move 41 on, so we tried mixing them into the value target
(`training.eval_weight`). It made result prediction worse. v2 was trained
for one more pass on the same 9.7M positions with three weights, then
measured against real results on about 880K held-out positions:

| `eval_weight` | Value MSE (lower is better) | Change vs 0.0 (95% margin) | Move accuracy |
|---|---|---|---|
| 0.0 | 0.5645 | – | 54.26% |
| 0.5 | 0.5804 | +0.016 (±0.007) | 54.28% |
| 1.0 | 0.6187 | +0.054 (±0.017) | 54.27% |

The loss was worse at every stage of the game, most around moves 21–40,
and rescaling the network's values did not remove it. `eval_weight` stays
at 0. Not covered: weights below 0.5, training from scratch, and playing
strength (no matches were played).

### v3 follow-ups: strength, fine-tuning, distillation — Done, not adopted (2026-12-30)

Three questions about v3, each answered with a match. Elo is from the first
network's side, with a 95% interval; an interval that includes 0 means the
match does not show which one is stronger.

| Match | Wins–losses–draws | Elo difference |
|---|---|---|
| v3 (60 simulations) vs v2 (200), about equal thinking time | 73–126–5 | −92 (−143 to −45) |
| Fine-tuned v3 vs v3 | 95–103–6 | −14 (−61 to +33) |
| v2 taught by v3 vs v2, 200 simulations each | 85–96–9 | −20 (−69 to +28) |

Move accuracy and value error on held-out 2026 games, which v2 and v3 have
never seen:

| Network | Move accuracy | Value MSE (lower is better) |
|---|---|---|
| v2 | 52.29% | 0.5839 |
| v2 taught by v3 | 53.55% | 0.5555 |
| v3 | 54.12% | 0.5597 |
| Fine-tuned v3 | 56.42% | 0.5270 |

- **v3 against v2:** v3 takes ~3.3× as long per position (~65 ms against
  ~20 ms on a Nokia G50), and in short searches that costs more than its
  better predictions gain. With equal simulations it was not tested.
- **Fine-tuning** (`configs/bonanza/v3_finetune.yaml`): much better
  predictions, but no sign of stronger play, so v3 stays the main network.
- **Distillation** (`configs/bonanza/v2_distill.yaml`): one pass over the
  2026 games. It predicts better than v2, but there is no sign of stronger
  play. The match was stopped after 190 of 304 planned games. Not tested:
  the same training without a teacher, so the better predictions may come
  from the new games alone, and a run on the full archive.

**Lesson:** better move prediction did not mean stronger play. Always decide
by a match.
