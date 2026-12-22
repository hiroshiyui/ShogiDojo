# TODO

## Open — Training and strength

- [ ] **Finite Elo estimate for v2.** v2 beat v1 208–0, so v1 is too
  weak a reference to measure v2 (only a lower bound of ~+735 Elo).
  Re-run against a closer opponent (a future larger net, or a v2
  checkpoint from epoch 1) and/or at `--temperature 0.5` so games
  differ, and report Elo with a confidence interval.
- [ ] **Larger network (15×192, ~10M params) on the packed archive.**
  v2's validation accuracy still rose ~0.7 points per epoch, so it is
  not saturated. Benchmarked at ~2,900 samples/s with AMP on an RTX
  3060, so 4 epochs take ~3 days; no preprocessing needed (reuse
  `data/packed/wdoor_all`).
- [ ] **Train the value head on a blend of game result and engine
  evaluation.** On held-out 2023-2025 games the evaluations predict the
  result better than v2's value head from move 41 on (mean squared error
  0.56 vs 0.64 overall), but worse before that, so the blend weight may
  need to depend on the move number.
- [ ] **Filter training games by player rating** *(low priority)*. Version
  2 shards store the ratings, but v2's move accuracy is similar for
  movers rated 1500 to 4000+, so little gain is expected.
- [ ] **Investigate data augmentation.** A left-right mirror doubles
  the data, but Shogi's starting position is not mirror-symmetric
  (rook and bishop swap sides), so mirrored games are legal but come
  from a different opening. Measure whether it helps before adopting.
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

### Shard format version 2 — Done (2026-12-22)

Packed shards also store engine evaluations and player ratings, and take
results from the server's summary line. The full archive was upgraded with
`scripts/bonanza/upgrade_packed.py` in 51 minutes (30 of 1,591 shards had
to be replayed). See `doc/bonanza/Bonanza_Reference.md`.

### Bonanza-only repository — Done (2026-12-22)

Removed the NNUE and AlphaZero self-play pipelines to focus on Bonanza.
The network, encoding, rules, search and match code that Bonanza uses
moved into `src/shogi_dojo/bonanza/`.
