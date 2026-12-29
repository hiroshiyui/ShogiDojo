# Bonanza Method Reference Guide

A technical reference for the Bonanza method of supervised evaluation
learning from professional Shogi game records (kifu). This document
covers the historical context, the learning formulation, and how the
method is implemented in ShogiDojo.

See also:

- [`Network_and_Search.md`](Network_and_Search.md) — the network, its input
  and move encoding, and the tree search used in matches.
- [`Deployment.md`](Deployment.md) — using an exported network.

---

## Table of Contents

1. [What is the Bonanza Method?](#1-what-is-the-bonanza-method)
2. [Historical Context](#2-historical-context)
3. [The Learning Formulation](#3-the-learning-formulation)
4. [ShogiDojo's Implementation](#4-shogidojos-implementation)
5. [Data: Professional Game Records](#5-data-professional-game-records)
6. [Strengths and Limitations](#6-strengths-and-limitations)
7. [Glossary](#7-glossary)
8. [References](#8-references)

---

## 1. What is the Bonanza Method?

The Bonanza method is a technique for training a Shogi evaluation
function (or, in our case, a move-prediction policy) by **supervised
learning on professional game records**. The core idea is simple:

> A professional player's move choices encode expert knowledge about
> which positions are good and which moves are strong. If we train a
> neural network to predict the moves professionals play, the network
> implicitly learns to evaluate positions — because predicting the
> right move requires understanding which positions the move leads to.

In ShogiDojo's implementation, we frame this as a classification
problem:

```
Input:   A board position (encoded as a tensor)
Label:   The move the professional played (an index into the policy space)
Loss:    Cross-entropy between the network's predicted move distribution
         and the one-hot target (the professional's chosen move)
```

No search is performed during training. The network learns purely from
static position → move supervision. This makes the training loop simple:
no engine and no self-play is needed to generate data.

---

## 2. Historical Context

### Bonanza (2006)

Bonanza, created by Kunihito Hoki, revolutionized computer Shogi at
WCSC26 (the 26th World Computer Shogi Championship) in 2006. Before
Bonanza, evaluation functions were hand-tuned by programmers — a
laborious process that required deep Shogi expertise.

Bonanza's key innovation: **automatically tune millions of evaluation
parameters** by minimizing prediction error on a database of
professional games. Specifically, Bonanza used logistic regression on
game outcomes: given a position from a professional game, the
evaluation should predict that the side who eventually won has a
higher score.

### The "Bonanza Method" Legacy

The term "Bonanza method" (ボナンザメソッド) became shorthand in the
Japanese computer Shogi community for "learn evaluation weights from
professional game records." Many subsequent engines (Apery, Ponanza,
GPS Shogi) adopted variants of this approach.

The method's dominance lasted roughly a decade (2006–2018), until
NNUE (2018) and AlphaZero (2017) demonstrated that **self-generated
data** (from engine search or network self-play) could surpass
human-game-based training given sufficient compute.

### Modern Relevance

Today the Bonanza method is not competitive at the top level, but it
remains valuable for two reasons:

1. **Simplicity.** No search engine needed for data generation. No
   self-play infrastructure. Just a dataset and a standard training
   loop.
2. **Pedagogy.** Supervised learning from labeled data is the most
   familiar form of machine learning, which gives new members a smooth
   on-ramp.

---

## 3. The Learning Formulation

### Original Bonanza: Evaluation Regression

Bonanza's original formulation trains an *evaluation function* (not
a policy). Given a position from a game that Black eventually won:

```
Loss = max(0, margin - eval(position))
```

This pushes the evaluation to be positive (favoring Black) in
positions from games Black won, and negative in positions from games
Black lost. The margin prevents overfitting to the exact outcome.

### ShogiDojo: Policy Classification

ShogiDojo uses a modernized formulation: instead of learning an
evaluation, we learn a **move-prediction policy**. This directly
produces a probability distribution over legal moves, which tree
search can use to decide what to look at first.

```
Input:    position tensor x  (shape: 45 × 9 × 9)
Target:   index of the professional's move in the 9×9×139 action space
Loss:     cross-entropy(softmax(policy_logits), target_index)
```

The value head is trained simultaneously on the game outcome:

```
Value target:  +1 if STM won the game, −1 if lost, 0 if draw
Value loss:    MSE(tanh(value_output), value_target)
```

### Why Classification Instead of Regression?

The original Bonanza used regression on game outcomes because its
evaluation function was a scalar. Our network has a policy head
(multi-class output), so classification is the natural formulation.
Additionally, modern deep learning tooling (cross-entropy loss,
softmax, GPU-accelerated batching) is optimized for classification,
making implementation straightforward.

---

## 4. ShogiDojo's Implementation

### Architecture

The network is a residual network with two heads, as introduced by
AlphaZero (`AlphaZeroNetwork` in `src/shogi_dojo/bonanza/network.py`; see
[Network_and_Search.md](Network_and_Search.md)). Both heads are trained:

- **Policy head** → cross-entropy against the professional's move
- **Value head** → MSE against the game outcome

### Data Pipeline

```
CSA game files (professional kifu)
    ↓  python-shogi CSA parser
List of games: (starting SFEN, [USI moves], winner)
    ↓  replay on shogi.Board
Per-position samples: (board_state, pro_move, legal_moves, game_outcome)
    ↓  encode_position + encode_move
Training tensors: (input_tensor, target_index, legal_mask, value_target)
    ↓  PyTorch DataLoader
Batched training
```

### Training Loop

Standard epoch-based supervised learning:

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        policy_logits, value = network(batch["input"])
        policy_loss = cross_entropy(policy_logits, batch["target"])
        value_loss = MSE(value, batch["value_target"])
        loss = policy_loss + lambda_value * value_loss
        optimizer.step(loss)
```

No MCTS. No self-play. No replay buffer. The simplicity is the point.

### Dataset Modes: Map-Style vs Streaming

``src/shogi_dojo/bonanza/dataset.py`` provides two PyTorch-compatible
dataset classes. The trainer (:class:`BonanzaTrainer`) auto-detects
which one it was given and configures the ``DataLoader`` accordingly;
the user chooses which to use based on dataset size.

- **``SupervisedDataset``** (map-style). Loads every training sample
  into memory at construction. Simpler, permits standard
  ``shuffle=True`` in the DataLoader for globally-random sampling.
  Use this when the full dataset fits in RAM — roughly under 100K
  training samples (≈ 1,000 games).

- **``StreamingSupervisedDataset``** (``IterableDataset``). Produces
  samples on-the-fly by replaying games during iteration. Memory use
  is bounded by a sliding shuffle buffer (default 10,000 samples),
  regardless of how many CSA files are in the source list. Use this
  for large datasets — e.g. the full shogi-server wdoor archive
  (~167K CSA files, ~13M samples, ~200 GB if loaded eagerly).

  The sliding shuffle buffer fills to N samples, shuffles, yields
  N/2, and carries the remaining N/2 forward to mix with new
  arrivals. At ~80 samples per game this mixes positions from ~120
  different games per yield — enough to break intra-game correlation
  that would otherwise hurt SGD convergence.

  When used with ``DataLoader(num_workers=M)`` each worker process
  iterates a round-robin-assigned slice of the file list with its
  own seeded RNG, so no sample is produced twice per epoch.

Choose at the CLI:

```bash
# Map-style (default) — small dataset:
python train_bonanza.py --data small_games.csa

# Streaming — large dataset:
find data/wdoor -name '*.csa' > data/wdoor_files.txt
python train_bonanza.py --data-list data/wdoor_files.txt --streaming
```

### Packed Dataset (Preprocess Once, Train Fast)

Both modes above replay every game with python-shogi **every epoch**,
and generating the legal-move mask at each position is slow. On the
v1 run (RTX 3060, 8 workers) this capped training at ~2,200
samples/s while the GPU could do ~27,000/s, so the GPU was idle ~90%
of the time.

``src/shogi_dojo/bonanza/packed.py`` does the replay **once** and
stores the results as compact NumPy shards:

```bash
# 1. Preprocess (one-time; resumable — re-run the same command after
#    an interruption and finished shards are skipped):
find data/wdoor -name '*.csa' | sort > data/wdoor_files.txt
python scripts/bonanza/preprocess_kifu.py \
    --data-list data/wdoor_files.txt --output data/packed/wdoor \
    --min-ply 10 --workers 10

# 2. Train from the shards:
python train_bonanza.py --config configs/bonanza/default.yaml \
    --packed data/packed/wdoor
```

How it stays small (~510 bytes per position instead of ~26 KB):

- Piece planes (channels 0–27) are 0/1, so they are stored as bits.
- Hand, repetition, side-to-move and move-number planes (28–44) are
  constant over the board, so one float per plane is stored.
- The legal-move mask (11,259 entries, ~100 of them `True`) is stored
  as the list of legal move indices.

``PackedDataset`` memory-maps the shards and decodes a whole batch at
once with vectorized NumPy. The decoded tensors are bit-for-bit
identical to ``replay_game``'s output (``tests/bonanza/test_packed.py``
checks this).

Measured on 2,000 wdoor games (RTX 3060, 12-core CPU):

| Step | Throughput |
|---|---|
| Preprocessing (10 workers, one-time) | ~2,800–3,000 samples/s; the full archive (188.4M positions) took ~18 h |
| Training-time loading (``PackedDataset``) | ~85,000–105,000 samples/s |

Notes:

- ``--min-ply`` / ``--max-ply`` are applied at preprocessing time and
  recorded in the output's ``config.json``. To change them, preprocess
  into a new directory. The tool refuses to mix settings in one
  directory.
- Disk: ~55–60 MB per 1,000 wdoor games; all 2011–2026 archives
  (1.57M games) take 93 GB. The shards compress to ~6.6% with
  ``zstd -9`` (consecutive positions in a game are nearly identical),
  so they can be archived at ~6 GB between training runs.
- Keep the file list **sorted and unchanged** when resuming: list
  order decides which shard each file goes to.
- If a worker process dies abruptly (segfault, out-of-memory kill),
  the shards it and the other workers were building are retried on a
  fresh pool, up to 3 times (`max_pool_restarts`). A shard that was
  already fully written when the pool broke is counted from its
  `meta.json` instead of being rebuilt. After that the tool
  stops with an error naming the shards, instead of hanging; re-running
  the same command resumes. (On the first full wdoor run, one worker
  segfaulted and the old `multiprocessing.Pool` code waited forever for
  the lost shard.)

#### Evaluations, ratings and corrected results (shard format version 2)

Floodgate files contain more than moves: most engines write their own
evaluation after each move, and the server records ratings and the
official result. ``src/shogi_dojo/bonanza/annotations.py`` reads these,
and version 2 shards store them per position. ``PackedDataset`` returns
them as extra batch entries, with NaN where a value is unknown:

| Entry | Meaning |
|---|---|
| ``eval`` | The mover's evaluation before the move, positive = good for the side to move. Win probability ≈ ``1 / (1 + exp(-eval / 400))`` |
| ``rating_own``, ``rating_opp`` | Floodgate ratings of the side to move and the opponent |

The trainer does not use them yet. In a sample of 250 games per year,
78–99% of moves have an evaluation (91% or more in every year since 2015).

Version 2 also corrects ``value_target``. Version 1 took the result from
python-shogi, which reports no winner for ``%KACHI`` and for games
without a ``%`` line (often losses on time). About 2% of sampled games
had a winner but were labelled as draws. Version 2 uses the server's
``'summary:`` line instead.

Upgrading the full archive (188.4M positions, 2026-12-22) gave a winner to
4.85M positions (2.6%) that had been labelled as draws; 3.6% are still
draws. 86% of positions have an evaluation and 65% have the mover's rating.

In 85 games (6,034 positions) the upgrade swapped winner and loser. All
are games the server ended as ``abnormal``, where the player who had just
moved was declared the loser. Version 1 had assumed that the side to move
resigned. The new labels follow the server, but such a result does not
always reflect the position: the last evaluation often favours the loser.

**Training on several folders.** ``--packed`` accepts more than one folder,
so newer games can be added without preprocessing the old ones again:

```bash
python train_bonanza.py --config configs/bonanza/v3.yaml \
    --packed data/packed/wdoor_all_v2 data/packed/wdoor_2026b \
    --val-fraction 0.02
```

Put the main dataset first. Validation games are taken from the first folder
only, so they are the same as in a run on that folder alone and accuracies
stay comparable. Training refuses to start if another folder contains one of
the held-out games, for example ``wdoor_all`` next to ``wdoor_all_v2``. All
folders must have the same format version.

**Fine-tuning a trained network.** ``--init-from CHECKPOINT`` starts a new run
from trained weights instead of random ones, for example to teach v3 newer
games in about an hour:

```bash
python train_bonanza.py --config configs/bonanza/v3_finetune.yaml \
    --init-from checkpoints/bonanza_v3/bonanza_best_weights.pt \
    --packed data/packed/wdoor_2026b --val-fraction 0.04
```

It differs from ``--resume``, which continues an interrupted run and restores
the optimizer, learning rate and epoch as well. With ``--val-fraction``, the
loaded network is measured before training, and ``bonanza_best.pt`` is saved
only if training improves on it.

**Learning from a larger network (distillation).** A game record shows one
move per position. A trained network can say how good it finds *every* legal
move, and who is winning. With ``training.distill`` in the config, a small
network (the student) learns from those answers of a large one (the teacher),
mixed with the real moves and results:

```bash
python train_bonanza.py --config configs/bonanza/v2_distill.yaml \
    --init-from checkpoints/bonanza_v2/bonanza_best.pt \
    --packed data/packed/wdoor_2026b --val-fraction 0.04
```

The aim is much of v3's skill at v2's speed, for phones. On an RTX 3060 this
trains ~4,500 positions per second, because the teacher has to answer too
(v2 alone: ~8,500).

**Neither fine-tuning nor distillation has given a stronger network so far.**
Both predicted held-out moves better, but did not win their matches. The
numbers are in ``doc/TODO.md`` under "v3 follow-ups". Judge a new network by
matches, not only by move accuracy.

**Training on strong games only.** ``train_bonanza.py --packed DIR
--min-rating 3000`` trains only on games where *both* players are rated
3000 or more; unrated games are left out. The shards on disk do not change,
so you can try several thresholds without preprocessing again. The filter
applies to the training side only: with ``--val-fraction``, validation still
uses every held-out game, so its accuracy stays comparable with unfiltered
runs. Do not expect too much: v2's move accuracy was similar for movers
rated 1500 to 4000+, and a filter leaves fewer games to learn from.

Version 1 datasets stay readable. To convert one, extract the CSA files
(see "Data Sources" below) and run:

```bash
python scripts/bonanza/upgrade_packed.py \
    --input data/packed/wdoor_all --output data/packed/wdoor_all_v2 \
    --workers 8
```

This reads only the text of the games and hard-links the unchanged
arrays, so it needs no replay and almost no extra disk space. The old
dataset is not modified. A shard whose rows cannot be matched to its
files with certainty is replayed from scratch.

### GPU Utilization Tuning

The default `configs/bonanza/default.yaml` includes three settings that
make a big difference for GPU-backed training; if you see low GPU
utilization in `nvidia-smi`, these are the first things to check:

- **`num_workers`** — DataLoader worker processes that parse CSA and
  encode tensors in parallel. With `num_workers=0` (the PyTorch default)
  all CSA parsing and sample encoding happens on the main thread, so
  the GPU sits idle between batches. The default config uses `8`; go
  as high as your CPU core count allows.
- **`pin_memory`** — when `true`, DataLoader staging buffers live in
  page-locked memory so the CPU→GPU transfer can happen asynchronously.
  Combined with `non_blocking=True` on the trainer's `.to(device)`
  calls (always on inside the trainer when using CUDA), transfers
  overlap with compute. CUDA-only; ignored on CPU.
- **`batch_size`** — the default network is tiny
  (~336K params). On a modern GPU, batch size must be large to keep
  the compute pipeline full. The default config uses `1024`; on an
  A100 or H100 you can probably push to `2048` or beyond.

The trainer logs **samples/second** at the end of every epoch. Use
that number to compare before/after changes: a CPU-bound pipeline
plateaus at a few thousand samples/sec even on a fast GPU, while a
well-tuned one on a modern GPU reaches tens of thousands.

### Training Recipe Options (v2)

v1 (``configs/bonanza/default.yaml``) trained a 4×64 net with Adam at
a constant LR for 50 epochs and plateaued at ~44% top-1 accuracy
(measured on the *training* data; v1 had no held-out set).
``configs/bonanza/v2.yaml`` turns on four optional trainer features.
All of them default to off, so v1 configs and checkpoints behave
exactly as before.

- **Mixed precision** (``amp: true``). The network runs in float16 on
  CUDA, roughly doubling throughput (RTX 3060, 10×128 net: 4,800 →
  8,900 samples/s). Losses are still computed in float32, because the
  ``-1e9`` illegal-move fill in ``masked_log_softmax`` does not fit in
  float16. A ``GradScaler`` scales the loss up before ``backward()`` so
  tiny float16 gradients do not round to zero. On CPU the setting is
  ignored, with a warning.
- **Optimizer** (``optimizer: adam | adamw | sgd``). ``adamw`` applies
  weight decay directly to the weights instead of mixing it into Adam's
  per-parameter scaling, so it acts as real regularization. Its
  ``weight_decay`` is therefore larger (``1e-2`` in v2, vs ``1e-4``).
  ``sgd`` uses Nesterov momentum 0.9.
- **LR schedule** (``lr_schedule``), updated every optimizer step: a
  linear warmup (``warmup_steps``), then ``constant``, ``cosine``
  (decays to ``lr × min_lr_ratio``) or ``step`` (×``gamma`` at
  ``milestones``, given as fractions of the run). Total steps are
  computed from the dataset length. Streaming datasets have no length,
  so set ``lr_schedule.total_steps`` for them. Scheduler and grad-scaler
  state are saved in every checkpoint, so ``--resume`` continues the
  schedule exactly where it stopped.
- **Validation** (``--val-fraction`` with ``--packed``). Whole shards,
  and therefore whole *games*, are held out. Splitting by position
  would leak data: consecutive positions of one game are nearly
  identical, so validation would just re-test the training set. The
  held-out set is evaluated after every epoch (in ``eval()`` mode, so
  BatchNorm uses its running statistics). The model with the lowest
  validation loss is saved as ``bonanza_best.pt``. Keep
  ``--val-seed`` fixed across resumes so the split does not change.

``log_every_steps`` prints running loss, accuracy, LR and throughput
inside an epoch. Running sums stay on the GPU between log lines, so the
loop never waits on ``.item()`` every step.

```bash
python train_bonanza.py --config configs/bonanza/v2.yaml \
    --packed data/packed/wdoor_all --val-fraction 0.02
```

Measured end to end on an RTX 3060 (packed data, 10×128, AMP, 4
loader workers): **~8,500 samples/s**, about 96% of the GPU-only
ceiling (the first few minutes are slower while the OS reads the
shards into its page cache). The v2 config's four epochs over 184.6M
training positions took 24 h 17 min.

#### v2 results (2026-10-23)

The first v2 run (wdoor 2011–2026: 1,571,095 games, 188.4M positions,
2% of shards held out) took **24 h 17 min** at ~8,500 samples/s.
Validation is on 3.82M positions from games never seen in training:

| After epoch | Val loss | Policy | Value | Val accuracy |
|---|---|---|---|---|
| 1 | 1.849 | 1.555 | 0.587 | 51.08% |
| 2 | 1.786 | 1.504 | 0.564 | 52.31% |
| 3 | 1.730 | 1.453 | 0.554 | 53.58% |
| 4 | 1.698 | 1.425 | 0.546 | **54.33%** |

For comparison, v1 ended at 44.46% top-1 accuracy on its *training*
data. Validation loss improved every epoch and stayed below training
loss, so the bigger net is not overfitting; more epochs or a larger net
may still help.

**Strength:** in a 208-game color-swapped match (200 MCTS simulations
per move, temperature 0.1) v2 beat v1 **208–0** with no draws — a lower
bound of roughly +735 Elo at 95% confidence. Near-greedy play makes
some games repeat, so the effective sample is smaller than 208, but the
gap is unambiguous. v1 is now too weak to measure v2 precisely; use a
stronger reference or a higher temperature for a finite Elo estimate.

The run's artifacts are committed: ``bonanza_v2.onnx`` and
``checkpoints/bonanza_v2/bonanza_epoch_000{1..4}.pt`` (epoch 4 is also
the best-validation model), plus ``train.log`` and the match logs.

#### v3 results (2026-12-27)

v3 is the v2 recipe with a larger network (15×192, 10.1M parameters, 3.3×
v2; ``configs/bonanza/v3.yaml``). It used the same games and the same
held-out positions. Training took about **71 h** at ~2,900 samples/s on an
RTX 3060, not counting pauses.

| After epoch | Val loss | Policy | Value | Val accuracy | v2 accuracy |
|---|---|---|---|---|---|
| 1 | 1.769 | 1.480 | 0.577 | 52.86% | 51.08% |
| 2 | 1.711 | 1.428 | 0.567 | 54.08% | 52.31% |
| 3 | 1.645 | 1.370 | 0.550 | 55.56% | 53.58% |
| 4 | 1.611 | 1.339 | 0.544 | **56.43%** | 54.33% |

Compare the accuracy and policy columns with v2, but **not the value or
total loss**: v3 was trained and tested on corrected game results
(``wdoor_all_v2``), where 2.6% of positions changed from a draw to a win
or loss.

Every measure improved after every epoch, so there was no harmful
overfitting. Early in epoch 4, though, training accuracy was already
~0.4 points above the last held-out score, which v2 never showed. An even
larger network may need more games rather than more epochs.

**At equal thinking time, v3 is weaker than v2 in short searches.** v3 needs
~9.0 ms per position on a PC CPU (2 threads) against ~2.7 ms for v2, so it
searches fewer positions. With 60 simulations against v2's 200 it won 73 games,
lost 126 and drew 5 (about −92 Elo). Equal simulations were not tested.

``bonanza_v3.onnx`` is the epoch 4 network, the best on held-out games,
stored in half precision (20 MB instead of 40 MB). On 8,000 held-out
positions it chose the same move as the full-precision export every time,
and the value differed by at most 0.004. 
``checkpoints/bonanza_v3/bonanza_best_weights.pt`` (40 MB) holds the same
network in full precision, for matches, exports and further training. It is
``bonanza_best.pt`` without the optimizer state, because the full file
(121 MB) is over GitHub's 100 MB limit. ``--resume`` therefore cannot use
it. The other v3 checkpoints are not in git.

### Checkpoint Cadence

Two independent checkpoint triggers:

- **`save_every`** (epochs) — save after every N epochs and always at
  the final epoch. Default `10`. Fine for small datasets.

- **`save_every_steps`** (optimizer steps) — save after every N
  optimizer steps, mid-epoch. Essential for long-running streaming
  training where a single epoch can take hours: without it, a
  mid-epoch crash loses all progress. Default in the shipped
  `default.yaml` is `5000` (≈ a few minutes at GPU speed). Set to
  `null` (or omit) to disable.

Step-based checkpoints are named ``bonanza_step_NNNNNNNN.pt``; epoch-
based are ``bonanza_epoch_NNNN.pt``. Both payloads include ``epoch``,
``global_step``, ``model_state_dict``, and ``optimizer_state_dict`` —
everything the trainer needs to resume. Step checkpoints also store the
position inside the epoch.

### Resuming Training

Pass ``--resume PATH`` to ``train_bonanza.py`` to continue from a
saved checkpoint:

```bash
python train_bonanza.py --resume checkpoints/bonanza_epoch_0010.pt \
    --data-list data/wdoor_files.txt --streaming
```

What happens next depends on the checkpoint:

| Checkpoint | Training continues |
|---|---|
| ``bonanza_epoch_*.pt``, ``bonanza_best.pt`` | at the start of the next epoch |
| ``bonanza_step_*.pt`` (packed or in-memory data) | in the middle of its epoch, right after the last position trained on |
| ``bonanza_step_*.pt`` (``--streaming``, or saved before 2026-12-22) | at the next epoch; the rest of the saved one is skipped |

So an interrupted packed run loses only the work since its last step
checkpoint. You can also use this to pause training on purpose: stop it
after a "checkpoint saved" log line and resume later.

**How mid-epoch resume works.** The shuffled order of each epoch depends
only on a seed and the epoch number (``EpochShuffleSampler``). A step
checkpoint stores that seed and how many positions of the epoch are
done. The resumed run rebuilds the same order and skips those positions,
so none is repeated or lost. A streaming dataset shuffles inside its
worker processes, so its order cannot be rebuilt this way.

Pass the **same data, ``--val-fraction`` and ``--val-seed``** as before.
The trainer refuses to continue an epoch if the number of training
positions has changed.

If ``training.epochs`` in the config is less than or equal to the
saved epoch (e.g. you resumed from the final checkpoint without
bumping the target), the trainer logs a warning and exits without
running any further updates.

Troubleshooting checklist if utilization is still low:

1. `nvidia-smi` during training — is the GPU at 100%? If yes, it is
   not the bottleneck; tune elsewhere (e.g. increase network size).
2. Run with `num_workers=0` briefly to confirm parallelism helps;
   it should slow training significantly.
3. Verify `pin_memory=True` is logged at trainer start (the trainer
   forces it off if the device is CPU).
4. Try `batch_size * 2` until OOM; each doubling raises GPU
   utilization until compute saturates.
5. For very large datasets, watch for DataLoader shared-memory
   limits: if workers crash with "bus error" or "Connection reset",
   raise the system's shared-memory quota (Docker/k8s `/dev/shm`
   default is 64 MB — bump to at least 2 GB).

---

## 5. Data: Professional Game Records

### CSA Format

CSA (Computer Shogi Association) is the standard machine-readable
format for Shogi game records. A CSA file contains:

```
V2.2
N+Sente Player Name
N-Gote Player Name
P1-KY-KE-GI-KI-OU-KI-GI-KE-KY
P2 * -HI *  *  *  *  * -KA *
P3-FU-FU-FU-FU-FU-FU-FU-FU-FU
...
+
+7776FU
-3334FU
+2726FU
%TORYO
```

Each move is a line like `+7776FU` (Black moves a Pawn from 77 to 76).
The game ends with a result line (`%TORYO` = resignation,
`%SENNICHITE` = repetition draw, etc.).

python-shogi's `shogi.CSA.Parser.parse_str()` handles all parsing
and returns structured game data.

### Data Sources

Professional Shogi game records are available from various archives.
Common sources include:

- **shogi-server (Floodgate) kifu archives** — the operator of the
  Floodgate 24/7 Shogi server periodically publishes compressed CSA
  game archives via GitHub Releases at
  [github.com/shogi-server/shogi-server/releases](https://github.com/shogi-server/shogi-server/releases).
  The
  [2026-04-10 release](https://github.com/shogi-server/shogi-server/releases/tag/2026-04-10)
  is what the team currently uses as a starting dataset.

  The release ships one 7-Zip archive per year, `wdoor2011.7z` …
  `wdoor2026.7z` (3.6 GB compressed in total), each containing one CSA
  file per game inside a `<year>/` directory:

  | Archive | Games | | Archive | Games |
  |---|---|---|---|---|
  | `wdoor2011.7z` | 86,920 | | `wdoor2019.7z` | 106,411 |
  | `wdoor2012.7z` | 116,429 | | `wdoor2020.7z` | 139,358 |
  | `wdoor2013.7z` | 113,707 | | `wdoor2021.7z` | 123,717 |
  | `wdoor2014.7z` | 90,387 | | `wdoor2022.7z` | 129,846 |
  | `wdoor2015.7z` | 82,367 | | `wdoor2023.7z` | 121,730 |
  | `wdoor2016.7z` | 80,141 | | `wdoor2024.7z` | 110,043 |
  | `wdoor2017.7z` | 75,245 | | `wdoor2025.7z` | 128,843 |
  | `wdoor2018.7z` | 47,813 | | `wdoor2026.7z` | 37,897 (to 2026-04-10) |

  **Total: 1,590,854 CSA files.** Replaying them gives 1,571,095
  parseable games and **188.4M positions** (~120 per game, with
  `--min-ply 1`). The runs used:

  | Run | Archives | Games | Positions |
  |---|---|---|---|
  | v1 | 2025 + 2026 | 166,740 | ~13M with `--min-ply 10` |
  | v2, v3 | all 16 | 1,571,095 | 188.4M with `--min-ply 1` |

  Most games are engine-vs-engine; many involve strong human players
  as well. Good for bootstrapping — filter by player rating
  (``--min-rating``, see above) if targeting strong play.

  **Newer games.** The server's own
  [download page](https://wdoor.c.u-tokyo.ac.jp/shogi/docs/archive) is
  updated more often than the GitHub release. Its `wdoor2026.7z` of
  2026-12-29 has 146,234 games, 108,337 more than the release. Of those,
  2,815 have no recorded result (interrupted, or still being played);
  leave such files out, because they would be labelled as draws. The page
  also offers 2008–2010, which we do not use: a sample of those games had
  no player ratings.

  Download, extract and preprocess the full archive:

  ```bash
  # Download (GitHub CLI; ~3.6 GB). Install 7z with p7zip-full.
  gh release download 2026-04-10 -R shogi-server/shogi-server \
      -p 'wdoor*.7z' -D data

  # Extract. Each archive already contains its year directory, so
  # extract every archive into data/wdoor (giving data/wdoor/2011/,
  # data/wdoor/2012/, ...). Unpacked size: ~25 GB.
  mkdir -p data/wdoor
  for a in data/wdoor20*.7z; do 7z x -aos -o"data/wdoor" "$a"; done

  # Build a SORTED file list. With 1.6M files, passing them on the
  # command line would exceed the argv limit, so tools read paths from
  # a file (--data-list). Sorting matters for packed preprocessing:
  # list order decides which shard each game lands in, so the same
  # sorted list always reproduces the same shards.
  find data/wdoor -name '*.csa' | sort > data/wdoor_all_files.txt
  wc -l data/wdoor_all_files.txt   # should report 1590854

  # Preprocess once (~18 h with 10 workers; output ~93 GB), then
  # train (see "Packed Dataset" and "Training Recipe Options (v2)"):
  python scripts/bonanza/preprocess_kifu.py \
      --data-list data/wdoor_all_files.txt \
      --output data/packed/wdoor_all --min-ply 1 --workers 10
  ```

  Once the packed shards exist, training never reads the CSA files
  again, so `data/wdoor/` can be deleted and re-extracted from the
  `.7z` files when needed.

  For a quick smoke test on a tiny subset, ``--data`` with a
  targeted glob works because there are only a few hundred files to
  pass:

  ```bash
  # Just one day's worth of games (argv-safe):
  python train_bonanza.py --config configs/bonanza/tiny.yaml \
      --data data/wdoor/2025/*20250215*.csa --min-ply 10
  ```
- **Japan Shogi Association records** — official kifu from
  professional title matches. Available through various fan sites
  and databases.
- **WCSC archives** — games from the World Computer Shogi
  Championship, useful for training on strong computer play.

For the survey, even a small dataset (1,000–10,000 games) is
sufficient to demonstrate the method. The network will learn basic
piece-value awareness and common opening moves.

### Data Quality Considerations

- **Filter by player strength.** Professional games teach better
  than amateur games. If mixing sources, weight professional games
  higher or filter by rating.
- **Exclude early resignations.** Games that end before move 30 may
  have been disconnections or errors, not meaningful play.
- **Balance by opening.** If the dataset is dominated by one opening
  (e.g., static rook), the network will overfit to that opening
  style.

---

## 6. Strengths and Limitations

### Strengths

- **No infrastructure.** No self-play engine, no MCTS, no replay
  buffer. Just a dataset, a network, and a training loop.
- **Fast iteration.** Training on a pre-existing dataset is much
  faster than generating new data by self-play.
- **Human-interpretable targets.** "Predict the professional's
  move" is immediately understandable; "match the MCTS visit
  distribution" requires algorithmic context.

### Limitations

- **Data dependency.** Requires professional game records. These
  are available for Shogi but not for every game variant.
- **Strength ceiling.** The network cannot learn patterns that
  professionals don't demonstrate. Unusual or theoretically
  superior lines that no professional has played are invisible.
- **Distribution mismatch.** The positions in professional games
  are not the same positions the network will encounter during
  self-play or search. Professionals rarely play into losing
  positions, so the network gets little training signal on "how
  to play when losing." This is the fundamental limitation that
  self-play-based methods overcome.
- **No search integration.** The training loop does not use search,
  so the network does not learn to work *with* a search algorithm.
  Its policy is shaped to match the recorded moves.

---

## 7. Glossary

| Term                  | Definition |
|-----------------------|------------|
| **Bonanza method**    | Supervised training of evaluation/policy weights from professional game records. Named after the Bonanza engine (2006). |
| **CSA format**        | Computer Shogi Association standard format for game records. Machine-readable text with one move per line. |
| **Kifu (棋譜)**       | A Shogi game record. Can be in CSA, KIF, or other formats. |
| **Policy prediction** | Training a network to predict which move a strong player would choose, framed as multi-class classification. |

---

## 8. References

- K. Hoki, *"Optimal control of minimax search results to learn
  positional evaluation,"* IPSJ Journal, 2006. The original Bonanza
  paper (in Japanese).
- K. Hoki and T. Kaneko, *"Large-scale optimization for evaluation
  functions with minimax search,"* JAIR 49, 2014. The English-language
  reference for the Bonanza method's mathematical formulation.
- T. Kaneko, *"Computer Shogi — survey,"* IPSJ Magazine, 2012. A
  survey of computer Shogi methods including the Bonanza approach.
  (In Japanese, widely referenced in English discussions.)

### Cross-References Within ShogiDojo

- [`Network_and_Search.md`](Network_and_Search.md) — network architecture, encodings, tree search and matches.
- [`Deployment.md`](Deployment.md) — single-source-of-truth contract for porting the trained network to a non-Python runtime (encoder layout, policy index decoding, value perspective convention).
