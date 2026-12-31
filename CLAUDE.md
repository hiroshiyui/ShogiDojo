# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Shogi Dojo is the repository for the Computer Shogi Studies Research Group. It has three parts: the main one, Bonanza; a smaller one that trains NNUE networks for phones; and `dojo_engine`, a Rust engine that plays with those networks. Bonanza trains a ResNet policy + value network with the **Bonanza method**: supervised learning from game records (kifu). MCTS is included for playing matches between networks; training itself uses no search and no self-play.

The team is junior in computer Shogi — code and comments should be thorough and beginner-friendly.

## Repository Layout

Each part has its own subdirectory, `bonanza` or `nnue`: `src/shogi_dojo/bonanza/`,
`configs/bonanza/`, `scripts/bonanza/`, `tests/bonanza/`, and `doc/bonanza/`.
The training entry points are `train_bonanza.py` and `train_nnue.py` at the
repository root. `dojo_engine/` is a separate Cargo project.

See `doc/TODO.md` for the roadmap (completed phases and open research
directions) and `doc/bonanza/*.md` for conceptual background.

## Commands

```bash
# Setup
source virtualenv/bin/activate
pip install -e .

# Training
python train_bonanza.py --data games.csa                    # small smoke test
python train_bonanza.py --config configs/bonanza/v2.yaml \
    --packed data/packed/wdoor_all --val-fraction 0.02      # full v2 recipe

# NNUE training (datasets and output live in $SHOGIDOJO_DATA_DIR)
export SHOGIDOJO_DATA_DIR=/path/to/datasets
python train_nnue.py --config configs/nnue/kp256.yaml       # --resume to continue

# Match between two checkpoints
python scripts/bonanza/match.py --network-a a.pt --network-b b.pt --num-games 100

# Tests and linting
pip install -e ".[dev]"
pytest tests/
ruff check .

# Rust engine
cd dojo_engine
cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings
tools/phone.sh test     # the same tests on a phone connected over USB
```

## Architecture

### Bonanza

All modules are in `src/shogi_dojo/bonanza/`.

**Training:** CSA files → `annotations` + `dataset` → (`packed`) → `trainer` → `train_bonanza.py`

- `dataset.py` — CSA-format parser (via python-shogi), game replay producing `(input, target_move_index, legal_mask, value_target)` samples. Two PyTorch dataset classes: `SupervisedDataset` (map-style, loads all samples into memory) and `StreamingSupervisedDataset` (`IterableDataset` with sliding-buffer shuffle, bounded memory for the full ~167K-file wdoor archive).
- `annotations.py` — text-only parser for floodgate comments: official result (`'summary:` line), per-move engine evaluations (stored from the side to move's view), player ratings. `MISSING` = -32768 marks unknown values.
- `packed.py` — one-time preprocessing of CSA kifu into compact memory-mapped NumPy shards (bit-packed piece planes, per-plane scalars, ragged legal-move index lists; ~510 B/position). `preprocess_csa_files` (multi-process, resumable, shard-atomic; `ProcessPoolExecutor` retries shards after a worker crash instead of hanging) and `PackedDataset` (map-style, batch-decoded via `__getitems__` + identity `collate_fn`). Removes python-shogi from the training loop (~2.2K → ~90K samples/s loader throughput). Shard format version 2 adds `eval` / `rating_own` / `rating_opp` and corrected results; version 1 stays readable, and `upgrade_packed_dataset` (`scripts/bonanza/upgrade_packed.py`) converts it without replaying. CLI at `scripts/bonanza/preprocess_kifu.py`; train with `train_bonanza.py --packed DIR [DIR ...]`. `CombinedPackedDataset` joins several folders, and `open_packed` builds the train/validation pair and refuses folders that share held-out games.
- `trainer.py` — `BonanzaTrainer`: epoch-based supervised loop with cross-entropy on the policy head and MSE on the value head. Auto-detects map-style vs streaming datasets and configures the DataLoader accordingly. Optional (off by default, v1-compatible): `amp` (float16 autocast + GradScaler; losses stay float32 because of the `-1e9` mask fill), `optimizer` (adam/adamw/sgd), per-step `lr_schedule` (warmup + constant/cosine/step via `make_lr_lambda`), `log_every_steps`, `eval_weight` (mixes engine evaluations into the value target; needs version 2 shards; validation always uses real results), `distill` (learn from a larger teacher network's move probabilities and values; `configs/bonanza/v2_distill.yaml`), and `train(dataset, val_dataset=...)` which evaluates each epoch and keeps `bonanza_best.pt`. `resume_from(path)` restores model + optimizer (+ scheduler, scaler, best_val_loss when present) state and sets `start_epoch` / `global_step` so training continues from epoch checkpoints (next epoch) or step checkpoints (mid-epoch: `EpochShuffleSampler` rebuilds the shuffle order from the saved seed and skips finished samples; streaming datasets skip to the next epoch instead).
- `train_bonanza.py` — CLI entry point. Supports `--data`, `--data-list` (for large file sets), `--streaming`, `--packed` (one or more folders of pre-processed shards; validation comes from the first), `--val-fraction`/`--val-seed` (game-level validation split of packed shards via `PackedDataset.split`), `--min-rating` (with `--packed`: train only on games where both players are rated at least N; validation stays unfiltered), `--init-from` (fine-tuning: new run from trained weights), and `--resume` (continue from a saved checkpoint) flags.
- `configs/bonanza/{tiny,default,v2,v3,v3_finetune,v2_distill}.yaml` — Fully commented configurations. `default` is the v1 recipe (4×64, Adam, constant LR); `v2` is 10×128 + AMP + AdamW + cosine LR for the packed full wdoor archive; `v3` is the v2 recipe with a 15×192 network (56.43% held-out accuracy, v2: 54.33%); `v3_finetune` continues from v3's weights on newer games; `v2_distill` teaches a v2-sized network from v3.
- `doc/bonanza/Bonanza_Reference.md` — Reference document covering history, formulation, CSA format, data sources (wdoor 2011–2026 archive), packed preprocessing, the v2 recipe, and the v2 and v3 results. `doc/bonanza/Network_and_Search.md` explains the network, encodings, tree search and matches. `doc/bonanza/Deployment.md` is the contract for consumers of the exported `bonanza.onnx` (v1) / `bonanza_v2.onnx` (v2) / `bonanza_v3.onnx` (v3, half precision).

**Network and play:** `encoding` → `network` → `rules` → `mcts` → `evaluation`

- `constants.py` — piece types, board geometry, hand pieces, SFEN letters.
- `sfen.py` — `parse_sfen`, a strict SFEN parser.
- `encoding.py` — Board → 45-channel input tensor; Move ↔ flat 9×9×139 policy index. `position_from_sfen` builds a position from SFEN text.
- `network.py` — `AlphaZeroNetwork` (the architecture's original name): ResNet with policy head (139 logit planes) and value head (tanh scalar). ~336K params by default, 3.0M for v2. Helpers: `masked_log_softmax`, `architecture_from_state_dict`.
- `mcts.py` — Game-agnostic PUCT MCTS (`Node`, `Edge`, `select_child`, optional `fpu_reduction`, optional `batch_size` with virtual loss, off by default). Takes four callables; no Shogi-specific code.
- `rules.py` — python-shogi adapter: `legal_moves_fn`, `apply_fn`, `is_terminal_fn` (mate, repetition, perpetual check, move limit), `make_evaluate_fn`. Piece-type translation (python-shogi uses 1-indexed IDs).
- `evaluation.py` — `run_match()` and `MatchResult`: color-swapped matches between two networks, with an Elo-difference estimate and a 95% interval. Built on `play_match` and the `Player` protocol (`NetworkPlayer`, `UsiEngine`).
- `usi.py` — the USI protocol, both sides: `UsiEngine` runs another program as an opponent (timeouts, option-name check, illegal move = loss) and `UsiServer` offers our network to Shogi apps (search in a thread, `stop`, simple time control). `usi_identity.py` holds the `usi` answer without importing PyTorch, because apps wait only ~10 s for it.

**Scripts** (`scripts/bonanza/`): `preprocess_kifu.py`, `upgrade_packed.py`, `match.py` (detects each checkpoint's size), `match_usi.py` (network against a USI engine, with a rating estimate), `usi_engine.py` (network as a USI engine), `shogidojo-v3.sh` (starts v3 as a USI engine from an app), `make_random_checkpoint.py` (sanity-floor opponent) and `export_onnx.py` (needs the `[export]` extra; `--half-precision` stores the weights as float16 for a file half the size).

### NNUE

All modules are in `src/shogi_dojo/nnue/`. They train a small evaluation network from another engine's scores and write an `nn.bin` for an alpha-beta engine, which does the searching: our `dojo_engine`, or YaneuraOu. Background: `doc/nnue/NNUE_Training.md`.

- `paths.py` — config paths are relative to the environment variable `SHOGIDOJO_DATA_DIR`. **Never write a machine's real dataset path into code, configs or docs.**
- `packed_sfen.py` — the 40-byte `PackedSfenValue` record, with a readable Python decoder and encoder.
- `features.py` — BonaPiece numbering and the two feature sets, `kp` (~1 MB network) and `halfkp` (~64 MB).
- `_decoder.cpp` + `native.py` — fast version of the two modules above, compiled on first use. Tests check that both agree, so change them together.
- `data.py` — `PackedSfenReader` streams a range of a (pre-shuffled) file from a background thread.
- `model.py` — `NnueModel` (256x2-32-32), integer scaling constants, `clip_weights`, `training_loss` (winning-chance MSE, mixing engine score and result).
- `nnue_file.py` — read/write `nn.bin`; `IntegerNetwork.evaluate_raw` matches YaneuraOu's arithmetic exactly.
- `trainer.py` — `NnueTrainer`: progress counted in positions, warmup + cosine LR, validation, `best/nn.bin`, resumable `last.pt`.
- `scripts/nnue/evaluate_network.py` — validation loss of any `nn.bin`, e.g. Suisho5's as a reference.

### dojo_engine

A Shogi engine library in Rust without dependencies, for phones; `dojo_engine/README.md` has the plan and state. `src/lib.rs` gives the reading order.

- `types`, `bitboard`, `attacks`, `zobrist`, `position`, `movegen`, `rules`, `sfen` — the rules. Squares are `file * 9 + rank`, as in YaneuraOu.
- `nnue/` — reads `nn.bin` (K-P and HalfKP). Its feature numbers and integer arithmetic must equal `src/shogi_dojo/nnue/{features,nnue_file}.py`: change them together. `unsafe` is allowed only in `nnue/simd.rs`.
- `search/` — alpha-beta. **A new search technique stays only if it wins a match against the version without it** (`src/bin/dojo_match.rs`; results in `dojo_engine/README.md`). There are three profiles (USI option `Profile`). `yaneuraou`, in `search/yaneuraou/`, imitates YaneuraOu: keep it close to the original, with fixed numbers (`numbers.rs`) and its origin named in `NOTICE.md`. `dojo` (default) is the same search with our own numbers and some randomness, in `search/policy.rs` (USI option `Policy` for experiments): it should play like a human, so judge it by that and not only by strength. `simple`, in `search/mod.rs`, is our first search: weaker, kept for learning; until 2027-01-01 it was called `dojo`. `usi.rs` and `src/bin/dojo_usi.rs` are the USI program.
- `search/temperature.rs` — plays worse moves on purpose, at random (USI option `TemperaturePercent`; by default only `dojo` does). Use `TemperaturePercent=0` in matches that compare anything else. The temperature means the same as in the app SeiShinGakuen_ShougiBu.
- `examples/choose_move.rs` — the engine as a library, for apps. Guide: `doc/nnue/Deployment.md`; memory: `doc/nnue/Memory_Usage.md` (a test in `search/yaneuraou/memory.rs` guards its numbers). Recommended for phones: profile `yaneuraou`, `nnue_kp256.nnue`, 2 threads.

## Testing Policy

- **Every code addition or change must include corresponding tests.** If you add or modify functionality, add or update tests to cover the changes. Tests and implementation must stay aligned — never leave untested code behind.

## Git Workflow

- Commit directly to `main` for routine changes.
- Use feature branches and pull requests when collaboration or review is needed.

## Key Design Concepts

**Perspective sign-flip on MCTS backup:** Terminal values and network value-head outputs are always from the STM's perspective. When backing a leaf value up the search path, the sign flips at every ply because the perspective alternates. Implemented in `src/shogi_dojo/bonanza/mcts.py::MCTS._simulate`. Getting this wrong makes the search prefer losing moves — hence the explicit test in `test_mcts.py`.

**Dense 9×9×139 action space:** Policy output is `(B, 139, 9, 9)` flattened to 11,259 logits per position. The 139 planes decompose as 64 queen-like sliding moves + 2 knight offsets + 66 promoting variants + 7 drops, matching the AlphaZero paper's Shogi encoding. See `src/shogi_dojo/bonanza/encoding.py` for the layout.

**Legal-move masking via `-1e9` fill:** Before softmax, illegal logits are set to a large negative number (`masked_log_softmax` in `network.py`). This keeps illegal actions at ≈ 0 probability and 0 gradient without requiring a custom softmax.
