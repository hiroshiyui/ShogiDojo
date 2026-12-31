# Shogi Dojo — Computer Shogi Studies Research Group

Research code for training neural networks to play Shogi (Japanese Chess) with the **Bonanza method**: supervised learning from game records (kifu). A residual network learns to predict the move that was played and the result of the game. There is no self-play and no search during training, just a dataset and a training loop. A Monte Carlo tree search (MCTS) is included for playing matches between trained networks.

The repository also trains small **NNUE** networks aimed at phones ([NNUE_Training.md](doc/nnue/NNUE_Training.md)), and contains [dojo_engine](dojo_engine/README.md), our own alpha-beta engine in Rust that plays with them. They also work in the YaneuraOu engine.

New members should start with the [Bonanza reference](doc/bonanza/Bonanza_Reference.md).

## Documentation

| Document | Contents |
|---|---|
| [Bonanza_Reference.md](doc/bonanza/Bonanza_Reference.md) | The method, data pipeline, training recipes and results |
| [Network_and_Search.md](doc/bonanza/Network_and_Search.md) | Network architecture, input and move encoding, tree search, matches |
| [Deployment.md](doc/bonanza/Deployment.md) | How to use an exported network outside Python |
| [V3-training.md](doc/bonanza/V3-training.md) | Commands to watch, pause and continue a long training run |
| [NNUE_Training.md](doc/nnue/NNUE_Training.md) | NNUE networks: data, types, training, use in YaneuraOu, comparison with Bonanza |
| [dojo_engine](dojo_engine/README.md) | The Rust engine: rules, evaluation, search, USI program |
| [Search_Techniques.md](doc/nnue/Search_Techniques.md) | What to try next in the engine's search, and why |
| [NNUE Deployment.md](doc/nnue/Deployment.md) | How to use `dojo_engine` in an app: setup, code, settings, Android |
| [Memory_Usage.md](doc/nnue/Memory_Usage.md) | How much memory the engine needs while playing, and why |
| [TODO.md](doc/TODO.md) | Roadmap |

Earlier revisions also contained a different NNUE pipeline and an AlphaZero self-play pipeline. They were removed before release 0.0.1 and remain in the git history (last present in commit `ddfc657`).

## Project Structure

```
ShogiDojo/
├── train_bonanza.py           # Entry point: supervised training
├── train_nnue.py              # Entry point: NNUE training
├── configs/bonanza/           # YAML configs (tiny, default = v1, v2, v3)
├── src/shogi_dojo/bonanza/    # Implementation
├── scripts/bonanza/           # Preprocessing, export, matches
├── tests/bonanza/             # Test suite
├── doc/bonanza/               # Reference documents
├── (the same folders with nnue/ instead of bonanza/)
├── dojo_engine/               # Alpha-beta engine in Rust (its own Cargo project)
├── bonanza.onnx, bonanza_v2.onnx, bonanza_v3.onnx   # Exported trained networks
├── nnue_kp256.nnue            # Trained NNUE network for dojo_engine
└── pyproject.toml
```

See [CLAUDE.md](CLAUDE.md) for the full module-by-module breakdown.

## Requirements

- Python ≥ 3.11
- PyTorch ≥ 2.0
- NumPy, PyYAML
- python-shogi (legal-move generation and CSA parsing)
- For NNUE training only: a C++ compiler (`g++` or `clang++`)
- For `dojo_engine` only: Rust ≥ 1.88

## Setup

```bash
git clone <repo-url>
cd ShogiDojo
source virtualenv/bin/activate

pip install -e .             # core dependencies
pip install -e ".[dev]"      # adds pytest + ruff
pip install -e ".[viz]"      # adds tensorboard
```

---

## Quick Start

Supervised learning on professional kifu — no MCTS, no self-play, just a dataset and a standard PyTorch training loop. Cross-entropy on the policy head against the move played by the professional, MSE on the value head against the game outcome from this position's side-to-move.

```bash
# Smoke test on a single CSA file (minutes on CPU with the tiny config):
python train_bonanza.py --data path/to/games.csa

# Default config with multiple files, skipping the first 10 plies (book moves):
python train_bonanza.py --config configs/bonanza/default.yaml \
    --data file1.csa file2.csa --min-ply 10

# Large dataset without preprocessing: --data-list (avoids the argv
# limit) and --streaming (bounded memory). Simple but CPU-bound
# (~2,200 positions/s), because every epoch replays every game:
find data/wdoor -name '*.csa' | sort > data/wdoor_files.txt
python train_bonanza.py --config configs/bonanza/default.yaml \
    --data-list data/wdoor_files.txt --streaming --min-ply 10

# Resume from a saved checkpoint (epoch- or step-based):
python train_bonanza.py --resume checkpoints/bonanza_epoch_0010.pt \
    --data-list data/wdoor_files.txt --streaming
```

**Recommended for the full archive: preprocess once, then train the v2 recipe.** Preprocessing replays every game a single time and saves compact NumPy shards; training then reads them at ~90,000 positions/s, so the GPU becomes the bottleneck:

```bash
# One-time preprocessing (~18 h with 10 workers for 1.6M games; ~93 GB;
# resumable — re-run the same command after an interruption):
python scripts/bonanza/preprocess_kifu.py \
    --data-list data/wdoor_all_files.txt \
    --output data/packed/wdoor_all --min-ply 1 --workers 10

# v2 recipe: 10x128 net, mixed precision, AdamW, cosine LR, 4 epochs
# (~24 h on an RTX 3060). 2% of games are held out for validation and
# the best model is saved as checkpoints/bonanza_v2/bonanza_best.pt:
python train_bonanza.py --config configs/bonanza/v2.yaml \
    --packed data/packed/wdoor_all --val-fraction 0.02
```

| Run | Data | Network | Training time | Move accuracy |
|---|---|---|---|---|
| v1 (`default.yaml`, streaming) | 166,740 games | 4×64, 336K params | ~4.5 days | 44.5% (training data) |
| v2 (`v2.yaml`, packed) | 1,571,095 games | 10×128, 3.0M params | ~24 h + 18 h preprocessing | 54.3% (held-out games); beat v1 208–0 |
| v3 (`v3.yaml`, packed) | same as v2 | 15×192, 10.1M params | ~71 h, reusing the v2 data | **56.4% (held-out games)** |

Details and per-epoch results: [Bonanza_Reference.md §4](doc/bonanza/Bonanza_Reference.md#4-shogidojos-implementation).

### Deploying the Trained Network

A trained checkpoint is a standard PyTorch `.pt` file (model weights + optimizer state). For inference outside PyTorch — mobile apps, browsers, C++ engines — convert it to ONNX, a portable format:

```bash
# Install export extras (onnx + onnxruntime)
pip install -e ".[export]"

# ONNX (recommended for mobile/web — Core ML, TFLite, ONNX Runtime Web all consume it):
python scripts/bonanza/export_onnx.py \
    --checkpoint checkpoints/bonanza/bonanza_epoch_0050.pt \
    --output bonanza.onnx
```

Add `--half-precision` to store the weights as float16. This halves the file size, which matters for mobile apps. Inputs, outputs and speed stay the same.

For the v1 4×64 network the export is a ~1.3 MB file (336K params at float32) with named I/O and a dynamic batch dimension, so the same file works for one-position-at-a-time mobile inference and for batched server inference.

Three exported networks are committed at the repository root, with identical I/O:

| File | Network | Params | Size | Notes |
|---|---|---|---|---|
| `bonanza.onnx` | v1, 4×64 | 336K | 1.3 MB | 44.5% move accuracy |
| `bonanza_v2.onnx` | v2, 10×128 | 3.0M | 12 MB | 54.3% held-out accuracy; beat v1 208–0 |
| `bonanza_v3.onnx` | v3, 15×192 | 10.1M | 20 MB (half precision) | 56.4% held-out accuracy; ~3.3× slower per position than v2 on a PC CPU |

The NNUE network `nnue_kp256.nnue` (K-P, 456K weights, 0.9 MB) is there too, but it is not an ONNX file: it is for [dojo_engine](dojo_engine/README.md). It was trained on [nodchip's Suisho5 dataset](https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9) (MIT licence); see [NNUE Training](doc/nnue/NNUE_Training.md#the-trained-network).

Larger networks must be exported with matching size flags, e.g. `--num-blocks 10 --num-filters 128 --value-head-hidden 128` for v2, or `--num-blocks 15 --num-filters 192 --value-head-hidden 128` for v3.

The exported file contains only the network — to actually use it in a deployment language (Swift, Kotlin, JavaScript, Rust) you also need an encoder, a legal-move mask, a policy decoder, and the value sign-flip convention. [doc/bonanza/Deployment.md](doc/bonanza/Deployment.md) is the single-source-of-truth contract for those pieces.

### Playing Matches

Move accuracy is only a proxy for strength, so compare networks by letting them play each other:

```bash
python scripts/bonanza/match.py --network-a model_v2.pt --network-b model_v1.pt --num-games 100
```

Each network's size (blocks, filters, value-head width) is read from its own checkpoint, so networks of different sizes can play each other directly. MCTS runs in Python on one CPU core per process, so for large matches run several `match.py` processes in parallel (`--device cuda` lets them share the GPU) and add up their results.

As a sanity check, a trained network should beat a randomly initialized one in ~95%+ of games; if not, something is wrong:

```bash
python scripts/bonanza/make_random_checkpoint.py --output checkpoints/random_init.pt --seed 0
python scripts/bonanza/match.py \
    --network-a checkpoints/bonanza/bonanza_epoch_0050.pt \
    --network-b checkpoints/random_init.pt --num-games 20
```

### Why Bonanza?

- **Simple pipeline.** No self-play and no replay buffer: a dataset, a network, and a training loop.
- **Strong baseline cheaply.** A few hours on commodity hardware over the wdoor archive produces a network that already plays sensible Shogi, because professionals are excellent demonstrators.

### Dataset Modes

| Mode | Class | When to use | Memory |
|---|---|---|---|
| Map-style  | `SupervisedDataset`           | Up to ~a few thousand games / a few GB of samples | Loads everything at construction |
| Streaming  | `StreamingSupervisedDataset`  | Large archives without a preprocessing step | Bounded by `--buffer-size` (default 10K samples) |
| Packed     | `PackedDataset`               | Large archives, fastest — after `preprocess_kifu.py` | Memory-mapped shards (~510 bytes/position on disk) |

`--streaming` and `--packed DIR` switch dataset modes; all three produce identically-shaped batches. `--packed` also accepts several folders. `--val-fraction` (packed only) holds out whole games for validation, taken from the first folder.

### Checkpoints

Two independent triggers configurable in the YAML:

- `save_every` (epochs) — periodic snapshot, default `10`.
- `save_every_steps` (optimizer steps) — mid-epoch snapshot. Essential for the wdoor archive where one epoch can take hours; without it a crash loses everything.

Resume from either kind via `--resume PATH`. A step checkpoint continues in the middle of its epoch, without repeating or losing positions, as long as you pass the same data and `--val-fraction`. With `--streaming`, the rest of that epoch is skipped instead.

### Data: Where to Get Kifu

The recommended dataset is the [shogi-server kifu archive (2026-04-10 release)](https://github.com/shogi-server/shogi-server/releases/tag/2026-04-10) — one archive per year, `wdoor2011.7z` … `wdoor2026.7z`, 1,590,854 CSA games from the Floodgate server (3.6 GB compressed, ~25 GB unpacked). v1 used only 2025–2026 (166,740 games); v2 uses all of them. Download them with `data/fetch_wdoor.sh`. See [Bonanza_Reference.md §5](doc/bonanza/Bonanza_Reference.md#5-data-professional-game-records) for extraction instructions, additional sources (Shogi24, 81Dojo dumps), CSA format details, and quality filtering guidance (rating thresholds, decisive-result filter).

For the Bonanza method's history (Bonanza 2006 at WCSC26), the formulation derivation, and GPU utilization tuning, see [Bonanza_Reference.md](doc/bonanza/Bonanza_Reference.md).

---

## Testing

```bash
pip install -e ".[dev]"
pytest tests/
ruff check .
```

CI runs both on every push/PR via GitHub Actions (`.github/workflows/ci.yml`).

## Contributing

Routine changes go directly to `main`. For larger work or when review is desired, use a feature branch and open a pull request. Every code addition or change should come with corresponding tests — see the testing policy in [CLAUDE.md](CLAUDE.md).

## License

Shogi Dojo is free software, licensed under the [GNU General Public License v3.0 or later](LICENSE). This choice follows from `python-shogi`, a GPL-3.0 runtime dependency. Third-party training data is attributed in [NOTICE.md](NOTICE.md).
