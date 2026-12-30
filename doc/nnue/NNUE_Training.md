# NNUE Training

How we train a small evaluation network for a classic alpha-beta engine, and
why. The result is a file called `nn.bin` that the
[YaneuraOu](https://github.com/yaneurao/YaneuraOu) (やねうら王) engine can load.

## 1. Why a second kind of network?

Our Bonanza networks (v1 to v3) are large. The search asks them about a few
dozen or hundred positions per move, and needs a good answer each time. That
is slow on a phone.

An **NNUE** takes the opposite approach. It is tiny and only answers "who is
better, and by how much?", but it answers hundreds of thousands of times per
second on a normal CPU, without a GPU. An alpha-beta search uses that speed to
look many moves ahead. Most of the strongest Shogi engines work this way.

| | Bonanza network | NNUE |
|---|---|---|
| Output | move probabilities and winning chance | one score |
| Search | MCTS | alpha-beta |
| Learns from | moves and results of recorded games | another engine's scores, and results |
| File size | 20 MB (v3) | about 1 MB (K-P) or 64 MB (HalfKP) |

The goal is a network that plays well on a mid-range phone. Whether an NNUE
does that better than v3 **must be decided by matches at equal thinking time**.
Section 6 compares the two in numbers.

## 2. The data

We use nodchip's
[shogi_suisho5_depth9](https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9)
(MIT licence): 7.99 billion positions, each scored by the engine Suisho5 (水匠5)
searching 9 moves deep. Each position takes 40 bytes:

- the position, compressed to 32 bytes
- Suisho5's score, from the side to move's view
- Suisho5's best move (we do not use it)
- the move number and who won the game

`packed_sfen.py` explains the compression. The positions are already shuffled,
so we just read the file from start to end. They are also "quiet" (no capture
is hanging), which is what the evaluation function sees at the end of a search.

### Download and unpack

You need about 185 GB for the download and 320 GB for the unpacked file. A USB
hard disk is fast enough. The download script asks for a folder on a disk with
enough space, checks every file, and continues if you interrupt and restart it:

```bash
data/fetch_shogi_suisho5_depth9.sh
```

Then tell the programs where your datasets are (the folder you gave to the
script), and unpack the archive:

```bash
export SHOGIDOJO_DATA_DIR=/path/to/datasets   # e.g. in ~/.profile
cd "$SHOGIDOJO_DATA_DIR"
# Both files are called shuffled.bin, so the big one goes into a subfolder:
7z x shogi_suisho5_depth9/shuffled.7z.001 -oshogi_suisho5_depth9/train
```

Paths in `configs/nnue/*.yaml` are relative to that folder. Training output goes
there too (`nnue_runs/`).

### Beware of validating on the same games

The network must be measured on positions from *other games*. Positions of one
game resemble each other and share the same result, so a network can remember
instead of understand. Our first trial used one file for both and showed a loss
of 0.019; on other games the same network scored 0.041. The real configs train on the archive
and validate on the separate small file.

## 3. The network

```
38 pieces, my view      -> [first layer] -> 256 --+
                            same weights          +-> 512 -> 32 -> 32 -> score
38 pieces, enemy's view -> [first layer] -> 256 --+
```

The first layer looks up one row of weights for every piece on the board and
adds them up. After a move only one or two pieces differ, so the engine corrects
the old sum instead of starting again. That is the trick that makes it fast.

There are two ways to describe a piece (`features.py`):

- **K-P** (`kp256.yaml`): what and where it is, plus both kings' squares. About
  1 MB, so it suits a phone app.
- **HalfKP** (`halfkp256.yaml`): the same, combined with the square of my king.
  81 times larger, and the same shape as Suisho5. This is our reference for how
  much the small network gives up.

The engine calculates with 8-bit and 16-bit integers. `nnue_file.py` converts,
and its `evaluate_raw` repeats the engine's arithmetic exactly. We compared it
with YaneuraOu v9.40 on 2,000 positions for each shape: every score was identical
(apart from huge ones, which YaneuraOu cuts off).

## 4. Training

```bash
python train_nnue.py --config configs/nnue/trial.yaml     # about a minute
python train_nnue.py --config configs/nnue/kp256.yaml
python train_nnue.py --config configs/nnue/kp256.yaml --resume   # after a stop
```

The network does not learn the score itself but the **winning chance** it stands
for: the difference between +100 and +300 matters, the one between +3000 and
+3200 does not. The target is 80% Suisho5's opinion and 20% the real result
(`result_weight`).

An RTX 3060 trains K-P at about 1.1 million positions per second and HalfKP at
about 0.7 million, so a billion positions take 15 to 25 minutes.

Every `save_every` positions you get:

- `<n>M/nn.bin`: the network after n million positions
- `best/nn.bin`: the one with the lowest validation loss
- `last.pt`: everything needed for `--resume`

### Reading the numbers

```bash
python scripts/nnue/evaluate_network.py nnue_runs/kp256/best/nn.bin
python scripts/nnue/evaluate_network.py /path/to/suisho5/nn.bin --fv-scale 24
```

Suisho5's own network scores a loss of 0.0221 on the validation file (score
loss 0.0165). It is not 0, because it sees the position without searching, while
the targets come from a 9-move search. Lower is better, but as v3 taught us,
better predictions do not always mean stronger play.

## 5. Playing with the network

YaneuraOu needs a build that matches the network's shape:

| Network | `YANEURAOU_EDITION` |
|---|---|
| K-P | `YANEURAOU_ENGINE_NNUE_KP256` |
| HalfKP | `YANEURAOU_ENGINE_NNUE` |

```bash
cd YaneuraOu/source
make normal TARGET_CPU=AVX2 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_KP256
```

Keep `FV_SCALE` at 16 for our networks (Suisho5 wants 24). Then play it against
v3:

```bash
python scripts/bonanza/match_usi.py --device cuda --num-games 40 \
    --network checkpoints/bonanza_v3/bonanza_best_weights.pt \
    --engine /path/to/YaneuraOu-by-gcc \
    --engine-option EvalDir="$SHOGIDOJO_DATA_DIR/nnue_runs/kp256/best" \
    --engine-option BookFile=no_book --engine-option Threads=1 \
    --go "nodes 100000"
```

YaneuraOu is GPL-3.0, like this project.

## 6. NNUE vs Bonanza

Training an NNUE is much faster than training a Bonanza network, on the same
graphics card (RTX 3060):

| | Bonanza v3 | NNUE (K-P) |
|---|---|---|
| Network | 15 residual blocks with 192 filters | a table lookup and three small layers |
| Weights | 10.1 million | about 0.46 million |
| Calculations per position | about 815 million | about 38,000 |
| Training speed | about 2,900 positions/s | 700,000 to 1.1 million positions/s |
| Time for a full run | 71 hours (4 x 185 million positions) | 1 to 2 hours (4 billion positions, estimated) |

### Why is it so fast?

1. **The network is tiny.** It needs about 20,000 times fewer calculations for a
   position.
2. **It skips almost all of its inputs.** K-P has 1,710 inputs, but only 40 of
   them are "on" at a time: 38 pieces and two kings. The others are 0 and cost
   nothing. A Bonanza network moves its filters over all 81 squares, in more than
   30 layers.
3. **The data is ready to use.** A position takes 40 bytes and already contains
   Suisho5's score. A small C++ program decodes it.
4. **Large batches.** The graphics card handles 16,384 positions at once.

Training is "only" about 250 to 400 times faster, not 20,000 times. With so
little to calculate, reading and preparing the positions takes a large part of
the time.

Somebody else also did the slow part for us: Suisho5 had to search all 8 billion
positions to score them.

### Is NNUE simply better?

No, it makes a different trade. With 10 seconds per move on our test phone, a
Nokia G50 with a Snapdragon 480:

| | Judges a position | Positions in 10 seconds |
|---|---|---|
| Bonanza v3 | slowly, but with a good understanding | about 150 |
| NNUE in `dojo_engine`, one CPU core | very quickly, but more simply | about 4 million |

The NNUE makes up for its simpler judgement by looking much further ahead. On a
phone, that seems to win: `dojo_engine` beat v3 **21-3** when each searched as
many positions as it can in 10 seconds on the phone (2026-12-30, 24 games).

That match ran on a PC, and it was short. A match on the phone itself still has
to confirm it. It also compares two complete programs, so the search has a share
in the result, not only the network.
