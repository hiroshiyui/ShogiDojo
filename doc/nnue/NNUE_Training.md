# NNUE Training

How we train a small evaluation network for a classic alpha-beta engine, and
why. The result is a file called `nn.bin` that our own engine
([dojo_engine](../../dojo_engine/README.md)) and
[YaneuraOu](https://github.com/yaneurao/YaneuraOu) (やねうら王) can load.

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

`7z` must end with "Everything is Ok". It compares the data with a checksum, but
only while unpacking, not again after it was written to the disk.

**If a file fails its check although the size is right**, suspect the hardware.
It happened to us twice in eight files: exactly one bit was wrong each time, and
a new download was fine. Test the memory and try another USB cable. If a USB
disk disconnects by itself, also switch off USB power saving for it.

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

### Different types of NNUE

The types differ in two things: **what an input means**, and **how large the
layers are**. A name such as `HalfKP 256x2-32-32` gives both: the inputs, 256
values for each of the two views, then two layers of 32.

What an input can mean:

| Inputs | One input stands for | Number of inputs |
|---|---|---|
| **K-P** | a piece on its square, or a king on its square | 1,710 |
| **HalfKP** | a piece on its square, *and* where my king is | 125,388 |
| **HalfKP_vm** | the same, but the board is mirrored so that my king is always on the same half | 69,660 |
| **HalfKPE9** | HalfKP, and how often each side attacks that square (0, 1, or 2 and more) | 1,128,492 |
| **HalfKA_hm** | HalfKP_vm, but the kings count as pieces too | 73,305 |

"Half" means that each view looks at one king only, its own. Knowing where the
king is helps a lot, because the value of a piece depends on it: a gold next to
the king protects it, the same gold far away does not. The price is a file many
times larger. Mirroring wins back almost half of it.

The types that YaneuraOu 9.40 offers, by size:

| Type | Size | `YANEURAOU_EDITION` | We can train it |
|---|---|---|---|
| **K-P 256x2-32-32** | 0.9 MB | `YANEURAOU_ENGINE_NNUE_KP256` | **yes, our choice for phones** |
| HalfKP_vm 256x2-32-32 | 36 MB | `YANEURAOU_ENGINE_NNUE_HALFKP_VM_256X2_32_32` | no |
| **HalfKP 256x2-32-32** | 64 MB | `YANEURAOU_ENGINE_NNUE` | **yes**; the standard type, used by Suisho5 |
| HalfKP 512x2-16-32 | 128 MB | `YANEURAOU_ENGINE_NNUE_HALFKP_512X2_16_32` | no |
| HalfKP 1024x2-8-32 and 1024x2-8-64 | 257 MB | `YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_32` (`_64`) | no |
| SFNN 1536 (HalfKA_hm) | about 225 MB | `YANEURAOU_ENGINE_SFNN1536` | no |
| HalfKPE9 256x2-32-32 | 578 MB | `YANEURAOU_ENGINE_NNUE_HALFKPE9` | no |

Except for K-P and HalfKP 256, the sizes are calculated: inputs x width x 2
bytes. Real files can be smaller if they are compressed.

SFNN follows newer Stockfish networks. It holds nine sets of the small layers
and chooses one of them by where the two kings are.

A larger network judges better but takes longer for each position. On a phone,
the download size counts too. `dojo_engine` reads K-P and HalfKP 256.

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

An RTX 3060 trains K-P at 1.1 to 1.5 million positions per second and HalfKP at
about 0.7 million, so a billion positions take 11 to 25 minutes.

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

### The trained network

`nnue_kp256.nnue` at the root of this repository is the `best/nn.bin` of
`configs/nnue/kp256.yaml`, trained on 2026-12-31 in 46 minutes:

| Network | Positions | Validation loss | Score loss |
|---|---|---|---|
| First run | 1 billion, each seen twice | 0.02487 | 0.01921 |
| **`nnue_kp256.nnue`** | 4 billion, each seen once | **0.02422** | **0.01858** |
| Suisho5's own (HalfKP, 64 MB) | | 0.0221 | 0.0165 |

It also plays better: with the same engine and 60 ms per move, it scored **58.3%
against the first network** in 366 games, about 58 Elo points stronger (95%
interval: +23 to +95).

Only the network is in the repository. The snapshots and `last.pt` stay in
`$SHOGIDOJO_DATA_DIR`. If you replace the file, update the scores in
`tests/nnue/test_shipped_network.py` and `dojo_engine/tests/nnue.rs`: these
tests notice a damaged file, and any difference between Python and Rust.

### K-P or HalfKP?

We also trained the larger type, with `configs/nnue/halfkp256.yaml` and the same
4 billion positions. **HalfKP plays clearly better.** Both finished files,
measured with `scripts/nnue/evaluate_network.py`:

| Network | File size | Validation loss | Score loss |
|---|---|---|---|
| K-P (`nnue_kp256.nnue`) | 0.9 MB | 0.02435 | 0.01870 |
| **HalfKP** | 64 MB | **0.02316** | **0.01757** |

(The losses of K-P differ a little from the table above, which shows the values
during training: the file holds rounded numbers.)

HalfKP against K-P in matches, with the same engine and equal time for both, on
one core of a PC (2026-12-31):

| Search profile | Per move | Games | Score of HalfKP | Elo (95% interval) |
|---|---|---|---|---|
| `simple` | 60 ms | 304 | 61.2% | +79 (+37 to +123) |
| `simple` | 500 ms | 88 | 65.9% | +115 (+43 to +197) |
| `yaneuraou` | 500 ms | 130 | 61.9% | +84 (+27 to +147) |

- **More time does not shrink the advantage,** and a better search does not
  replace the better network.
- **On a phone it may be smaller.** HalfKP loses more speed there: with the
  profile `simple` on one core of a Nokia G50, it searched 350,000 positions per
  second, and K-P about 405,000.
- **The price is the size:** 64 MB more to download for an app. That is why only
  K-P is in the repository.

## 5. Playing with the network

**In `dojo_engine`:** set its option `EvalFile` to `nnue_kp256.nnue`, or to the
`nn.bin` of your own training. Its
[README](../../dojo_engine/README.md) shows how to use it in a Shogi app and in
matches.

**In YaneuraOu:** it needs a build that matches the network's shape:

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
| Training speed | about 2,900 positions/s | about 1.5 million positions/s |
| Time for a full run | 71 hours (4 x 185 million positions) | 46 minutes (4 billion positions) |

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

Training is "only" about 500 times faster, not 20,000 times. With so
little to calculate, reading and preparing the positions takes a large part of
the time.

Somebody else also did the slow part for us: Suisho5 had to search all 8 billion
positions to score them.

### Size of the network and the engine

NNUE is more lightweight in both:

| | Bonanza v3 | NNUE (K-P) |
|---|---|---|
| Network file | 20.2 MB (half precision) | 0.9 MB, about 22 times smaller |
| Software needed | a library that runs neural networks, and the tree search | `dojo_engine`, without any other library |
| Program on an ARM phone | depends on that library | 0.8 MB |

Engine and network together need less than 2 MB. But keep in mind:

- **Memory while playing.** `dojo_engine` remembers the positions it has
  searched. This table takes 64 MB by default (`USI_Hash`), far more than the
  network. It can be smaller, at the cost of some strength.
- **Not every NNUE is small.** See the types in section 3.
- **Lightweight does not mean less battery.** The engine keeps its CPU core busy
  for the whole thinking time. It just plays better in the same time.

The work is also in a different place. In Bonanza, almost all the time goes into
the large network, and the tree search is simple. In an NNUE engine, the network
is tiny and the search is the clever part. That is why we test so many search
techniques ([Search_Techniques.md](Search_Techniques.md)).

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
