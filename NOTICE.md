# NOTICE

This file attributes the third-party data that Shogi Dojo trains on and
that its shipped model artifacts were derived from. It is kept separate
from the technical documentation so that anyone redistributing the
checkpoints or exported networks can find the attributions in one place.

Shogi Dojo itself is licensed under the GNU General Public License v3.0 or
later (see `LICENSE`). Software dependencies carry their own licenses and
are declared in `pyproject.toml`. The one that shapes this project's license is `python-shogi` (GPL-3.0-only),
which the code imports at runtime.

## Code that follows other projects

### YaneuraOu (やねうら王)

The search profile `yaneuraou` of our engine
(`dojo_engine/src/search/yaneuraou/`) imitates the search of
[YaneuraOu](https://github.com/yaneurao/YaneuraOu) v9.40 by Motohiro Isozaki
(やねうらお) and its contributors. That search in turn follows
[Stockfish](https://github.com/official-stockfish/Stockfish) by the Stockfish
developers. Both are published under the GNU General Public License v3. We wrote
the code anew in Rust, but its structure, techniques and numbers come from
YaneuraOu, so treat this folder as a derived work.

The default profile `dojo` uses the same search with numbers of its own
(`dojo_engine/src/search/policy.rs`). These began as a copy of YaneuraOu's, so
treat it as a derived work too. The rest of `dojo_engine`, including the profile
`simple`, is our own, with one exception: the piece values used to sort moves and
to judge exchanges (`value` in `dojo_engine/src/search/ordering.rs`) are
YaneuraOu's.

## Data sources used for training

### Floodgate game records (shogi-server "wdoor" kifu archives)

The Bonanza-method networks (`bonanza.onnx`, `bonanza_v2.onnx`, and the
`checkpoints/bonanza_*.pt` files) were trained on game records played on
**Floodgate**, the 24/7 computer-Shogi server operated by the
shogi-server project at the University of Tokyo
(`wdoor.c.u-tokyo.ac.jp`). The records are published as yearly CSA
archives through the shogi-server GitHub releases:

- Project: <https://github.com/shogi-server/shogi-server>
- Release used: <https://github.com/shogi-server/shogi-server/releases/tag/2026-04-10>
  (`wdoor2011.7z` … `wdoor2026.7z`, 1,590,854 CSA files)
- Maintainer: Daigo Moriwaki and the shogi-server contributors
- shogi-server software license: GNU General Public License v2.0

The game records themselves are the output of engines (and some human
players) that connected to Floodgate, and the release page does not state
a separate license or terms of use for the archives. Treat them as
provided by the shogi-server project for research use, cite the project
and release when publishing results obtained from them, and check the
shogi-server repository and the Floodgate website for any updated terms
before redistributing the raw records.

These records are **not** committed to this repository. Download and
extraction instructions are in
[doc/bonanza/Bonanza_Reference.md §5](doc/bonanza/Bonanza_Reference.md#5-data-professional-game-records).

### Suisho5 depth-9 positions (NNUE training)

The NNUE pipeline (`train_nnue.py`) trains on
[nodchip/shogi_suisho5_depth9](https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9),
published by nodchip under the MIT License. The positions were scored by the
engine Suisho5 (水匠5) by Tayayan (たややん). The dataset is not committed to
this repository.

## Data sources referenced but not used

The documentation mentions further datasets as options for future work.
None of them were used to produce any artifact in this repository:

- Japan Shogi Association professional records, World Computer Shogi
  Championship (WCSC) game archives, Shogi24 and 81Dojo dumps — listed
  in `doc/bonanza/Bonanza_Reference.md` as possible sources of
  higher-quality kifu. Each has its own terms; check them before use.

## Citing

If you use the Floodgate-trained networks or results from this repository,
please credit the shogi-server project and the Floodgate server as the
source of the game records, in addition to Shogi Dojo.
