# Which search techniques should dojo_engine try next?

The first techniques in `dojo_engine` were picked from general knowledge. This
document replaces that by evidence: what other engines measured, what is
special about Shogi, and what our own engine needs. It ends with an ordered
list. Whatever we choose, the rule stays the same: **a technique is kept only if
it wins a match against the version without it.**

Written on 2026-12-30.

## Words used here

- **Elo**: a difference in strength. +20 Elo means a score of about 53%, +100
  about 64%, +200 about 76%.
- **Pruning**: not searching a move at all. **Reduction**: searching it less
  deeply. **Extension**: searching it more deeply.
- **Quiet move**: neither a capture nor a pawn promotion.
- **Quiescence search**: the capture-only search at the end of each line.

## Source 1: Stockfish (chess)

Older versions of Stockfish note beside each step what it was worth, found by
removing it and playing thousands of games. The values are from the comments in
`src/search.cpp` of [Stockfish 11](https://github.com/official-stockfish/Stockfish/blob/sf_11/src/search.cpp)
(2020) and [Stockfish 15](https://github.com/official-stockfish/Stockfish/blob/sf_15/src/search.cpp) (2022).

| Technique | SF 11 | SF 15 | dojo_engine |
|---|---|---|---|
| Late move reductions (LMR) | ~200 | ~98 | has it |
| Pruning at shallow depth, all kinds together | ~200 | ~98 | part of it (#4) |
| – of this: captures and moves that lose material (SEE) | ~45 | ~12 | only for captures in the quiescence search; more lost its match |
| – of this: moves with a bad history | ~20 | ~2 | tried, not proven |
| Singular extensions | ~70 | ~58 | has it |
| Reverse futility pruning ("child node") | ~50 | ~25 | has it |
| Null move pruning | ~40 | ~22 | has it |
| Adjusting LMR by history | ~30 | ~30 | has it |
| ProbCut | ~10 | ~4 | missing |
| Check extensions | ~2 | ~1 | had it for *every* check; removed |
| Less depth without a table move (#8) | ~1 | ~3 | tried, left out |
| Razoring | ~1 | – | missing |

How to read these numbers:

- They are for a complete, finely tuned engine. In a young engine like ours the
  same technique can be worth much more or less.
- They overlap: if one technique is missing, another does part of its work. So
  they must not be added up.
- Chess is not Shogi.

They are still a good guide to the *order of size*. Stockfish also measured that
[1% more speed is worth about 2 Elo](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
in fast games, so plain speed counts too.

## Source 2: YaneuraOu (Shogi)

We read the comments in the search of
[YaneuraOu](https://github.com/yaneurao/YaneuraOu) v9.40 (`yaneuraou-search.cpp`)
for ideas; Source 5 compares the code itself. It follows Stockfish, and its comments explain where Shogi is different:

- **Mate in one at the start of the quiescence search**: measured at **+37 Elo**
  at 1 second and +35 at 6 seconds per move (2016). Chess engines do not need
  this. In Shogi, dropped pieces make sudden mates common.
- **Extending every check is dangerous.** With pieces in hand, a player can give
  check many times in a row, and the search explodes. Our engine extended every
  check until a match confirmed this advice.
- **Singular extensions need a larger margin** than in chess. In most Shogi
  positions one move is much better than the rest, so with the chess value
  nearly every move would be extended. Its advice: set it so that about 10% of
  moves count as singular.
- **Moves that lose material may still lead to mate**, so prune them with care.
- **Ignoring captures that cannot help enough** (our failed #7) makes exceptions
  for checks and for taking back a piece. It can change the strength by about 30
  Elo if done badly. Ours made no such exceptions, which may be why it lost 74.
- **The check of a null move by a second search is not needed**: positions where
  passing would be best are much rarer than in chess.

## Source 3: our own engine

50 openings, 300,000 positions each, on a PC that was busy with matches:

| | #1–3, 8, 9 | and #4–6 |
|---|---|---|
| Average depth | 9.9 | 12.5 |
| Positions in the quiescence search | 58% | 45% |
| Cutoffs by the first move tried | 92% | 90% |
| Positions per second | 1.43 million | 0.97 million |

- **Move ordering is already good**: about 90% of cutoffs come from the first
  move. Better ordering alone will not bring much. History is still promising
  for *deciding how much to reduce*.
- **About half of all work is the quiescence search**, so improving or
  shortening it pays.
- **The new techniques lower the speed** by a third: more of the remaining work
  is in expensive positions with many legal moves. Generating moves in stages
  (captures first, the rest only if needed) could win some of this back.

The matches at 60 ms per move agree quite well with Stockfish's order of size:

| Technique | Our result | Remark |
|---|---|---|
| Reverse futility pruning (#3) | +124 (+51 to +208) | |
| Late move reductions (#2) | +93 (+35 to +157) | |
| Null move pruning (#1) | +46 (+9 to +83) | |
| #4, #5 and #6 together | +94 (+37 to +157) | only +17 to +26 each on their own |
| Skipping captures that lose material (#9) | +33 (+7 to +60) | +77 with the faulty #7 |
| Less depth without a table move (#8) | +10 (-11 to +32) | small, as in Stockfish; +57 with the faulty #7; +8 (-15 to +32) with #4–6 |

The last three rows teach something: a technique's value depends on the others
around it. A surprising single result deserves a second look.

## Source 4: our games against ぴよ将棋 Lv40

On 2026-12-31 `dojo_engine` played 20 games against the app ぴよ将棋 at its highest
level (R2610 on our test phone), with as many positions as one core of a Nokia
G50 searches in 10 seconds (4 million):

| Network | Won | Lost |
|---|---|---|
| First K-P (1 billion positions, twice) | 4 | 6 |
| `nnue_kp256.nnue` (4 billion) | 3 | 7 |

YaneuraOu with Suisho5's network then judged 18 of these games:

- **We lose ground between moves 31 and 90.** In the opening and after move 120
  both sides play equally well.
- **20 moves were serious mistakes** (at least 10% less winning chance). With
  Suisho5's network, our engine avoids 8 of them, with HalfKP 5, with five times
  more search only 2. These positions were chosen *because* our engine went wrong
  there, so this says little about the value of more search in general.
- **No single technique is to blame.** We switched off each kind of pruning and
  reduction, one at a time. None of the changes lowered the average loss in these
  20 positions.

The search as a whole is the weak part. With the *same* network (Suisho5's) and
50,000 positions per move for YaneuraOu:

| Positions for `dojo_engine` | Games | Our score |
|---|---|---|
| as many | 44 | 2% |
| 4 times as many | 40 | 19% |

So YaneuraOu gets far more out of every position it searches: even four times as
many do not make up for it. Part of this gap may be smaller at 4 million
positions. It still shows where the most strength is to be gained: in what we do
not have yet, and in better numbers for what we have (#9), more than in removing
something.

### The same opponent with the profile `yaneuraou`

Later that day, after reading YaneuraOu's code (next section), the new search played
ten more games against Lv40. **It won all ten, each by checkmate.**

| Search | Positions per move | Won | Lost |
|---|---|---|---|
| `simple` (called `dojo` then), one core for 10 seconds | 4 million | 3 | 7 |
| **`yaneuraou`, two cores for 14.5 seconds** | 9.1 million | **10** | **0** |

Both rows use the same network, `nnue_kp256.nnue`. The second search also had more
positions, so the search alone does not explain the whole difference. But in a direct
match with equal time, `yaneuraou` scored 98% against `simple`.

- **Equal thinking time:** by its own clock, Lv40 used 14.6 seconds per move on average
  (534 moves), and 14.5 seconds are what a Nokia G50 needs for our 9.1
  million positions.
- **The app ran on the phone, and our engine on a PC,** limited to that number of
  positions. One more game, with the engine on the phone itself, was won as well.
- **How sure is this?** With ten wins in ten games, the true score is very likely
  above 74% (95% confidence). It says nothing about stronger opponents.

## Source 5: YaneuraOu's code, compared with ours

On 2026-12-31 we read YaneuraOu's search (v9.40) line by line and compared it with
our own. It was called `dojo` then; since 2027-01-01 it is the profile `simple`:

| | YaneuraOu | Our profile `simple` |
|---|---|---|
| Which moves are shortened | all but the first, also captures and checks | quiet moves without check, from the 4th on |
| By how much | steps of 1/1024 move, about 10 signals | whole moves, 4 signals |
| Expectation | knows where a good reply will probably end the search, and shortens by 3.5 moves more there | none |
| Null move | 7 + a third of the depth less | 4 + a quarter less |
| Move order | 8 memories | 1 memory and 2 killer moves |
| Skipping quiet moves | judged by the *shortened* depth | by the full depth |
| Corrects the network | learns during the search where it is wrong | no |
| Window at the root | ±5 and more | ±40 |
| Captures at the end of a line | two per position, with exceptions | all that lose nothing |
| Same board, fewer pieces in hand | nearly lost | not noticed |

**Which of these matter?** We built YaneuraOu so that single techniques can be
switched off, and let it play against its complete self (100,000 positions per
move, `nnue_kp256.nnue`). We stopped these matches early, so the numbers are rough:

| Switched off | Games | Score | Elo |
|---|---|---|---|
| Late move reductions | 40 | 14% | -319 (-540 to -208) |
| Singular extensions | 42 | 24% | -202 (-389 to -85) |
| Reverse futility pruning | 40 | 28% | -168 (-280 to -82) |
| Late move pruning (by the number of moves) | 40 | 28% | -168 (-307 to -67) |
| Null move | 80 | 44% | -44 (-121 to +30) |
| Mate in one, main search | 80 | 48% | -17 (-101 to +64) |
| ProbCut | 40 | 53% | +17 (-89 to +127) |

Our profile has the first five as well, in simpler forms. So what is missing is
less a single technique than the way they work together: YaneuraOu can shorten
boldly because its move order is good and it looks again when a shortened move
turns out well. Tested one by one, some parts looked useless in our engine, for
example shortening captures.

Therefore we took over all of it at once, as the second search profile
`yaneuraou` (see `dojo_engine/README.md`). With 1 million positions it looks 20
moves deep in our test position, YaneuraOu 21, and our own profile 14.

**Mate in one is left out of `yaneuraou` too.** YaneuraOu asks for it before it
searches a new position. We built such a check for mates from a square next to
the king or by a knight. It was correct, but cost about 10% of the speed. With
0.2 seconds per move, it scored 51.7% in 1,000 games against the version without
it, +12 (-9 to +34): no proven gain. It may still help with longer times or if it
becomes cheaper.

## Progress on the list

2026-12-30:

- **1, fewer check extensions**: extending no check at all won, +33 (+7 to +59),
  and is in the engine.
- **2, prune moves that lose material**: lost, -113 (-192 to -44). Our limits
  (60 points per remaining move for quiet moves, 100 for captures) were guesses.
  YaneuraOu's warning fits: in Shogi, a sacrifice often leads to mate.
- **3, mate in one**: lost, -61 (-116 to -9), although it cost only about 7% of
  the speed. YaneuraOu measured its gain at 1 second per move or more; we played
  at 0.06 seconds. Worth another try with longer thinking times.
- **4, #7 with exceptions**: lost again, -45 (-95 to +3).
- **5, history decides the reduction**: undecided at first, +25 (+1 to +49)
  after 800 games. A new, longer match then won, +41 (+14 to +69), so it is in
  the engine. Adding continuation history to it gave -7 (-36 to +22) and +14
  (-9 to +37) in two settings, against the version without either: no proven
  gain, so it is not.
- **6, singular extensions**: won with a margin of 4 points per depth and
  multi-cut, +76 (+28 to +128); it is in the engine. The match was short, so the
  real gain is probably smaller. With 8 points and without multi-cut it was
  undecided, +23 (-1 to +46). In three test positions, about 40% of the tested
  moves counted as singular, more than YaneuraOu advises. But both other margins
  were no better against this one: 2 points gave -27 (-67 to +12) and 8 points,
  with multi-cut, -2 (-27 to +23). So 4 stays.
- **Not on the list: is the position improving?** The engine compares its
  evaluation with the one at its last turn. If it did not get better, late moves
  are searched 1 less deeply; if it did, reverse futility pruning needs one pawn
  less. This won, +120 (+54 to +196), and is in the engine. The match was short,
  so the real gain is probably smaller.
- **7, moves in stages**: +16 (-4 to +35) after 1,200 games, not proven. It
  tries the move from the table before generating the others. It seemed about
  11% faster, but the PC was busy, so measure that again.
- **8, checks in the quiescence search**: won alone, +60 (+18 to +104), but on
  top of "improving" it brought nothing, -23 (-60 to +14). Left out. Another
  example that techniques overlap.
- **Moves with a bad history**, skipped at shallow depth: +10 (-12 to +32) after
  796 games, not proven.

## The list

Ordered by expected gain, and by how sure we are of it, against the work. The
results are under "Progress on the list".

| | Technique | Why | Work | State |
|---|---|---|---|---|
| 1 | **Extend fewer checks** (or none) | Shogi-specific warning; almost worthless in chess | tiny | in the engine: none |
| 2 | **Prune moves that lose material** at shallow depth | ~45 in SF 11; the calculation (`exchange_gains`) exists | small | lost |
| 3 | **Mate in one** in the quiescence search | +37, measured in Shogi | medium | lost; try again with longer times |
| 4 | **#7 again**, with exceptions for checks and taking back | about half of our work is in this search | small | lost |
| 5 | **History decides the reduction**, then *continuation history* (which reply works after which move) | ~30 and ~20 | medium | first part in the engine; second not proven |
| 6 | **Singular extensions** with a margin set for Shogi | ~60–70, but hard to set right | medium | in the engine |
| 7 | **Generate moves in stages** | speed: 1% is worth about 2 Elo | medium | not proven; measure the speed again |
| 8 | **Checks in the quiescence search**, first step only | king attacks decide games; YaneuraOu describes it as an option | medium | won alone, but adds nothing now |
| 9 | **Tune the numbers** in all of these by automatic matches | ours are guesses | computer time | in progress: one of the first 20 changes was better |

Not worth trying soon: razoring, ProbCut, a second search after a null move.

**Several CPU cores** are a separate step of the plan. The G50 has eight.

## How to test

- Compare at equal *time* with `dojo_match`, never only at equal depth.
- One change at a time. If a technique drops out, test again whatever was tested
  on top of it.
- For small gains, add several that look slightly positive and test them
  together, as with #4–6.
- 60 ms on a PC is about as many positions as 0.2 to 0.3 seconds on the G50. Some
  techniques only pay at greater depth, so confirm the final version with
  longer thinking times too.
