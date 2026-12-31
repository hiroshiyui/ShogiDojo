# How much memory does the engine use, and why?

This page explains the memory of `dojo_engine` while it plays: what is stored, how
the sizes come about, and when the memory is taken and given back. You need no
knowledge of the code. It is about playing only, not about training networks.

**The short answer:** with the profile `yaneuraou`, two threads and our K-P network,
the engine uses about **254 MB**. The network is only 1 MB of that. Nearly
everything else is what the engine *remembers* while it thinks.

(1 MB means 1,000,000 bytes here. Settings such as "64 MB for the table" count in
steps of 1,048,576 bytes, so that table takes 67 MB.)

## 1. What is stored

```text
┌──────────────── shared by all threads ─────────────────┐
│  network            1 MB   how good is a position?     │
│  table             67 MB   positions already searched  │
└────────────────────────────────────────────────────────┘
┌──── thread 1 ─────┐  ┌──── thread 2 ─────┐
│  memories   91 MB │  │  memories   91 MB │   which moves were good?
└───────────────────┘  └───────────────────┘
   the program and small working memory: about 4 MB
```

| Part | How many | Size | Setting |
|---|---|---|---|
| **Network** | 1 | 0.9 MB (K-P) or 64 MB (HalfKP) | `EvalFile` |
| **Table of known positions** | 1 | as chosen | `USI_Hash`, or `Table::new` |
| **Memories of the search** | 1 for each thread | 91 MB | `Threads`; only the profile `yaneuraou` |
| **Program and working memory** | 1 | about 4 MB | |

So the total is:

```text
memory ≈ network + table + threads × 91 MB + 4 MB
254 MB ≈  1 MB   + 67 MB +    2    × 91 MB + 4 MB
```

The profile `simple` has no such memories: about 72 MB in total.

## 2. The table of known positions

Different orders of the same moves lead to the same position. The engine keeps the
results of positions that it has already searched, so it need not search them again.

One entry takes 16 bytes: 8 to recognize the position, and 8 for the result (best
move, score, depth and so on). A table of 64 MB has room for

```text
64 × 1,048,576 bytes ÷ 16 bytes = 4,194,304 positions
```

When it is full, new results replace old and shallow ones. So a smaller table never
stops the engine, but it forgets sooner.

## 3. The memories of the search

The engine looks at the most promising moves first, because a good first move saves
most of the work. To guess which moves are promising, it keeps notes on how moves
did before. This is a large part of what makes YaneuraOu's search strong.

Each note is one number of 2 bytes. There are many of them, because there is one for
every *combination* of things. The most important unit is a **piece on a square**:

```text
2 players × 14 kinds of pieces × 81 squares = 2,268
```

| Memory | One number for each… | Calculation | Size |
|---|---|---|---|
| `follow` | move, after each earlier move | (4 × 2,268 + 1) × 2,268 × 2 bytes | **41.2 MB** |
| `pawns` | move, with each pawn structure | 8,192 × 2,268 × 2 bytes | **37.2 MB** |
| `follow_corrections` | mistake of the network, by the last two moves | 2,269 × 2,268 × 2 bytes | 10.3 MB |
| `corrections` | mistake of the network, by the pieces on the board | 4 × 2 × 65,536 × 2 bytes | 1.0 MB |
| `near_root` | move, among the first moves of the search | 5 × 65,536 × 2 bytes | 0.7 MB |
| `quiet` | move of each player | 2 × 65,536 × 2 bytes | 0.3 MB |
| `captures` | capture, by the captured piece | 2,268 × 14 × 2 bytes | 0.1 MB |
| **Total** | | | **90.6 MB** |

- The "4 ×" in `follow`: there are separate notes for whether the earlier move
  captured something, and whether the player was in check.
- There are far more than 8,192 pawn structures. Several share one row, which makes
  the notes a little less exact.

**Why does each thread have its own?** The threads work at the same time. With their
own notes they never disturb each other. The price is another 91 MB per thread.

These sizes are in `dojo_engine/src/search/yaneuraou/memory.rs`. A test there fails
if the total changes, as a reminder to update this page.

## 4. When memory is taken and given back

Measured with the program `dojo_usi`, profile `yaneuraou`, two threads and a table of
64 MB (2026-12-31):

| Moment | Nokia G50 | PC | What happened |
|---|---|---|---|
| Program started | 3 MB | 3 MB | |
| Network and table loaded | 4 MB | 4 MB | The table is reserved, but still empty. |
| **Thinking** | **253 MB** | **254 MB** | The table fills up, and each thread has created its memories. |
| Waiting for the opponent | 254 MB | 254 MB | Everything is kept for the next move. |
| New game (`usinewgame`) | 75 MB | 74 MB | The memories are deleted, and the table is emptied. |

- **Why only 4 MB after loading?** The operating system hands out memory only when a
  program first writes to it. An empty table costs almost nothing; within seconds of
  thinking it is all in use. So measure *while the engine thinks*.
- **It does not keep growing.** All large parts have a fixed size, so a long game
  needs no more than a short one.
- **It stays in use between moves.** An app that goes to the background can give it
  back: `table.clear()` deletes the memories, and dropping the `Table` frees the table
  too. The engine then only has to learn again.

## 5. How we measured it

Linux and Android show the memory of every program. `VmRSS` is what it really
occupies at the moment:

```bash
grep VmRSS /proc/$(pidof dojo_usi)/status            # on a PC
adb shell 'grep VmRSS /proc/$(pidof dojo_usi)/status'  # on a phone
```

The number is in units of 1,024 bytes: `247784 kB` are 247,784 × 1,024 bytes =
253.7 MB. On a Nokia G50 the engine used 162.8 MB with one thread and 253.7 MB with
two. The second thread added 90.9 MB, and the calculation above says 90.6 MB.

## 6. Using less

| Change | Saves | Price |
|---|---|---|
| Table of 16 instead of 64 MB | 50 MB | forgets sooner; effect on strength not measured |
| One thread instead of two | 91 MB | half the speed |
| Profile `simple` | 181 MB | much weaker: it lost 97.6% to 2.4% |
| Let the threads share their memories | 38 to 91 MB | needs changes in the engine; the threads could slow each other down; not tried |

YaneuraOu shares the memory for pawn structures and `corrections` between its
threads. But it makes them larger with every thread, so this does not save memory:
it lets the threads learn from each other.
