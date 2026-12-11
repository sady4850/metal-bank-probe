# metal-bank-probe

A small Metal microbenchmark that measures **threadgroup-memory bank conflicts** on Apple GPUs. It times a simdgroup
access pattern against the contiguous one and prints what a banked-memory model predicts next to each measurement.

Apple does not document how threadgroup memory is banked (bank count, bank width, wide accesses), and independent
Apple GPU microbenchmarks list it as unknown. Kernel authors pad strides "against bank conflicts" on the
assumption that the hardware works like NVIDIA's shared memory. This tool checks that assumption.

## Result: Apple M1 Pro (Apple7, 16-core GPU)

On an M1 Pro (16-core GPU, macOS 27.2.1, AC power), threadgroup memory is **32 banks of 4 bytes with a 128-byte
period**. Raw data: `results/m1-pro-16c/`.

- **Loads of every width (2, 4, 8, 16 B) follow the model.** All 32 lanes of a load are served together:
  - Every pattern the model predicts conflict-free measures 1.00.
  - Conflicted patterns measure close to the predicted pass count, slightly below it at high degrees: 2-way
    1.8–1.95×, 8-way 6.4–7.5×, 32-way 22–24×.
  - Two lanes on one 4-byte word share it, so 2-byte loads at a 4-byte stride are free.
  - A load of a single address by all lanes is cheaper than a contiguous load (broadcast).
- **8- and 16-byte stores follow the same model**, with the same pass counts as loads.
- **4- and 2-byte stores use the same bank mapping, but a conflict costs about half the model's passes.** The
  patterns that are conflict-free for loads are conflict-free for stores too. A 32-way conflicted 4-byte store costs
  15× the contiguous store (loads: 24×), and a 2-way one costs nothing measurable. This fits narrow stores being
  issued 16 lanes at a time, so the contiguous store already takes two passes. It is not a full explanation:
  some half-simdgroup patterns fall between the two models (see *Open questions*).

### Stride sweeps (`results/m1-pro-16c/sweep.txt`)

Slowdown is the pattern's GPU time over the contiguous pattern's (lane `l` at `l·width`), as the median of 9 paired
rounds. The model gives the 32 × 4 B model's passes over the contiguous pattern's.

| access | stride (in widths) | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 33 |
|---|---|---|---|---|---|---|---|---|---|
| load 2 B | measured | 1.00 | 0.98 | 1.90 | 1.77 | 3.06 | 6.37 | 11.4 | **0.99** |
| | model | 1 | 1 | 2 | 2 | 4 | 8 | 16 | 1 |
| load 4 B | measured | 1.00 | 1.80 | 1.00 | 3.18 | 6.41 | 11.8 | 23.7 | **1.00** |
| | model | 1 | 2 | 1 | 4 | 8 | 16 | 32 | 1 |
| load 8 B | measured | 1.00 | 1.81 | 1.00 | 3.56 | 7.42 | 14.1 | 14.2 | **1.00** |
| | model | 1 | 2 | 1 | 4 | 8 | 16 | 16 | 1 |
| load 16 B | measured | 1.00 | 1.95 | 1.00 | 3.73 | 7.54 | 7.55 | 7.63 | **1.00** |
| | model | 1 | 2 | 1 | 4 | 8 | 8 | 8 | 1 |
| store 4 B | measured | 1.00 | 1.02 | 1.00 | 2.36 | 4.27 | 8.42 | 15.2 | **1.00** |
| store 8 B | measured | 1.00 | 1.86 | 1.00 | 3.49 | 7.35 | 14.8 | | 1.00 |
| store 16 B | measured | 1.00 | 1.94 | 1.00 | 3.83 | 6.84 | | | 1.00 |

Store rows stop where a pattern's per-simdgroup region leaves fewer than 8 simdgroups a threadgroup. Below that
the stores are bound by latency rather than by banks (see *Method*). The CSV records the simdgroup count of every row.

What the sweeps rule out:

- **64 banks:** stride 64 would cost twice stride 32. For 4-byte loads they are equal (23.8 vs 23.7).
- **16 banks of 8 bytes:** a 4-byte load at stride 3 would be 2-way conflicted. Every odd stride measures 1.00.
- **A different rule for wide accesses:** 8- and 16-byte accesses follow the same 4-byte banks. A 16-byte access
  takes four consecutive banks, so a 128-byte row holds 8 groups of 16 bytes. 32 lanes × 16 B need 4 passes at
  best, and all lanes in one group cost 8× that.

### Which lanes share a pass (`results/m1-pro-16c/phases.txt`)

With only lanes 0 and `k` active, putting lane `k` in lane 0's banks makes a load cost about 2× (4 B: 2.03–2.08,
8 B: 1.62, 16 B: 1.13–1.17) for every `k` from 1 to 31. All 32 lanes of a load share one pass. The test says
nothing about stores: a two-lane store never limits throughput, so it measures 1.00 whatever the banks.

### Common layouts (`results/m1-pro-16c/cases.txt`)

| layout | width | load | store | model |
|---|---|---|---|---|
| 2 rows × 16 lanes, every other `uint4`, row pitch 32 `uint4` (512 B) | 16 | 1.95 | 1.94 | 2 |
| same, **pitch 33** | 16 | **1.00** | **1.00** | 1 |
| same, pitch 34 | 16 | 1.95 | 1.94 | 2 |
| column of a row-major tile, pitch 16 words | 4 | 11.8 | 8.31 | 16 |
| pitch 17 words | 4 | **1.00** | **1.00** | 1 |
| pitch 20 words | 4 | 3.21 | 2.01 | 4 |
| pitch 32 words | 4 | 23.7 | 15.1 | 32 |
| pitch 32 words, column XOR-swizzled by the row | 4 | **1.00** | **1.00** | 1 |
| 2-byte transpose, rows 16 apart | 2 | 11.6 | 2.31 | 16 |
| same, 8-element chunks XOR-swizzled by `(row >> 4) & 7` | 2 | 1.58 | 1.12 | 2 |

## Method

- One kernel per operation (load, store) and width (2, 4, 8, 16 B). Every launch is 4096 simdgroups.
- Threadgroup memory is filled with run-time data first, sized per pattern: 16 KiB, or 32 KiB for large patterns.
  A pattern and its reference always run at the same size, so occupancy matches.
- **Loads:** 8 simdgroups a threadgroup.
  - Each lane does `iters` iterations of 8 independent loads, 1 KiB apart (a multiple of any plausible bank
    period).
  - Every component of every loaded value feeds a checksum, so a wide load cannot be narrowed. The address adds a
    run-time zero that depends on the previous iteration's values, so loads cannot be hoisted or merged.
- **Stores:** up to 8 simdgroups a threadgroup, each in its own region of the memory, so no two simdgroups write one
  address.
  - The region is a multiple of 128 B, so every region sees the same banks.
  - The 8 stores of an iteration reach the same addresses through 8 different run-time zeros, so the compiler
    cannot drop any of them. A checksum over the whole memory follows.
  - Large patterns leave room for fewer regions, and then fewer simdgroups. With 4 or fewer, stores are bound by
    latency, and conflicts show up compressed.
- **Timing:** each round times the reference (the contiguous pattern, unless stated) and the pattern, alternating
  which goes first. The slowdown is the median of the rounds' ratios. Stride sweeps run in shuffled order. Every
  operation and width first runs ½ s of warm-up.
- **The model** (`Model` in `probe.mm`) splits each lane's access into bank-width words.
  - A bank serves one distinct word a pass, and lanes on one word share it.
  - Its ratio is the most words any bank serves, over the same for the contiguous pattern.
  - Stores where two lanes touch one word are not modeled. Whether they merge is something to measure, not assume.
  - `--banks` and `--bank-bytes` set the model.

The slowdown is relative and includes everything else in the loop. It is not a direct count of hardware passes.
High conflict degrees measure a little below the model, for reasons the probe cannot separate.

## Usage

```sh
make
./probe                     # stride sweeps: loads and stores, 2/4/8/16 B (~10 min)
./probe cases               # common layouts, naive and fixed
./probe phases              # which lanes of a load share a pass
./probe pattern load 16 'l*128'                       # one pattern, as an expression in the lane l ...
./probe pattern store 4 0,132,264,...                 # ... or as 32 byte offsets
./probe pattern load 4 '(l%16)*4' --mask 0xffff       # only lanes 0-15 active
./probe sweep --banks 16 --bank-bytes 8               # compare against another bank model
./probe env                 # the device and the settings
./run.sh <machine-name>     # the full run with environment and CSV, into results/<machine-name>/
```

Options: `--iters N` (2000), `--reps N` paired rounds (9), `--simdgroups N` a threadgroup (8), `--mask HEX` active
lanes, `--banks B` and `--bank-bytes W` for the model, `--csv FILE` to append rows.

To check a kernel, write down which byte offset each of a simdgroup's 32 lanes touches in one access instruction.
Then pass it to `probe pattern`.

## Open questions and limits

- **Narrow stores.** 4- and 2-byte stores cost about half the model at high conflict degrees. Patterns in which
  each half-simdgroup is conflict-free on its own, but the halves collide, cost 1.0–1.4×. That sits between a
  32-lane and a 16-lane pass model. Something else, perhaps store combining, takes part.
- One device so far: M1 Pro, 16-core GPU. Other Apple7/8 parts (M1, M1 Max, M2) very likely match. Apple9 and later
  (M3 on, dynamic caching) may not. Results from other machines are welcome: `./run.sh <name>` and a pull request.
- These are timings of one access pattern in isolation. In a real kernel, a conflict costs only as much as
  threadgroup traffic limits that kernel. Removing a conflict does not speed up a kernel bound by something else,
  and the index arithmetic of a swizzle has its own cost.
