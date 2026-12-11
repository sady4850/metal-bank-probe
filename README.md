# metal-bank-probe

A small Metal microbenchmark that measures **threadgroup-memory bank conflicts** on Apple GPUs. It times a
simdgroup access pattern against a conflict-free one, and prints what a banked-memory model predicts next to the
measurement.

Apple does not document the threadgroup memory's banking (bank count, bank width, wide accesses), and independent
Apple GPU microbenchmarks list it as unknown. Kernel authors pad strides "against bank conflicts" on the
assumption that the hardware works like NVIDIA's shared memory. This tool checks that assumption.

## Result: Apple M1 Pro (Apple7, 16-core GPU) has 32 banks of 4 bytes

On an M1 Pro (16-core GPU, macOS 27.2.1, AC power), threadgroup memory behaves exactly like **32 banks × 4 bytes,
with a 128-byte period**. This holds for loads and stores, and for 4-, 8- and 16-byte accesses:

- Every pattern the model predicts conflict-free measures **1.00**.
- Every pattern it predicts conflicted measures the predicted pass count, slightly compressed at high degrees
  (loop overhead): 2-way 1.8–1.9×, 8-way 6–8.5×, 32-way 24–27×.

Time relative to lane `l` at `l·width`. The model column is the passes the 32×4 B model needs over the fewest
possible (`results/m1-pro-16c-sweep.txt`):

| access | stride (in widths) | 1 | 2 | 4 | 8 | 16 | 32 | 33 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| load 4 B | measured | 1.00 | 1.80 | 3.25 | 6.17 | 12.1 | 26.9 | **1.00** | 26.9 |
| | model | 1 | 2 | 4 | 8 | 16 | 32 | 1 | 32 |
| store 4 B | measured | 1.00 | 1.85 | 2.55 | 5.98 | 12.5 | 24.6 | **1.00** | 25.5 |
| load 8 B | measured | 1.00 | 1.78 | 3.38 | 6.65 | 14.2 | 16.0 | 1.00 | |
| | model | 1 | 2 | 4 | 8 | 16 | 16 | 1 | |
| load 16 B | measured | 1.01 | 1.92 | 3.71 | 8.50 | 7.38 | | | |
| | model | 1 | 2 | 4 | 8 | 8 | | | |
| store 16 B | measured | 1.00 | 1.94 | 3.88 | 8.15 | 7.67 | | | |

What this rules out:

- **64 banks:** stride 64 would cost half of stride 32. They are equal (26.9 vs 26.9).
- **16 banks of 8 bytes:** a 4-byte access at stride 3 would be 3-way conflicted. Every odd stride measures 1.00.
- **Wide accesses with a different rule:** 8- and 16-byte accesses follow the same 4-byte banks. A 16-byte access
  is four consecutive banks, so a 128-byte row holds 8 groups of 16 bytes. 32 lanes × 16 B need 4 passes at best.
  All lanes in one group cost 8× that.

Caveat on broadcast: loads of one address by all lanes are cheap, as the model predicts. Stores to one address are
cheaper than a conflict, but not as cheap as the model's broadcast: 16 B stores measure 0.74 against 0.25. The
model does not try to describe same-address stores.

### Common layouts (`./probe cases`)

`cases` runs a few textbook layouts as written naively and with the usual fix: padded row pitches, columns of
row-major tiles, an XOR swizzle and a two-byte transpose. Use them as templates for your own patterns.

## Method

- One kernel per operation (load, store) and width (4, 8, 16 B).
- Each thread of a 512 × 256-thread grid does `iters` iterations of 8 independent accesses at its lane's offset.
  The 8 accesses are 1 KiB apart (a multiple of any plausible bank period). Threadgroup memory is set per pattern (16 KiB, or 32 KiB for offsets past 8 KiB), the same for the pattern and its baseline.
- Load addresses add a runtime zero that depends on the previous iteration's values, so the compiler can neither
  hoist nor merge the accesses. Stores end in a barrier and a read-back.
- A pattern's time is the median GPU time (`GPUEndTime − GPUStartTime`) of 7 command buffers. It is divided by the
  time of the conflict-free pattern of the same operation and width, measured in the same run.
- The model (`modelRatio` in `probe.mm`) splits each lane's access into bank-width words. A bank serves one
  distinct word a pass, and lanes on the same word share it. It returns the maximum words a bank serves over the
  fewest passes the access could take. `--banks` and `--bank-bytes` set the model.

## Usage

```sh
make
./probe                      # stride sweeps, loads and stores, 4/8/16 B (~2 min)
./probe cases                # common layouts, naive and fixed
./probe pattern store 16 0,32,64,...   # your own pattern: 32 byte offsets, multiples of the width, below 25 KiB
./probe sweep --banks 16 --bank-bytes 8   # compare the measurements against another bank model
```

To check a kernel, write down which byte offset each of a simdgroup's 32 lanes touches in one access instruction.
Pass that list to `probe pattern`.

## Limits

- One device so far: M1 Pro, 16-core GPU. Other Apple7/8 parts (M1, M1 Max, M2) very likely match. Apple9+
  (M3 and later, dynamic caching) may not. Results from other machines are welcome in `results/`.
- Relative timings of one access pattern in isolation. In a real kernel, a conflict costs only as much as
  threadgroup traffic limits that kernel. Removing a conflict does not speed up a kernel that is bound by something
  else.

