# Decode graphs (`src/core/dgraph.h`)

A decode step is a few hundred to a thousand small kernels. Launched one by one from the host, each costs a host
launch plus a gap on the GPU. Captured once into a hipGraph and replayed every token, the host does one launch a
step. The driver then dispatches the kernels back to back.

`dgraph.h` does this for any engine:

- **`DGraphs`** captures one step per key and replays it. The key is (batch size, variant), and **every runtime-variable branch inside the captured lambda must be encoded in the key**: a branch the key does not know about replays the wrong kernel set, silently. NemoChonk packs several into one integer — `key(1, (limit << 2) | (int(sparse) << 1) | int(score))` for a single row, `key(2, (limit << 2) | (int(sparse1) << 1) | int(sparse0))` for a paired verify — so the two row counts cannot collide.
- **`DStep` / `DStepBuf`** is a small device struct that holds every per-token value the step reads.
- **`G9_GRAPH=0`** turns graphs off for every engine (A/B and debugging).

Inkling 2 Mini is the first user and the reference port (`src/models/inkling-2-mini/inkling.hip`, `launch_decode`). Muse Glimmer (`G9_GL_GRAPH`, on by default), Cascade-3 and NemoChonk use `DGraphs` as well.

## What it buys, measured on gfx906 (MI50, ROCm 7)

- **Launch cost.** A dependent kernel launched from a graph costs 1.4–1.7 µs, against 2.1–2.4 µs from a stream. A
  step's host gaps go away: Inkling decode measured 0.04 ms of gaps a token out of 10.6 ms. The microbench is
  `scratch/inkling/floor/floor.hip`.
- **What it does not buy.** A kernel's own latency chain (load → reduce → barrier → store) is unchanged.
  - A small dependent kernel still takes 4–8 µs.
  - Two dependent phases fused in one kernel with a spin barrier cost the same 1.5 µs a phase as two graph launches.
  - So once a step is a graph, fusing dependent kernels to save launches gains nothing.
- **What does gain inside a graph.** Putting independent work beside a long kernel, in the same launch (Inkling
  quadf: +2.2 %). Adding work to a short dependent kernel made it slower (Inkling rmsrt, rtgu: dropped).

## API

```cpp
#include "dgraph.h"
DGraphs  dg_;     // one per engine instance
DStepBuf step_;   // step_.alloc() once, at init

// each token:
step_.set(stream, slot, token, position);   // host values in (a tiny kernel, ordered on the stream)
dg_.launch(DGraphs::key(batch, variant), stream, [&] { /* launch the whole step on `stream` */ });
```

- **`launch`.** The first call for a key runs the lambda under stream capture (relaxed mode) and instantiates it.
  Later calls replay it. If the engine's own switch is off, call the lambda directly; `DGraphs::enabled()` reads
  `G9_GRAPH`.
- **`invalidate()`.** Drops every graph, so each key is captured again on its next use.
- **`captures()` / `replays()`.** Counters for tests and logs.
- **Slot fields.** `DStepSlot` (32 bytes) holds `{tok, pos, seq, kv, temp, top_p, top_k, rng}`. Slot `s` lives at
  `step_.dev()->s[s]`.
  - `step_.tok(s)` and `step_.pos(s)` give device pointers to kernels.
  - `set_n` writes up to 8 slots in one launch.

## Rules for a graph-safe step

1. **No per-token kernel arguments.** Position, sequence length, KV / SWA ring offset, slot ids, the token and
   sampling values come from the `DStep` (or from buffers the step itself writes). A value passed as an argument is
   frozen at capture: replays silently use the first token's value.
2. **No host sync, allocation or host-side branch on device results inside a step.** Read results back after the
   replay, with an event (Inkling `argmax_async`, `topk_to_host`).
3. **Host → device per-token data goes through `DStepBuf::set` / `set_n`, never `hipMemcpyAsync` from pageable
   memory.** ROCm did not order an 8-byte pageable copy before a replayed graph's first kernel. In Inkling it gave
   wrong tokens under sampling and a KLD of 0.026 instead of 0.0058, and greedy output hid it (fixed in a377662).
   Large rows (a host-embedded input) need pinned memory, or embedding on the device as Inkling's chain does.
4. **Structural choices are keys or invalidations.**
   - A kernel chosen from the position becomes a `variant` in the key. Inkling has three: unsplit attention, split
     attention, and `k_attn_dec` past 384 keys.
   - A batch size is the `batch` in the key.
   - A buffer realloc, context resize or model reload needs `invalidate()`.
   - The kernel grid must not depend on the position. Size it for the largest case and let blocks with nothing to do
     exit (Inkling `k_attn_dec`: the grid has the most splits a layer can use, and the device picks how many work).
5. **Counters and partial buffers reset themselves.** A last-block counter must be zeroed by the kernel that
   consumes it (Inkling `k_softcap_am`: `*cnt = 0`), because nothing runs between replays.
6. **A greedy chain may write the next step's input on the device.** Inkling's last kernel writes the argmax and
   position + 1 into slot 0, so the next replay needs nothing from the host. Keep `seq` in step with `pos`.

## Porting an engine

1. **Find the decode step.** List everything the step's kernels read that changes per token. Usual suspects:
   `n_past` as an argument, the KV write row, the SWA ring index, `seq_len` for attention, rope position, the
   token id for the embedding, sampling seeds.
2. **Move those values into the step struct.** Give each such kernel a `const int * dpos`-style device pointer,
   used when set: Inkling passes `dpos_` while recording and `nullptr` otherwise, so the plain path is unchanged.
   Prefer reading `step->s[slot].pos` over computing on the host.
3. **Make kernel choices that depend on position into variants,** or make one kernel cover the range with a
   device-side choice (rule 4).
4. **Replace the host's per-token copies** with `step_.set` and an embedding on the device, or with pinned memory
   for unavoidable rows.
5. **Wrap the step** in `dg_.launch(DGraphs::key(batch, variant), stream, step)`. With the engine's switch off, call
   `step()` directly.
6. **Check:**
   - Greedy text identical, `G9_GRAPH=0` vs `1`, on 3 prompts × 400 tokens (`scratch/inkling/ident2.sh` pattern).
   - Seeded sampling identical, which catches rule 3.
   - KLD unchanged.
   - One locked alternating A/B (`abspeed.sh` pattern, under `bench.lock`).
7. **Slots / batching.** Capture a key per batch size actually served. Slots that join or leave change the batch,
   hence the key. Per-slot positions live in `s[slot]`.

## Engines

| Engine | State |
|---|---|
| Inkling 2 Mini | on `dgraph` (inkling-max): one slot, 3 attention variants × chain / host-embedded input |
| Qwen4-35B-A3B | next. Its hc mixer is a dependent chain (~10 µs × 81 calls a token): a graph removes the launch gaps, not the chain (see above) |
| Qwen3.8-27B, Flash-Next, small models | follow this guide |
