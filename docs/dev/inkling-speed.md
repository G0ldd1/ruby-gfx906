# Inkling 2 Mini: speed work, measured and closed (2026-12-11)

One MI50 32 GB, UD-Q4_K_XL, cool GPU. Figures marked *estimate* are not measured.

## Single-chat decode: ~98 tok/s, closed

- Profile (kmap): 10.1 ms a token. The run reads 4.19 GB a token, so the floor is 5.35 ms (187 tok/s), and decode runs at
  53 % of the memory limit.
- The loss is in 683 launches under 10 µs each (3.8 ms a token): the depth-mix, attention-residual, router, control and
  norm kernels, all dependent on each other.
- The earlier note that decode had 2x headroom is refuted: 2x would be faster than the memory floor.
- Every fusion tried for the small kernels was exact but slower in the kernel-lab micro-test, and none was kept:
  - depth-mix output folded into the next norm: 24-38 µs, against ~10 µs for the two separate kernels;
  - single-block attention-residual;
  - one-block router;
  - router + gate/up.
- *Estimate*: the single-stream ceiling without a new idea is ~115-130 tok/s.

## Several requests at once (`--slots N`)

`decode_batch` runs each column through the kernels single decode would run at that position. The result:
- Batch output is bit-identical to solo: KL 0, top-1 512/512, all 8 slots give the same text.
- Seeded sampling gives the same text alone and in a batch.

| Slots | Total tok/s (g9-inkbatch-test) |
|---|---|
| 1 | 98.3 |
| 2 | 143.9 |
| 4 | 176.7 |
| 8 | 213.0 |

- Server: 4 requests at once on `--slots 8` give 162.3 tok/s in total, against 91.0 for one alone.
- Images work with slots. On the CPU and the GPU encoder, the answers to 9 questions are the same at 4 slots as at 1,
  and 4 image requests at once give the same answers as each alone.
- `G9_INK_BQUAD=N` caps how many columns go through the fused quad launch (default 4, 0 is off). Above 4 columns the
  plain launches are faster.

## Prefill: ~1000 tok/s warm

- Through the server, warm: 2851 tokens in 2.84 s, and 8515 tokens in 9.15 s.
- A cold first call shows one ~1.1 s stall before the first MoE matmul. The server's warm-up already covers it.
- Most of the busy time is in the MoE matmuls (`k_mmq_items`), whose settings belong to the kernel sweep.

## DSpark drafter: not ported (closed)

Upstream llama.cpp runs Inkling with its DSpark block drafter. Acceptance measured there at depth 1:

| Workload | First draft accepted | Tokens a cycle | Ruby, tok/s (*estimate*) |
|---|---|---|---|
| chat    | 63 % | 1.63 | ~101 |
| code    | 69 % | 1.69 | ~105 |
| edit    | 77 % | 1.77 | ~110 |
| tool    | 95 % | 1.95 | ~121 |
| rewrite | 67 % | 1.67 | ~104 |
| zh      | 52 % | 1.52 | ~94 (slower) |

Plain decode is ~98 tok/s. The estimate uses two figures:
- the measured 13.9 ms of a 2-column verify step;
- ~2.2 ms a drafter cycle (*estimate*).

The drafter's own cost eats the gain. Each cycle reads ~969 MB: its 3 layers, the target's 492 MB LM head and a
206 MB fp32 Markov matrix. Depth 2 helps tool (~131) and edit (~115), but chat drops to ~94.

Upstream is ~33 tok/s plain and gains 1.0-1.6x from the drafter. In Ruby the gain would be about +3 % on chat and a
loss on zh, which does not pay for the port. It is worth revisiting only for a drafter with a much cheaper output head.
