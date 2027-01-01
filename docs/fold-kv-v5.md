# Fold-KV v5 on MI50

Use `--kv fold` to request Fold. The memory planner can select a fallback at short context. Use `G9_FOLD_FORCE=1` in a controlled test to exercise Fold. Check the model log to confirm which path ran. Qwen4 uses its dense path below the native indexer threshold.

## Archive and decode

Each cold page has 64 rows. The encoder reverses RoPE on the rotary channels and applies H32 to eligible nonrotary channels. It alternates code assignment and least-squares fitting twice for K. The V fit accounts for the mean of the assigned codes in each 32-channel group. All readers apply the K gain to the scaled code only. The default is 1.0177.

Calibration uses the first complete cold page regardless of ingest batch size. The radar rotates each centered 16-row centroid to its midpoint and compares it with the post-RoPE query. A rotary pair participates when `15 * frequency < pi/2`. Refinement scores the full uncentered reconstructed key with each token’s own rotation. Both passes standardize scores separately for each query head. The selector ranks full floating-point scores and breaks exact ties by ascending page ID. Half the slots, rounded up, use the maximum standardized score across query heads. The rest cycle through the heads, skipping pages already chosen.

For M cold pages and G query heads per KV head, the default budget is `min(M, clamp(round(sqrt(M*G/4)), 24, 192))`. Refinement uses up to twice that budget, capped at 256 candidates. Unselected pages contribute lab-frame K and V means from decoded codes and rounded metadata. The key intercept compensates for both the rounded slope and the configured gain. Each wave partitions its work by powers of two in page age. The logit bias is the log of the number of represented tokens. This preserves token counts. It approximates the partition function for nonuniform logits.

## Prefill

`begin_prefill` copies sinks and the hot tail into batch scratch. Append current rows at `tile.prefix`. The tile reader uses absolute positions for causality and maps historical rows to either the packed archive or the compact FP16 slice. Call `ingest_prefill` with the same prefix after attention. Wait before reusing shared buffers. Before a single-token write, call `prepare_ring` to restore archived rows if the conversation was shortened. Scratch grows with the largest submitted batch plus the ring allowance. Rewind recovers previously quantized rows. A partial archived page can retain quantization error from its original page fit. Replay from an earlier complete page when the application requires a fresh prefix fit.

The generic kernel shares a 32-key tile among 64 queries. Cascade uses its own PF2 layout. NemoChonk retains native indexed positions and reads two 128-channel slices for a 256-channel key. Qwen4 retains its block cache. A per-layer HIP event protects QSA writes and reads. The next group's index scores can run during unpack because they use separate storage from the selected block IDs.

## Controls and compatibility

| Control | Default | Effect |
| --- | --- | --- |
| `G9_FOLD_KMIN`, `G9_FOLD_KMAX` | 24, 192 | Set lower and upper limits. An explicit smaller upper limit also lowers the minimum. |
| `G9_FOLD_S15_K` | automatic | Set a fixed candidate count. Zero disables refinement. |
| `G9_FOLD_RESIDUAL` | 1 | Zero omits residual bins for comparison. |
| `G9_FOLD_COLD_K_GAIN` | 1.0177 | Adjust K residual scaling. |
| `G9_FOLD_ASYNC_INGEST` | 1 | Zero keeps ingest and QSA transfers on the caller stream. |
| `G9_CASCADE_PF2` | 1 | Zero uses the general tiled Fold path for Cascade. |

V5 removes sparse prefill probes, unweighted summary rows, participation-ratio budgeting, HT sampling and the residual variance bonus. The corresponding `G9_FOLD_PF_*`, `G9_FOLD_PR_TAU`, `G9_FOLD_HT_TAIL` and `G9_FOLD_RES_VAR` controls no longer affect these paths. Historical results in `fold-kv.md` describe earlier kernels.

## Reproduce the checks

Run on a configured gfx906 build with one idle MI50.

```sh
cmake --build build --target g9-fold-kv-test g9-fold-v5-test g9-kld
build/bin/g9-fold-v5-test --long
G9_FOLD_V2=1 build/bin/g9-fold-v5-test
build/bin/g9-fold-kv-test 4096
build/bin/g9-fold-kv-test 32768
G9_FOLD_KMIN=192 build/bin/g9-fold-kv-test 32768
for percent in 10 30 50 70 90; do
    build/bin/g9-fold-kv-test 262144 "$percent"
done
build/bin/g9-kld MODEL.gguf BASE.kldbase --kv fold --prefill --chunks 1
```

The long synthetic case checks residual mass with uniform logits over 1,048,576 rows. The direct prefill tests compare against attention on the decoded archive, including gates, sink logits and relative bias. The percentile argument places an eight-row synthetic needle at that depth and checks the first query head against a dense FP16 reference. The KLD runner compares a model with a reference score file. Measure long-prompt retrieval and end-to-end throughput separately.

## Validation scope

On one 32 GiB MI50 with host HIP 7.1, the 262,144-row synthetic test passed at all five depths. The maximum relative L2 error was 0.00460 against a 0.15 threshold. This measures the output vector of one query head with a strong, repeated needle. It does not measure text recall.

NemoChonk UD-IQ2_XXS allocated 1,048,576 context rows, eight Fold archives and a 1,980,733,448-byte prompt workspace. A 5,117-token prompt completed with 1,024-token batches. A full million-token prompt and a multi-needle sweep remain separate tests.
