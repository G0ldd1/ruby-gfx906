# Models

[Muse Glimmer 1.5 30B](../docs/muse-glimmer.md) supports text, tools and still images. Its setup guide covers the projector, optional drafter and two-card tensor split.

[Agnes 3.1 Flash 42B-A4B](agnes-3.1-flash/README.md) runs on the Qwen4 kernels: text, pictures, tool calls and several chats on one 32 GB card.

[Nemotron-Labs-Dory2.0-4B](dory2/README.md) runs several chats on one card, with tool calls, an optional drafter and, with the Omni files, pictures.

## One chat, one card

- **[NemoChonk Nano 95B-A7B](nemochonk/README.md)** runs one chat on one 32 GB card, with its MTP head. Thanks to @akashskypatel for the engine in [#112](https://github.com/G0ldd1/ruby-gfx906/pull/112).
- **[Nemotron-Labs-Cascade-3 30B-A3B](nemotron-cascade3/README.md)** runs one chat on one 32 GB card. Thanks to @akashskypatel for the engine in [#111](https://github.com/G0ldd1/ruby-gfx906/pull/111).
- **[Gemma 4 26B-A4B](gemma4/README.md)** runs one chat on one 32 GB card, text and pictures, with its MTP head. Thanks to @MivraDev for the engine in [#144](https://github.com/G0ldd1/ruby-gfx906/pull/144).

## Experimental ports

- **[Flint 40B](flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

## Chat benchmarks

[Ruby 2.2.0 measurements](../bench/2.2.0.md) cover five models, including quality checks for Inkling.
The table below is Ruby against upstream llama.cpp at 150 W, with the version each row was measured on. The pages it links to have older measurements, with their dates.

<!-- speeds: models, from models/speeds.json by scripts/readme.py -->
| Model | Decode, Ruby vs llama.cpp | Ruby |
|---|--:|--:|
| [NemoChonk Nano 95B-A7B](nemochonk/README.md) (UD-IQ2_XXS) | 67.1 vs 55.1 tok/s (1.2×); 79.1 with MTP (1.4×) | 2.2.5 |
| [Agnes 3.1 Flash 42B-A4B](agnes-3.1-flash/README.md) (Q4_K_M) | 114 vs 50.5 tok/s (2.3×); 178 with MTP (3.5×) | 2.2.6 |
| [Flint 40B](flint/README.md) (UD-Q4_K_XL) | 132 tok/s (1.6×) | 2.2.2 |
| [Qwen4-35B-A3B](qwen4-35b-a3b/README.md) (UD-Q4_K_XL; 7 files in the README) | 139 vs 69.4 tok/s (2.0×); 257 with MTP (3.7×) | 2.2.2 |
| [Nemotron-Labs-Cascade-3 30B-A3B](nemotron-cascade3/README.md) (IQ4_NL) | 194 vs 111 tok/s (1.7×) | 2.2.6 |
| [Muse Glimmer 1.5 30B](../docs/muse-glimmer.md) (Q4_K_M) | 33.6 vs 24.6 tok/s (1.4×); 70.1 with DFlash-2 (2.8×) | 2.2.5 |
| [Qwen3.8-27B](qwen3.8-27b/README.md) (unsloth UD-IQ3_XXS; 4 files in the README) | 36.7 vs 18.9 tok/s (1.9×); 58.8 with MTP (3.1×) | 2.2.2 |
| [Gemma 4 26B-A4B](gemma4/README.md) (unsloth UD-Q4_K_XL) | 129 vs 80.8 tok/s (1.6×); 259 with MTP (3.2×) | 2.2.6 |
| [Inkling 2 Mini](inkling-2-mini/README.md) (unsloth UD-Q4_K_XL; 2 files in the README) | 92.4 vs 42.2 tok/s (2.2×) | 2.2.2 |
| [Qwen3.5-9B](qwen3.5/README.md) (IQ4_XS) | 104 vs 85.8 tok/s (1.2×); 141 with MTP (1.6×) | 2.2.2 |
| [Qwen3.5-4B](qwen3.5/README.md) (IQ4_XS) | 164 vs 115 tok/s (1.4×); 210 with MTP (1.8×) | 2.2.2 |
<!-- speeds: end of models -->

[`kld.sh`](kld.sh) is the quality gate for any file; each folder's `bench.sh` runs its speed comparison. The
benchmark results are in [bench/](../bench/README.md). Model files are not in this repository: each folder links to where
its file is published.

## Quality

Mean KL divergence of Ruby's next-token distribution against llama.cpp's on the same file, with how often both pick
the same top token. 0 is identical. The gate is a KLD of at most 0.01 and the same top token at least 95 % of the
time; every file below passes, apart from two models with more noise of their own. Qwen4-35B-A3B's own quantisation noise is
larger (llama.cpp differs from itself by 0.018), so its gate is relative to that noise; see [its page](qwen4-35b-a3b).
Gemma 4's is larger still: llama.cpp differs from itself by 0.354 when only the batch size changes. See [its page](gemma4/README.md#quality).
Decode feeds one token at a time, prefill a whole prompt at once.

| Model | File | Decode KLD (same top) | Prefill KLD (same top) | 128K decode KLD (same top) | 128K prefill KLD (same top) |
|---|---|--:|--:|--:|--:|
| NemoChonk Nano 95B-A7B | [unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 0.00273 (98.5 %) | 0.00301 (97.9 %) | | |
| Qwen4-35B-A3B | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 0.01641 (96.1 %) | 0.01757 (96.0 %) | | |
| Nemotron-Labs-Cascade-3 30B-A3B | [Xylolabs IQ4_NL](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | 0.00887 (95.7 %) | 0.00765 (95.8 %) | | |
| Qwen3.8-27B | [unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00052 (98.0 %) | 0.00049 (98.4 %) | 0.00311 (98.9 %) | 0.00315 (98.6 %) |
| Qwen3.8-27B | [GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00033 (98.8 %) | 0.00034 (99.1 %) | | |
| Qwen3.8-27B | [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00045 (98.0 %) | 0.00045 (98.3 %) | | |
| Qwen3.8-27B | Huihui abliterated UD-DW-Q4_K_M | 0.00045 (99.2 %) | 0.00047 (98.7 %) | | |
| Gemma 4 26B-A4B | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | 0.317 (85.9 %) | 0.373 (85.2 %) | | |
| Inkling 2 Mini | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 0.00589 (97.2 %) | 0.00541 (97.1 %) | 0.00278 (99.1 %) | 0.00284 (99.2 %) |
| Inkling 2 Mini | [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 0.00532 (96.4 %) | 0.00479 (96.8 %) | | |

Short context is 4 × 512 tokens (Gemma 4: 16 × 512, measured by MivraDev); 128K is one 131,072-token window, scored at its end.

Fine-tunes that pass the same checks: [docs/fine-tunes.md](../docs/fine-tunes.md).
