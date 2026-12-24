<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
    <img alt="Ruby: fast LLM inference for AMD gfx906 GPUs" src="assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<h1 align="center">Ruby: an LLM inference engine for AMD MI50, MI60, Radeon VII and Radeon Pro VII (gfx906)</h1>

<p align="center">
  <a href="docs/quickstart.md"><b>Quickstart</b></a> · <a href="#speed-on-the-mi50">Speed</a> ·
  <a href="docs/architecture.md">Architecture</a> · <a href="docs/env.md">Settings</a> ·
  <a href="https://github.com/G0ldd1/ruby-gfx906/discussions">Discussions</a>
</p>

<p align="center">
  <a href="https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.2"><img alt="v2.2.2" src="https://img.shields.io/badge/release-v2.2.2-d4143f"></a>
  <img alt="gfx906" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d4143f">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="tested on MI50 32 GB" src="https://img.shields.io/badge/tested%20on-1%20or%202%20MI50%2032%20GB-success">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <img alt="Visitors" src="https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2FG0ldd1%2Fruby-gfx906&label=visitors&icon=github&color=%23d4143f&style=flat&tz=UTC">
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

---

**Ruby 2.2.2** runs Qwen, [Muse Glimmer](docs/muse-glimmer.md) and Inkling GGUF files on AMD gfx906 cards, with experimental support for Flint and Clef-2. It ships as a Docker image with an
OpenAI-compatible server, an Anthropic endpoint and [Ruby-Harness](harness/README.md) for terminal use.

On one MI50 32 GB at 150 W, Qwen4-35B-A3B writes chat text at **172 tok/s**, code at **233 tok/s** and edits at
**349 tok/s** with MTP, and at **139 tok/s** without it. It reads a 512-token prompt at **1,434 tok/s** through the server, level with 2.2.1. Qwen3.5 9B wrote at **105 tok/s** and 4B at **163 tok/s** without MTP.
[2.2.2 measurements](bench/2.2.2.md) · [2.2.0 measurements](bench/2.2.0.md) · [What's new in 2.2.2](#new-in-222) · [Changes and credits](CHANGELOG.md)

Ruby runs GGUF models on gfx906 with its own GPU kernels: native-quant matvecs, int8 prefill GEMMs, fused Gated
DeltaNet layers, split-K attention and MTP speculative decoding. It repacks the weights losslessly at load and serves
an OpenAI-compatible API.

See [model quality](models/README.md#quality) for the checks against llama.cpp and the context lengths tested.

<a href="models/qwen4-35b-a3b/README.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/v222-hero-dark.svg">
    <img alt="Ruby 2.2.2: Qwen4-35B-A3B on one MI50 at 150 W with MTP: 349 tok/s editing, 233 tok/s code, 172 tok/s chat and 257 tok/s over six tasks, 12 to 15 % faster than Ruby 2.2.1." src="assets/v222-hero-light.svg" width="100%">
  </picture>
</a>

**Qwen4-35B-A3B on Ruby 2.2.2**, one MI50 32 GB at 150 W, UD-Q4_K_XL, through the server with the separate 1207 MTP head at depth 4 ([mtp-head.md](docs/mtp-head.md)), tok/s:

| <img width="1000" height="0"> | Chat <img width="1000" height="0"> | Code <img width="1000" height="0"> | JSON <img width="1000" height="0"> | Maths <img width="1000" height="0"> | Edit <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| Ruby 2.2.2 | **172** (+14 %) | **233** (+15 %) | **246** (+16 %) | **275** (+16 %) | **349** (+12 %) |
| Ruby 2.2.1 | 151 | 202 | 213 | 237 | 313 |

Both versions ran in the same session on 24 December, with the same card, files, prompts and replies, one chat at a time. llama.cpp 15dd330 wrote at about
67 tok/s on this card on 5 and 9 December, at 190 W and with other prompts. Its speed hardly changes with the text. Ruby's does: an edit repeats much of its input, so MTP drafts more of it. Several chats at once: about
340 tok/s in total with 8 slots in 2.1 (306 in 2.0). Seven Qwen4 quants are tested, UD-IQ2_M to UD-Q5_K_XL, and context goes up to 1M
tokens with the KV cache in host RAM. Details: [Qwen4-35B-A3B](models/qwen4-35b-a3b/README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v2-vision-dark.svg">
  <img alt="New in Ruby 2.0: images and video for Qwen4-35B-A3B and Qwen3.8-27B, image_url and video_url, an opt-in GPU vision encoder." src="assets/v2-vision-light.svg" width="100%">
</picture>

## Speed on the MI50

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/headline-dark.svg">
  <img alt="Ruby vs llama.cpp, decode and prefill speed, same card and file" src="bench/charts/headline-light.svg" width="100%">
</picture>

One Instinct MI50 32 GB, both engines on the same card and GGUF file, cool GPU, 190 W cap. Qwen4 rows: Ruby 2.1.3 through the server with MTP; the original three quant tables use earlier g9-gen runs.

Click a model for its quants. The first three tables show the speed-up over llama.cpp in brackets. The Qwen3.5 tables use the 150 W release checks. Flint and Clef were tested separately. Size excludes the projector. Lower KLD means closer agreement with llama.cpp.

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 7 quants · up to 2.7× llama.cpp · 1M context</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| UD-IQ2_M | 26.6 GB | 80.7 (1.5×) | 111.2 (2.1×) | 1166 (1.2×) | 0.0106 (0.0112) |
| UD-IQ3_XXS | 28.7 GB | 104.4 (1.9×) | 133.3 (2.5×) | 1742 (1.8×) | 0.0109 (0.0108) |
| UD-Q3_K_XL | 30.9 GB | 99.9 (1.8×) | 138.1 (2.4×) | 1767 (1.7×) | 0.0129 (0.0126) |
| UD-IQ4_XS | 32.0 GB | 87.7 (1.5×) | 122.6 (2.1×) | 1649 (1.5×) | 0.0185 (0.0190) |
| UD-Q4_K_M | 35.2 GB | 121.3 (2.0×) | 152.5 (2.6×) | 1748 (1.6×) | 0.0166 (0.0183) |
| **UD-Q4_K_XL** | 36.2 GB | **127.2 (2.1×)** | **160.9 (2.7×)** | **1807 (1.6×)** | 0.0164 (0.0176) |
| UD-Q5_K_XL | 43.2 GB | 109.9 (1.8×) | 132.7 (2.2×) | 1606 (1.4×) | 0.0176 (0.0187) |

Against upstream llama.cpp (54 to 60 tok/s decode). Prefill is Ruby 2.1 (cool card, release image) for IQ2_M, IQ3_XXS, IQ4_XS and Q4_K_XL, and 2.0 for the other three. Sizes are both file parts; the per-layer embeddings part stays
in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1); every quant is within it. Context to 1M tokens, logs, and the memory table:
[models/qwen4-35b-a3b](models/qwen4-35b-a3b/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.8-27B</b> · text and images · up to 1.9× llama.cpp-gfx906</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-IQ3_XXS** | 10.9 GB | **38.9 (1.28×)** | **57.6 (1.90×)** | **336 (1.43×)** | 0.00052 |
| ISTA-DASLab GSQ-RCO IQ2_S | 9.3 GB | 39.0 (1.29×) | 47.3 ¹ | 289 (1.25×) | 0.00033 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10.1 GB | 38.7 (1.32×) ¹ | 48.0 ¹ | 287 ¹ | 0.00045 |
| Huihui abliterated UD-DW-Q4_K_M | 16.6 GB | 34.9 (1.15×) ¹ | 43.5 ¹ | 279 ¹ | 0.00045 |

Against llama.cpp-gfx906 (llama.cpp with the gfx906 kernels from
[mi50-playground](https://github.com/G0ldd1/mi50-playground)); its MTP drafts nothing on this file, so its plain
decode (30.3 tok/s) is the comparison. An 8K prompt, sustained, prefills at 289 tok/s (1.50×) on UD-IQ3_XXS. MTP speed depends on the text: the number above is a prose prompt; a code
prompt gives 55.1. ¹ Measured on development builds (2026-11-30 to 12-02) against llama.cpp-gfx906 numbers from an
earlier session. Details: [models/qwen3.8-27b](models/qwen3.8-27b/README.md); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;<b>Inkling 2 Mini</b> · up to 3.0× llama.cpp</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.6 GB | **84.1 (2.99×)** | – | **691 (1.55×)** ² | 0.00589 |
| ISTA-DASLab GSQ-RCO IQ3_S | 11.4 GB | 78.1 ¹ | – | – | 0.00532 |

Against upstream llama.cpp (28.1 tok/s decode). ¹ Ruby on a development build (2026-12-02), llama.cpp not measured
with it. ² A 1.5K-token prompt. Inkling has no MTP head. Fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).
Details: [models/inkling-2-mini](models/inkling-2-mini/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-9B</b> · IQ4_XS · 104.5 tok/s · 8 slots</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 5.17 GB | 104.5 | No head | 930.6 | 0.000662 |

All 48 replies matched the single-worker run with eight slots at 8,192 tokens each under a 16 GiB software limit. Image and video tests used a separate 922 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-4B</b> · IQ4_XS · 162.5 tok/s · 8 slots</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 2.48 GB | 162.5 | No head | 1704.3 | 0.001308 |

All 48 replies matched the single-worker run with eight slots at 8,192 tokens each under a 16 GiB software limit. Image and video tests used a separate 676 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6a7166893cf1b834b1a7dfff/B8aWcllku8aYdub8_vi2A.png" alt="RecursiveSI" width="20" height="20" align="absmiddle">&nbsp;<b>Flint 40B</b> · UD-Q4_K_XL · one slot · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-Q4_K_XL** | 25.05 GB | 123.8¹ | No head | Unmeasured | 0.252635 |

¹ Median tok/s across 523 logged generations in the single-slot agent and tool run with `G9_FLINT_SPEC=7`, including failed tasks. The prompts and generation lengths varied. This is a different workload from Qwen plain decode. Flint missed the quality target and can repeat tool calls. [Setup and limits](models/flint/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle">&nbsp;<b>Clef-2</b> · Q4_K_M · decision scoring · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Weights on GPU <img width="1000" height="0"> | Projector <img width="1000" height="0"> | Context tested <img width="1000" height="0"> | Labels matched <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 33.01 GB | 20.89 GB | BF16 · 903 MB | 32,768 | 39/39 |

Clef scores supplied choices with one inference at a time. The reference check includes a repeated record. The context, image and video checks ran separately. [SystemOne API](models/clef-2/README.md)

</details>

<details>
<summary><b>Muse Glimmer 1.5 30B</b> · Q4_K_M · one slot · text and still images</summary>

| File <img width="1000" height="0"> | Size <img width="1000" height="0"> | Runs on <img width="1000" height="0"> | Needed for <img width="1000" height="0"> |
|---|--:|---|---|
| **Q4_K_M** | 19.25 GB | One card, or two with `G9_TSPLIT=0,1` | Text and tool calls |
| DFlash-2 drafter Q4_K_M | 1.88 GB | The first card | Drafting for text (optional) |
| Projector BF16 | 3.85 GB | The CPU | Still images (optional) |

Speed and quality against llama.cpp haven't been measured yet. On two cards, greedy replies were the same with and without the drafter. [Docker example and limits](docs/muse-glimmer.md)

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the engine, DFlash-2, ATEM chat and vision contributions (#60–63).

</details>

[Historical benchmark logs](bench/README.md) · [2.2.2 results](bench/2.2.2.md) · [2.2.0 results](bench/2.2.0.md) · [Releases](https://github.com/G0ldd1/ruby-gfx906/releases) · [Changelog](CHANGELOG.md)

## New in 2.2.2

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v222-key-dark.svg">
  <img alt="Ruby 2.2.2 key takeaways. A Qwen4 chat after a picture reuses 10,073 of 10,074 tokens, up from 0. The memory estimate for six slots on two 32 GB cards falls from 41.0 to 30.9 GB a card. A slot is free 0.81 s after a disconnect; before it was still busy at 20 s. Clef-2 takes 128 fields, up from 64." src="assets/v222-key-light.svg" width="100%">
</picture>

- **Faster Qwen4 kernels by default.** Qwen4-35B-A3B UD-Q4_K_XL and UD-Q5_K_XL on one card now use the decode kernels that were optional before,
  all from pull requests by [@aberthondeleo](https://github.com/aberthondeleo). `-e G9_FAST=0` goes back to the 2.2.1 defaults. [What it covers](docs/env.md#faster-qwen4-kernels)
  With MTP at depth 4, one chat at a time, Q4_K_XL went from 224 to 257 tok/s over six tasks (+15 %) and Q5_K_XL from 188 to 208 (+11 %).
  Without MTP, Q4_K_XL went from 129 to 139 tok/s (+8 %). Prompt reading is about the same as in 2.2.1.
- **New model: [Muse Glimmer 1.5 30B](docs/muse-glimmer.md).** Text chat and tool calls on one MI50, or across two with a tensor split. Still images need the
  optional projector, which runs on the CPU. A DFlash-2 drafter is optional. One request runs at a time and the rest queue.
- **Qwen4 chats resume after a picture.** With chat resume on, a slot that had read an image stopped keeping text chats until a restart.
  In the test, four chats of about 10,000 tokens now come back with all but one token reused. Prompts with images are still not kept.
- **Row split: more slots fit.** Ruby counted too much memory for each card and refused setups that fit. Six Qwen4 slots at 262,144 context with
  Q8 KV now load on two 32 GB cards.
- **Row split: a disconnect frees the slot.** On the forced `forward_n` prompt path the slot was still busy after 20 seconds in 2.2.0. It is now free after 0.81 seconds.
- **[Clef-2](models/clef-2/README.md)** takes up to 128 fields and 256 options in total, twice as many as before, and `--host` sets the address it listens on.
- **Qwen3.5 4B and 9B** can reuse a long system prompt when an image follows a short first text message.
- **ROCm 10.4.** Ruby sets up host memory the way the newer runtime expects, instead of stopping with an out-of-memory error. I haven't run it on 10.4 myself.
- **`ruby serve`** checks the API key before it reads a request and refuses bodies over 100 MiB.
- **Ruby-Harness** shows the whole command before it asks you to approve it.

[Before and after, with settings](bench/2.2.2.md) · [All changes and credits](CHANGELOG.md#222) · [Known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24)

## New in 2.2.1

**If you serve images or video, use 2.2.1 or later.** Ruby restricts what the decoder can open for uploads and files under `--video-dir`. See the [security notice](docs/security-2.2.1.md) for affected versions and workarounds.

Adding or removing a picture now keeps the shared text in the cache. In a 5,269-token chat, Ruby reused 5,268 tokens on both follow-ups.

| Prompt tokens processed | 2.2.0 | 2.2.1 |
|---|---:|---:|
| Add a picture | 5,315 | 46 |
| Remove it | 5,316 | 48 |

Tool calls and structured replies preserve small exponents and long integer IDs. Inkling gets new decode kernels. Qwen4 gets optional kernels, on by default since 2.2.2, and a [six-task server benchmark](bench/bench6.py).

[Changes, limitations and credits](CHANGELOG.md#221) · [Qwen4 settings](docs/env.md#faster-qwen4-kernels)

## New in 2.2.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v220-key-dark.svg">
  <img alt="Key takeaways on MI50. Tool failures fell from 22 to 17 on Qwen4 35B and 7 to 3 on Qwen3.8 27B. Qwen3.5 9B and 4B each matched all 48 replies at eight slots." src="assets/v220-key-light.svg" width="100%">
</picture>

- **Inkling 2 Mini.** [@AIndoria](https://github.com/AIndoria) shared work across active chat slots in the router, expert projections and top-k selection ([#40](https://github.com/G0ldd1/ruby-gfx906/pull/40)). Greedy replies matched solo runs at 2, 3, 4 and 8 slots over 64 tokens per slot.
- **Tool calls.** Ruby reads the rendered history in one pass, so a tool name split differently on replay
  needn't send the server back to an earlier checkpoint. The parser also accepts spaces before a closing tool tag.
- **Thinking budgets.** Set `G9_THINK_ROOM=1` to leave room for an answer. On Qwen3.5 4B this is automatic for
  structured JSON with thinking enabled. [How it works](docs/clients.md#thinking-budgets)
- **Eight slots on one card.** [Qwen3.5 9B and 4B](models/qwen3.5/README.md) each completed 48 requests from
  eight workers with the same replies as one worker. Tested on a 32 GB MI50 limited to 16 GiB, at 8,192 tokens per slot.
- **Two cards.** On a Qwen4 row split, other slots can now make progress between chunks of a long prompt.
- **[Flint 40B](models/flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](models/clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

### Tool calls before and after

Failures in 286 requests per model. A lower count is better. Wrong argument values are counted separately.

| Model | 2.1.3 | 2.2.0 candidate | Fewer failures |
|---|---:|---:|---:|
| Qwen4 35B | 22 | 17 | 5 |
| Qwen3.8 27B | 7 | 3 | 4 |
| Qwen3.5 9B | 4 | 4 | 0 |
| Qwen3.5 4B | 13 | 12 | 1 |

### What changed in practice

| Case | 2.1.3 | 2.2.0 |
|---|---|---|
| Replaying a Bash or Grep call | Splitting the prompt into parts could change the tokens on replay | Ruby tokenizes the rendered history together to preserve the shared prefix |
| Missing or duplicate tool arguments | The grammar allowed both | For up to eight arguments, the Qwen grammar requires every mandatory name and rejects repeats |
| A space before `</tool_call>` | The grammar allowed it but the parser could reject it | The parser accepts it |
| Long prompts on Qwen4 row split | Other slots waited through prompt reading | Other slots can decode between prompt chunks |
| Qwen3.8 27B with automatic MTP | Depth 1 | Depth 3 with the built-in head |

The Qwen4 memory change targets a single slot with the cache on the GPU and no drafter. In a separate test with a 16 GiB software limit and 47,104 context, Ruby kept the full 1,024-token prompt chunk, passed retrieval and matched the top token at all 31 positions. This used a substitute model shard. No physical 16 GB speedup was measured.

### 2.2.0 measurements

One MI50 32 GB, 150 W cap, tok/s. Prompt reading uses 512 tokens. Plain decode uses 256 tokens with MTP off.

These comparisons use the Qwen candidate tested before the experimental Flint and Clef ports were combined. Each arrow shows 2.1.3 → 2.2.0 in tok/s.

| Model | File | Prompt reading | Plain decode | MTP 1 | MTP 3 |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | UD-Q4_K_XL | 1704.3 → 1727.4 | 126.5 → 127.5 | 159.6 → 158.7 | — |
| Qwen3.8-27B | UD-IQ3_XXS | 307.5 → 307.6 | 36.7 → 36.7 | 50.7 → 51.2 | 53.4 → 53.7 |
| Qwen3.5-9B | IQ4_XS | 933.0 → 930.6 | 103.9 → 104.5 | — | — |
| Qwen3.5-4B | IQ4_XS | 1705.0 → 1704.3 | 160.8 → 162.5 | — | — |

Ruby packs inputs for dense verification, writes small top-k results directly and combines the last row operations on Qwen4. Overall decode speeds stayed close to 2.1.3.

**Two 32 GB MI50s.** The mean covers chat, code and editing with MTP off and at depth 4.

| Model and split | Chat, MTP 4 | Code, MTP 4 | Edit, MTP 4 | Mean, MTP 0 and 4 |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, row | 182.3 → 181.6 | 219.7 → 220.0 | 326.0 → 328.3 | 192.8 → 192.7 |
| Qwen3.8-27B, tensor | 68.8 → 69.1 | 82.6 → 82.8 | 94.4 → 94.5 | 68.6 → 68.8 |

[Two-card results, tool calls and test settings](bench/2.2.0.md)

## What Ruby does

- **Models:** Qwen4-35B-A3B (text, images, video, MTP; 7 UD quants), Qwen3.8-27B (text, images, video, MTP),
  [Qwen3.5 9B and 4B](models/qwen3.5/README.md) (text, images and video),
  [Muse Glimmer 1.5 30B](docs/muse-glimmer.md) (text and still images, one request at a time) and
  Inkling 2 Mini (text and still images), plus [7 tested fine-tunes](docs/fine-tunes.md)
- **Experimental:** [Flint 40B](models/flint/README.md) for single-slot text and [Clef-2](models/clef-2/README.md) for decisions
- **GPUs:** one or two gfx906 cards ([docs/multi-gpu.md](docs/multi-gpu.md))
- **Speculative decoding:** MTP, and DFlash-2 on Muse Glimmer, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI (chat completions and Responses), Ollama and Anthropic APIs, streaming, tool calls, thinking, structured output, embeddings,
  reranking, `/metrics`
- **Context:** up to 262K, with an f16 or q8_0 KV cache; Qwen4-35B-A3B up to 1M with the KV cache in host RAM
- **Fit check:** Ruby checks that the model fits before it loads, lowers the default 32K context if it has to, and says
  what to change when something doesn't
- **Docker:** a prebuilt image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver

## Two GPUs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v2-gpus-dark.svg">
  <img alt="Two GPUs, one model: Qwen4-35B-A3B prefill 2320 tok/s on two cards vs 1574 on one; one Qwen4 chat 144 vs 152; one Qwen3.8-27B chat 75 vs 56 with the tensor split." src="assets/v2-gpus-light.svg" width="100%">
</picture>

Everything here is optional: without these settings Ruby uses one card. [Muse Glimmer](docs/muse-glimmer.md) supports tensor split with one slot. This Qwen table covers
layer and tensor splits. Row split and a copy on each card follow below.

| <img width="1000" height="0"> | Layer split (`-e G9_SPLIT=1,0`) <img width="1000" height="0"> | Tensor split (`-e G9_TSPLIT=0,1`), opt-in <img width="1000" height="0"> |
|---|---|---|
| Models | Qwen4-35B-A3B, Qwen3.8-27B | Qwen3.8-27B |
| Replies | Identical to one card | Within the KLD bound, not byte-identical |
| Faster | Long prompts, several chats at once, models that don't fit one card | A single chat on Qwen3.8-27B |
| Slots | As on one card | At most 4 |
| Two 16 GB cards | Yes, the recommended mode | Not recommended |

A single chat does not get faster with the layer split: each token still passes every layer in turn. The tensor
split is refused on Qwen4 (with several slots its replies differed from solo ones, and with one it was slower
than one card); see [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24). Numbers and settings: [docs/multi-gpu.md](docs/multi-gpu.md).

For 2.2.0 on two 32 GB MI50s, Qwen4 row split reached 181.6 tok/s on chat and 220.0 on code at MTP 4.
Qwen3.8-27B tensor split reached 69.1 and 82.8 respectively. [Test details](bench/2.2.0.md)

**Earlier 2.1.3 measurements at 190 W** with the two opt-in configurations below:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v213-gpus-dark.svg">
  <img alt="Ruby 2.1.3: one Qwen4 chat on two cards against one: an 8K prompt 2073 vs 1717 tok/s, chat 189 vs 159, edits 390 vs 305. With a copy on each card, 8 chats write 567 tok/s in total." src="assets/v213-gpus-light.svg" width="100%">
</picture>

- **Row split** (`-e G9_RSPLIT=0,1`, Qwen4-35B-A3B): both cards work on every token of one chat. Against one card: an 8K prompt
  is read about 21 % faster (1717 -> 2073 tok/s), edits are written 28 % faster (305 -> 390 tok/s) and chat 19 % faster (159 -> 189).
- **A full copy on each card** (`-e G9_CARDS=0,1`): requests run on separate cards behind one server, so they don't slow each other down:
  567 tok/s in total with 8 chats. One chat isn't faster.

## Images and video

Use `image_url` for still images and `video_url` for video. Since 2.2.1, sending a video as an image returns HTTP 400.

Qwen4-35B-A3B, Qwen3.8-27B and Qwen3.5 9B and 4B read pictures (`image_url`) and video (`video_url`) when started with their vision
projector (`MMPROJ` / `--mmproj`). Video is sampled by frame rate and a frame budget, with each frame's time kept;
the vision encoder runs on the CPU by default, on the GPU with `G9_VISION_GPU=1` (2-9x faster per image). See [docs/qwen4-vision.md](docs/qwen4-vision.md) and
[docs/video.md](docs/video.md). For still images on Inkling 2 Mini, load the matching `inkling2v` projector (for example, `--mmproj mmproj-BF16.gguf`) and pass an `image_url` in the chat request.

## Model management

```bash
ruby pull qwen4               # picks the quant for your cards (1 or 2, 16 or 32 GB), resumes, checks sha256
ruby list
ruby serve                   # every pulled model behind one port; the least recently used is unloaded
```

Details: [docs/models.md](docs/models.md).

## Ruby-Harness

Ruby-Harness is the terminal chat that ships in the image (`docker exec -it ruby ruby-harness`, or `chat`): it
streams the reply, shows the speed after each one, attaches files, pictures and video with `@file`, and gives the
model tools for the folder it runs in; nothing that writes or runs anything happens before you say `y`. It works with
any OpenAI-compatible server or Anthropic's API too. See [harness/](harness/README.md).

## Quickstart: Docker on an MI50, MI60 or Radeon VII

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
mkdir -p ~/models   # then download Qwen3.8-27B (12 GB) into it:
docker run --rm --user $(id -u):$(id -g) -v ~/models:/models ghcr.io/g0ldd1/ruby-gfx906:latest pull qwen3.8-27b
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf --name ruby ghcr.io/g0ldd1/ruby-gfx906:latest
```

`pull` prints a command with the best settings for your card. On a 16 GB card, add `-e KV=q8_0` to the one above.

Then, in a second terminal, chat with it, tools included: `docker exec -it ruby ruby-harness` (or `chat`). Ruby-Harness
also runs on its own against any OpenAI-compatible server or Anthropic's API ([harness/](harness/README.md)).

For Qwen4-35B-A3B, run `pull qwen4` instead, or put both parts of the file in `~/models` yourself, and set `MODEL` to the first
(`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`); it needs about 12 GB of free system RAM besides the GPU. For
faster MTP, also put the new MTP head file in the same folder: Ruby picks it up by itself (see
[docs/mtp-head.md](docs/mtp-head.md); download: [Goldd1/Qwen4-35B-A3B-MTP-GGUF](https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF) on Hugging Face).

Then point any OpenAI client at `http://127.0.0.1:8080/v1`. The prebuilt image runs on any x86-64 CPU with AVX. To
tune the CPU side (tokenizer, sampler, image encoder) for your own CPU, build it instead: `docker build -t ruby .` in
a clone of this repo, then use `ruby` as the image name. [docs/quickstart.md](docs/quickstart.md) goes from a
fresh machine to a running server, and [docs/clients.md](docs/clients.md) covers Open WebUI, SillyTavern, pi, Claude Code
and the OpenAI SDK.

Native build, with a ROCm whose rocBLAS includes gfx906 (CMake 3.21 or newer):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build g9-server
build/bin/g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --mtp auto
```

**Hardware:** developed and tested on one and two Instinct MI50 32 GB; a user runs it on two Radeon Pro VII 16 GB ([#22](https://github.com/G0ldd1/ruby-gfx906/issues/22)). A 16 GB card runs Qwen3.8-27B at IQ3_XXS with
about 38K of context (`--kv q8_0`); two 16 GB cards run Qwen4-35B-A3B UD-Q4_K_XL with the layer split (both checked
with a simulated 16 GB limit). The MI60 and Radeon VII have the same chip but are untested; results are welcome in Discussions.

## What's next

**Known issues, limits and what's planned** are kept in one place: [issue #24](https://github.com/G0ldd1/ruby-gfx906/issues/24). What each release changed is in the [changelog](CHANGELOG.md).

## How it works

Ruby repacks the GGUF weights at load, runs decode, prefill and MTP on its own gfx906 kernels, and serves the
result over an OpenAI-compatible API. [How Ruby runs a model](docs/architecture.md) has the diagram and a map of the
code.

## Help and feedback

Ruby is a one-person project. If it's useful to you, please star it and share it with anyone running MI50s or other
gfx906 cards; that's the best way to help it improve.

Sorry if something doesn't work for you. If you get stuck, hit a bug, or see numbers that don't match, please
[open an issue](https://github.com/G0ldd1/ruby-gfx906/issues). Every report helps, and I read them all. Questions,
results from your own card and model requests go in [Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions).

- [Troubleshooting](docs/troubleshooting.md): GPU not found, out of memory, model won't load, server unreachable,
  slow speed.
- [FAQ](docs/faq.md): which file to download, other GPUs, several GPUs, RAM offload, fine-tunes, apps.
- [Security](SECURITY.md): API key, binding, and how to report a vulnerability.

If Ruby saves you time or money, you can [support it on Ko-fi](https://ko-fi.com/g0ldd1).

## Credits

Thanks to everyone whose work is in 2.2.2: Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for Muse Glimmer,
[@randomdreft](https://github.com/randomdreft) for chat resume after images, [@tolylee](https://github.com/tolylee) for Clef-2,
[@aberthondeleo](https://github.com/aberthondeleo) for the Qwen4 kernels and build work, [@AIndoria](https://github.com/AIndoria) for Inkling,
[@urani-dev](https://github.com/urani-dev) for the row-split docs, and [@iskyun](https://github.com/iskyun) for the row-split reports.
The [changelog](CHANGELOG.md) credits each change, and those of earlier releases.

Ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) for CPU-side code: the GGUF reader,
tokenizer, chat templates, sampler and image encoder ([details](third_party/README.md)). The GPU kernels are Ruby's
own, built on ggml's quant formats; the decode matvec in `src/kernels/mv_row.inc` is ported from
[mi50-playground](https://github.com/G0ldd1/mi50-playground) and keeps the ggml MIT notice.

## Licence

[MIT](LICENSE)
