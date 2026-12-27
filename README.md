<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/cover-narrow.svg">
  <img alt="Ruby: runs AI models on AMD MI50, MI60 and Radeon VII cards" src="assets/look/cover.svg" width="100%">
</picture>
</p>

<h1 align="center">LLM inference for AMD MI50, MI60 and Radeon VII</h1>

<p align="center">
  <a href="#models"><b>Models</b></a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#speed-on-the-mi50"><b>Speed</b></a> · <a href="#docs"><b>Docs</b></a> ·
  <a href="https://github.com/G0ldd1/ruby-gfx906/discussions"><b>Discussions</b></a>
</p>

<p align="center">
  <a href="https://github.com/G0ldd1/ruby-gfx906/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/G0ldd1/ruby-gfx906?color=d4143f"></a>
  <a href="https://github.com/G0ldd1/ruby-gfx906/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/G0ldd1/ruby-gfx906?style=flat&logo=github&color=d4143f"></a>
  <img alt="GPU: MI50, MI60, Radeon VII" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d4143f">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="Tested on one or two MI50 32 GB" src="https://img.shields.io/badge/tested%20on-1%20or%202%20MI50%2032%20GB-success">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <img alt="Visitors" src="https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2FG0ldd1%2Fruby-gfx906&label=visitors&icon=github&color=%23d4143f&style=flat&tz=UTC">
  <a href="https://github.com/sponsors/G0ldd1"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/sponsor-EA4AAA?logo=githubsponsors&logoColor=white"></a>
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

**Ruby** is an inference engine for the AMD Instinct MI50 and MI60, Radeon VII and Radeon Pro VII (gfx906). It runs Qwen, Muse Glimmer,
Inkling, Nemotron-Labs-Cascade-3 and NemoChonk GGUF files with its own GPU kernels, plus the experimental Flint 40B and Clef-2 ports, and
ships as a Docker image that speaks the OpenAI, Ollama and Anthropic APIs.

<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/hero-narrow.svg">
  <img alt="Qwen4-35B-A3B on one MI50 in tokens per second: editing 349 against 67 in llama.cpp, code 233 against 68, chat 172 against 67, all six tasks 257 against 224 in Ruby 2.2.1" src="assets/look/hero.svg" width="100%">
</picture>
</p>

UD-Q4_K_XL, one chat on an MI50 32 GB. Ruby 2.2.2 ran at 150 W with its [MTP head](docs/mtp-head.md). llama.cpp ran without one, at 190 W and with other prompts, on 9 December.
[Settings and all six tasks](bench/2.2.2.md)

**New in 2.2.2:** faster Qwen4 by default, Muse Glimmer 1.5 30B, and fixes. [What changed](CHANGELOG.md#222)

**This branch carries more than 2.2.2:** one Glimmer engine instead of two, with quantized KV, HIP-graph decode and adaptive DFlash-2, and
the new Nemotron-Labs-Cascade-3-30B-A3B and NemoChonk-Nano-95B-A7B runtimes. [Unreleased changes](CHANGELOG.md#unreleased-fork)

## Models

Click a model for its files, largest first. Speeds are for one chat on one MI50 at 150 W. Qwen4 and Qwen3.8 are shown with MTP.

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 257 tok/s · 3.7× llama.cpp · text, images, video</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| UD-Q5_K_XL | 43.2 GB | 119 (1.8×) | 208 (3.1×) | 1,598 (1.5×) | 0.0176 (0.0187) |
| **UD-Q4_K_XL** | 36.2 GB | **139 (2.0×)** | **257 (3.7×)** | **1,681 (1.5×)** | 0.0164 (0.0176) |
| UD-Q4_K_M | 35.2 GB | 119 (1.7×) | 215 (3.1×) | 1,757 (1.6×) | 0.0166 (0.0183) |
| UD-IQ4_XS | 32.0 GB | 85.7 (1.3×) | 165 (2.4×) | 1,580 (1.5×) | 0.0185 (0.0190) |
| UD-Q3_K_XL | 30.9 GB | 106 (1.8×) | 203 (3.5×) | 1,735 (1.7×) | 0.0129 (0.0126) |
| UD-IQ3_XXS | 28.7 GB | 104 (1.6×) | 197 (3.1×) | 1,646 (1.6×) | 0.0109 (0.0108) |
| UD-IQ2_M | 26.6 GB | 79.2 (1.3×) | 162 (2.7×) | 1,129 (1.2×) | 0.0106 (0.0112) |

Ruby 2.2.2, one MI50 at 150 W. MTP is the average of six tasks with the separate [MTP head](docs/mtp-head.md). Sizes are both file parts; the per-layer embeddings part stays
in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1). Context to 1M tokens, logs, and the memory table:
[models/qwen4-35b-a3b](models/qwen4-35b-a3b/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle">&nbsp;<b>Clef-2</b> · picks from a list of choices · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Weights on GPU <img width="1000" height="0"> | Projector <img width="1000" height="0"> | Context tested <img width="1000" height="0"> | Labels matched <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 33.01 GB | 20.89 GB | BF16 · 903 MB | 32,768 | 39/39 |

Clef scores supplied choices with one inference at a time. The reference check includes a repeated record. The context, image and video checks ran separately. [SystemOne API](models/clef-2/README.md)

</details>

<details>
<summary><img src="assets/look/flint.png" alt="RecursiveSI" width="20" height="20" align="absmiddle">&nbsp;<b>Flint 40B</b> · 132 tok/s · 1.6× llama.cpp · text · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-Q4_K_XL** | 25.05 GB | **132 (1.6×)** | No head | **1,838 (1.4×)** | 0.252635 |

Ruby 2.2.2, one MI50 at 150 W. Flint missed the quality target and can repeat tool calls. [Setup and limits](models/flint/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" alt="Meta" width="20" height="20" align="absmiddle">&nbsp;<b>Muse Glimmer 1.5 30B</b> · 31.6–39.4 tok/s · up to 69.4 with DFlash-2 · text, images</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | DFlash-2 prose <img width="1000" height="0"> | DFlash-2 code <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|--:|
| ggml-org Q4_K_M ¹ | 19.25 GB | **31.6 (1.3×)** | – ¹ | – ¹ | **309 (1.1×)** | 0.000675 |
| **INT4-Q4_K** ² | 14.92 GB | **39.4 (1.3×)** / **39.0 (1.4×)** | **55.8** | **67.5** | **317.6 (1.1×)** | 0.001539 |
| **UD-IQ2_XXS** ² | 11.25 GB | **39.2 (2.0×)** / **39.1 (2.1×)** | 35.7 | **44.1** | **354.4 (1.2×)** | 0.002688 |

Ruby 2.2.2 (one MI50 at 150 W) for ¹ and `b89fff6` (one MI50, GPU-2, power sampled) for ², tokens a second. ¹ The upstream ggml-org file, measured on Ruby 2.2.2 against
llama.cpp: 31.6 against 24.6 when decoding, 309 against 273 on a prompt. With the drafter (1.88 GB) that file ran 29.2 (1.2×),
but as the average of six tasks of up to 400 tokens — rewriting a file reached 122 while prose fell to 15 — so it is neither a prose figure nor
a code one, and it fills neither DFlash-2 column. This is a different file from `INT4-Q4_K` below, so the rows are not comparable.
² One idle-protocol session at `b89fff6` on GPU-2: `--temp 0`, legs of 128 tokens, power and clocks sampled at
1 Hz against a 178 W cap. Every figure in these two rows comes from that one session, so no row mixes two
measurements, and each Decode pair is `f16` KV then `q8_0` KV. The multipliers are against same-day
`llama-bench` (`a08d6ab`, build `b13723`) on the same card, which ran under that same idle protocol — one
discarded warm-up, two measured runs — and gave 29.6 decode and 296.2 at pp512 on `INT4-Q4_K`, and 19.5 and
303.3 on `UD-IQ2_XXS`: Ruby decodes 1.3× and 1.4× faster on `INT4-Q4_K` and 2.0× and 2.1× on `UD-IQ2_XXS`, the
lead widest where each token costs least. Prefill at 8192 runs 284.7 (1.0×, +2.6 %) on `INT4-Q4_K` and 317.8
(1.1×, +11.7 %) on `UD-IQ2_XXS`, so the smaller file keeps its lead at long context while the larger one's
narrows to inside the noise floors. Both DFlash-2 columns are `f16` KV at the shipped adaptive depth. An
earlier, unsampled `b89fff6` session measured the same files at 38.7 bare and, at the same depth and format,
53.1 prose and 66.6 code on `INT4-Q4_K` and 39.6 prose and 44.1 code on `UD-IQ2_XXS`; that session also has
`q8_0` figures of 58.1 and 67.5 for `INT4-Q4_K` — its 67.5 is a `q8_0` figure and is not the code cell above,
which is this session's `f16` leg — and 36.5 and 43.5 for `UD-IQ2_XXS`, plus 69.4 and 47.0 code at
`--dflash-n-max 4`. That session's `UD-IQ2_XXS` prose row read 39.6 against 38.7 bare without stating its
sampling state, and it does not reproduce at `--temp 0`, where the same configuration gives 35.7 against 39.2
— which is why the prose column shows 35.7. The KLD column is measured at `b89fff6`
against the same pinned four-chunk base as every other row in [model notes](models/README.md); the
`UD-IQ2_XXS` figure is above upstream `Glimmer`'s 0.002498 for the reason given there.

DFlash-2 now pays off on prose for the larger file, and still not for the smaller one. On `INT4-Q4_K` it lifts prose from 39.4 to 55.8, where a
fixed draft depth used to leave prose slower than plain decode; the compact draft body and head (about 6.4 ms a draft) and a depth that adapts
between 3 and 15 drafts a cycle to how many the last cycle accepted are what changed. Pass `--dflash-n-max N` to fix the depth at N, or
`G9_DFL_ADAPT=0` to pin it at 15. Depth is worth more than any engine change: pinned at 15, the same build that runs 55.8 at adaptive depth runs
24.15, and 14.45 instead of 35.7 on `UD-IQ2_XXS`. Leave the drafter off for `UD-IQ2_XXS` prose at either KV format — 35.7 against 39.2 bare on
`f16` KV, and 36.5 against 38.8 on `q8_0` — because that drafter accepts under one token a pass there, against 1.37 on `INT4-Q4_K`. The
engine also takes a quantized KV cache (`--kv f16|f16-q8_0|q8_0`, or `G9_KV`), decodes through HIP graphs with the speculative verify in `forward_n`, and reads IQ2 and IQ3
weights over several columns at a time. On two cards, set `G9_TSPLIT=0,1`.
Still images need the 3.85 GB BF16 projector, which runs on the CPU. [Docker example and limits](docs/muse-glimmer.md)

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the engine, DFlash-2, ATEM chat and vision contributions (#60–63).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;<b>Inkling 2 Mini</b> · 92.4 tok/s · 2.2× llama.cpp · text, images</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.6 GB | **92.4 (2.2×)** | – | **642 (1.3×)** | 0.00589 |
| ISTA-DASLab GSQ-RCO IQ3_S | 11.4 GB | 80.5 (1.8×) | – | 244 (0.5×) ¹ | 0.00532 |

Ruby 2.2.2, one MI50 at 150 W. Prefill is a 1.5K-token prompt. Inkling has no MTP head. ¹ Slow prompts on this file are a [known issue](https://github.com/G0ldd1/ruby-gfx906/issues/24).
Fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md). Details: [models/inkling-2-mini](models/inkling-2-mini/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.8-27B</b> · 58.8 tok/s · 3.1× llama.cpp · text, images, video</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| Huihui abliterated UD-DW-Q4_K_M | 16.6 GB | 31.7 (1.3×) | 45.4 (1.9×) | 280 (1.2×) | 0.00045 |
| **unsloth UD-IQ3_XXS** | 10.9 GB | **36.7 (1.9×)** | **58.8 (3.1×)** | **307 (1.5×)** | 0.00052 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10.1 GB | 36.9 (1.9×) | 48.0 ¹ | 302 (1.8×) | 0.00045 |
| ISTA-DASLab GSQ-RCO IQ2_S | 9.3 GB | 36.7 (1.8×) | 47.3 ¹ | 302 (2.0×) | 0.00033 |

Ruby 2.2.2, one MI50 at 150 W. ¹ Older runs on development builds, 30 November to 2 December. The other MTP speeds are averages of six tasks of up to 400 tokens, with the head inside the file. llama.cpp with the gfx906 kernels from [mi50-playground](https://github.com/G0ldd1/mi50-playground)
is faster than upstream here: 30.3 tok/s on UD-IQ3_XXS at 190 W, where Ruby ran at 38.9. Details: [models/qwen3.8-27b](models/qwen3.8-27b/README.md); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-9B</b> · 104 tok/s · 1.2× llama.cpp · text, images, video</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 5.17 GB | **104 (1.2×)** | **141 (1.6×) ¹** | **921 (1.1×)** | 0.000662 |

Ruby 2.2.2, one MI50 at 150 W. ¹ With a separate MTP head file, which isn't published yet. Images and video need the separate 922 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-4B</b> · 164 tok/s · 1.4× llama.cpp · text, images, video</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 2.48 GB | **164 (1.4×)** | **210 (1.8×) ¹** | **1,714 (1.1×)** | 0.001308 |

Ruby 2.2.2, one MI50 at 150 W. ¹ With a separate MTP head file, which isn't published yet. Images and video need the separate 676 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

Speeds are Ruby 2.2.2 on a cool MI50 32 GB at 150 W, in tokens per second. Brackets show the speed-up over upstream llama.cpp without MTP, on the same file and card. A lower KLD means closer agreement with llama.cpp.
[7 fine-tunes](docs/fine-tunes.md) are tested too.

## Quickstart

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest

# download Qwen3.8-27B (12 GB) into ~/models
mkdir -p ~/models
docker run --rm --user $(id -u):$(id -g) -v ~/models:/models \
  ghcr.io/g0ldd1/ruby-gfx906:latest pull qwen3.8-27b

# start the server
docker run --rm -it --name ruby \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models \
  -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf \
  ghcr.io/g0ldd1/ruby-gfx906:latest
```

`pull` prints a command with the best settings for your card. On a 16 GB card, add `-e KV=q8_0` to the one above.

Then chat with it in a second terminal with `docker exec -it ruby ruby-harness`, or point any OpenAI client at `http://127.0.0.1:8080/v1`.

- [Full quickstart](docs/quickstart.md): Qwen4-35B-A3B, 16 GB cards, every setting, and building it yourself
- [App setup](docs/clients.md): Open WebUI, SillyTavern, pi, Claude Code and the OpenAI SDK

I develop and test on MI50 32 GB cards, and a user runs two Radeon Pro VII 16 GB. The MI60 and Radeon VII have the same chip but are untested.

## Speed on the MI50

<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/versus-narrow.svg">
  <img alt="Ruby against llama.cpp on one MI50, tokens per second. Writing: Qwen4-35B-A3B with MTP 257 against 69.4, Qwen3.8-27B with MTP 58.8 against 18.9, Inkling 2 Mini 92.4 against 42.2, Muse Glimmer 31.6 against 24.6, Qwen3.5-9B 104 against 85.8. Reading a prompt: Qwen4-35B-A3B 1681 against 1102, Qwen3.8-27B 307 against 211, Inkling 2 Mini 642 against 476, Muse Glimmer 309 against 273, Qwen3.5-9B 921 against 844." src="assets/look/versus.svg" width="100%">
</picture>
</p>

Ruby 2.2.2 and upstream llama.cpp on the same MI50 32 GB and the same files, at 150 W. llama.cpp ran without MTP.
[How the numbers were measured](docs/faq.md#how-were-the-numbers-measured)

[2.2.2 results](bench/2.2.2.md) · [2.2.0 results](bench/2.2.0.md) · [Releases](https://github.com/G0ldd1/ruby-gfx906/releases) · [Changelog](CHANGELOG.md)

## What Ruby does

- **Images and video:** send pictures or clips along with your message ([images](docs/qwen4-vision.md), [video](docs/video.md))
- **Several chats at once:** up to 8 on one card, each with its own context
- **Long context:** up to 262K, or 1M on Qwen4-35B-A3B with enough system RAM
- **Tools and JSON:** tool calls, thinking and structured output, plus embeddings and reranking
- **Your apps:** OpenAI, Ollama and Anthropic APIs, so Open WebUI, SillyTavern and Claude Code [just connect](docs/clients.md)
- **The right file:** [`ruby pull`](docs/models.md) picks one for your card, and Ruby checks that it fits before loading
- **A terminal chat:** [Ruby-Harness](harness/README.md) works with files, pictures and commands, and asks before it changes anything

## Two GPUs

<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/two-gpus-narrow.svg">
  <img alt="One Qwen4 chat on two cards against one: edits 390 against 305 tokens a second, reading an 8K prompt 2073 against 1717, chat 189 against 159" src="assets/look/two-gpus.svg" width="100%">
</picture>
</p>

Two MI50 32 GB at 190 W with Ruby 2.1.3. Everything here is optional; without it Ruby uses one card.

- **Row split:** one Qwen4 chat runs faster. Needs two 32 GB cards.
- **Tensor split:** one Qwen3.8-27B chat runs faster.
- **Layer split:** for long prompts, several chats, or a model too big for one card. Use this one on two 16 GB cards.
- **A copy on each card:** the most speed in total with several chats: 567 tok/s across 8.

[Which one to use, settings and numbers](docs/multi-gpu.md)

## Docs

- **Use it:** [models](docs/models.md) · [settings](docs/env.md) · [API](docs/api.md) · [apps](docs/clients.md) · [fine-tunes](docs/fine-tunes.md)
- **Understand it:** [how Ruby runs a model](docs/architecture.md) · [quality against llama.cpp](models/README.md#quality) · [benchmarks](bench/README.md)
- **Keep up:** [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24) · [changelog](CHANGELOG.md) · [releases](https://github.com/G0ldd1/ruby-gfx906/releases)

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

## Support Ruby

Ruby is free and open source, and I build and test it on my own cards. If it saves you time or money, a sponsorship or a coffee helps
pay for electricity and more hardware to test on.

<a href="https://github.com/sponsors/G0ldd1"><img alt="Sponsor Ruby on GitHub" src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" height="40"></a>
<a href="https://ko-fi.com/g0ldd1"><img alt="Support Ruby on Ko-fi" src="https://img.shields.io/badge/Support_on_Ko--fi-ff5e5b?style=for-the-badge&logo=ko-fi&logoColor=white" height="40"></a>

## Credits

Thanks to everyone who has contributed. The [changelog](CHANGELOG.md) credits each change.

Ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) for CPU-side code: the GGUF reader,
tokenizer, chat templates, sampler and image encoder ([details](third_party/README.md)). The GPU kernels are Ruby's
own, built on ggml's quant formats; the decode matvec in `src/kernels/mv_row.inc` is ported from
[mi50-playground](https://github.com/G0ldd1/mi50-playground) and keeps the ggml MIT notice.

## Licence

[MIT](LICENSE)
