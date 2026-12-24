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
  <a href="https://github.com/sponsors/G0ldd1"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=white"></a>
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

---

**Ruby** runs Qwen, Muse Glimmer and Inkling GGUF files on AMD gfx906 cards with its own GPU kernels. It ships as a Docker
image with a server that speaks the OpenAI, Ollama and Anthropic APIs, so the apps you already use can talk to it.

<a href="models/qwen4-35b-a3b/README.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/v222-hero-dark.svg">
    <img alt="Ruby 2.2.2: Qwen4-35B-A3B on one MI50 at 150 W with MTP: 349 tok/s editing, 233 tok/s code, 172 tok/s chat and 257 tok/s over six tasks, 12 to 15 % faster than Ruby 2.2.1." src="assets/v222-hero-light.svg" width="100%">
  </picture>
</a>

One MI50 32 GB at 150 W: UD-Q4_K_XL, one chat at a time, with the separate [MTP head](docs/mtp-head.md).
[Settings and all six tasks](bench/2.2.2.md) · [More about this model](models/qwen4-35b-a3b/README.md)

**New in 2.2.2:** faster Qwen4 by default, Muse Glimmer 1.5 30B, and fixes. [What changed](CHANGELOG.md#222)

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

Then chat with it in a second terminal with `docker exec -it ruby ruby-harness`, or point any OpenAI client at `http://127.0.0.1:8080/v1`.

- [Full quickstart](docs/quickstart.md): Qwen4-35B-A3B, 16 GB cards, every setting, and building it yourself
- [App setup](docs/clients.md): Open WebUI, SillyTavern, pi, Claude Code and the OpenAI SDK

I develop and test on MI50 32 GB cards, and a user runs two Radeon Pro VII 16 GB. The MI60 and Radeon VII have the same chip but are untested.

## Speed on the MI50

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/headline-dark.svg">
  <img alt="Ruby vs llama.cpp, decode and prefill speed, same card and file" src="bench/charts/headline-light.svg" width="100%">
</picture>

One MI50 32 GB, both engines on the same card and file, 190 W cap. The Qwen4 rows are Ruby 2.1.3 with MTP. [How the numbers were measured](docs/faq.md#how-were-the-numbers-measured)

Click a model for its files, largest first. Speeds are tokens a second, with the speed-up over llama.cpp in brackets. Lower KLD means closer agreement with llama.cpp. The Qwen3.5 rows were measured at 150 W, and Flint and Clef-2 were tested separately.

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 7 quants · up to 2.7× llama.cpp · 1M context</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| UD-Q5_K_XL | 43.2 GB | 109.9 (1.8×) | 132.7 (2.2×) | 1606 (1.4×) | 0.0176 (0.0187) |
| **UD-Q4_K_XL** | 36.2 GB | **127.2 (2.1×)** | **160.9 (2.7×)** | **1807 (1.6×)** | 0.0164 (0.0176) |
| UD-Q4_K_M | 35.2 GB | 121.3 (2.0×) | 152.5 (2.6×) | 1748 (1.6×) | 0.0166 (0.0183) |
| UD-IQ4_XS | 32.0 GB | 87.7 (1.5×) | 122.6 (2.1×) | 1649 (1.5×) | 0.0185 (0.0190) |
| UD-Q3_K_XL | 30.9 GB | 99.9 (1.8×) | 138.1 (2.4×) | 1767 (1.7×) | 0.0129 (0.0126) |
| UD-IQ3_XXS | 28.7 GB | 104.4 (1.9×) | 133.3 (2.5×) | 1742 (1.8×) | 0.0109 (0.0108) |
| UD-IQ2_M | 26.6 GB | 80.7 (1.5×) | 111.2 (2.1×) | 1166 (1.2×) | 0.0106 (0.0112) |

Against upstream llama.cpp (54 to 60 tok/s decode). Prefill is Ruby 2.1 (cool card, release image) for IQ2_M, IQ3_XXS, IQ4_XS and Q4_K_XL, and 2.0 for the other three. Sizes are both file parts; the per-layer embeddings part stays
in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1); every quant is within it. Context to 1M tokens, logs, and the memory table:
[models/qwen4-35b-a3b](models/qwen4-35b-a3b/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle">&nbsp;<b>Clef-2</b> · Q4_K_M · decision scoring · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Weights on GPU <img width="1000" height="0"> | Projector <img width="1000" height="0"> | Context tested <img width="1000" height="0"> | Labels matched <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 33.01 GB | 20.89 GB | BF16 · 903 MB | 32,768 | 39/39 |

Clef scores supplied choices with one inference at a time. The reference check includes a repeated record. The context, image and video checks ran separately. [SystemOne API](models/clef-2/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6a7166893cf1b834b1a7dfff/B8aWcllku8aYdub8_vi2A.png" alt="RecursiveSI" width="20" height="20" align="absmiddle">&nbsp;<b>Flint 40B</b> · UD-Q4_K_XL · one slot · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-Q4_K_XL** | 25.05 GB | 123.8¹ | No head | Unmeasured | 0.252635 |

¹ Median tok/s across 523 logged generations in the single-slot agent and tool run with `G9_FLINT_SPEC=7`, including failed tasks. The prompts and generation lengths varied. This is a different workload from Qwen plain decode. Flint missed the quality target and can repeat tool calls. [Setup and limits](models/flint/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" alt="Meta" width="20" height="20" align="absmiddle">&nbsp;<b>Muse Glimmer 1.5 30B</b> · Q4_K_M · one slot · text and still images</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with DFlash-2 <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 19.25 GB | Not measured yet | Not measured yet | Not measured yet | Not measured yet |

Runs on one card, or on two with `G9_TSPLIT=0,1`. The optional DFlash-2 drafter is 1.88 GB and runs on the first card. Still images need the 3.85 GB BF16 projector, which runs on the CPU.
On two cards, greedy replies were the same with and without the drafter. [Docker example and limits](docs/muse-glimmer.md)

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the engine, DFlash-2, ATEM chat and vision contributions (#60–63).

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
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.8-27B</b> · text and images · up to 1.9× llama.cpp-gfx906</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| Huihui abliterated UD-DW-Q4_K_M | 16.6 GB | 34.9 (1.15×) ¹ | 43.5 ¹ | 279 ¹ | 0.00045 |
| **unsloth UD-IQ3_XXS** | 10.9 GB | **38.9 (1.28×)** | **57.6 (1.90×)** | **336 (1.43×)** | 0.00052 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10.1 GB | 38.7 (1.32×) ¹ | 48.0 ¹ | 287 ¹ | 0.00045 |
| ISTA-DASLab GSQ-RCO IQ2_S | 9.3 GB | 39.0 (1.29×) | 47.3 ¹ | 289 (1.25×) | 0.00033 |

Against llama.cpp-gfx906 (llama.cpp with the gfx906 kernels from
[mi50-playground](https://github.com/G0ldd1/mi50-playground)); its MTP drafts nothing on this file, so its plain
decode (30.3 tok/s) is the comparison. An 8K prompt, sustained, prefills at 289 tok/s (1.50×) on UD-IQ3_XXS. MTP speed depends on the text: the number above is a prose prompt; a code
prompt gives 55.1. ¹ Measured on development builds (2026-11-30 to 12-02) against llama.cpp-gfx906 numbers from an
earlier session. Details: [models/qwen3.8-27b](models/qwen3.8-27b/README.md); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-9B</b> · IQ4_XS · 104.5 tok/s · 8 slots</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 5.17 GB | 104.5 | Not measured yet | 930.6 | 0.000662 |

All 48 replies matched the single-worker run with eight slots at 8,192 tokens each under a 16 GiB software limit. Image and video tests used a separate 922 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-4B</b> · IQ4_XS · 162.5 tok/s · 8 slots</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 2.48 GB | 162.5 | Not measured yet | 1704.3 | 0.001308 |

All 48 replies matched the single-worker run with eight slots at 8,192 tokens each under a 16 GiB software limit. Image and video tests used a separate 676 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

[Historical benchmark logs](bench/README.md) · [2.2.2 results](bench/2.2.2.md) · [2.2.0 results](bench/2.2.0.md) · [Releases](https://github.com/G0ldd1/ruby-gfx906/releases) · [Changelog](CHANGELOG.md)

## What Ruby does

- **Models:** Qwen4-35B-A3B (text, images, video, MTP; 7 UD quants), Qwen3.8-27B (text, images, video, MTP),
  [Qwen3.5 9B and 4B](models/qwen3.5/README.md) (text, images and video),
  [Muse Glimmer 1.5 30B](docs/muse-glimmer.md) (text and still images, one request at a time) and
  Inkling 2 Mini (text and still images), plus [7 tested fine-tunes](docs/fine-tunes.md)
- **Experimental:** [Flint 40B](models/flint/README.md) for single-slot text and [Clef-2](models/clef-2/README.md) for decisions
- **GPUs:** one or two gfx906 cards ([docs/multi-gpu.md](docs/multi-gpu.md))
- **Speculative decoding:** MTP, and DFlash-2 on Muse Glimmer, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI, Ollama and Anthropic APIs, streaming, tool calls, thinking, structured output, embeddings,
  reranking, `/metrics`
- **Context:** up to 262K, with an f16 or q8_0 KV cache; Qwen4-35B-A3B up to 1M with the KV cache in host RAM
- **Fit check:** Ruby checks that the model fits before it loads, lowers the default 32K context if it has to, and says
  what to change when something doesn't
- **Docker:** a prebuilt image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver
- **Images and video:** start Ruby with the model's vision projector ([images](docs/qwen4-vision.md), [video](docs/video.md))
- **Model management:** `ruby pull` picks and downloads the right file for your cards, and `ruby serve` puts every model behind
  one port ([docs/models.md](docs/models.md))
- **[Ruby-Harness](harness/README.md):** a terminal chat with file, picture and command tools that asks before it changes anything

## Two GPUs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v213-gpus-dark.svg">
  <img alt="Ruby 2.1.3: one Qwen4 chat on two cards against one: an 8K prompt 2073 vs 1717 tok/s, chat 189 vs 159, edits 390 vs 305. With a copy on each card, 8 chats write 567 tok/s in total." src="assets/v213-gpus-light.svg" width="100%">
</picture>

Two MI50 32 GB at 190 W with Ruby 2.1.3. Everything here is optional; without it Ruby uses one card.

- **Row split:** one Qwen4 chat runs faster. Needs two 32 GB cards.
- **Tensor split:** one Qwen3.8-27B chat runs faster.
- **Layer split:** for long prompts, several chats, or a model too big for one card. Use this one on two 16 GB cards.
- **A copy on each card:** the most speed in total with several chats.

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
