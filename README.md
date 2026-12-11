<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
    <img alt="Ruby: fast LLM inference for AMD gfx906 GPUs" src="assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<h3 align="center">An LLM inference engine for AMD gfx906 GPUs (MI50, MI60, Radeon VII).</h3>

<p align="center">
  <a href="docs/quickstart.md"><b>Quickstart</b></a> · <a href="#speed">Speed</a> ·
  <a href="docs/architecture.md">Architecture</a> · <a href="docs/env.md">Settings</a> ·
  <a href="https://github.com/G0ldd1/ruby-gfx906/discussions">Discussions</a>
</p>

<p align="center">
  <img alt="v2.1.0" src="https://img.shields.io/badge/release-v2.1.0-d4143f">
  <img alt="gfx906" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d4143f">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="tested on MI50 32 GB" src="https://img.shields.io/badge/tested%20on-1%20or%202%20MI50%2032%20GB-success">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <img alt="Visitors" src="https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2FG0ldd1%2Fruby-gfx906&label=visitors&icon=github&color=%23d4143f&style=flat&tz=UTC">
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

---

Ruby runs GGUF models on gfx906 with its own GPU kernels: native-quant matvecs, int8 prefill GEMMs, fused Gated
DeltaNet layers, split-K attention and MTP speculative decoding. It repacks the weights losslessly at load and serves
an OpenAI-compatible API.

Every kernel is checked against llama.cpp on the same file with a KLD gate, at short context and at 128K
([results](models/README.md#quality)).

<a href="models/qwen4-35b-a3b/README.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/v2-hero-dark.svg">
    <img alt="New in Ruby 2.0: Qwen4-35B-A3B on one MI50 at 232 tok/s editing (3.5x llama.cpp) and 167 tok/s chat (2.5x) with MTP, 1721 tok/s prefill (1.8x)." src="assets/v2-hero-light.svg" width="100%">
  </picture>
</a>

**Qwen4-35B-A3B on Ruby 2.0**, one MI50 32 GB, UD-Q4_K_XL, through the server with the MTP head file
([mtp-head.md](docs/mtp-head.md)), same session as llama.cpp 15dd330:

| <img width="1000" height="0"> | Chat <img width="1000" height="0"> | Code <img width="1000" height="0"> | Edit <img width="1000" height="0"> | Prefill 512 <img width="1000" height="0"> | Prefill 4K <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| Ruby 2.0 | **167** (2.5x) | **191** (2.8x) | **232** (3.5x) | **1721** (1.8x) | **1579** (1.4x) |
| Ruby 1.1.8 (built-in head) | 153 | 158 | 187 | 1719 | 1573 |
| llama.cpp | 67.4 | 67.6 | 67.0 | 960 | 1150 |

Speed depends on the text: an edit repeats much of its input, so MTP drafts more of it. Several chats at once: about
340 tok/s in total with 8 slots in 2.1 (306 in 2.0). Seven Qwen4 quants are tested, UD-IQ2_M to UD-Q5_K_XL, and context goes up to 1M
tokens with the KV cache in host RAM. Details: [Qwen4-35B-A3B](models/qwen4-35b-a3b/README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v2-vision-dark.svg">
  <img alt="New in Ruby 2.0: images and video for Qwen4-35B-A3B and Qwen3.8-27B, image_url and video_url, an opt-in GPU vision encoder." src="assets/v2-vision-light.svg" width="100%">
</picture>

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/headline-dark.svg">
  <img alt="Ruby vs llama.cpp, decode and prefill speed, same session" src="bench/charts/headline-light.svg" width="100%">
</picture>

One Instinct MI50 32 GB, both engines measured in the same session on the same GGUF file, cool GPU, 190 W cap. Qwen4 rows: Ruby 2.0 through the server with the MTP head file (2026-12-09); the per-quant table below has the v1.1 g9-gen numbers.

Click a model for its quants. Speed is Ruby's, with the speed-up over llama.cpp on the same file in brackets.
Quality is the mean KL divergence against llama.cpp's own output (0 is identical).

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 7 quants · up to 2.7× llama.cpp · 1M context</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| UD-IQ2_M | 26.6 GB | 80.7 (1.5×) | 111.2 (2.1×) | 1158 (1.2×) | 0.0106 (0.0112) |
| UD-IQ3_XXS | 28.7 GB | 104.4 (1.9×) | 133.3 (2.5×) | 1696 (1.8×) | 0.0109 (0.0108) |
| UD-Q3_K_XL | 30.9 GB | 99.9 (1.8×) | 138.1 (2.4×) | 1767 (1.7×) | 0.0129 (0.0126) |
| UD-IQ4_XS | 32.0 GB | 87.7 (1.5×) | 122.6 (2.1×) | 1626 (1.4×) | 0.0185 (0.0190) |
| UD-Q4_K_M | 35.2 GB | 121.3 (2.0×) | 152.5 (2.6×) | 1748 (1.6×) | 0.0166 (0.0183) |
| **UD-Q4_K_XL** | 36.2 GB | **127.2 (2.1×)** | **160.9 (2.7×)** | **1718 (1.5×)** | 0.0164 (0.0176) |
| UD-Q5_K_XL | 43.2 GB | 109.9 (1.8×) | 132.7 (2.2×) | 1606 (1.4×) | 0.0176 (0.0187) |

Against upstream llama.cpp (54 to 60 tok/s decode). Sizes are both file parts; the per-layer embeddings part stays
in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1); every quant is within it. Context to 1M tokens, logs, and the memory table:
[models/qwen4-35b-a3b](models/qwen4-35b-a3b).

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
earlier session. Details: [models/qwen3.8-27b](models/qwen3.8-27b); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;<b>Inkling 2 Mini</b> · up to 3.0× llama.cpp</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.6 GB | **84.1 (2.99×)** | – | **691 (1.55×)** ² | 0.00589 |
| ISTA-DASLab GSQ-RCO IQ3_S | 11.4 GB | 78.1 ¹ | – | – | 0.00532 |

Against upstream llama.cpp (28.1 tok/s decode). ¹ Ruby on a development build (2026-12-02), llama.cpp not measured
with it. ² A 1.5K-token prompt. Inkling has no MTP head. Fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).
Details: [models/inkling-2-mini](models/inkling-2-mini).

</details>

Each model folder has the logs and the scripts to reproduce these numbers; every run over time, with its commit
and notes, is in [bench/](bench/README.md).

## What's in 2.1.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v21-slots-dark.svg">
  <img alt="New in Ruby 2.1: several chats at once. Qwen4-35B-A3B about 285 tok/s in total with 4 slots and 340 with 8, Inkling 2 Mini 156 with 4, every reply identical to running it alone; going back to a chat in 0.9 s with --chat-resume." src="assets/v21-slots-light.svg" width="100%">
</picture>

- **Several chats at once, faster and exact.** Qwen4-35B-A3B decodes its slots in batched kernels: about 285 tok/s
  total with `SLOTS=4` and 340 with `SLOTS=8` on one MI50 (release image, 190 W), every reply identical to running it
  alone. **Inkling 2 Mini gets slots too** (`SLOTS=4`: 156 tok/s total vs 79 for one chat), images included.
- **Seeds you can rely on.** A request with a `seed` gives the same text alone, next to other chats, and with MTP on or
  off. The text for a given seed differs from 2.0.1; temperature 0 is unchanged.
- **Going back to a chat is instant** (opt-in, Qwen): `--chat-resume MB` keeps the conversations a slot lets go in
  host RAM, so returning to one restores it instead of reading it again (a 12K-token Qwen4 chat: 13.4 s -> 0.9 s to
  the first word). `--sys-checkpoint` lets new chats that share a long system prompt and tools skip reading it.
- **Faster:** Qwen4 prefill +5 % (pp512 1808 tok/s), Inkling decode +6 % (same card, same session as 2.0.1).

## What's in 2.0.1

- **Faster Qwen4 MTP without a head file.** `MTP=auto` drafts 1 or 2 tokens a step and copies drafts from the prompt
  when the reply repeats it: an edit through the server 169 -> 209 tok/s, tool calls 170 -> 188 (g9-gen), same text.
  With the 12-07 head file nothing changes. The rest is in the [changelog](CHANGELOG.md).
- **`--edit-checkpoint`** (opt-in, by @AIndoria): agents that edit the last message of a long prompt skip reading it
  again. **Inkling 2 Mini reads still images** (by @AIndoria). A Qwen tool-call parser fix.

## What's in 2.0

- **Two GPUs.** One model across two cards with the layer split (`-e G9_SPLIT=1,0`): replies identical to one card,
  long prompts and several chats at once get faster, and Qwen4-35B-A3B UD-Q4_K_XL fits on two 16 GB cards. For
  Qwen3.8-27B, an opt-in tensor split speeds up a single chat. See [Two GPUs](#two-gpus).
- **Several chats at once on Qwen4.** Up to 8 slots (`SLOTS=8`), each with its own KV cache in host RAM.
- **Video.** `video_url` in a chat for Qwen4-35B-A3B and Qwen3.8-27B; the vision encoder can run on the GPU
  (`G9_VISION_GPU=1`, opt-in). See [Images and video](#images-and-video).
- **More APIs.** Ollama (`/api/chat`, `/api/generate`, `/api/tags`, ...), Anthropic Messages (`/v1/messages`),
  structured output (`response_format`), `logprobs`, a required or named `tool_choice`, `/tokenize`, embeddings and
  reranking (`/v1/embeddings`, `/v1/rerank`). Every endpoint: [docs/api.md](docs/api.md).
- **Sampling.** Server defaults (`--temp`, `--top-p`, `--top-k`, `--min-p`), presence, frequency and repeat
  penalties, and `reasoning_effort` on every model.
- **Model management.** `ruby pull` picks a quant for your cards and downloads it, `ruby serve` runs several models
  behind one port. See [Model management](#model-management).
- **Faster MTP.** A separate MTP head file for Qwen4 ([docs/mtp-head.md](docs/mtp-head.md)) and adaptive draft depth
  on Qwen3.8-27B.
- **Ruby-Harness 2.0.** File and picture attachments, one-file install, `/issue` bug reports. See
  [Ruby-Harness](#ruby-harness).

The 1.x releases are in [CHANGELOG.md](CHANGELOG.md).

Everything Ruby does:

- **Models:** Qwen4-35B-A3B (text, images, video, MTP; 7 UD quants), Qwen3.8-27B (text, images, video, MTP) and
  Inkling 2 Mini (text and still images), plus [7 tested fine-tunes](docs/fine-tunes.md)
- **GPUs:** one or two gfx906 cards ([docs/multi-gpu.md](docs/multi-gpu.md))
- **Speculative decoding:** MTP, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI, Ollama and Anthropic APIs, streaming, tool calls, thinking, structured output, embeddings,
  reranking, `/metrics`
- **Context:** up to 262K, with an f16 or q8_0 KV cache; Qwen4-35B-A3B up to 1M with the KV cache in host RAM
- **Fit check:** Ruby checks that the model fits before it loads, picks the largest context that does, and says
  what to change when something doesn't
- **Docker:** a prebuilt image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver

## Two GPUs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v2-gpus-dark.svg">
  <img alt="Two GPUs, one model: Qwen4-35B-A3B prefill 2320 tok/s on two cards vs 1574 on one; one Qwen4 chat 144 vs 152; one Qwen3.8-27B chat 75 vs 56 with the tensor split." src="assets/v2-gpus-light.svg" width="100%">
</picture>

Ruby runs one model across two cards in two ways:

| <img width="1000" height="0"> | Layer split (`-e G9_SPLIT=1,0`) <img width="1000" height="0"> | Tensor split (`-e G9_TSPLIT=0,1`), opt-in <img width="1000" height="0"> |
|---|---|---|
| Models | Qwen4-35B-A3B, Qwen3.8-27B | Qwen3.8-27B (not Qwen4 in 2.0) |
| Replies | Identical to one card | Within the KLD bound, not byte-identical |
| Faster | Long prompts, several chats at once, models that don't fit one card | A single chat on Qwen3.8-27B |
| Slots | As on one card | At most 4 |
| Two 16 GB cards | Yes, the recommended mode | Not recommended |

A single chat does not get faster with the layer split: each token still passes every layer in turn. The tensor
split is refused on Qwen4 in 2.0 (with several slots its replies differed from solo ones, and with one it was slower
than one card); see [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24). Numbers and settings: [docs/multi-gpu.md](docs/multi-gpu.md).

## Images and video

Qwen4-35B-A3B and Qwen3.8-27B read pictures (`image_url`) and video (`video_url`) when started with their vision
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

## Quickstart

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf --name ruby ghcr.io/g0ldd1/ruby-gfx906:latest
```

Then, in a second terminal, chat with it, tools included: `docker exec -it ruby ruby-harness` (or `chat`). Ruby-Harness
also runs on its own against any OpenAI-compatible server or Anthropic's API ([harness/](harness/README.md)).

For Qwen4-35B-A3B, put both parts of the file in `~/models` and set `MODEL` to the first
(`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`); it needs about 12 GB of free system RAM besides the GPU. For
faster MTP, also put the new MTP head file in the same folder: Ruby picks it up by itself (see
[docs/mtp-head.md](docs/mtp-head.md); download location to be announced).

Then point any OpenAI client at `http://127.0.0.1:8080/v1`. The prebuilt image runs on any x86-64 CPU with AVX. To
tune the CPU side (tokenizer, sampler, image encoder) for your own CPU, build it instead: `docker build -t ruby .` in
a clone of this repo, then use `ruby` as the image name. [docs/quickstart.md](docs/quickstart.md) goes from a
fresh machine to a running server, and [docs/clients.md](docs/clients.md) covers Open WebUI, SillyTavern, pi and the
OpenAI SDK.

Native build, with a ROCm whose rocBLAS includes gfx906 (CMake 3.21 or newer):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build g9-server
build/bin/g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --mtp 1
```

**Hardware:** developed and tested on one and two Instinct MI50 32 GB. A 16 GB card runs Qwen3.8-27B at IQ3_XXS with
about 38K of context (`--kv q8_0`); two 16 GB cards run Qwen4-35B-A3B UD-Q4_K_XL with the layer split (both checked
with a simulated 16 GB limit). Other gfx906 cards should work but are untested.

## What's next

**Known issues, limits and what's planned** are kept in one place: [issue #24](https://github.com/G0ldd1/ruby-gfx906/issues/24). What 2.1.0 changed is in the [changelog](CHANGELOG.md).

## How it works

Ruby repacks the GGUF weights at load, runs decode, prefill and MTP on its own gfx906 kernels, and serves the
result over an OpenAI-compatible API. [How Ruby runs a model](docs/architecture.md) has the diagram and a map of the
code.

## How it's built

<img alt="Every GPU job behind Ruby since 29 November 2026 on two MI50s, by day and by project." src="assets/gpu-work-light.svg" width="100%">

If anyone was curious, this has been my GPU usage mapped. Maybe eventually I can mess around with my own engine 😂

Real recording started on 3 December, when every GPU job began going through a queue that logs it (which card it
used is logged from 5 December; before that the bars are drawn on GPU 0). Everything earlier, from 29 November, is
mapped from the output files the runs left behind (their file times), so those days show when work ran, not how
long a card was busy.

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

Ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) for CPU-side code: the GGUF reader,
tokenizer, chat templates, sampler and image encoder ([details](third_party/README.md)). The GPU kernels are Ruby's
own, built on ggml's quant formats; the decode matvec in `src/kernels/mv_row.inc` is ported from
[mi50-playground](https://github.com/G0ldd1/mi50-playground) and keeps the ggml MIT notice.

## Licence

[MIT](LICENSE)
