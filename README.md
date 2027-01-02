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

**Ruby** is an inference engine for the AMD Instinct MI50 and MI60, Radeon VII and Radeon Pro VII (gfx906). It runs Qwen, Agnes, Muse Glimmer, NemoChonk,
Nemotron Cascade, Inkling and Gemma 4 GGUF files with its own GPU kernels, and ships as a Docker image that speaks the OpenAI, Ollama, Anthropic and Gemini APIs.

It's more than an inference engine. You can [plug in your own](#bring-your-own-engine): Ruby gives it the APIs, tool calls, streaming and apps, and the engine stays yours.

<!-- speeds: chart, from models/speeds.json by scripts/readme.py -->
<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/versus-narrow.svg">
  <img alt="Ruby against llama.cpp on one MI50, tokens per second. Writing: NemoChonk Nano 95B-A7B with MTP 79.1 against 55.1, Agnes 3.1 Flash 42B-A4B with MTP 178 against 50.5, Qwen4-35B-A3B with MTP 257 against 69.4, Nemotron-Labs-Cascade-3 30B-A3B 194 against 111, Muse Glimmer 1.5 30B with DFlash-2 70.1 against 24.6, Qwen3.8-27B with MTP 58.8 against 18.9, Gemma 4 26B-A4B with MTP 259 against 80.8, Inkling 2 Mini 92.4 against 42.2, Qwen3.5-9B 104 against 85.8, Qwen3.5-4B 164 against 115. Reading a prompt: NemoChonk Nano 95B-A7B 616 against 501, Agnes 3.1 Flash 42B-A4B 1,738 against 849, Qwen4-35B-A3B 2,207 against 1,102, Nemotron-Labs-Cascade-3 30B-A3B 1,039 against 1,075, Muse Glimmer 1.5 30B 412 against 273, Qwen3.8-27B 307 against 211, Gemma 4 26B-A4B 1,735 against 1,319, Inkling 2 Mini 642 against 476, Qwen3.5-9B 921 against 844, Qwen3.5-4B 1,714." src="assets/look/versus.svg" width="100%">
</picture>
</p>

Ruby 2.2.6, 2.2.5, 2.2.2 and upstream llama.cpp, one chat on the same MI50 32 GB and the same files, at 150 W. llama.cpp ran without MTP or a drafter. Gemma 4 26B-A4B was measured by MivraDev. Nemotron-Labs-Cascade-3 30B-A3B's writing speed was measured by MivraDev.
[How the numbers were measured](docs/faq.md#how-were-the-numbers-measured)
<!-- speeds: end of chart -->

**New in 2.2.6:** Agnes 3.1 Flash, Hotrod (an optional, faster engine for Qwen4 and Agnes), faster Nemotron Cascade-3 and Gemma 4, a drafter for Inkling, and splits over three and four cards. [What changed](CHANGELOG.md#226)

## Models

Largest first. Speeds are for one chat on one MI50 at 150 W, "against" is upstream llama.cpp without MTP on the same file and card.

<!-- speeds: models, from models/speeds.json by scripts/readme.py -->
| Model | Takes | Writes, tok/s | Against llama.cpp | Reads, tok/s | Against llama.cpp |
|---|---|--:|--:|--:|--:|
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/634c17653d11eaedd88b314d/9OgyfKstSZtbmsmuG8MbU.png" alt="Mistral AI" width="20" height="20" align="absmiddle">&nbsp;[**NemoChonk Nano 95B-A7B**](models/nemochonk/README.md) | text | **79.1** with MTP | 1.4× | **616** | 1.2× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/695fa41c18729d7dc9a21b5c/91L1ZXlyTEwq0iMNLjNgJ.png" alt="Agnes AI" width="20" height="20" align="absmiddle">&nbsp;[**Agnes 3.1 Flash 42B-A4B**](models/agnes-3.1-flash/README.md) | text, images | **178** with MTP | 3.5× | **1,738** | 2.0× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle">&nbsp;[**Clef-2**](models/clef-2/README.md) · experimental | picks from a list of choices | – | – | – | – |
| <img src="assets/look/flint.png" alt="RecursiveSI" width="20" height="20" align="absmiddle">&nbsp;[**Flint 40B**](models/flint/README.md) · experimental | text | **132** | 1.6× | **1,838** | 1.4× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;[**Qwen4-35B-A3B**](models/qwen4-35b-a3b/README.md) | text, images, video | **257** with MTP | 3.7× | **2,207** | 2.0× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/65df9200dc3292a8983e5017/Vs5FPVCH-VZBipV3qKTuy.png" alt="NVIDIA" width="20" height="20" align="absmiddle">&nbsp;[**Nemotron-Labs-Cascade-3 30B-A3B**](models/nemotron-cascade3/README.md) | text | **194** | 1.7× | **1,039** | 1.0× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" alt="Meta" width="20" height="20" align="absmiddle">&nbsp;[**Muse Glimmer 1.5 30B**](docs/muse-glimmer.md) | text, images | **70.1** with DFlash-2 | 2.8× | **412** | 1.5× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;[**Qwen3.8-27B**](models/qwen3.8-27b/README.md) | text, images, video | **58.8** with MTP | 3.1× | **307** | 1.5× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/5dd96eb166059660ed1ee413/WtA3YYitedOr9n02eHfJe.png" alt="Google" width="20" height="20" align="absmiddle">&nbsp;[**Gemma 4 26B-A4B**](models/gemma4/README.md) | text, images | **259** with MTP | 3.2× | **1,735** | 1.3× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;[**Inkling 2 Mini**](models/inkling-2-mini/README.md) | text, images | **92.4** | 2.2× | **642** | 1.3× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;[**Qwen3.5-9B**](models/qwen3.5/README.md) | text, images, video | **104** | 1.2× | **921** | 1.1× |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;[**Qwen3.5-4B**](models/qwen3.5/README.md) | text, images, video | **164** | 1.4× | **1,714** | 1.1× |
<!-- speeds: end of models -->

[7 fine-tunes](docs/fine-tunes.md) are tested too.

### Every file tested

Click a model for its quants, sizes and quality. Brackets show the speed-up over llama.cpp. A lower KLD means closer agreement with it.

<!-- speeds: files, from models/speeds.json by scripts/readme.py -->
<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/634c17653d11eaedd88b314d/9OgyfKstSZtbmsmuG8MbU.png" alt="Mistral AI" width="20" height="20" align="absmiddle">&nbsp;<b>NemoChonk Nano 95B-A7B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-IQ2_XXS** | 26.76 GB | **67.1 (1.2×)** | **79.1 (1.4×)** ¹ | **616 (1.2×)** | 0.002725 |

Ruby 2.2.5, one MI50 at 150 W. ¹ With the separate MTP head file (3.53 GB), average of six tasks of up to 400 tokens. One chat, one 32 GB card. [Setup and limits](models/nemochonk/README.md)

Thanks to [@akashskypatel](https://github.com/akashskypatel) for the engine ([#112](https://github.com/G0ldd1/ruby-gfx906/pull/112)).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/695fa41c18729d7dc9a21b5c/91L1ZXlyTEwq0iMNLjNgJ.png" alt="Agnes AI" width="20" height="20" align="absmiddle">&nbsp;<b>Agnes 3.1 Flash 42B-A4B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 38.7 GB | **114 (2.3×)** | **178 (3.5×)** ¹ | **1,738 (2.0×)** | 0.0087 |

Ruby 2.2.6, one MI50 at 150 W. ¹ With the MTP head in the file, average of six tasks of up to 400 tokens. 26.4 GB goes on the card, the rest stays in system RAM. Several chats, and context to 1M tokens. [Setup and limits](models/agnes-3.1-flash/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle">&nbsp;<b>Clef-2</b> · 1 file · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Weights on GPU <img width="1000" height="0"> | Projector <img width="1000" height="0"> | Context tested <img width="1000" height="0"> | Labels matched <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 33.01 GB | 20.89 GB | BF16 · 903 MB | 32,768 | 39/39 |

Clef scores supplied choices with one inference at a time. The reference check includes a repeated record. The context, image and video checks ran separately. [SystemOne API](models/clef-2/README.md)

</details>

<details>
<summary><img src="assets/look/flint.png" alt="RecursiveSI" width="20" height="20" align="absmiddle">&nbsp;<b>Flint 40B</b> · 1 file · experimental</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-Q4_K_XL** | 25.05 GB | **132 (1.6×)** | No head | **1,838 (1.4×)** | 0.252635 |

Ruby 2.2.2, one MI50 at 150 W. Flint missed the quality target and can repeat tool calls. [Setup and limits](models/flint/README.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 7 files</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| UD-Q5_K_XL | 43.2 GB | 119 (1.8×) | 232 (3.4×) ¹ | 1,598 (1.5×) | 0.0176 (0.0187) |
| **UD-Q4_K_XL** | 36.2 GB | **139 (2.0×)** | **257 (3.7×)** | **2,207 (2.0×)** ² | 0.0164 (0.0176) |
| UD-Q4_K_M | 35.2 GB | 119 (1.7×) | 215 (3.1×) | 1,757 (1.6×) | 0.0166 (0.0183) |
| UD-IQ4_XS | 32.0 GB | 85.7 (1.3×) | 165 (2.4×) | 1,580 (1.5×) | 0.0185 (0.0190) |
| UD-Q3_K_XL | 30.9 GB | 106 (1.8×) | 203 (3.5×) | 1,735 (1.7×) | 0.0129 (0.0126) |
| UD-IQ3_XXS | 28.7 GB | 104 (1.6×) | 197 (3.1×) | 1,646 (1.6×) | 0.0109 (0.0108) |
| UD-IQ2_M | 26.6 GB | 79.2 (1.3×) | 162 (2.7×) | 1,129 (1.2×) | 0.0106 (0.0112) |

Ruby 2.2.2, one MI50 at 150 W. ¹ Ruby 2.2.3. Tasks of up to 400 tokens. ² Ruby 2.2.5. MTP is the average of six tasks with the separate [MTP head](docs/mtp-head.md). Prompts got faster in 2.2.4, so the 2.2.2 prefill speeds are on the low side. Sizes are both file parts; the per-layer embeddings part stays in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1). Context to 1M tokens, logs, and the memory table: [models/qwen4-35b-a3b](models/qwen4-35b-a3b/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/65df9200dc3292a8983e5017/Vs5FPVCH-VZBipV3qKTuy.png" alt="NVIDIA" width="20" height="20" align="absmiddle">&nbsp;<b>Nemotron-Labs-Cascade-3 30B-A3B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_NL** | 18.49 GB | **194 (1.7×)** ¹ | No head | **1,039 (1.0×)** | 0.008871 |

Ruby 2.2.5, one MI50 at 150 W. ¹ Ruby 2.2.6, measured by MivraDev. One chat, one 32 GB card. A reply that repeats part of the chat, such as an edited file, is written at 382 tok/s in Ruby 2.2.6. [Setup and limits](models/nemotron-cascade3/README.md)

Thanks to [@akashskypatel](https://github.com/akashskypatel) for the engine ([#111](https://github.com/G0ldd1/ruby-gfx906/pull/111)).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" alt="Meta" width="20" height="20" align="absmiddle">&nbsp;<b>Muse Glimmer 1.5 30B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with DFlash-2 <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 19.25 GB | **33.6 (1.4×)** | **70.1 (2.8×)** ¹ | **412 (1.5×)** | 0.000772 |

Ruby 2.2.5, one MI50 at 150 W. ¹ The optional DFlash-2 drafter (1.88 GB), average of six tasks of up to 400 tokens: 165 tok/s rewriting a file, 42.3 on prose. On two cards, set `G9_TSPLIT=0,1`. Still images need the 3.85 GB BF16 projector. [Docker example and limits](docs/muse-glimmer.md)

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the engine, DFlash-2, ATEM chat and vision contributions (#60–63).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.8-27B</b> · 4 files</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| Huihui abliterated UD-DW-Q4_K_M | 16.6 GB | 31.7 (1.3×) | 45.4 (1.9×) | 280 (1.2×) | 0.00045 |
| **unsloth UD-IQ3_XXS** | 10.9 GB | **36.7 (1.9×)** | **58.8 (3.1×)** | **307 (1.5×)** | 0.00052 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10.1 GB | 36.9 (1.9×) | 48.0 ¹ | 302 (1.8×) | 0.00045 |
| ISTA-DASLab GSQ-RCO IQ2_S | 9.3 GB | 36.7 (1.8×) | 47.3 ¹ | 302 (2.0×) | 0.00033 |

Ruby 2.2.2, one MI50 at 150 W. ¹ Older runs on development builds, 30 November to 2 December. The other MTP speeds are averages of six tasks of up to 400 tokens, with the head inside the file. llama.cpp with the gfx906 kernels from [mi50-playground](https://github.com/G0ldd1/mi50-playground) is faster than upstream here: 30.3 tok/s on UD-IQ3_XXS at 190 W, where Ruby ran at 38.9. Details: [models/qwen3.8-27b](models/qwen3.8-27b/README.md); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/5dd96eb166059660ed1ee413/WtA3YYitedOr9n02eHfJe.png" alt="Google" width="20" height="20" align="absmiddle">&nbsp;<b>Gemma 4 26B-A4B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.0 GB | **129 (1.6×)** | **259 (3.2×)** ¹ | **1,735 (1.3×)** | 0.317 (0.354) |

Ruby 2.2.6, one MI50 at 150 W, measured by MivraDev. ¹ With the separate MTP head file, six prompts in all: 366 tok/s rewriting a text, 185 on prose. llama.cpp can use the head too: 135 tok/s, so Ruby is 1.9× as fast then. Quality in brackets is llama.cpp's own noise. One chat, one 32 GB card. Images need the separate projector. [Setup and limits](models/gemma4/README.md)

Thanks to [@MivraDev](https://github.com/MivraDev) for the engine ([#144](https://github.com/G0ldd1/ruby-gfx906/pull/144)).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;<b>Inkling 2 Mini</b> · 2 files</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (1.5K) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.6 GB | **92.4 (2.2×)** | No head | **642 (1.3×)** | 0.00589 |
| ISTA-DASLab GSQ-RCO IQ3_S | 11.4 GB | 80.5 (1.8×) | No head | 244 (0.5×) ¹ | 0.00532 |

Ruby 2.2.2, one MI50 at 150 W. ¹ Slow prompts on this file are a [known issue](https://github.com/G0ldd1/ruby-gfx906/issues/24). Prefill is a 1.5K-token prompt. With an optional [DFlash2 drafter](models/inkling-2-mini/README.md#faster-writing-with-a-dflash2-drafter), Ruby 2.2.6 writes a story at 110 tok/s instead of 93 and maths at 166 instead of 94 (UD-Q4_K_XL, measured by MivraDev). Fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md). Details: [models/inkling-2-mini](models/inkling-2-mini/README.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-9B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 5.17 GB | **104 (1.2×)** | **141 (1.6×)** ¹ | **921 (1.1×)** | 0.000662 |

Ruby 2.2.2, one MI50 at 150 W. ¹ With a separate MTP head file, which isn't published yet. Images and video need the separate 922 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.5-4B</b> · 1 file</summary>

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_XS** | 2.48 GB | **164 (1.4×)** | **210 (1.8×)** ¹ | **1,714 (1.1×)** | 0.001308 |

Ruby 2.2.2, one MI50 at 150 W. ¹ With a separate MTP head file, which isn't published yet. Images and video need the separate 676 MB BF16 projector. [Setup](models/qwen3.5/README.md) · [Measurements](bench/2.2.0.md)

</details>
<!-- speeds: end of files -->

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
- [App setup](docs/clients.md): Open WebUI, SillyTavern, pi, Codex, Claude Code, opencode, Gemini CLI and the SDKs

I develop and test on MI50 32 GB cards, and a user runs two Radeon Pro VII 16 GB. The MI60 and Radeon VII have the same chip but are untested.

## Speed on the MI50

The chart at the top has every model against llama.cpp. This is Qwen4-35B-A3B task by task, because drafting helps some texts more than others:

<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/hero-narrow.svg">
  <img alt="Qwen4-35B-A3B on one MI50 in tokens per second: editing 349 against 67 in llama.cpp, code 233 against 68, chat 172 against 67, all six tasks 257 against 224 in Ruby 2.2.1" src="assets/look/hero.svg" width="100%">
</picture>
</p>

UD-Q4_K_XL, one chat on an MI50 32 GB. Ruby 2.2.2 ran at 150 W with its [MTP head](docs/mtp-head.md). llama.cpp ran without one, at 190 W and with other prompts, on 9 December.
[Settings and all six tasks](bench/2.2.2.md)

**Want it faster?** [Hotrod](engines/hotrod/README.md) is a second engine for this file, off unless you start the server with `--engine hotrod`. On longer replies it wrote 396 tok/s
over the same kind of six tasks, where Ruby's own engine wrote 248, with the same text. It runs Agnes 3.1 Flash too: 295 tok/s instead of 209. It's for one chat on one MI50 32 GB.

[2.2.2 results](bench/2.2.2.md) · [2.2.0 results](bench/2.2.0.md) · [Releases](https://github.com/G0ldd1/ruby-gfx906/releases) · [Changelog](CHANGELOG.md)

## What Ruby does

- **Images and video:** send pictures or clips along with your message ([images](docs/qwen4-vision.md), [video](docs/video.md))
- **Several chats at once:** up to 8 on one card, each with its own context
- **Long context:** up to 262K, or 1M on Qwen4-35B-A3B and Agnes 3.1 Flash with enough system RAM
- **Tools and JSON:** tool calls, thinking and structured output, plus embeddings and reranking
- **Your apps:** OpenAI, Ollama, Anthropic and Gemini APIs, so Open WebUI, SillyTavern, Codex and Claude Code [connect to it](docs/clients.md)
- **The right file:** [`ruby pull`](docs/models.md) picks one for your card, and Ruby checks that it fits before loading
- **Help with setup:** [`ruby`](docs/utilities.md) shows what fits your cards, sets up your coding agent and finds problems
- **LoRA adapters:** [add one](docs/adapters.md) to a Qwen model while it loads
- **A terminal chat:** [Ruby-Harness](harness/README.md) works with files, pictures and commands, and asks before it changes anything

## Bring your own engine

Written a faster engine for a model? Put it in front of Ruby's. You write the part that runs the model, and Ruby does the rest:

- **Every chat model Ruby runs:** Qwen, Muse Glimmer, NemoChonk, Nemotron Cascade-3, Inkling, Gemma 4 and Flint
- **Everything around it:** the four APIs, chat templates, tool calls, streaming, stop strings, the queue and every app that connects to Ruby
- **Your engine stays yours:** it lives in its own folder with its own code and licence, and you decide where and whether to publish it
- **You stay in control:** you choose which files and cards it takes, and it can keep its own generation loop
- **A safety net:** if it doesn't take a file or fails to load, Ruby's own engine runs instead

[Hotrod](engines/hotrod/README.md), the faster engine for Qwen4 and Agnes that comes with Ruby, is built this way, and its code is open. An engine can also take pictures, a layer split over two cards and very long contexts.
LoRA adapters always use Ruby's own engine. I've tested plug-ins on a card with Qwen4, and on the CPU with the other models and with an engine's own generation loop.

[How to plug one in](docs/engine-slot.md)

## Two GPUs

<p>
<picture>
  <source media="(max-width: 600px)" srcset="assets/look/two-gpus-narrow.svg">
  <img alt="One Qwen4 chat on two cards against one: edits 390 against 305 tokens a second, reading an 8K prompt 2073 against 1717, chat 189 against 159" src="assets/look/two-gpus.svg" width="100%">
</picture>
</p>

Two MI50 32 GB at 190 W with Ruby 2.1.3. Everything here is optional; without it Ruby uses one card.

- **Row split:** one Qwen4 chat runs faster, on two 32 GB cards. NemoChonk can use it too, for files that don't fit one card.
- **Tensor split:** one Qwen3.8-27B chat runs faster.
- **Layer split:** for long prompts, several chats, or a model too big for one card. Use this one on two 16 GB cards. It also takes three or four cards.
- **A copy on each card:** the most speed in total with several chats: 567 tok/s across 8.

[Which one to use, settings and numbers](docs/multi-gpu.md)

## Docs

- **Use it:** [models](docs/models.md) · [`ruby` commands](docs/utilities.md) · [apps](docs/clients.md) · [API](docs/api.md) · [settings](docs/env.md)
- **Make it yours:** [LoRA adapters](docs/adapters.md) · [chat templates](docs/chat-templates.md) · [fine-tunes](docs/fine-tunes.md) · [plug in an engine, with its own generation loop if it has one](docs/engine-slot.md)
- **Understand it:** [how Ruby runs a model](docs/architecture.md) · [quality against llama.cpp](models/README.md#quality) · [benchmarks](bench/README.md)
- **Everything:** [all the docs](docs/README.md)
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
