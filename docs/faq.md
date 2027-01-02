# Ruby FAQ: LLMs on the MI50, MI60, Radeon VII and Radeon Pro VII

Something broken? See [troubleshooting](troubleshooting.md) first.

- [Which model file should I download?](#which-model-file-should-i-download)
- [Does it work on my GPU?](#does-it-work-on-my-gpu)
- [Can I use two or more GPUs?](#can-i-use-two-or-more-gpus)
- [Can it offload to system RAM?](#can-it-offload-to-system-ram)
- [Which apps work with it?](#which-apps-work-with-it)
- [Will my fine-tune work?](#will-my-fine-tune-work)
- [Docker or native?](#docker-or-native)
- [Why does going back to an earlier chat read the whole prompt again?](#why-does-going-back-to-an-earlier-chat-read-the-whole-prompt-again)
- [How were the numbers measured?](#how-were-the-numbers-measured)
- [How does it compare with llama.cpp?](#how-does-it-compare-with-llamacpp)
- [How does it compare with other engines?](#how-does-it-compare-with-other-engines)

## Which model file should I download?

For several agents on a 16 GB card, see [Qwen3.5 9B and 4B](../models/qwen3.5/README.md). Both passed eight-worker tests with a 16 GiB software limit.

| Card | Model | File |
|---|---|---|
| 32 GB | **Qwen4-35B-A3B** | UD-Q4_K_XL, both parts (36 GB on disk: 24.5 GB goes on the GPU, the 11.5 GB of per-layer embeddings stay in system RAM) from [this version of unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL): 139 tok/s, 2.0× llama.cpp, and 257 with MTP |
| 16 GB | Qwen3.8-27B | `Qwen3.8-27B-UD-IQ3_XXS.gguf` (11 GB) from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), with `--kv q8_0` |
| 32 GB | Qwen3.8-27B | The same UD-IQ3_XXS, or Q4_K_M (16.6 GB) for a little more quality |
| 32 GB | Inkling 2 Mini | UD-Q4_K_XL (17.6 GB) |

- UD-IQ3_XXS is the file most numbers in this repo use, and it includes the MTP head that makes decoding faster.
- On a 16 GB card, UD-IQ2_S (8.4 GB) leaves room for more context, at some cost in quality.
  [Troubleshooting](troubleshooting.md#16-gb-and-32-gb-cards) has the context that fits each one.
- For images, also download the vision projector (`mmproj-BF16.gguf` on the same page) and pass it with `--mmproj` (Docker:
  `MMPROJ`). `ruby pull` fetches it for the Qwen models. Keep the projectors of different models apart: they share that name.
- To check a file before you load it, run `g9-info MODEL.gguf`. It shows the architecture, whether the MTP head is
  there, and any matrix in a quant type Ruby can't run.

## Does it work on my GPU?

Only on gfx906: Instinct MI50 and MI60, Radeon VII, Radeon Pro VII. Ruby's GPU code is written for this one chip,
so other AMD GPUs (RDNA, CDNA 2/3, gfx908 and newer) and NVIDIA GPUs won't run it. For those, use llama.cpp.

Ruby is developed and tested on Instinct MI50 32 GB cards. A user runs it on two Radeon Pro VII 16 GB
([#22](https://github.com/G0ldd1/ruby-gfx906/issues/22)). The MI60 and Radeon VII have the same chip, but I haven't
tested them. Results from those cards are welcome in
[Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions).

## Can I use two or more GPUs?

Two, yes. The layer split (`-e G9_SPLIT=1,0`) puts the first layers on one card and the rest on the other; replies are
the same as on one card, long prompts and several chats at once get faster, and it is the mode for two 16 GB cards.
The tensor split (`-e G9_TSPLIT=0,1`) is an opt-in for Qwen3.8-27B and Muse Glimmer that makes a single chat faster; it is not available
for Qwen4. On two 32 GB cards, the row split (`-e G9_RSPLIT=0,1`) makes a single Qwen4 chat faster, and `-e G9_CARDS=0,1` puts
a whole copy on each card for several chats at once. See [multi-gpu.md](multi-gpu.md). More than two cards: the layer
split takes three or four (`-e G9_SPLIT=2,1,0`); the other modes take two.

## Can it offload to system RAM?

Not the layers: those have to fit on the GPU. Decoding reads them for every token, and PCIe is far slower than the card's
memory, so offloading would cost most of the speed. Ruby checks the model fits before it loads and tells you what to
change if it doesn't. If you need offload, llama.cpp has it.

Two parts of Qwen4-35B-A3B do use system RAM: its n-gram table always (11.5 GB for UD-Q4_K_XL), and the KV cache if you
set `G9_KV_HOST=1` ([context and memory](../models/qwen4-35b-a3b/README.md#context-and-memory)).

## Which apps work with it?

Any app that speaks the OpenAI, Ollama, Anthropic or Gemini API. OpenAI apps use `http://127.0.0.1:8080/v1`, most others `http://127.0.0.1:8080`.
[docs/clients.md](clients.md) has settings for Open WebUI, SillyTavern, pi, Codex, Claude Code, opencode, Gemini CLI and the SDKs, and lists the
parts of the API that aren't there.

## Will my fine-tune work?

Any GGUF of a Qwen3.8-27B or Inkling 2 Mini fine-tune should work, as long as it keeps the architecture and uses
quant types Ruby supports. `g9-info MODEL.gguf` checks both. Fine-tunes measured so far are in
[fine-tunes](fine-tunes.md), for example Caveling 2 Mini.

Qwen4-35B-A3B needs a 32 GB card or two 16 GB cards; 7 of its UD quants are tested (see its page). [Agnes 3.1 Flash](../models/agnes-3.1-flash/README.md) is the same kind of model with 48 layers. [Qwen3.5 9B and
4B](../models/qwen3.5/README.md) work too. [Muse Glimmer 1.5 30B](muse-glimmer.md) supports text and still images on one or two cards. [NemoChonk](../models/nemochonk/README.md) and [Nemotron Cascade-3](../models/nemotron-cascade3/README.md) run one text chat on a 32 GB card, and so does [Gemma 4 26B-A4B](../models/gemma4/README.md). [Nemotron-Labs-Dory2.0-4B](../models/dory2/README.md) runs up to 8 chats on one card, with pictures from the Omni files. [Flint 40B](../models/flint/README.md) and
[Clef-2](../models/clef-2/README.md) are experimental. Other architectures are not supported.

## Docker or native?

Docker, unless you already have a ROCm with gfx906 support. Official ROCm has dropped gfx906; the Docker image
brings a community ROCm 7.14 build that still has it, so the host only needs the `amdgpu` driver.
[docs/quickstart.md](quickstart.md) has the steps. A prebuilt image is on GHCR
(`docker pull ghcr.io/g0ldd1/ruby-gfx906:latest`); building it yourself tunes the CPU side for your own CPU.

Ruby is developed on Linux. Windows and WSL are untested.

## Why does going back to an earlier chat read the whole prompt again?

Ruby reuses the part of a prompt that the slot already holds: a follow-up turn in the same chat, or a regenerated
reply, starts where the shared part ends. A slot holds one conversation at a time, and a Qwen model's saved state
keeps its recurrent layers, so once another chat has used the slot the earlier chat is read again from the start.

Since 2.1, `--chat-resume MB` (Docker: `-e G9_CHAT_RESUME_MB=4096`) fixes that for the Qwen models and, since 2.2.3, Muse Glimmer: when a slot moves to
another conversation, the one it leaves is kept within the host RAM budget (in MiB), and going back to it restores it instead of
reading it again (a 12K-token Qwen4 chat: 13.4 s -> 0.9 s to the first word). Each kept chat costs host RAM (the
server logs how much, e.g. about 1.4 GB for a 16K-token Qwen3.8-27B chat); the oldest goes first when the budget is
full. `--sys-checkpoint` (`G9_SYS_CHECKPOINT=1`) helps new chats that share a long system prompt and tools.
`--base-cache MB` keeps those apart from the chats, on the disk too ([Base prompts](base-prompts.md)).
Before 2.2.2, a Qwen4 slot that had read an image stopped saving text chats until a restart. Chat resume is off with `G9_KV_HOST=1`, a two-card split and image prompts. On a layer split `G9_SPLIT_RESUME=1` turns it
on ([env.md](env.md)).

More slots also keep chats warm: `-e SLOTS=4` (or `--slots 4`), and a request goes to the slot whose conversation
matches it the longest. Each slot needs its own KV cache, so less context fits. A reply goes on while another slot
reads its prompt: on Qwen4 side by side (`G9_READ_CUS`), else in turns (`G9_DECODE_SHARE`, see [env.md](env.md)). MTP stays on while
one reply is being written; several at once use it or batched steps, whichever is faster.

## How were the numbers measured?

[bench/results.csv](../bench/results.csv) has the runs up to Ruby 2.1.3, with the date, the commit, the file, the power cap,
the KLD against llama.cpp, and a llama.cpp baseline on the same file. The 2.2.0 release checks are in [bench/2.2.0.md](../bench/2.2.0.md).
The README's tables are Ruby 2.2.2 and upstream llama.cpp on the same card and files, measured from 22 to 24 December 2026: 256 tokens written, or a 512-token prompt after a warm-up pass (1,556 tokens on Inkling),
the middle of three runs. llama.cpp's figure is its best run. The figures marked Ruby 2.2.5 were measured on 1 January 2027: NemoChonk, Nemotron Cascade-3, Muse Glimmer and UD-Q4_K_XL's prompt speed. Agnes 3.1 Flash was measured on 2 January 2027 with 2.2.6. Gemma 4's figures and Cascade-3's writing speed are MivraDev's.
[bench/README.md](../bench/README.md) lists the results and the method: an idle GPU, a cool-down, one warm-up run,
then two measured runs. [CONTRIBUTING.md](../CONTRIBUTING.md) has the full protocol.

The published speeds come from a cool card. A card that runs hot for a long time clocks down; see
[troubleshooting](troubleshooting.md#it-is-slower-than-expected).

## How does it compare with llama.cpp?

On Qwen4-35B-A3B (UD-Q4_K_XL, one MI50 32 GB) Ruby 2.2.2 writes at 257 tok/s with MTP, 3.7×
llama.cpp, and 139 tok/s without, 2.0×. Ruby 2.2.5 reads prompts at 2,207 tok/s, 2.0×. Ruby loads the same GGUF files. Every kernel has to pass a KLD check against a llama.cpp reference on the same file
before it ships, so the output should match llama.cpp's closely. The speed-ups are in
the [README](../README.md#speed-on-the-mi50).

Use llama.cpp for other models, other GPUs, more than four GPUs or CPU offload. Use Ruby for Qwen4-35B-A3B, Agnes 3.1 Flash, Qwen3.8-27B,
Qwen3.5 9B and 4B, Muse Glimmer, NemoChonk, Nemotron Cascade-3, Gemma 4 26B-A4B or Inkling 2 Mini on gfx906 cards.

## How does it compare with other engines?

Ruby writes faster than upstream llama.cpp on the models below, on the same card and GGUF file. llama.cpp reads prompts faster on Inkling 2 Mini IQ3_S
(a [known issue](https://github.com/G0ldd1/ruby-gfx906/issues/24)) and about as fast on Nemotron Cascade-3. The [README](../README.md#models) has every file. Clef-2 isn't compared. At 150 W:

<!-- speeds: engines, from models/speeds.json by scripts/readme.py -->
| Model | Against | Ruby | Other engine | Ruby version |
|---|---|--:|--:|--:|
| NemoChonk Nano 95B-A7B UD-IQ2_XXS | upstream llama.cpp, decode | 67.1 tok/s (79.1 with MTP) | 55.1 tok/s | 2.2.5 |
| NemoChonk Nano 95B-A7B UD-IQ2_XXS | upstream llama.cpp, prefill 512 | 616 tok/s | 501 tok/s | 2.2.5 |
| Agnes 3.1 Flash 42B-A4B Q4_K_M | upstream llama.cpp, decode | 114 tok/s (178 with MTP) | 50.5 tok/s | 2.2.6 |
| Agnes 3.1 Flash 42B-A4B Q4_K_M | upstream llama.cpp, prefill 512 | 1,738 tok/s | 849 tok/s | 2.2.6 |
| Qwen4-35B-A3B UD-Q4_K_XL | upstream llama.cpp, decode | 139 tok/s (257 with MTP) | 69.4 tok/s | 2.2.2 |
| Qwen4-35B-A3B UD-Q4_K_XL | upstream llama.cpp, prefill 512 | 2,207 tok/s | 1,102 tok/s | 2.2.5 |
| Nemotron-Labs-Cascade-3 30B-A3B IQ4_NL | upstream llama.cpp, decode, measured by MivraDev | 194 tok/s | 111 tok/s | 2.2.6 |
| Nemotron-Labs-Cascade-3 30B-A3B IQ4_NL | upstream llama.cpp, prefill 512 | 1,039 tok/s | 1,075 tok/s | 2.2.5 |
| Muse Glimmer 1.5 30B Q4_K_M | upstream llama.cpp, decode | 33.6 tok/s (70.1 with DFlash-2) | 24.6 tok/s | 2.2.5 |
| Muse Glimmer 1.5 30B Q4_K_M | upstream llama.cpp, prefill 512 | 412 tok/s | 273 tok/s | 2.2.5 |
| Qwen3.8-27B unsloth UD-IQ3_XXS | upstream llama.cpp, decode | 36.7 tok/s (58.8 with MTP) | 18.9 tok/s | 2.2.2 |
| Qwen3.8-27B unsloth UD-IQ3_XXS | upstream llama.cpp, prefill 512 | 307 tok/s | 211 tok/s | 2.2.2 |
| Qwen3.8-27B unsloth UD-IQ3_XXS | llama.cpp-gfx906 (mi50-playground kernels), decode, older run at 190 W | 38.9 tok/s (57.6 with MTP) | 30.3 tok/s | – |
| Gemma 4 26B-A4B unsloth UD-Q4_K_XL | upstream llama.cpp, decode, measured by MivraDev | 129 tok/s (259 with MTP) | 80.8 tok/s | 2.2.6 |
| Gemma 4 26B-A4B unsloth UD-Q4_K_XL | upstream llama.cpp, prefill 512, measured by MivraDev | 1,735 tok/s | 1,319 tok/s | 2.2.6 |
| Gemma 4 26B-A4B unsloth UD-Q4_K_XL | upstream llama.cpp, both with the MTP head, measured by MivraDev | 259 tok/s | 135 tok/s | 2.2.6 |
| Inkling 2 Mini unsloth UD-Q4_K_XL | upstream llama.cpp, decode | 92.4 tok/s | 42.2 tok/s | 2.2.2 |
| Inkling 2 Mini unsloth UD-Q4_K_XL | upstream llama.cpp, prefill 1.5K | 642 tok/s | 476 tok/s | 2.2.2 |
| Qwen3.5-9B IQ4_XS | upstream llama.cpp, decode | 104 tok/s (141 with MTP) | 85.8 tok/s | 2.2.2 |
| Qwen3.5-9B IQ4_XS | upstream llama.cpp, prefill 512 | 921 tok/s | 844 tok/s | 2.2.2 |
| Qwen3.5-4B IQ4_XS | upstream llama.cpp, decode | 164 tok/s (210 with MTP) | 115 tok/s | 2.2.2 |
<!-- speeds: end of engines -->

Apart from Gemma 4, the figures with MTP are against llama.cpp without speculative decoding. Users have measured both with MTP: on two
Radeon Pro VII, Ruby 114-120 tok/s against llama.cpp's 57-58 ([#22](https://github.com/G0ldd1/ruby-gfx906/issues/22));
on one MI50 with a GSQ-RCO IQ3_XXS file, Ruby 128.5 against 71.0, but there llama.cpp's prefill was faster
([#23](https://github.com/G0ldd1/ruby-gfx906/discussions/23)). On the Qwen models a first image is also slower when the card has no room for Ruby's vision encoder, which then runs on the CPU; the log says so.

Not measured yet on the same card and file: Strata, the vLLM forks for gfx906, other llama.cpp builds for gfx906
(such as iacopPBK's fork) and reinstinct. sixvolts' furnace has been measured on [Gemma 4](../models/gemma4/README.md) only. Some of them publish Qwen4-35B-A3B figures from their
own setups; until I run them side by side I make no claim either way. If you have numbers from one of them on your card, please post them in
[Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions/2).
