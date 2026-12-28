# Quickstart: your first model in about 5 minutes

This gets Qwen3.8-27B answering on an OpenAI-compatible API, using Docker. The model download is 11 GB.

## 1. What you need

- A gfx906 card. I test on Instinct MI50 32 GB cards, and a user runs two Radeon Pro VII 16 GB. The MI60 and Radeon VII are
  the same chip and should work but are untested (a report in Discussions helps). I check 16 GB with a simulated limit only.
- Linux with the `amdgpu` driver (any recent kernel has it) and Docker. No ROCm install is needed on the host:
  the container brings its own.

Check that the card is visible:

```bash
ls /dev/kfd && cat /sys/class/drm/card*/device/vendor   # /dev/kfd exists, 0x1002 = AMD
```

## 2. Get the image

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
docker tag ghcr.io/g0ldd1/ruby-gfx906:latest ruby
```

The prebuilt image runs on any x86-64 CPU with AVX. To tune the CPU side for your own CPU, build it instead
(this takes a while):

```bash
git clone https://github.com/G0ldd1/ruby-gfx906.git
cd ruby-gfx906
docker build -t ruby .
```

Without Docker, you need a ROCm whose rocBLAS includes gfx906, and CMake 3.21 or newer:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build g9-server
build/bin/g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --mtp auto
```

## 3. Download a model

**Shortcut:** `mkdir -p ~/models && docker run --rm --user $(id -u):$(id -g) -v ~/models:/models ruby pull qwen3.8-27b`
picks the best file for your cards, downloads it and prints the command for step 4 (`--user` keeps the files yours;
without `mkdir`, Docker creates `~/models` owned by root); `ruby serve` serves several models from one endpoint. See
[models.md](models.md). By hand:

Unsloth's UD-IQ3_XXS (11 GB) is the one most Qwen3.8-27B numbers in this repo use, it fits a 16 GB card, and it has the MTP head that makes decoding faster:

```bash
mkdir -p ~/models
curl -L -o ~/models/Qwen3.8-27B-UD-IQ3_XXS.gguf \
  https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ3_XXS.gguf
```

| Card | Good starting file | Context that fits |
|---|---|---|
| 16 GB | UD-IQ3_XXS (11 GB), with `KV=q8_0` | about 38K with `KV=q8_0` (20K with the default f16 cache) |
| 32 GB | UD-IQ3_XXS, or Q4_K_M (16.6 GB) for a little more quality | the full 262K |

Q4_K_M doesn't fit on a 16 GB card. A smaller file such as UD-IQ2_S (8.4 GB) leaves room for about 100K of
context there.

For Qwen4-35B-A3B (one 32 GB card or two 16 GB ones, and about 12 GB of free system RAM), `ruby pull qwen4` fetches all the
files. By hand, download both parts of the model (36 GB) and the [MTP head file](mtp-head.md) (0.9 GB) into the same folder:

```bash
cd ~/models
R=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL
curl -L -O $R/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
curl -L -O $R/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
curl -L -O https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF/resolve/main/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf
```

Set `MODEL` to the first part. On two 16 GB cards also add `-e G9_SPLIT=1,0 -e CTX=65536` ([multi-gpu.md](multi-gpu.md)).

For eight agents on a smaller model, see [Qwen3.5 9B and 4B](../models/qwen3.5/README.md).

## 4. Run it

```bash
docker run --rm -it --name ruby \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models \
  -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf \
  ruby
```

Loading takes about a minute. It's ready when it prints `g9-server: ... on http://0.0.0.0:8080`. The warning
about listening with no API key refers to the inside of the container: with `-p 127.0.0.1:8080:8080` only this
machine can reach it.

Ruby checks the model fits before loading it and prints one line with the result, for example:

```
fit: weights 11.9 GB + buffers 3.8 GB + KV 36 KiB a token x 32768 tokens: 16.9 of 17.2 GB free (most that fits: --ctx 38912)
```

With no `CTX` set it uses a 32K context, or the most that fits if 32K doesn't. If the model can't fit at all,
it says so and suggests a smaller file.

## 5. Talk to it

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about old GPUs."}]}'
```

Point any OpenAI-compatible app at `http://127.0.0.1:8080/v1` (any API key works unless you set one).
[clients.md](clients.md) has the settings for Open WebUI, SillyTavern, pi, Codex, Claude Code, opencode, Gemini CLI and the SDKs, and `ruby client` can write some of them for you.

If something is wrong, [`ruby doctor`](utilities.md#doctor) checks the machine, your models and the server.

## Settings

Pass these with `-e NAME=value` on `docker run`. [`ruby configure`](utilities.md#configure) can choose the main ones for your cards. [Muse Glimmer](muse-glimmer.md) keeps its KV cache in f16 and has a few settings of its own.

| Variable | Default | What it does |
|---|---|---|
| `MODEL` | (required) | GGUF file name in the mounted `/models` folder |
| `CTX` | 32768, lowered to fit | Context length |
| `MTP` | auto | Draft depth. `0` disables it. With `auto`, a matching head file can set the depth. With a built-in head, Qwen4-35B-A3B defaults to 2 and Qwen3.8-27B to 3 (gap 2). Without a head, MTP stays off. [Head files and defaults](mtp-head.md) |
| `KV` | f16 | `q8_0` halves the KV cache, and `tq4` (Qwen, since 2.2.3) halves it again but is less exact. With `q8_0`: about twice the context and faster decoding in long chats. For Qwen4 plain-text JSON with thinking off, prefer F16 or use [structured output](api.md#structured-output). Q8 can add reasoning to the reply ([why](troubleshooting.md#extra-text-in-a-json-reply)) |
| `MMPROJ` | none | Vision projector GGUF in `/models`, to accept images (and video on the Qwen models). It is `mmproj-BF16.gguf` on the model's Hugging Face page; `ruby pull` saves it with the model's name, such as `mmproj-Qwen3.8-27B-BF16.gguf` |
| `SLOTS` | 1 | Concurrent requests (`--slots`). Qwen4-35B-A3B, Qwen3.5 4B and 9B, Qwen3.8-27B and Inkling 2 Mini were tested with 8 slots. Qwen3.8-27B on a tensor split (`G9_TSPLIT`) takes at most 4. The server can schedule more slots than it decodes in one batch. A reply goes on, with MTP, while another slot reads its prompt; replies written at the same time share the GPU with MTP or in batched steps, whichever is faster. Agent frameworks: give each concurrent agent its own slot, or the agents evict each other's prompt cache and re-prefill it every step. Measure your own mix: [agent benchmark](agent-benchmark.md) |
| `ADAPTER` | none | A LoRA adapter GGUF in `/models`, for Qwen4-35B-A3B and Qwen3.8-27B ([adapters.md](adapters.md)) |
| `CHAT_TEMPLATE_FILE`, `CHAT_TEMPLATE`, `CHAT_TEMPLATE_KWARGS` | none | Your own chat template, or its default options ([chat-templates.md](chat-templates.md)) |
| `PORT` | 8080 | Port inside the container |
| `API_KEY` | none | Require `Authorization: Bearer <key>`. Set one if the port is reachable from other machines. |
| `ALIAS` | file name | Model name shown on `/v1/models` |
| `EMBED`, `RERANK` | none | Qwen3-Embedding or Qwen3-Reranker GGUF in `/models`, for `/v1/embeddings` and `/v1/rerank`. Works with or without `MODEL` |
| `EMBED_CTX` | 8192 | Longest text those two take, in tokens |
| `ARGS` | none | Extra `g9-server` arguments |
| `G9_KV_HOST` | unset | Qwen4-35B-A3B: `1` keeps the KV cache in host RAM, for contexts bigger than VRAM holds (up to 1M; set `CTX` too). RAM needed: [Context and memory](../models/qwen4-35b-a3b/README.md#context-and-memory). Add `--ulimit memlock=-1` to `docker run` |

`GET /metrics` gives Prometheus metrics (token counts and speed, requests running and waiting, context, VRAM),
with llama-server's metric names, so dashboards made for llama.cpp work. With `API_KEY` set it needs the key.

To make it reachable from other machines on your network, publish `-p 8080:8080` instead of
`-p 127.0.0.1:8080:8080`, and set `API_KEY`.

## Upgrading

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
```

If your command uses the local name `ruby`, repeat `docker tag ghcr.io/g0ldd1/ruby-gfx906:latest ruby` first.
Recreate the container with the same settings. Each release is also tagged by number
(`ghcr.io/g0ldd1/ruby-gfx906:2.2.4`). Glimmer needs 2.2.2 or later. [`ruby update`](utilities.md#update) can do the swap for you, and undo it.

Since 2.2.4 the image holds only what Ruby needs: about 2 GB on disk instead of 9.8 GB. It has no compilers, so build from a clone, not inside it.

Since 2.2.3, faster kernels are on for seven Qwen4 files. If something looks wrong after the update, try `-e G9_FAST=0` before you roll back
([what it does](env.md#faster-qwen4-kernels)).

To go back to 2.2.3, pull the earlier image. Run the second command only if you use the local name `ruby`.

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:2.2.3
docker tag ghcr.io/g0ldd1/ruby-gfx906:2.2.3 ruby
```

Recreate the container using `ghcr.io/g0ldd1/ruby-gfx906:2.2.3` or the updated local name `ruby`. Versions before 2.2.1 have a
[media security problem](security-2.2.1.md), so leave `MMPROJ` unset on them. From a clone: `git pull`, then
`docker build -t ruby .` again. Models and settings stay as they are. Since 2.1.2, `G9_KV_HOST=1` and `G9_PLE_LOCK=1` need
`--ulimit memlock=-1` on `docker run`.

If you used `ruby pull qwen4` with 2.0.x, run it again once: it downloads only the new MTP head (0.9 GB) and updates the
entry in `ruby-models.json`, so `ruby serve` drafts with it. Files already there are not downloaded again.

## Troubleshooting

- **`no /dev/kfd`**: the `--device` flags are missing, or the host has no `amdgpu` driver loaded.
- **`hipErrorNoBinaryForGpu` or no device found**: the card isn't gfx906, or the `--group-add` flags are missing
  (the container user needs the `video` and `render` groups).
- **`out of GPU memory` or `does not fit`**: lower `CTX`, set `KV=q8_0`, or use a smaller file.
- Anything else: open a thread in [Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions) with the
  full log.
