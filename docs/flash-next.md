# Qwen3.8-Flash-Next (preview)

> **This branch is messy and more or less abandoned.** Ruby has grown, and I no longer have much time to optimise models
> myself. I mostly make sure everyone else's optimisations work. So this is here for anyone who wants to pick it up, and
> anything you can do is appreciated. It isn't in any release, and I don't plan to finish it on my own.

Qwen3.8-Flash-Next is bigger than one card. Ruby runs it on one or two gfx906 cards: what doesn't fit in VRAM goes to
system RAM. It works with text, images, video and tool calls. The prebuilt image can't load it, so you build Ruby yourself from this
branch.

**What I checked on this branch** (29 December, two MI50 32 GB): the layer split, the row split and one card with experts in RAM on
IQ3_XXS, and the Coder version on one card. Chat, code, a long prompt and a tool call work on all four, and pictures on IQ3_XXS. I didn't
measure speeds or accuracy again after moving it to 2.2.4.

## What you need

- A gfx906 card, Linux with the `amdgpu` driver, and Docker. No ROCm on the host.
- Disk: 77 GB for IQ3_XXS or 59 GB for the Coder version, 3 GB more for the MTP head, and about 10 GB for the Docker image.
  Part of the model (28.8 GB) is read from disk while it runs, so use an SSD.

`ruby pull` picks the version for your cards and RAM:

| Your cards | System RAM | Version | Experts |
|---|---|---|---|
| 2 x 32 GB | 16 GB or more | IQ3_XXS | all in VRAM |
| 1 x 32 GB | 64 GB | IQ3_XXS | partly in RAM |
| 1 x 32 GB | 32 GB | Coder IQ1_M (half the experts, kept for code) | all in VRAM |
| 2 x 16 GB | 64 GB | IQ3_XXS | partly in RAM |
| 2 x 16 GB | 32 GB | Coder IQ1_M | partly in RAM |
| 1 x 16 GB | 64 GB, or 32 GB with a [raised limit](env.md#gpu-mapped-memory) | Coder IQ1_M | mostly in RAM |

## 1. Build Ruby

```bash
git clone -b flash-next https://github.com/G0ldd1/ruby-gfx906.git
cd ruby-gfx906
docker build -t ruby .
```

The build took 26 minutes on my 16-core Threadripper, with other builds running beside it. It can sit on one file for over
ten minutes without printing anything. Wait until it's done before you go on: until then `ruby` isn't there, and Docker fetches
the Ruby programming language's image instead. `exec: "pull": executable file not found` means that happened. Finish the
build and it's fixed.

Already have a clone? `git fetch && git checkout flash-next`, then the same build.

## 2. Get the files

```bash
mkdir -p ~/models
docker run --rm --user $(id -u):$(id -g) -v ~/models:/models ruby pull flash-next
```

Add `--dry-run` to see the plan without downloading. A stopped download resumes, and every file is checked.

By hand, all into one folder:

| File | Size | From |
|---|--:|---|
| `IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 47.0 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) |
| `IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | 28.8 GB | same |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (images) | 0.9 GB | same |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (two 32 GB cards) | 2.8 GB | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| Coder instead: `IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` | 29.6 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) |
| Coder: `IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf` | 28.8 GB | same |

## 3. Start it

`ruby pull` prints the start command for your machine. Run that. These are the two main ones.

**Two 32 GB cards:**

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -e CTX=131072 -e MTP=auto -e MMPROJ=mmproj-Qwen3.8-Flash-Next-BF16.gguf -e G9_RSPLIT=0,1 \
  -e ARGS='--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0' \
  -e ALIAS=qwen3.8-flash-next ruby
```

- `G9_RSPLIT=0,1` is the [row split](multi-gpu.md#row-split-g9_rsplit-opt-in-qwen4): both cards work on
  every token. `G9_SPLIT=1,0` instead gives the layer split.
- The log should name the MTP head file and say `depth 3`. With `MTP head: none`, the head isn't in the model's folder.
- Several chats at once: add `-e SLOTS=4` and set `CTX=65536`. `CTX` is per chat; with four, about 77K each fits (estimate).

**One 32 GB card and 64 GB of RAM:**

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -e MTP=0 -e MMPROJ=mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  -e ARGS='--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0' \
  -e ALIAS=qwen3.8-flash-next ruby
```

- About 27 GB of the RAM is pinned for the GPU (estimate).
- The context is 16384 when experts are in RAM. `-e CTX=32768` works too, but leaves less VRAM for cached experts.

Then try it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about old GPUs."}]}'
```

## Known limits

- **The row split needs two 32 GB cards.** Two 16 GB cards use the layer split. It reads whole layers' experts from RAM on
  every token and has no cache, so I expect it to be slow. I haven't measured it.
- **16 GB cards and 32 GB of RAM are only simulated.** A report from a real one would help.
- **It uses the CPU while it writes.** With 16 or more CPU threads, up to about three cores stay busy waiting for the GPUs and
  the disk. `-e G9_HST_SPIN=0` turns that off; the replies are the same.
- **Thinking plus a long file in one tool call** can hit `max_tokens`. The call then arrives cut off and can't be run. Raise
  `max_tokens` or turn thinking off for that step.
- **It can keep calling tools longer than it needs to.** Of my three small agent tasks, capped at ten turns, one never
  finished in time and one only did with thinking on.
- **Replies can differ from llama.cpp's.** Reading a prompt rounds slightly differently, and this model reacts to that more than
  the others do.
- **MTP is off by default on one card.** With experts in RAM it slowed short replies when I tried it.
- **Chat resume (`--chat-resume`)** doesn't work with the row split.
- **Tool calls, all Qwen models:** a call can leave out a required argument or repeat one, and `parallel_tool_calls` is off
  unless the request sets it.

The settings for experts in RAM are in [env.md](env.md#experts-in-system-ram-qwen38-flash-next).
