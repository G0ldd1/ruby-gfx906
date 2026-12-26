# Muse Glimmer 1.5 30B

| File | Role |
| --- | --- |
| `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | Required text model |
| `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | Optional CPU projector for still images |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | Optional DFlash-2 drafter |

The model and projector are from [ggml-org](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF). The drafter is from [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF).

## Docker example

Pull the 2.2.2 image before starting the server. This example expects the three GGUFs in `~/models` and exposes the API on loopback. It starts at a 4,096-token context on a card with enough free VRAM.

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:2.2.2
docker run --pull=never --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models:ro \
  -e MODEL=Muse-Glimmer-1.5-30B-Q4_K_M.gguf -e CTX=4096 \
  -e MMPROJ=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  -e 'ARGS=--dflash-file /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf' \
  ghcr.io/g0ldd1/ruby-gfx906:2.2.2
```

In a second terminal, send a text request. The default API model ID is the GGUF basename.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-Q4_K_M.gguf","messages":[{"role":"user","content":"What causes the seasons?"}],"max_tokens":256,"enable_thinking":false}'
```

For image requests, use a base64 `data:` URL in an `image_url` content part. Glimmer accepts still images only. Omit `MMPROJ` for text-only serving, and omit `ARGS` to leave out the drafter.

## Runtime limits

- Ruby runs one chat at a time by default and queues concurrent requests. `--slots N` (up to 8) keeps N chats, each with
  its own KV cache of `--ctx` tokens, so memory for the cache grows with N. Chats that write at the same time share each
  decode pass, and a chat's reply is the one it would get alone. The KV cache uses f16.
- With several slots, a new chat that starts with the same tokens as a chat in another slot (one long system prompt for
  several agents, a conversation that forks) normally reads those tokens again. `G9_GL_PREFIX_SHARE` lets it copy them
  from the other slot's cache on the cards instead. It is off by default, because a copy shows: the reply starts sooner
  and its cache count (`timings.cache_n`, `cache_read_input_tokens`) includes the copied tokens, so a client can find out that another chat starts like its prompt. See
  [Sharing a prompt prefix between slots](#sharing-a-prompt-prefix-between-slots).
- On two cards, add `-e G9_TSPLIT=0,1` before the image name. These are visible HIP device indices. This splits the model tensors across both cards. The drafter stays on the first card and the projector uses system RAM.
- The selected layout must fit the model, KV cache and working buffers, plus the drafter if enabled. With `CTX` omitted, the server starts from 32,768 tokens and lowers the context to fit available VRAM. An explicit context that exceeds available VRAM produces a fit error.
- The entrypoint passes `MODEL` as the positional GGUF, `CTX` as `--ctx`, and `MMPROJ` as `--mmproj`. `--dflash-file` takes an explicit container path. DFlash-2 drafts up to 15 tokens per cycle by default. Set `MTP=0` to disable DFlash-2.
- ATEM renders chat and tool calls. Tool calls and JSON schemas are prompt-driven, with no grammar enforcement for `tool_choice: required` or `response_format`.

## Optional settings

Pass these with `-e` in Docker.

| Setting | Default | What it does |
|---|---|---|
| `G9_GL_DATE` | Today | The date in the system prompt, fixed when the server starts. Empty leaves it out |
| `G9_GL_SPEC` | 2 | Drafting: `0` none, `1` prompt lookup only, `2` lookup and DFlash-2 |
| `G9_GL_DRAFT_ADAPT` | 1 | With a DFlash-2 drafter: check only the drafts that are expected to pay for their time, and decode plainly for a few passes when drafting doesn't pay. Replies are the same. `0` checks every draft |
| `G9_GL_BATCH` | 1 with `--slots` above 1 | Chats that write at the same time share each decode pass. `0` gives each chat a pass in turn |
| `G9_GL_DEC_SHARE` | 35 | With several slots: the share of GPU time, in percent, that writing chats keep while another chat's prompt is read |
| `G9_GL_SLOT_KEEP` | 50 | A new request takes over a slot's chat when it keeps at least this percentage of that slot's tokens. `0` always takes the slot with the longest shared start |
| `G9_GL_PREFIX_SHARE` | off | With several slots: copy a prompt prefix from another slot's cache instead of reading it again. `session`: only between requests that send the same `X-Ruby-Session` header; a request without the header shares with nobody. `all`: between all requests, for a server whose clients may see each other's prompts. Any other value is off |
| `G9_GL_PREFIX_SHARE_MIN` | 512 | The fewest tokens a copy must save. Below that the tokens are read |
| `G9_GL_DRAFT_CARRY` | 1 | With several chats writing: a chat whose drafter is paused reuses its last DFlash-2 draft for more drafts |
| `G9_GL_IMAGE_MAX_TOKENS` | 1024 | Most tokens for one image, 16 to 4096. Fewer is faster and less detailed |
| `G9_GL_VTHREADS` | Automatic | CPU threads for the image encoder |
| `G9_GL_VCACHE_MB` | 1024 | System RAM, in MiB, for encoded images, so a repeated image isn't encoded again |

`--dflash-n-max N` in `ARGS` sets the most DFlash-2 drafts a cycle, from 1 to 15.

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the Glimmer engine and tensor split (#60), DFlash-2 (#61), ATEM chat (#62), and CPU vision support (#63).

## Sharing a prompt prefix between slots

`G9_GL_PREFIX_SHARE=session` or `all`, with `--slots` above 1. Off by default.

What it does: a request whose prompt starts as the chat in another slot does takes that start from the other slot. The
K and V rows are copied on the cards, slot to slot, in one turn between two passes, also while the other slot is reading
or writing. The copy covers text up to the prompt's first image and never the prompt's last token. It is made only when
it saves `G9_GL_PREFIX_SHARE_MIN` tokens over what the request's own slot and the chat-resume archive already hold.

Who shares with whom:

| Value | A request may copy from |
|---|---|
| off (default) | no other slot |
| `session` | a slot last used by a request with the same `X-Ruby-Session` header value. A request without the header copies from nobody, and nobody copies from it |
| `all` | any slot. Every client can then learn, from reply time and the cache count, whether another client's chat starts like its own prompt. Use it for one person or one trusted group only |

With `session`, a slot that another session's request may not copy from is not looked at: not its tokens, its length or
its checkpoints. Whether a copy is made and how long that takes depend only on the slots of the request's own session.
A slot belongs to the session of the last request that took it; when that changes, the slot is cut back in the same turn
to the tokens the new request sent itself. The server's log names the slot and the number of tokens of a copy, never
text. The header is read in one function (`session_key` in `tools/g9-server.cpp`). The server trusts the header: put it
behind a gateway that sets it if clients should not choose their own.

This setting adds no sharing to what a slot already does for the next request that takes it (prefix reuse, checkpoints,
`--chat-resume`): those do not look at the header.

What the copy is: the copied rows are the other slot's rows, byte for byte. The sliding-window layers keep only a
window, so the state at the end of the prefix comes from the other slot's window when that still reaches back to the
prefix, and otherwise from the other slot's longest checkpoint inside it (the end of an earlier prompt, or the end of
the system prompt with `--sys-checkpoint`); without one the prompt is read as before. It needs checkpoints
(`G9_GL_CKPT` not 0). The drafter's context is copied along.

A greedy reply after a copy is the reply the slot would give from those same rows. It isn't always the reply after
reading the prefix again: a row written while a chat replied and the same row read as a prompt differ in rounding, as
they already do when a slot reuses its own prefix.

`g9-gen --check-copy` copies a prefix from one sequence to another and compares the rows and the logits that follow.
