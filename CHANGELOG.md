# Changelog

Ruby 2.1: see the [release notes](https://github.com/G0ldd1/ruby-gfx906/releases) and the README.

## 2.1

**v2.1.0:** several chats at once get faster and exact, seeds become reliable, and going back to a chat is instant.
- **Qwen4-35B-A3B slots:** the router, the GDN head, the hc mixer, the QSA block selection (also with host KV and a
  q8_0 KV cache) and the indexer cache writes run batched for all slots. One MI50, release image, 190 W: `SLOTS=4`
  about 285 tok/s total, `SLOTS=8` about 340; every reply equals the same request run alone.
- **Inkling 2 Mini slots** (`--slots N`, up to 8): per-slot state and one captured decode step a batch size; images
  work with slots. `SLOTS=4`: 156 tok/s total vs 79 for one chat. Inkling decode is also about 6 % faster (one launch
  for the q, gate, k and v matvecs, the argmax on the device, top-K on the device for sampled replies).
- **Seeded sampling** ([#24](https://github.com/G0ldd1/ruby-gfx906/issues/24)): a request with a `seed` gives the same
  text alone, alongside other requests, or with MTP on or off. A sampled token comes from a draw keyed on the seed
  and the token's place in the reply, and sampled MTP keeps a draft only when it is that same draw. The text for a
  given seed differs from 2.0.1's; temperature 0 is unchanged.
- **`--chat-resume MB`** (`G9_CHAT_RESUME_MB`, opt-in, Qwen): when a slot moves to another conversation, the one it
  leaves is kept in up to MB of host RAM (KV rows and recurrent state; the server logs the size of each, e.g. about
  1.4 GB for a 16K-token Qwen3.8-27B chat); going back to it restores it instead of reading it again. A 12K-token
  Qwen4 chat: 13.4 s -> 0.9 s to the first word. The switching request pays the copy; the oldest conversation goes
  first when the budget is full. Off with `--kv-host`, a layer or tensor split, and image prompts.
- **`--sys-checkpoint`** (`G9_SYS_CHECKPOINT`, opt-in, Qwen): a checkpoint where the system prompt and tools end, so a
  new conversation with the same ones reads only its own messages.
- **Qwen4 prefill:** experts read 4 tokens' activations behind one wait, and the GDN conv window slides over 8 tokens
  a block; both bit-exact. pp512 1718 -> 1808 tok/s.

## 2.0

**v2.0.1:** Qwen4-35B-A3B's MTP gets a speculation controller. With the MTP head built into the model file,
`MTP=auto` now drafts 1 or 2 tokens a step depending on how often recent drafts were accepted, and adds drafts copied
from the prompt when the reply repeats it (edits, tool calls, rewrites). The text is the same as plain decode. One
request through the server, one MI50: an edit 169 -> 209 tok/s. With g9-gen: tool calls 170 -> 188, code 164 -> 173,
proofreading 169 -> 218, chat 140 -> 144. With the separate 12-07 head file (`mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`), the
file's own settings run, unchanged from 2.0 (see [docs/mtp-head.md](docs/mtp-head.md)). Also:
- Qwen tool calls: a string argument holding a `</parameter>` line no longer splits the call.
- `--edit-checkpoint` (opt-in): a client that edits or replaces the last message of a long prompt no longer makes
  the server read the whole prompt again (a 19K-token Qwen4 prompt: 17.6 s -> 0.24 s). By
  [@AIndoria](https://github.com/AIndoria) ([#17](https://github.com/G0ldd1/ruby-gfx906/pull/17)).
- Still images on Inkling 2 Mini (`--mmproj`, `image_url`), by [@AIndoria](https://github.com/AIndoria)
  ([#21](https://github.com/G0ldd1/ruby-gfx906/pull/21)).
- Docs from [#22](https://github.com/G0ldd1/ruby-gfx906/issues/22), thanks to @TFas: MTP with shared slots, the
  server-wide sampling defaults, and PCIe 3.0 x8 does not hold the layer split back.

## 1.1

**v1.1.8:** the Docker image now ships the per-model tune tables (`tune/`); every earlier image ran without them.
Reported, with the fix, by [@wlatic](https://github.com/wlatic) ([#13](https://github.com/G0ldd1/ruby-gfx906/issues/13)).

**v1.1.7:** Inkling replies no longer end in a literal `<|end_message|>` (v1.1.4 to v1.1.6); fix by
[@AIndoria](https://github.com/AIndoria).

**v1.1.6 (tool calls):** with tools in a request, a Qwen tool call can now only be written well formed and with a
tool that exists (a grammar on the sampler, `G9_TOOL_GRAMMAR`); thinking that merely mentions `<tool_call>` no
longer breaks the reply, and a call that cannot be read to its end is never handed to the client to run.

**v1.1.5:** Qwen4-35B-A3B reads [images](docs/qwen4-vision.md) (`--mmproj`; `G9_VISION_GPU=1` encodes them on
the GPU), thanks to @kamuiun-source. Long chats no longer time out while the server reads the prompt, Qwen tool calls
accept Python `True` / `False`, and `GET /` answers like `/health` (for llama-swap); thanks to @andyelka-creator for
the last two.

**v1.1.4 (fix):** a chat could stop right after the thinking when the model wrote a broken tool call: the reply was
lost without an error. It now arrives as text and is logged. Qwen tool-call parameters are accepted in any order, and
the first request after the server starts is no longer slower.

**v1.1.3 (fix):** a streamed reply with tool calls could stop partway with `Invalid diff: now finding less tool
calls!`, which ended a coding agent's turn. v1.1.3 fixes it.

**v1.1.2 (fix):** with thinking on (the default), the server put Qwen4's whole reply in the reasoning and its tool
calls never arrived as tool calls, so coding agents such as Qwen Code stopped. v1.1.2 fixes it. It also adds
`GET /metrics` (Prometheus, llama-server's metric names) and long context through the server: `-e G9_KV_HOST=1`
keeps Qwen4's KV cache in host RAM, tested to about 800K tokens. Other models are unchanged.

**v1.1.1 (fix):** v1.1 stopped with an error once a Qwen4 conversation passed 2051 tokens. v1.1.1 adds Qwen4's
sparse attention (QSA block selection, as in llama.cpp), so long prompts and chats work; 6 more Qwen4 quants are
tested; and `g9-gen --kv-host` keeps the KV cache in host RAM for up to 1M tokens of context. Speed below 2051
tokens and every other model are unchanged.
