# Server API

`g9-server` speaks three APIs on one port: OpenAI chat completions, Ollama, and Anthropic Messages. All three go
down the same path inside the server: the model's chat template, tool calls constrained by the tool-call grammar,
thinking, images, and prefix reuse. A request gives the same reply whichever API it comes in through (the gate checks
this at temperature 0).

[Muse Glimmer](muse-glimmer.md) queues requests and processes one sequence at a time. It accepts still images with a CPU projector. Its tool selection and JSON output rely on the prompt. Validate the reply before using it.

Base URLs (default port 8080):

| Client speaks | Base URL |
|---|---|
| OpenAI | `http://HOST:8080/v1` |
| Ollama | `http://HOST:8080` (in place of `http://localhost:11434`) |
| Anthropic | `http://HOST:8080` (the SDK adds `/v1/messages`) |

With `--api-key KEY`, every route except `/health` needs `Authorization: Bearer KEY` or `x-api-key: KEY`. A missing
or wrong key gets 401 in the API's own error format.

The server runs one model. The `model` field of a request is not checked: any name reaches the loaded model.

## Endpoints

| Method and path | API | Notes |
|---|---|---|
| `GET /`, `GET /health` | - | `{"status":"ok"}` |
| `GET /metrics` | Prometheus | llama.cpp metric names where one exists |
| `GET /v1/models` | OpenAI, Anthropic | the one model, with the fields both SDKs read |
| `POST /v1/chat/completions` | OpenAI | streamed (SSE) or not |
| `POST /v1/embeddings` | OpenAI | with `--embed MODEL`. `input` is a string, a list of strings or token ids; `encoding_format` (`float`, `base64`), `dimensions` |
| `POST /v1/rerank` (also `/rerank`) | Jina, Cohere, TEI | with `--rerank MODEL`. `query`, `documents`, `top_n`, `return_documents` |
| `GET /v1/diag` | - | version, GPUs, settings and recent throttling, for bug reports. Read it before you share it |
| `POST /tokenize` | llama-server | `{"content": "...", "add_special": false, "with_pieces": false}` -> `{"tokens": [...]}` (`with_pieces`: `[{"id", "piece"}]`) |
| `POST /detokenize` | llama-server | `{"tokens": [...]}` -> `{"content": "..."}` |
| `POST /api/chat` | Ollama | streamed (NDJSON, the default) or `"stream": false` |
| `POST /api/generate` | Ollama | as chat with one user turn; `raw: true` skips the template |
| `GET /api/tags`, `GET /api/ps` | Ollama | the one model |
| `POST /api/show` | Ollama | details, context length, capabilities |
| `GET /api/version` | Ollama | reports `0.13.0`, so clients that check the version accept the server |
| `POST /v1/messages` | Anthropic | streamed (SSE events) or not |
| `GET /slots` | llama-server | what each slot is doing, for dashboards: prompt tokens read so far, tokens written. An engine that keeps no per-slot view answers `[]`; its slot count is `server.slots` in `GET /v1/diag` |
| `POST /v1/messages/count_tokens` | Anthropic | the prompt's token count, images included |

## OpenAI: `/v1/chat/completions`

| Field | Supported |
|---|---|
| `messages` (system, user, assistant, tool), `stream`, `stream_options` | Yes |
| `tools`, `tool_choice` (`auto`, `none`, `required`, or `{"type": "function", "function": {"name": ...}}`), `parallel_tool_calls` | If you omit `parallel_tool_calls`, Ruby follows the chat template. Pass `false` for at most one call. A named function: only that tool is offered and a call is required. On Qwen and Inkling, `required` is enforced: after any thinking the reply is a tool call at once (Qwen: the template's tool-call grammar from the first answer token; Inkling: a text block, or a second thinking block, becomes a tool block, and that block follows the tools' schemas, one call a reply). |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Yes (defaults 0.6 / 0.95 / 20 / 0; the server's `--temp`, `--top-p`, `--top-k`, `--min-p` change them) |
| `presence_penalty`, `frequency_penalty` (-2 .. 2), `repeat_penalty` / `repetition_penalty` (> 0), `repeat_last_n` | Yes, on the reply's own tokens (llama.cpp's penalties; `repeat_last_n` default 64, `-1` the whole reply). Off by default; `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`, `--repeat-last-n` set server defaults. A request with a penalty decodes without MTP. |
| `max_tokens`, `max_completion_tokens`, `stop` (string or list) | Yes. Without one, a reply stops at 8192 tokens (thinking included): agents that write whole files should send a larger `max_tokens`. A reply cut inside a tool call ends with `finish_reason: "length"` and no call (`G9_CUT_CALL`). On Inkling a stop string ends the reply only in its answer, not in thinking or a tool call; on Qwen models it is matched in the reasoning too, as llama-server does. |
| `response_format`: `text`, `json_object`, `json_schema` | Grammar support depends on the model and schema. See [Structured output](#structured-output). |
| Thinking: `chat_template_kwargs.enable_thinking`, `enable_thinking`, `reasoning_effort` | Yes. Reasoning comes back in `reasoning_content`. `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) maps to the nearest level the model's template takes (Qwen4: `low` / `high` / `xhigh`, Qwen3.8: `low` / `medium` / `xhigh`); `none` turns thinking off, any other level turns it on, and `enable_thinking` saying the opposite is a 400. Inkling takes its own levels as before. |
| `reasoning_budget_tokens`, `reasoning_budget_message` | With [the Qwen thinking reserve](clients.md#thinking-budgets) active, lower the reasoning budget or change the sentence that ends it. |
| Images (`image_url` parts with base64 `data:` URLs) | With `--mmproj` |
| Video (`video_url` parts) | On the Qwen models with `--mmproj`. See [video.md](video.md) |
| `logprobs`, `top_logprobs` (0 .. 20) | Yes. See [Logprobs](#logprobs). |
| `n` > 1, `logit_bias`, `user`, `metadata` | Ignored |

Errors: `{"error": {"message", "type", "code"}}` with status 400 (bad request), 401, 404, or 500.
A prompt longer than the context is a 400 with `code: "context_length_exceeded"` (Anthropic: `prompt is too long: N tokens > M maximum`), before any stream starts (`G9_CTX_400`).
With `G9_CTX_ROOM=N` the same 400 comes as soon as the prompt leaves fewer than N tokens for the reply (or fewer than `max_tokens`, when that is smaller).

### Structured output

On Qwen and Inkling, with `response_format` `{"type": "json_schema", "json_schema": {"schema": {...}}}`, the answer is sampled under a
grammar made from the schema by llama.cpp's `json_schema_to_grammar`. This is the same grammar engine the tool calls
use. `json_object` allows any JSON object. Ollama's `format` (`"json"` or a schema) maps to the same thing.

- Glimmer uses the prompt for `response_format` and `tool_choice: required` and does not enforce either with a grammar.
- The JSON grammar starts after `</think>`. On Qwen3.5 4B, Ruby automatically reserves room for the JSON answer when thinking is on. Set `G9_THINK_ROOM=0` to disable the reserve.
- The schema features are llama.cpp's: types, `properties`, `required`, `additionalProperties`, `enum`, `const`,
  `items`, `minItems` / `maxItems`, string `pattern` and `format` (subset), `anyOf` / `oneOf`, `$ref` within the schema.
  A schema that cannot be converted gets 400. A few schemas convert but give a grammar that does not load, for example
  `minLength` 3000: the reply is then not constrained, and the server log says `the response_format grammar did not parse`.
- A reply cut off by `max_tokens` is incomplete JSON (`finish_reason: "length"`).
- Not with `tools` in the same request (400).
- Inkling: its answer is a `<|content_text|>` block after its thinking blocks, so the grammar starts at that block
  and ends with it; the thinking blocks are free.

### Logprobs

`"logprobs": true` adds `choices[0].logprobs.content`: one entry for each generated token, with `token`, `logprob`,
`bytes`, and the `top_logprobs` most likely alternatives.

- The values are the model's own log-probabilities: a log-softmax of the raw logits at temperature 1, before the
  sampler settings and before any grammar. At temperature 0 the chosen token is the first of `top_logprobs`, unless
  a grammar (tool call, `response_format`) refused it.
- Every generated token is listed, reasoning and tool-call tokens included, in order, so the list matches
  `usage.completion_tokens`. A token cut by a stop string is still listed.
- Streamed, the list comes in one chunk just before the final one, because the stream's deltas are parsed text,
  not tokens.
- With MTP (`--mtp`), only accepted tokens are listed. Each value comes from the verify pass of the main model
  (the same logits that accepted the draft), never from the draft head. Greedy output and its log-probabilities are
  then the same as without MTP, up to rounding.
- A token holding part of a UTF-8 character shows U+FFFD in `token`; `bytes` has the exact bytes.
- It costs one copy of the logits row to the host for each token, only on requests that ask for it.
- Ollama's and Anthropic's endpoints do not return log-probabilities.

## Ollama: `/api/chat`, `/api/generate`

| Field | Maps to |
|---|---|
| `messages[].content`, `.images` (base64), `.thinking`, `.tool_calls`, `.tool_name` | the same chat as OpenAI |
| `tools` | OpenAI tools (same format) |
| `options.temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `repeat_last_n` | the sampler |
| `options.num_predict` | `max_tokens` (`-1` and `-2`: the server's limit) |
| `options.stop` | `stop` |
| `format`: `"json"` or a JSON schema | `response_format` |
| `think`: `true`, `false`, `"low"` / `"medium"` / `"high"` | thinking on or off; a level is the `reasoning_effort` (above) |
| `stream` (default `true`) | NDJSON lines; the last has `done: true`, `done_reason`, and the counts and durations |
| `system`, `prompt`, `images`, `raw` (generate) | a system turn and a user turn; `raw` tokenizes the prompt as is |
| `options.num_ctx`, `keep_alive`, `context`, `template` | ignored (the context is the server's `--ctx`) |
| `suffix` | 400 (no fill-in-the-middle) |

Replies: `message.content`, `message.thinking` (the reasoning), `message.tool_calls` with `arguments` as an object.
A streamed tool call arrives whole, in one line before the final one, as Ollama sends it. `/api/generate` with no
prompt answers `done_reason: "load"`, as Ollama does when it loads a model.

Not supported (501 with `{"error": ...}`): `/api/pull`, `/api/push`, `/api/create`, `/api/copy`, `/api/delete`,
`/api/embed`, `/api/embeddings`. Errors: `{"error": "message"}` with the HTTP status.

## Anthropic Messages: `/v1/messages`

| Field | Supported |
|---|---|
| `system` (string or text blocks), `messages` with string or block content; `system` / `developer` messages inside `messages` | Yes |
| Blocks: `text`, `image` (base64 source), `tool_use`, `tool_result` (text content, `is_error`), `thinking` | Yes. A `tool_reference` in a `tool_result` becomes the text `Loaded tool: NAME`. `redacted_thinking` and server-tool blocks (`server_tool_use`, `web_search_tool_result`, `tool_search_tool_result`) are dropped; `document` blocks and image URLs get 400. An image inside a `tool_result` is replaced by a short note saying it was left out. |
| `tools` (client tools with `input_schema`) | Yes. Anthropic's server tools (web search, tool search and so on) are skipped and named in the server log (since 2.1.2). |
| `tool_choice`: `auto`, `any`, `none`, `{"type": "tool", "name"}`, `disable_parallel_tool_use` | Yes |
| `max_tokens` (required), `stop_sequences`, `temperature`, `top_p`, `top_k` | Yes |
| `thinking`: `enabled` / `adaptive` / `disabled` | Thinking on or off. With [the Qwen thinking reserve](clients.md#thinking-budgets) active, `thinking.type=enabled` accepts a positive integer `thinking.budget_tokens` to start closing the thinking block earlier. Closing text also uses tokens. Without the field, the server's default is used (thinking on unless `--no-think`). |
| `output_config.effort` (or a top-level `reasoning_effort`) | Passed on as `reasoning_effort` (`off` / `none`: thinking off). `thinking: {"type": "disabled"}` always keeps thinking off (since 2.1.2). |
| `stream` | SSE: `message_start`, `content_block_start` / `_delta` / `_stop` (`thinking_delta`, `text_delta`, `input_json_delta`), `message_delta`, `message_stop`, and `ping` while waiting |
| `metadata`, `service_tier`, cache control | Ignored |

- `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` (with `stop_sequence` set), or `tool_use`.
- `usage.input_tokens` counts the prompt tokens processed. `cache_read_input_tokens` counts the prefix reused from the
  last request, so their sum is the prompt length.
- Thinking blocks carry an empty `signature`. Clients send them back, and the server reads them as earlier reasoning.
- Errors: `{"type": "error", "error": {"type": "invalid_request_error", "message"}}` (also `authentication_error`,
  `not_found_error`, `api_error`). A streamed reply that fails ends with an `error` event.

## Limits shared by all three

- One model per server. For several models behind one port, use [`ruby serve`](models.md#serve-several-models).
- A tool call the model writes so that it cannot be read to its end is never handed out as a call. Not streamed, it
  comes back as text. Streamed, the reply ends with an error (OpenAI: an `error` chunk; Ollama: an `{"error"}` line;
  Anthropic: an `error` event).
- Images need `--mmproj` and arrive as base64. Remote URLs are not fetched.

## muse-glimmer: `--experimental-muse`

One architecture has a native path of its own: `muse-glimmer` (30B, 52 blocks, a 2048-token window). It is opt-in both
ways: a `muse-glimmer` file is refused by a server not started with `--experimental-muse`, and that flag on a file of any
other architecture is refused too. What it runs is this repository's greedy decode of that model, reached through the chat
endpoint. The word "experimental" is the whole claim. Anything it cannot do is answered with a 400 naming the option, or
said at startup where the reason can still be given; nothing is approximated, and nothing is dropped without a word.

```bash
build/bin/g9-server Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf --experimental-muse --host 127.0.0.1 --port 8099

curl -s http://127.0.0.1:8099/v1/chat/completions -d '{
  "model": "model.gguf",
  "messages": [{"role": "user", "content": "Name three primary colours, separated by commas."}],
  "max_tokens": 768
}'
```

The reasoning and the answer come back apart, the way the file's template writes them:

```json
{"choices": [{"message": {"role": "assistant", "content": "Red, Blue, Green",
                          "reasoning_content": "The user wants three primary colours..."},
              "finish_reason": "stop"}]}
```

| | what this path does |
|---|---|
| Sequences at once | one. `--slots N` above 1 prints `--slots N is not used` and continues with one; further requests queue behind it. |
| Sampling | greedy at temperature 0. `--temp 0` and no `--temp` stand; any other value, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty` and `--repeat-last-n` are refused at startup. Same rule for a request: temperature other than 0, `top_p`, `top_k`, `min_p`, `seed`, the penalties and `logprobs` are refused, so "it was accepted but changed nothing" never happens. |
| Context | default one window, the file's own: 2048 tokens for prompt and reply together; a prompt the window cannot hold is a 400. `--ctx` above it opts into the bounded long-context route (see below): a whole positive decimal, at most the smaller of 4096 and the file's trained context; malformed text or a value past the ceiling is refused at startup, by name. |
| KV cache | f16. `--kv q8_0` is refused, and `GET /v1/diag` reports `f16` because that is the only cache this path holds. |
| MTP, images, video | none. `--mmproj` is refused at startup; a content part with an image or a video is refused in the request. |
| Prefix reuse, checkpoints | none. A request is computed from the weights alone, so the same prompt answers the same again in the same process. |
| `tools`, `response_format`, a forced tool block, `enable_thinking` | refused (400). `/api/show` lists `completion` and `thinking` for this model and not `tools`; a `tools` request then matches what the listing says. |
| `--no-think`, `enable_thinking`, `reasoning_effort` | `--no-think` prints that it is not used: the file's template has no thinking switch, so a request sending `enable_thinking` (any value) is refused. `reasoning_effort` passes through only when the file's own template names that value; any other value is a 400 naming it, never a silent default. |

### The window is shared with the thinking

This file's template asks the model to reason before it answers, and it does. Measured on one MI50 at 2.6 tokens/second:
a one-line ask renders to 160 prompt tokens; the reply to "Reply with the name of a colour." spent about 250 tokens
reasoning before its first answer token, and ended on its own at 257; a second one-line ask ran 720 tokens and still ended
on its own inside the window. Those are measurements of this file at its template's own default effort, not a bound: how
long the reasoning runs is the model's choice, and a harder prompt spends more of the shared window on it.

So leave room in `max_tokens`. A reply the limit cuts before the answer begins comes back `finish_reason: "length"`, with
the reasoning up to the cut in `reasoning_content` and an **empty `content`**: that is not a failure and nothing was
withheld from `content`, the answer had simply not started. A cut that lands inside the file's own block markup sends that
markup to nobody: it is where one block ends and the next begins, and no part of it is an answer. Ask for what the answer
needs (768 above) or send no limit and let the reply end on its own.

### `--ctx 4096`: the bounded long-context route (opt-in)

`--ctx` above the window does not stretch the window: 2048 stays the file's number. It raises only the bound on how
far attention may read. A sliding-window block then keeps its causal left edge per query - a token at position q
sees keys `max(0, q - 2047) .. q` - while the full-attention blocks read the whole prefix, positions absolute and
never re-based, every generated row retained. A run whose prompt + reply still fits 2048 takes the same path with
the same bytes as before: the clamp cannot bite inside the first window. Quality past the file's own window is not
what the file was measured for: nothing here rewrites how it reads the past, it only decides which of its keys each
block may look at.

What the option accepts, exactly: an un-given `--ctx` leaves the default route, the file's window. A typed `--ctx`
must be a whole positive decimal - digits only; a sign, a suffix, whitespace or an overflowing digit string is
refused by name before the model opens, on both the server and `g9-gen --muse-greedy`. Its value must sit above the
file's window and at or below the route's ceiling: the smaller of 4096 and the file's own trained context (1,048,576
on the pinned file, so 4096 there). `--ctx 4097` is refused by name, and a library caller that skips the tools meets
the same refusal from the engine, which re-reads the file's own numbers on the way in. Zero and negatives are not
bounds. A run whose prompt + reply exceeds the declared bound ends on `finish_reason: "length"` like any other.

What it costs, stated before it is paid (the pinned 30B file: 52 layers, 2 KV heads at 128 wide = 512 bytes of f16
per layer per key, vocab 202,048, and both fp32 logits buffers per prefill row):

| Ask | retained KV (device) | prefill logits (device, full-T head) | checked before allocation as |
|---|---|---|---|
| bound 2,050, prompt 2,048 + 2 steps | 109,158,400 B ≈ 104 MiB | 3,310,354,688 B ≈ 3.08 GiB | KV + logits + 8 GiB headroom |
| bound 4,096, full 4,096-row prompt | 218,103,808 B ≈ 208 MiB | 6,620,709,376 B ≈ 6.16 GiB | KV + logits + 8 GiB headroom |

KV and logits are a LOWER bound - the live attention scratch, hidden and per-block chain buffers, FFN scratch and
GEMM workspace are not in that sum - so the check adds a fixed 8 GiB headroom: an ESTIMATE, not a measured margin.
Its one sample: the pinned Q4_K route showed a device footprint of 19,046,084,608 bytes during a short generation
- neither a 2,048-row prefill measurement nor a measured peak, which is exactly why the headroom is fixed and
stated as an estimate.
An ask past the window is also refused outright if the card will not answer the free-memory question at all; an ask
inside the window proceeds exactly as it did before the check existed.

Host RAM and disk are separate bills and neither is in that table: the diagnostic route copies every prefill logit
row back once (≈ 3.08 GiB host at a 4,096-row prompt) and writes `logits.f32.bin` plus `logits_precap.f32.bin`
(≈ 3.08 GiB each), so a full 4,096 diagnostic wants several GiB of free disk and room for the readback; the
generation path keeps its KV on the device and writes no files, but its long prompt pays the same full-prefill
readback until the last-row projection lands. The head producing every prefill row when
generation needs only the last row is the next scaling task before this route is pushed past 32K rows - it changes
where a non-finite logit aborts a run, so it is a decision to take, not a detail to slip in.
