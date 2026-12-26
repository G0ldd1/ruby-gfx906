# Server API

`g9-server` speaks three APIs on one port: OpenAI chat completions, Ollama, and Anthropic Messages. All three go
down the same path inside the server: the model's chat template, tool calls constrained by the tool-call grammar,
thinking, images, and prefix reuse. A request gives the same reply whichever API it comes in through (the gate checks
this at temperature 0).

[Muse Glimmer](muse-glimmer.md) is detected from the GGUF and needs no special flag. It queues requests and processes one sequence at a time. It accepts still images with a CPU `--mmproj` projector and an optional DFlash-2 drafter through `--dflash-file`, and its KV cache takes `--kv f16|f16-q8_0|q8_0`. Its tool selection and JSON output rely on the prompt. Validate the reply before using it.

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
