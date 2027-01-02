# Server API

`g9-server` speaks five APIs on one port: OpenAI chat completions, OpenAI Responses, Ollama, Anthropic Messages, and Gemini. All go
down the same path inside the server: the model's chat template, tool calls constrained by the tool-call grammar,
thinking, images, and prefix reuse. A request gives the same reply whichever API it comes in through (the gate checks
this at temperature 0).

[Muse Glimmer](muse-glimmer.md) accepts still images, enforces tool calls and `response_format` with a grammar, and honours client thinking budgets.

To connect an app, start with [app setup](clients.md). This page lists what each API takes.

Base URLs (default port 8080):

| Client speaks | Base URL |
|---|---|
| OpenAI | `http://HOST:8080/v1` |
| Ollama | `http://HOST:8080` (in place of `http://localhost:11434`) |
| Anthropic | `http://HOST:8080` (the SDK adds `/v1/messages`) |
| Gemini | `http://HOST:8080` (the SDK adds `/v1beta/models/...`) |

With `--api-key KEY`, every route except `/health` needs `Authorization: Bearer KEY` or `x-api-key: KEY`. A missing
or wrong key gets 401 in the API's own error format. Gemini routes also take `x-goog-api-key: KEY`.

The server runs one model. The `model` field of a request is not checked: any name reaches the loaded model (Gemini puts the
name in the path, where it must be the server's alias).

## Optional features

Off, or without effect, until you use them. Each page has an example.

| Page | What it gives you | Turn it on | Through `ruby serve` |
|---|---|---|---|
| [Autocomplete in an editor](fim.md) | `/v1/completions` and Ollama `suffix`: code between two pieces of code | always there | yes |
| [Gemini API](gemini.md) | Google's SDKs and clients | always there | yes |
| [Several tool calls](tool-batches.md) | a reply's calls sent all together or not at all | `G9_TOOL_BATCH=1` | yes |
| [Strict tool arguments](strict-tools.md) | calls that match their schema or are not sent | `G9_STRICT_TOOLS=1` | yes |
| [Prompt cache by session](prompt-cache.md) | people who share a server never share a prompt cache | the `X-Ruby-Session` header | with `RUBY_BACKEND_KEY=1` |
| [Responses history](responses-state.md) | `previous_response_id`: the server remembers the chat for 15 minutes | `G9_RESPONSES_STATE=1` | with `RUBY_BACKEND_KEY=1` |
| [Responses over WebSocket](responses-websocket.md) | one open socket in place of many requests | `G9_RESPONSES_WS=1` | no |
| [Responses compaction](responses-compaction.md) | old tool output cut down to excerpts | `G9_RESPONSES_COMPACT=1` | with `RUBY_BACKEND_KEY=1` |
| [Runtime snapshots](native-runtime.md) | slots, cache and counters as JSON | an API key | with `RUBY_BACKEND_KEY=1` |
| [Model list and loading](model-management-api.md) | which models there are and which are loaded | an API key; loading: `RUBY_MODEL_ADMIN=1` | yes |

`ruby serve` starts its model servers without a key by default, so it drops the keyed options (`G9_RESPONSES_STATE`, `G9_RESPONSES_COMPACT`)
and says so in its log; `RUBY_BACKEND_KEY=1` gives each model server a private key and forwards it on every backend request (see
[router.md](router.md)). WebSocket is still not available through the router.

## Endpoints

| Method and path | API | Notes |
|---|---|---|
| `GET /` | - | `{"status":"ok"}` |
| `GET /health` | - | `{"status":"ok"}`. 503 with `stuck` when a request has made no progress for `G9_HEALTH_STALL` seconds, or `stopping` while the server shuts down |
| `GET /metrics` | Prometheus | llama.cpp metric names where one exists |
| `GET /v1/models` | OpenAI, Anthropic | the one model, with the fields both SDKs read |
| `POST /v1/chat/completions` | OpenAI | streamed (SSE) or not |
| `POST /v1/responses` | OpenAI | the Responses API (Codex, the SDKs' `responses.create` / `responses.stream`), stateless by default, with optional session history and SSE |
| `POST /v1/responses/compact` | OpenAI | a shorter form of a Responses history, off by default ([compaction](responses-compaction.md)) |
| `POST /v1/responses/input_tokens` | OpenAI | the prompt's token count for a Responses request |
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
| `POST /v1/completions` | OpenAI | plain text completion, with `suffix` for [autocomplete](fim.md); streamed or not |
| `GET /v1beta/models`, `POST /v1beta/models/NAME:generateContent`, `:streamGenerateContent`, `:countTokens` | Gemini | [the Gemini API](gemini.md) |
| `GET /ruby/v1/...` | Ruby | [runtime snapshots](native-runtime.md) and [the model list](model-management-api.md), with an API key |
| `GET /slots` | llama-server | what each slot is doing, for dashboards: prompt tokens read so far, tokens written |
| `POST /v1/messages/count_tokens` | Anthropic | the prompt's token count, images included |

## OpenAI: `/v1/chat/completions`

| Field | Supported |
|---|---|
| `messages` (system, user, assistant, tool), `stream`, `stream_options` | Yes |
| `tools`, `tool_choice` (`auto`, `none`, `required`, or `{"type": "function", "function": {"name": ...}}`), `parallel_tool_calls` | If you omit `parallel_tool_calls`, Ruby follows the chat template. Pass `false` for at most one call. A named function: only that tool is offered and a call is required. On Qwen, Inkling and Muse Glimmer, `required` is enforced: after any thinking the reply is a tool call at once (Qwen / Glimmer: the template's tool-call grammar from the first answer token; Inkling: a text block, or a second thinking block, becomes a tool block, and that block follows the tools' schemas, one call a reply). |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Yes (defaults 0.6 / 0.95 / 20 / 0; the server's `--temp`, `--top-p`, `--top-k`, `--min-p` change them) |
| `presence_penalty`, `frequency_penalty` (-2 .. 2), `repeat_penalty` / `repetition_penalty` (> 0), `repeat_last_n` | Yes, on the reply's own tokens (llama.cpp's penalties; `repeat_last_n` default 64, `-1` the whole reply). Off by default; `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`, `--repeat-last-n` set server defaults. Qwen keeps MTP on for them (`G9_PEN_MTP=0`: off). |
| `max_tokens`, `max_completion_tokens`, `stop` (string or list) | Yes. Without one, a reply stops at 8192 tokens (thinking included): agents that write whole files should send a larger `max_tokens`. A reply cut inside a tool call ends with `finish_reason: "length"` and no call (`G9_CUT_CALL`). On Inkling a stop string ends the reply only in its answer, not in thinking or a tool call; on Qwen models it is matched in the reasoning too, as llama-server does. |
| `response_format`: `text`, `json_object`, `json_schema` | Grammar support depends on the model and schema. See [Structured output](#structured-output). |
| Thinking: `chat_template_kwargs.enable_thinking`, `enable_thinking`, `reasoning_effort` | Yes. Reasoning comes back in `reasoning_content`. `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) maps to the nearest level the model's template takes (Qwen4: `low` / `high` / `xhigh`, Qwen3.8: `low` / `medium` / `xhigh`); `none` turns thinking off, any other level turns it on, and `enable_thinking` saying the opposite is a 400. Inkling takes its own levels as before. |
| `reasoning_budget_tokens`, `reasoning_budget_message` | With [thinking budgets](clients.md#thinking-budgets) active (on by default for explicit client budgets on Muse Glimmer; opt-in via `G9_THINK_ROOM=1` on Qwen), lower the reasoning budget or change the sentence that ends it. |
| Images (`image_url` parts with base64 `data:` URLs) | With `--mmproj` |
| Video (`video_url` parts) | On the Qwen models with `--mmproj`. See [video.md](video.md) |
| `logprobs`, `top_logprobs` (0 .. 20) | Yes. See [Logprobs](#logprobs). |
| `n` > 1, `logit_bias` | Error 400 |
| `user`, `metadata` | Ignored |

Errors: `{"error": {"message", "type", "code"}}` with status 400 (bad request), 401, 404, or 500.
A prompt longer than the context is a 400 with `code: "context_length_exceeded"` (Anthropic: `prompt is too long: N tokens > M maximum`), before any stream starts (`G9_CTX_400`).
With `G9_CTX_ROOM=N` the same 400 comes as soon as the prompt leaves fewer than N tokens for the reply (or fewer than `max_tokens`, when that is smaller).

### Structured output

On Qwen, Inkling, Muse Glimmer, NemoChonk, Nemotron Cascade-3, Dory 2.0 and Gemma 4, with `response_format` `{"type": "json_schema", "json_schema": {"schema": {...}}}`, the answer is sampled under a
grammar made from the schema by llama.cpp's `json_schema_to_grammar`. This is the same grammar engine the tool calls
use. `json_object` allows any JSON object. Ollama's `format` (`"json"` or a schema) maps to the same thing.

- The JSON grammar starts after `</think>` (on Glimmer, after its reasoning channel). On Qwen3.5 4B, Ruby automatically reserves room for the JSON answer when thinking is on. Set `G9_THINK_ROOM=0` to disable the reserve.
- The schema features are llama.cpp's: types, `properties`, `required`, `additionalProperties`, `enum`, `const`,
  `items`, `minItems` / `maxItems`, string `pattern` and `format` (subset), `anyOf` / `oneOf`, `$ref` within the schema.
  A schema that cannot be converted gets 400. A minimum above 2000 (`minLength`, `minItems`) is enforced; a maximum above
  2000 isn't, if the minimum is 2000 or less. If a grammar still does not load, the reply is not constrained. The reply says so in the
  `X-Ruby-Warning` header, and in `warnings` on `/v1/chat/completions` (with `stream`, in the last chunk). With `strict: true` the request gets 400 instead.
- A reply cut off by `max_tokens` is incomplete JSON (`finish_reason: "length"`).
- With `tools` in the same request (as `codex exec --output-schema` sends), the reply is either tool calls or the JSON
  answer, with no other text. `tool_choice: required` allows only the calls.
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

## OpenAI Responses: `/v1/responses`

By default every request carries the conversation in `input` and `store` is reported as `false`.
See [optional session history](responses-state.md) for authenticated storage, continuation, retrieval and deletion.

| Field | Supported |
|---|---|
| `input`: a string, or a list of items | Messages (`user`, `assistant`, `system`, `developer`; `input_text`, `output_text` and `input_image` parts; `type` may be left out), `function_call`, `function_call_output` (a string or a list of parts), `reasoning`, `custom_tool_call`, `custom_tool_call_output`. Adjacent reasoning, assistant message and call items are one assistant turn, so a reply sent back renders the prompt it was written after and the prefix is reused. `input_file`, `item_reference` and other item types get 400. |
| `instructions`, `system` / `developer` messages | The system prompt: `instructions`, then the `system` / `developer` messages that come before the first other item. A later one keeps its place: as a system message where the model's template takes one there (Qwen4), else as a user message (Qwen3.5, Qwen3.8). |
| `tools`: `function` (the flat Responses shape), `custom`, `namespace` | A `custom` (freeform) tool is offered as a function with one string argument `input` and comes back as a `custom_tool_call`; its grammar is shown to the model, not enforced. A namespace's tools are offered as `namespace__name` and come back with `namespace` and `name`. OpenAI's own tools (`web_search`, `file_search`, `tool_search` and so on) are skipped and named in the server log. `defer_loading` is ignored, and `strict` too unless [`G9_STRICT_TOOLS=1`](strict-tools.md). |
| `tool_choice` (`auto`, `none`, `required`, or `{"type": "function", "name": ...}`), `parallel_tool_calls` | As on `/v1/chat/completions`. A `tool_choice` naming a skipped tool, or `allowed_tools`, gets 400. |
| `max_output_tokens`, `temperature`, `top_p` | Yes. Without `max_output_tokens` a reply can use the rest of the context (Codex has no setting for it), not the 8192 tokens of `/v1/chat/completions`. |
| `reasoning.effort` | The `reasoning_effort` of `/v1/chat/completions` (`none`: thinking off). `reasoning.summary` is ignored: there are no summaries. |
| `text.format`: `text`, `json_object`, `json_schema` | The `response_format` of `/v1/chat/completions`, see [Structured output](#structured-output). |
| `stream` | SSE: `response.created`, `response.in_progress`, then for each output item `response.output_item.added`, `response.content_part.added`, the deltas (`response.output_text.delta`, `response.reasoning_text.delta`, `response.function_call_arguments.delta`), their `done` events and `response.output_item.done`, and last `response.completed`, `response.incomplete` or `response.failed`. Each Responses event has a `sequence_number`. Transport keepalives are unnumbered. While the stream waits (a long prompt being read) a `keepalive` event is sent, because Codex gives up on a stream that is silent for five minutes. |
| `previous_response_id` | Requires [session history](responses-state.md). Disabled by default (400, GET and DELETE return 404). |
| `conversation`, `prompt`, `background: true` | Unsupported (400). |
| `include`, `metadata`, `truncation`, `prompt_cache_key`, `service_tier`, `user`, `text.verbosity` | Ignored |

- `output` holds `reasoning`, `message`, `function_call` and `custom_tool_call` items. A reasoning item carries the
  model's reasoning in `content` (`reasoning_text`), with an empty `summary` and no `encrypted_content`. Clients send it
  back, and the server reads it as earlier reasoning.
- `status` is `completed`, `incomplete` (cut by the token limit: `incomplete_details.reason` is `max_output_tokens`, and
  the cut item has `status: "incomplete"`) or `failed` (streams only, with `error`).
- The text of a custom tool (a Codex patch) is passed on as the model wrote it. Codex checks it and tells the model what is wrong.
- A call cut by the token limit or one that cannot be read to its end never gets its `done` events in a stream, so a
  client that runs calls as they finish does not run it. If whole calls came before it, the reply ends as `completed` with those;
  if not, as `incomplete` or `failed`.
- `usage.input_tokens` is the whole prompt; `input_tokens_details.cached_tokens` counts the prefix reused from the last
  request. With no reasoning item, `output_tokens_details.reasoning_tokens` is zero. With reasoning, the separate count is unavailable and the detail object is omitted.
- Errors: as `/v1/chat/completions`, a too long prompt included (`code: "context_length_exceeded"`).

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
| `suffix` (generate) | [code between `prompt` and `suffix`](fim.md), where the model's vocabulary has the tokens for it; else 400 |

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
| `seed` | Yes. Not an Anthropic field: the same as `seed` on `/v1/chat/completions` |
| `thinking`: `enabled` / `adaptive` / `disabled` | Thinking on or off. With [thinking budgets](clients.md#thinking-budgets) active (on by default for explicit client budgets on Muse Glimmer; opt-in via `G9_THINK_ROOM=1` on Qwen), `thinking.type=enabled` accepts a positive integer `thinking.budget_tokens` to start closing the thinking block earlier. Closing text also uses tokens. Without the field, the server's default is used (thinking on unless `--no-think`). |
| `output_config.effort` (or a top-level `reasoning_effort`) | Passed on as `reasoning_effort` (`off` / `none`: thinking off). `thinking: {"type": "disabled"}` always keeps thinking off (since 2.1.2). |
| `stream` | SSE: `message_start`, `content_block_start` / `_delta` / `_stop` (`thinking_delta`, `text_delta`, `input_json_delta`), `message_delta`, `message_stop`, and `ping` while waiting |
| `metadata`, `service_tier`, cache control | Ignored |

- `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` (with `stop_sequence` set), or `tool_use`.
- `usage.input_tokens` counts the prompt tokens processed. `cache_read_input_tokens` counts the prefix reused from the
  last request, so their sum is the prompt length.
- Thinking blocks carry an empty `signature`. Clients send them back, and the server reads them as earlier reasoning.
- Errors: `{"type": "error", "error": {"type": "invalid_request_error", "message"}}` (also `authentication_error`,
  `not_found_error`, `api_error`). A streamed reply that fails ends with an `error` event.

## Limits shared by all

- One model per server. For several models behind one port, use [`ruby serve`](models.md#serve-several-models).
- A tool call the model writes so that it cannot be read to its end is never handed out as a call. Not streamed, it
  comes back as text. Streamed, the reply ends with an error (OpenAI: an `error` chunk, on `/v1/responses` a
  `response.failed` event unless whole calls came before it; Ollama: an `{"error"}` line; Anthropic: an `error` event).
- A request body nested deeper than 512 levels is a 400.
- Images need `--mmproj` and arrive as base64. Remote URLs are not fetched.
