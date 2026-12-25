# Using Ruby with your apps

Ruby's server speaks the OpenAI chat and Responses APIs, and also the Ollama and Anthropic Messages APIs ([docs/api.md](api.md)), so most apps work by pointing them at it. The base URL is
`http://127.0.0.1:8080/v1` (or your machine's address and port). The API key can be anything unless you started
the server with one.

These were tested against `g9-server` with Qwen3.8-27B UD-IQ3_XXS.

| App | Status | What was checked |
|---|---|---|
| [Open WebUI](#open-webui) | Works | Chat, streaming, the thinking section, code blocks, its built-in tools, title and follow-up generation |
| [SillyTavern](#sillytavern) | Works | Model list, character chat, streaming, reasoning shown separately |
| [pi](#pi-coding-agent) | Works | Multi-step tool use (writes a file, runs it, reports the result), prompt reuse between turns |
| [Claude Code](#claude-code) | Works | Writing, running and editing files, images, plan mode (with Qwen4-35B-A3B on 2.1.3) |
| [OpenAI Python SDK](#openai-sdk-and-scripts) | Works | 15 request shapes, see below |

## Open WebUI

Admin settings > Connections > OpenAI API: add `http://127.0.0.1:8080/v1` with any key. The model shows up as
the GGUF file name, or whatever you passed with `ALIAS` / `--alias`.

With Docker on the same machine:

```bash
docker run -d --network host -e PORT=3000 -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=none \
  -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

The model's thinking appears as a collapsible "Thought for N seconds" section.

## SillyTavern

API Connections > Chat Completion > Source: **Custom (OpenAI-compatible)**. Set the Custom Endpoint to
`http://127.0.0.1:8080/v1`, press Connect, and pick the model.

Thinking is on by default, and it uses tokens before the reply starts. For quick roleplay replies, turn it off
in the connection's additional body parameters:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

## pi coding agent

Add a provider to `models.json`:

```json
{
  "providers": {
    "ruby": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": { "supportsDeveloperRole": false, "supportsStore": false, "maxTokensField": "max_tokens" },
      "models": [{ "id": "ruby", "name": "Qwen3.8-27B (Ruby)", "reasoning": true, "input": ["text"],
                   "contextWindow": 32768, "maxTokens": 8192 }]
    }
  }
}
```

Start the server with `--alias ruby` (Docker: `-e ALIAS=ruby`) so the id matches, and set `contextWindow` to
the context the server prints at startup.

## Claude Code

Claude Code uses the Anthropic API. Start the server with `--alias ruby` (Docker: `-e ALIAS=ruby`), then:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=none
export ANTHROPIC_DEFAULT_HAIKU_MODEL=ruby
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=140000
claude --model ruby
```

**Set the compaction window.** Claude Code does not know how much context your server has, so a long session can grow until
the server answers 400 (`prompt is too long`). `CLAUDE_CODE_AUTO_COMPACT_WINDOW` tells it when to compact: pick a number some
way below the context the server prints at startup (140000 above is for a context of 163840). Its minimum is 100000, so with
a smaller context, run `/compact` yourself before it fills up. This is Claude Code's own setting; I have not yet
tested it over a long session.

## Codex

Use the [Ruby model profile](ruby.config.toml) with the HTTP [Responses API](api.md#openai-responses-v1responses).
The installed Codex CLI 0.180.0-alpha.5 loads named profiles from `$CODEX_HOME/<name>.config.toml`.
Save the example as `ruby.config.toml` there, usually under `~/.codex`. It assumes a loopback server
on port 8080 with `--alias ruby --ctx 32768` and an API key. Set `RUBY_API_KEY` in the client environment
to the same secret. Adjust both context limits for a smaller server. Do not put a key in the file.
For a trusted loopback server without a key, omit the `env_key` line.

```sh
codex --profile ruby
```

For an optional live smoke check in a trusted test repository, start from an environment without MCP servers,
apps or hooks. Keep the sandbox read-only. Check the exit status and final text.

```sh
codex exec --profile ruby --ephemeral --sandbox read-only "Do not use tools. Reply with exactly RUBY_OK."
```

The model name identifies the local alias. The client selects its tool set. Keep tool descriptions short
and disable unneeded integrations. Codex's bundled models use freeform patches. When a client offers
`apply_patch` as a custom grammar tool, Ruby returns the original patch string for the client to validate
and approve. Ruby never applies a patch. Keep chat history in the client and send complete items each turn.

With only a provider set, Codex says "Model metadata not found" and offers no `apply_patch` tool; the model can still edit files
through the shell. To get the tool, copy an entry from `codex debug models --bundled` into a file `{"models": [...]}`, set its
`slug` to `ruby` and its `apply_patch_tool_type` to `"freeform"`, and name the file in `model_catalog_json`.

`codex exec --output-schema` works on Qwen and Inkling: Codex can still call its tools, and the answer follows the schema
([Structured output](api.md#structured-output)).

This profile uses SSE and does not require stored responses or a remote search provider.

## OpenAI SDK and scripts

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = c.chat.completions.create(model="ruby", messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

What the server supports:

| Feature | Supported |
|---|---|
| `stream`, `stream_options.include_usage` | Yes |
| Thinking | On by default. `reasoning_content` in responses and stream deltas. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`, or for the whole server with `--no-think`. |
| Tool calls (`tools`, `tool_choice`, streamed or not, tool results sent back) | Yes |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Yes (defaults 0.6 / 0.95 / 20 / 0) |
| `max_tokens`, `max_completion_tokens`, `stop` | Yes |
| `presence_penalty`, `frequency_penalty`, `repeat_penalty` | Yes, off by default. A request with one decodes without MTP |
| Images (`image_url` content parts, data URLs) | Yes, when the server is started with `--mmproj` |
| Video (`video_url` content parts) | Yes, on the Qwen models with `--mmproj` ([docs/video.md](video.md)) |
| Fields sent as `null`, and fields Ruby doesn't use (`n`, `user`, `logit_bias`, `metadata`) | Ignored safely |
| `response_format` (`json_object`, `json_schema`) | Yes, enforced by the grammar ([docs/api.md](api.md#structured-output)) |
| `logprobs`, `top_logprobs` | Yes ([docs/api.md](api.md#logprobs)) |
| `n` > 1 | Not supported |
| `/v1/completions` (legacy text completion) | Not supported: use chat completions |

**Sampling defaults.** A request that leaves out `temperature`, `top_p`, `top_k` or `min_p` gets Qwen's recommended values (0.6 / 0.95 / 20 / 0). To change them for every request that doesn't send its own, set server-wide defaults on the container, for example `ARGS="--top-k 40 --min-p 0.05"` (llama-server's defaults); a value a request sends still wins. Qwen4-35B-A3B at 4-bit sometimes switches language for a word in non-English replies (in German: a Chinese or Russian word in about 1 short answer in 15 at temperature 0.7, measured). Upstream llama.cpp does the same with the same file, and `min_p` 0.05 does not remove it: these are likely words to the model, not sampling noise.

### Thinking budgets

On Qwen, start the server with `G9_THINK_ROOM=1` to
ask the model to wrap up its reasoning before it runs out of output tokens. With 2,048 tokens available,
Ruby starts closing the thinking block after 1,536 reasoning tokens at the latest. The closing text also
uses tokens. A smaller `reasoning_budget_tokens` value on a chat request or `thinking.budget_tokens` on
an Anthropic request with thinking enabled brings that point forward. This still counts towards the
request's total output limit. Requests for log probabilities skip this mechanism.

On Qwen3.5 4B, thinking with structured JSON output reserves space by default. Set `G9_THINK_ROOM=0`
to disable the reserve for all requests.

### Many requests with the same system prompt

For a batch of short requests that share a long system prompt or tool list,
start a Qwen model with `--sys-checkpoint` (Docker: `-e G9_SYS_CHECKPOINT=1`). The shared part is then read once and each
request reads only its own messages. It is off by default because Qwen4's replies can differ in a few tokens from a server
without it. Text prompts only, and the shared part has to be at least 256 tokens ([env.md](env.md)).

Each response also carries a `timings` object (prompt and decode speed, MTP drafts accepted a cycle). When a reply was
drafted, `timings.draft` says how: `max_depth` (most drafts a cycle), `gap` (how sure the head must be to draft one more; 0:
no limit) and `vocab` (token ids the draft head scores; 0: all, or chosen as the reply goes), then `cycles`, `drafted` and
`accepted` for each drafter that was used: `mtp` (the MTP head), `lookup` (text repeated from the prompt or the reply) and
`dflash`.
