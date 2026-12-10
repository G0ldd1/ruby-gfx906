# Using Ruby with your apps

Ruby's server speaks the OpenAI chat API, and also the Ollama and Anthropic Messages APIs ([docs/api.md](api.md)), so most apps work by pointing them at it. The base URL is
`http://127.0.0.1:8080/v1` (or your machine's address and port). The API key can be anything unless you started
the server with one.

These were tested against `g9-server` with Qwen3.8-27B UD-IQ3_XXS.

| App | Status | What was checked |
|---|---|---|
| [Open WebUI](#open-webui) | Works | Chat, streaming, the thinking section, code blocks, its built-in tools, title and follow-up generation |
| [SillyTavern](#sillytavern) | Works | Model list, character chat, streaming, reasoning shown separately |
| [pi](#pi-coding-agent) | Works | Multi-step tool use (writes a file, runs it, reports the result), prompt reuse between turns |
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
| Images (`image_url` content parts, data URLs) | Yes, when the server is started with `--mmproj` |
| Fields sent as `null`, and fields Ruby doesn't use (`n`, `user`, `logit_bias`, penalties, `metadata`) | Ignored safely |
| `response_format` (`json_object`, `json_schema`) | Yes, enforced by the grammar ([docs/api.md](api.md#structured-output)) |
| `logprobs`, `top_logprobs` | Yes ([docs/api.md](api.md#logprobs)) |
| `n` > 1 | Not supported |
| `/v1/completions` (legacy text completion) | Not supported: use chat completions |

**Sampling defaults.** A request that leaves out `temperature`, `top_p`, `top_k` or `min_p` gets Qwen's recommended values (0.6 / 0.95 / 20 / 0). To change them for every request that doesn't send its own, set server-wide defaults on the container, for example `ARGS="--top-k 40 --min-p 0.05"` (llama-server's defaults); a value a request sends still wins. Qwen4-35B-A3B at 4-bit sometimes switches language for a word in non-English replies (in German: a Chinese or Russian word in about 1 short answer in 15 at temperature 0.7, measured). Upstream llama.cpp does the same with the same file, and `min_p` 0.05 does not remove it: these are likely words to the model, not sampling noise.

Each response also carries a `timings` object (prompt and decode speed, MTP drafts accepted a cycle).
