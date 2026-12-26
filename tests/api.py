#!/usr/bin/env python3
"""tests/api.py PORT NAME: the other APIs of a running g9-server (layer C, next to contract.py).
Prints one line a check: PASS|FAIL C.NAME.api.check detail. Exact checks, temperature 0, thinking off unless said:
- Ollama (/api/chat, /api/generate, /api/tags, /api/show, /api/ps, /api/version) and Anthropic Messages (/v1/messages,
  /v1/messages/count_tokens): the reply equal to the OpenAI endpoint's for the same chat, streamed equal to not
  streamed, a tool round trip (call, then the answer after the tool result), each API's own error format;
- OpenAI extras: response_format json_schema (the reply must validate, Inkling too) and json_object, logprobs, a stop
  sequence, tool_choice naming a function, /tokenize and /detokenize."""
import http.client, json, sys

port, name = int(sys.argv[1]), sys.argv[2]
INK = name.startswith("inkling")
BAD = ["<|", "|>", "<think>", "</think>", "<tool_call", "</tool_call>", "<parameter", "</parameter>", "<function", "[TOOL_CALLS]"]
Q = "What is the capital of France? One word."
TOOL_Q = "What is the weather in Paris right now? Use the get_weather tool."
WEATHER = {"name": "get_weather", "description": "Current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
TOOL_RESULT = '{"city": "Paris", "temp_c": 18, "sky": "cloudy"}'
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                           "tags": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age", "tags"], "additionalProperties": False}
SCHEMA_Q = "Make up a person: their name, their age, and two tags describing them. Reply in JSON."


def say(ok, check, detail=""):
    print(("PASS" if ok else "FAIL"), f"C.{name}.api.{check}", str(detail).replace("\n", "\\n")[:160], flush=True)


def req(method, path, body=None, headers=None, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    c.request(method, path, body if isinstance(body, (bytes, str)) or body is None else json.dumps(body), h)
    r = c.getresponse()
    data = r.read()
    ctype = r.getheader("Content-Type", "")
    c.close()
    return r.status, ctype, data


def clean(s):
    return not any(b in s for b in BAD)


def run(check, f):   # a check that throws is a FAIL, never skipped
    try:
        f()
    except Exception as e:
        say(False, check, f"failed: {type(e).__name__}: {e}")


def valid(v, s):   # the JSON Schema subset SCHEMA uses
    t = s.get("type")
    if t == "object":
        if not isinstance(v, dict) or any(k not in v for k in s.get("required", [])):
            return False
        if s.get("additionalProperties") is False and any(k not in s.get("properties", {}) for k in v):
            return False
        return all(valid(v[k], s["properties"][k]) for k in v if k in s.get("properties", {}))
    if t == "array":
        return isinstance(v, list) and all(valid(x, s.get("items", {})) for x in v)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    return True


# ------------------------------------------------------------------ OpenAI (the reference)
def oai(messages, stream=False, **kw):
    body = {"model": "m", "messages": messages, "temperature": 0, "max_tokens": kw.pop("max_tokens", 256), "stream": stream,
            "chat_template_kwargs": {"enable_thinking": kw.pop("think", False)}}
    body.update(kw)
    st, _, d = req("POST", "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {d[:200]!r}")
    if not stream:
        j = json.loads(d)
        return j["choices"][0]["message"], j["choices"][0]["finish_reason"]
    content, finish, calls = "", None, {}
    for line in d.split(b"\n"):
        if not line.startswith(b"data: {"):
            continue
        j = json.loads(line[6:])
        if "error" in j:
            raise RuntimeError(f"stream error {j['error']}")
        for ch in j.get("choices") or []:
            dl = ch.get("delta") or {}
            content += dl.get("content") or ""
            for tc in dl.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"name": "", "arguments": ""})
                c["name"] += (tc.get("function") or {}).get("name") or ""
                c["arguments"] += (tc.get("function") or {}).get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return {"content": content, "calls": [calls[k] for k in sorted(calls)]}, finish


REF = {}


def ref():
    m, _ = oai([{"role": "user", "content": Q}])
    REF["content"] = m.get("content") or ""


run("openai.reference", ref)


# ------------------------------------------------------------------ Ollama
def ollama(path, body):
    st, ctype, d = req("POST", path, body)
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {d[:200]!r}")
    if not body.get("stream", True):
        return json.loads(d), ctype
    lines = [json.loads(x) for x in d.split(b"\n") if x.strip()]
    return lines, ctype


def ol_chat():
    msgs = [{"role": "user", "content": Q}]
    base = {"model": "m", "messages": msgs, "options": {"temperature": 0, "num_predict": 256}, "think": False}
    a, ct = ollama("/api/chat", dict(base, stream=False))
    say(ct.startswith("application/json") and a.get("done") is True and a.get("done_reason") == "stop" and a["message"]["role"] == "assistant",
        "ollama.chat", f"done {a.get('done')} {a.get('done_reason')}: {a['message'].get('content')!r}")
    say(a["message"]["content"] == REF.get("content"), "ollama.chat-equals-openai", f"{a['message']['content']!r} vs {REF.get('content')!r}")
    say(a.get("eval_count", 0) > 0 and a.get("prompt_eval_count", 0) > 0 and a.get("eval_duration", 0) > 0 and "created_at" in a,
        "ollama.chat-stats", f"eval {a.get('eval_count')} prompt {a.get('prompt_eval_count')}")
    b, ct = ollama("/api/chat", dict(base, stream=True))
    text = "".join(x.get("message", {}).get("content", "") for x in b)
    say(ct.startswith("application/x-ndjson") and b[-1].get("done") is True and all(x.get("done") is False for x in b[:-1])
        and b[-1].get("eval_count") == a.get("eval_count"), "ollama.chat-stream-shape", f"{len(b)} lines, {ct}")
    say(text == a["message"]["content"], "ollama.chat-stream-equal", f"stream {text!r} plain {a['message']['content']!r}")
    say(clean(text), "ollama.chat-no-markers", repr(text[:80]))


def ol_generate():
    base = {"model": "m", "prompt": Q, "options": {"temperature": 0, "num_predict": 256}, "think": False}
    a, _ = ollama("/api/generate", dict(base, stream=False))
    b, _ = ollama("/api/generate", dict(base, stream=True))
    text = "".join(x.get("response", "") for x in b)
    say(a.get("done") is True and a["response"] == REF.get("content"), "ollama.generate-equals-openai", f"{a.get('response')!r}")
    say(text == a["response"] and b[-1].get("done") is True, "ollama.generate-stream-equal", f"stream {text!r}")
    c, _ = ollama("/api/generate", {"model": "m", "stream": False})
    say(c.get("done") is True and c.get("done_reason") == "load", "ollama.generate-load", f"{c}")


def ol_tools():
    tools = [{"type": "function", "function": WEATHER}]
    msgs = [{"role": "user", "content": TOOL_Q}]
    base = {"model": "m", "options": {"temperature": 0, "num_predict": 512}, "think": False, "tools": tools}
    a, _ = ollama("/api/chat", dict(base, messages=msgs, stream=False))
    tc = a["message"].get("tool_calls") or []
    ok = len(tc) >= 1 and tc[0]["function"]["name"] == "get_weather" and isinstance(tc[0]["function"]["arguments"], dict) \
        and "paris" in str(tc[0]["function"]["arguments"].get("city", "")).lower()
    say(ok, "ollama.tool-call", f"{tc}")
    b, _ = ollama("/api/chat", dict(base, messages=msgs, stream=True))
    stc = [c for x in b for c in (x.get("message", {}).get("tool_calls") or [])]
    say([c["function"] for c in stc] == [c["function"] for c in tc] and b[-1].get("done") is True, "ollama.tool-call-stream-equal", f"{stc}")
    if not tc:
        return
    msgs2 = msgs + [{"role": "assistant", "content": a["message"].get("content", ""), "tool_calls": tc},
                    {"role": "tool", "content": TOOL_RESULT, "tool_name": "get_weather"}]
    r, _ = ollama("/api/chat", dict(base, messages=msgs2, stream=False))
    t = r["message"].get("content", "")
    say(not r["message"].get("tool_calls") and t.strip() != "" and clean(t) and "18" in t, "ollama.tool-round-trip", repr(t[:120]))


def ol_format():
    a, _ = ollama("/api/chat", {"model": "m", "messages": [{"role": "user", "content": SCHEMA_Q}], "stream": False, "think": False,
                                "format": SCHEMA, "options": {"temperature": 0, "num_predict": 300}})
    v = json.loads(a["message"]["content"])
    say(valid(v, SCHEMA), "ollama.format-schema", a["message"]["content"][:120])


def ol_meta():
    st, _, d = req("GET", "/api/version")
    say(st == 200 and json.loads(d).get("version"), "ollama.version", d[:80])
    st, _, d = req("GET", "/api/tags")
    ms = json.loads(d).get("models") if st == 200 else None
    say(st == 200 and ms and ms[0].get("name") and ms[0].get("size", 0) > 0 and ms[0].get("details", {}).get("format") == "gguf", "ollama.tags", d[:120])
    st, _, d = req("POST", "/api/show", {"model": ms[0]["name"] if ms else "m"})
    j = json.loads(d) if st == 200 else {}
    ctx = [v for k, v in j.get("model_info", {}).items() if k.endswith(".context_length")]
    say(st == 200 and "completion" in j.get("capabilities", []) and ctx and ctx[0] > 0, "ollama.show", d[:120])
    st, _, d = req("GET", "/api/ps")
    ps = json.loads(d).get("models") if st == 200 else None
    say(st == 200 and ps and ps[0].get("size_vram", 0) > 0 and ps[0].get("context_length", 0) > 0, "ollama.ps", d[:120])


def ol_errors():
    for check, path, body in [("ollama.error-bad-json", "/api/chat", b"{not json"),
                              ("ollama.error-bad-request", "/api/chat", {"model": "m"}),
                              ("ollama.error-bad-option", "/api/generate", {"prompt": "x", "options": {"temperature": "hot"}})]:
        st, _, d = req("POST", path, body)
        e = json.loads(d).get("error") if d.startswith(b"{") else None
        say(st == 400 and isinstance(e, str) and e, check, f"HTTP {st} {d[:80]!r}")
    st, _, d = req("POST", "/api/no-such", {})
    say(st == 404 and isinstance(json.loads(d or b"{}").get("error"), str), "ollama.error-not-found", f"HTTP {st} {d[:80]!r}")


for c, f in [("ollama.chat", ol_chat), ("ollama.generate", ol_generate), ("ollama.tools", ol_tools), ("ollama.format", ol_format),
             ("ollama.meta", ol_meta), ("ollama.errors", ol_errors)]:
    run(c, f)


# ------------------------------------------------------------------ Anthropic Messages
def anth(body, stream=False):
    body = dict(body, stream=stream)
    st, ctype, d = req("POST", "/v1/messages", body, {"anthropic-version": "2023-06-01", "x-api-key": "x"})
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {d[:200]!r}")
    if not stream:
        return json.loads(d)
    ev, cur = [], None
    for line in d.split(b"\n"):
        if line.startswith(b"event: "):
            cur = line[7:].decode()
        elif line.startswith(b"data: "):
            ev.append((cur, json.loads(line[6:])))
    return ev


def fold(ev):   # events -> the message the SDK would build, plus a list of what is wrong with the order
    bad, msg, blocks, open_ = [], None, [], None
    for i, (e, d) in enumerate(ev):
        if e != d.get("type"):
            bad.append(f"event {e} carries type {d.get('type')}")
        if i == 0 and e != "message_start":
            bad.append("first event is not message_start")
        if e == "message_start":
            msg = d["message"]
        elif e == "content_block_start":
            if open_ is not None or d["index"] != len(blocks):
                bad.append(f"block {d['index']} started out of order")
            open_ = d["index"]
            b = dict(d["content_block"])
            if b["type"] == "tool_use":
                b["_json"] = ""
            blocks.append(b)
        elif e == "content_block_delta":
            if d["index"] != open_:
                bad.append("delta for a block that is not open")
            b, dl = blocks[d["index"]], d["delta"]
            if dl["type"] == "text_delta":
                b["text"] += dl["text"]
            elif dl["type"] == "thinking_delta":
                b["thinking"] += dl["thinking"]
            elif dl["type"] == "input_json_delta":
                b["_json"] += dl["partial_json"]
        elif e == "content_block_stop":
            if d["index"] != open_:
                bad.append("stop for a block that is not open")
            open_ = None
        elif e == "message_delta":
            msg = dict(msg or {}, **d["delta"])
            msg["usage"] = dict((msg or {}).get("usage", {}), **d.get("usage", {}))
        elif e == "error":
            bad.append(f"error event {d}")
    if not ev or ev[-1][0] != "message_stop":
        bad.append("last event is not message_stop")
    for b in blocks:
        if b["type"] == "tool_use":
            b["input"] = json.loads(b.pop("_json") or "{}")
    if msg is not None:
        msg["content"] = blocks
    return msg, bad


def text_of(m):
    return "".join(b.get("text", "") for b in m["content"] if b["type"] == "text")


def an_basic():
    base = {"model": "m", "max_tokens": 256, "temperature": 0, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": Q}]}
    a = anth(base)
    say(a.get("type") == "message" and a.get("role") == "assistant" and a.get("stop_reason") == "end_turn" and a["id"].startswith("msg_"),
        "anthropic.message", f"{a.get('stop_reason')}: {text_of(a)!r}")
    say(text_of(a) == REF.get("content"), "anthropic.equals-openai", f"{text_of(a)!r} vs {REF.get('content')!r}")
    u = a.get("usage", {})
    say(u.get("output_tokens", 0) > 0 and u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) > 0, "anthropic.usage", f"{u}")
    m, bad = fold(anth(base, True))
    say(not bad, "anthropic.stream-events", "; ".join(bad) or "message_start, blocks in order, message_stop")
    say(m is not None and text_of(m) == text_of(a) and m.get("stop_reason") == a["stop_reason"], "anthropic.stream-equal", f"{text_of(m) if m else None!r}")
    say(m is not None and m["usage"].get("output_tokens") == u.get("output_tokens"), "anthropic.stream-usage", f"{m['usage'] if m else None}")
    st, _, d = req("POST", "/v1/messages/count_tokens", {"model": "m", "messages": base["messages"], "thinking": {"type": "disabled"}})
    n = json.loads(d).get("input_tokens") if st == 200 else None
    say(st == 200 and n == u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0), "anthropic.count-tokens", f"count {n}, usage {u}")


def an_stops():
    a = anth({"model": "m", "max_tokens": 256, "temperature": 0, "thinking": {"type": "disabled"}, "stop_sequences": ["3"],
              "messages": [{"role": "user", "content": "Count from 1 to 5, separated by commas."}]})
    say(a["stop_reason"] == "stop_sequence" and a["stop_sequence"] == "3" and "3" not in text_of(a), "anthropic.stop-sequence",
        f"{a['stop_reason']} {a.get('stop_sequence')!r}: {text_of(a)!r}")
    b = anth({"model": "m", "max_tokens": 3, "temperature": 0, "thinking": {"type": "disabled"},
              "messages": [{"role": "user", "content": "Write a long story about a lighthouse."}]})
    say(b["stop_reason"] == "max_tokens" and b["usage"]["output_tokens"] == 3, "anthropic.max-tokens", f"{b['stop_reason']} {b['usage']}")


def an_think():
    a = anth({"model": "m", "max_tokens": 2048, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 1024},
              "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]})
    th = [b for b in a["content"] if b["type"] == "thinking"]
    say(th and th[0]["thinking"].strip() and "42" in text_of(a) and clean(text_of(a)) and clean(th[0]["thinking"]), "anthropic.thinking",
        f"{len(th)} thinking block(s), text {text_of(a)!r}")
    m, bad = fold(anth({"model": "m", "max_tokens": 2048, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 1024},
                        "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]}, True))
    say(not bad and m and [b["type"] for b in m["content"]] == [b["type"] for b in a["content"]] and text_of(m) == text_of(a)
        and m["content"][0].get("thinking") == th[0]["thinking"], "anthropic.thinking-stream-equal", "; ".join(bad) or text_of(m))


def an_tools():
    tools = [{"name": WEATHER["name"], "description": WEATHER["description"], "input_schema": WEATHER["parameters"]}]
    base = {"model": "m", "max_tokens": 512, "temperature": 0, "thinking": {"type": "disabled"}, "tools": tools}
    msgs = [{"role": "user", "content": TOOL_Q}]
    a = anth(dict(base, messages=msgs))
    tu = [b for b in a["content"] if b["type"] == "tool_use"]
    say(a["stop_reason"] == "tool_use" and tu and tu[0]["name"] == "get_weather" and "paris" in str(tu[0]["input"].get("city", "")).lower()
        and tu[0]["id"], "anthropic.tool-use", f"{a['stop_reason']} {tu}")
    m, bad = fold(anth(dict(base, messages=msgs), True))
    stu = [b for b in (m or {}).get("content", []) if b["type"] == "tool_use"]
    say(not bad and m["stop_reason"] == "tool_use" and [(b["name"], b["input"]) for b in stu] == [(b["name"], b["input"]) for b in tu],
        "anthropic.tool-use-stream-equal", "; ".join(bad) or f"{stu}")
    if not tu:
        return
    msgs2 = msgs + [{"role": "assistant", "content": a["content"]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"], "content": TOOL_RESULT}]}]
    r = anth(dict(base, messages=msgs2))
    t = text_of(r)
    say(r["stop_reason"] == "end_turn" and t.strip() and clean(t) and "18" in t, "anthropic.tool-round-trip", repr(t[:120]))
    c = anth(dict(base, messages=[{"role": "user", "content": "Say hello."}], tool_choice={"type": "tool", "name": "get_weather"}))
    say(c["stop_reason"] == "tool_use" and any(b["type"] == "tool_use" and b["name"] == "get_weather" for b in c["content"]),
        "anthropic.tool-choice-named", f"{c['stop_reason']}")


def an_errors():
    for check, body in [("anthropic.error-bad-json", b"{not json"),
                        ("anthropic.error-no-max-tokens", {"model": "m", "messages": [{"role": "user", "content": "x"}]}),
                        ("anthropic.error-bad-role", {"model": "m", "max_tokens": 5, "messages": [{"role": "robot", "content": "x"}]})]:
        st, _, d = req("POST", "/v1/messages", body)
        j = json.loads(d) if d.startswith(b"{") else {}
        say(st == 400 and j.get("type") == "error" and j.get("error", {}).get("type") == "invalid_request_error" and j["error"].get("message"),
            check, f"HTTP {st} {d[:100]!r}")


for c, f in [("anthropic.basic", an_basic), ("anthropic.stops", an_stops), ("anthropic.thinking", an_think), ("anthropic.tools", an_tools),
             ("anthropic.errors", an_errors)]:
    run(c, f)


# ------------------------------------------------------------------ OpenAI extras
def jload(s):   # the JSON, or None (a check fails on it rather than the whole group)
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return None


def oa_schema():
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": SCHEMA, "strict": True}}
    # budgets leave room for Inkling, which writes a thinking block even with thinking off
    a, fa = oai([{"role": "user", "content": SCHEMA_Q}], max_tokens=1024, response_format=rf)
    say(fa == "stop" and valid(jload(a["content"]), SCHEMA), "openai.json-schema", f"{fa} {a['content'][:120]!r}")
    b, _ = oai([{"role": "user", "content": SCHEMA_Q}], True, max_tokens=1024, response_format=rf)
    say(b["content"] == a["content"], "openai.json-schema-stream-equal", b["content"][:120])
    c, finish = oai([{"role": "user", "content": SCHEMA_Q}], max_tokens=2048, think=True, response_format=rf)
    say(valid(jload(c["content"]), SCHEMA) and (c.get("reasoning_content") or "").strip() != "", "openai.json-schema-thinking", f"{finish} reasoning_chars={len(c.get('reasoning_content') or '')} content={c['content'][:120]!r}")
    streamed, end = oai([{"role": "user", "content": SCHEMA_Q}], True, max_tokens=2048, think=True, response_format=rf)
    say(end=="stop" and valid(jload(streamed["content"]),SCHEMA) and streamed["content"]==c["content"],
        "openai.json-schema-thinking-stream", f"finish={end} bytes={len(streamed['content'])}")
    d, fd = oai([{"role": "user", "content": "Describe Paris in a small JSON object: three short fields."}], max_tokens=2048,
                response_format={"type": "json_object"})
    say(fd == "stop" and isinstance(jload(d["content"]), dict), "openai.json-object", f"{fd} {d['content'][:120]!r}")
    st, _, e = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "xml"}})
    say(st == 400 and json.loads(e).get("error", {}).get("message"), "openai.error-bad-response-format", f"HTTP {st} {e[:80]!r}")


def oa_stop():
    a, f = oai([{"role": "user", "content": "Count from 1 to 5, separated by commas."}], stop=["3"])
    b, _ = oai([{"role": "user", "content": "Count from 1 to 5, separated by commas."}], True, stop=["3"])
    say(f == "stop" and "3" not in a["content"] and a["content"].startswith("1") and b["content"] == a["content"], "openai.stop", repr(a["content"]))


def oa_tool_choice():
    m, f = oai([{"role": "user", "content": "Say hello."}], max_tokens=512, tools=[{"type": "function", "function": WEATHER}],
               tool_choice={"type": "function", "function": {"name": "get_weather"}})
    say(f == "tool_calls" and (m.get("tool_calls") or [{}])[0].get("function", {}).get("name") == "get_weather", "openai.tool-choice-named", f"{f}")


def oa_tokenize():
    s = "Hello world, 123 ünïcödé"
    st, _, d = req("POST", "/tokenize", {"content": s})
    toks = json.loads(d).get("tokens") if st == 200 else None
    say(st == 200 and toks and all(isinstance(t, int) for t in toks), "tokenize", f"{len(toks or [])} tokens")
    st, _, d = req("POST", "/detokenize", {"tokens": toks or []})
    say(st == 200 and json.loads(d).get("content") == s, "detokenize-round-trip", d[:80])
    st, _, d = req("POST", "/tokenize", {"content": s, "with_pieces": True})
    p = json.loads(d).get("tokens") if st == 200 else []
    say(st == 200 and [x["id"] for x in p] == toks and "".join(x["piece"] for x in p) == s, "tokenize-pieces", f"{p[:3]}")
    st, _, d = req("POST", "/detokenize", {"tokens": [-5]})
    say(st == 400 and json.loads(d).get("error", {}).get("message"), "detokenize-error", f"HTTP {st} {d[:80]!r}")


def oa_logprobs():
    q = [{"role": "user", "content": "Count from 1 to 5, separated by commas."}]
    plain, _ = oai(q)
    body = {"model": "m", "messages": q, "temperature": 0, "max_tokens": 256, "logprobs": True, "top_logprobs": 3,
            "chat_template_kwargs": {"enable_thinking": False}}
    st, _, d = req("POST", "/v1/chat/completions", body)
    j = json.loads(d)
    ch = j["choices"][0]
    c = (ch.get("logprobs") or {}).get("content") or []
    say(ch["message"].get("content") == plain.get("content"), "openai.logprobs-same-reply", repr(ch["message"].get("content")))
    ok = len(c) == j["usage"]["completion_tokens"] and all(e["logprob"] <= 0 and len(e["top_logprobs"]) == 3 and
         e["top_logprobs"][0]["logprob"] >= e["top_logprobs"][1]["logprob"] >= e["top_logprobs"][2]["logprob"] for e in c)
    say(ok, "openai.logprobs-shape", f"{len(c)} entries, {j['usage']['completion_tokens']} tokens")
    greedy = all(abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-6 and e["top_logprobs"][0]["token"] == e["token"] for e in c)
    say(c and greedy, "openai.logprobs-greedy-is-top", "at temperature 0 each token is the most likely one")
    text = "".join(e["token"] for e in c)
    say(plain.get("content", "") in text and bytes(b for e in c for b in e["bytes"]).decode("utf-8", "replace") == text, "openai.logprobs-tokens-spell-reply", repr(text[:80]))
    st, _, d2 = req("POST", "/v1/chat/completions", dict(body, stream=True))
    sc = []
    for line in d2.split(b"\n"):
        if line.startswith(b"data: {"):
            for chn in json.loads(line[6:]).get("choices") or []:
                sc += (chn.get("logprobs") or {}).get("content") or []
    say([(e["token"], round(e["logprob"], 4)) for e in sc] == [(e["token"], round(e["logprob"], 4)) for e in c], "openai.logprobs-stream-equal", f"{len(sc)} entries")
    st, _, d3 = req("POST", "/v1/chat/completions", dict(body, top_logprobs=99))
    say(st == 400, "openai.logprobs-error-top", f"HTTP {st}")
    say("logprobs" not in json.loads(req("POST", "/v1/chat/completions", dict(body, logprobs=False))[2])["choices"][0], "openai.logprobs-absent-when-off", "")


for c, f in [("openai.json-schema", oa_schema), ("openai.logprobs", oa_logprobs), ("openai.stop", oa_stop), ("openai.tool-choice-named", oa_tool_choice), ("tokenize", oa_tokenize)]:
    run(c, f)
