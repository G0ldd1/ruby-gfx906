#!/usr/bin/env python3
"""tests/testbed/suite.py: live protocol checks of g9-server on the CPU (one g9-testbed process, scripted engine).
  suite.py [-k TEXT] [--jobs N] [--features] [--no-modules] [--env K=V ...] [--bin PATH] [--model GGUF] [--keep-log FILE]
Prints PASS / FAIL / KNOWN a check and a last line; exit 1 when a check fails. KNOWN: a fault this suite found that the
server still has (listed in KNOWN below, with what is wrong); once it is fixed the check says so and fails until it is
taken off the list. The checks run with the server's defaults; the tests/api81_*_smoke.py modules present then run through
tests/api81_smoke.py's client on a second server with every opt-in feature on (harness.SWITCHES). --features turns those on
for the checks as well: what they promise must hold with the features too.
It proves the HTTP side only: no model, no KV cache, no GPU and no speed."""
import argparse, base64, concurrent.futures, http.client, itertools, os, re, runpy, sys, threading, time, traceback
import json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from harness import MARKUP, ROOT, SWITCHES, Server, call

CHECKS, ALONE, KNOWN = [], [], {}
_n = itertools.count(1)
S = None    # the server
E = None    # its engine
FEATURES = False   # --features


def check(f=None, alone=False, known=None):
    """alone: not beside other checks. known: (text the failure must hold, what is wrong)"""
    def add(f):
        name = f.__name__.replace("__", ".").replace("_", "-")
        (ALONE if alone else CHECKS).append((name, f))
        if known:
            KNOWN[name] = known
        return f
    return add(f) if f else add


def key(what="q"):
    """a text no other check uses: scripts and records are found by it"""
    return f"{what}-{next(_n)}-{os.urandom(4).hex()}."


def eq(got, want, what=""):
    assert got == want, f"{what}: got {got!r}, want {want!r}"


# ======================================================================================= one shape for the four APIs
READ = {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}, "required": ["path"]}
PATCH_FORMAT = {"type": "grammar", "syntax": "lark", "definition": 'start: "*** Begin Patch" LF hunk+ "*** End Patch"'}
PATCH = "*** Begin Patch\n*** Add File: notes/a.txt\n+first line\n+  second <b> & \"quoted\" \\n line\n*** End Patch"


class Reply:
    """text, think, calls [(name, args)], ids, end (stop | length | tool | stop_seq), tokens in / cached / out"""
    def __init__(self):
        self.text = self.think = self.end = ""
        self.calls, self.ids, self.error, self.raw = [], [], None, None
        self.n_in = self.n_cached = self.n_out = None
        self.pings = 0

    def same(self, o):
        for k in ("text", "think", "calls", "end", "n_in", "n_out"):
            eq(getattr(o, k), getattr(self, k), f"streamed {k} against whole")
        eq(len(set(o.ids)), len(o.calls), "one id a call")


class Chat:
    path = "/v1/chat/completions"

    def body(self, msgs, tools=False, limit=400, **kw):
        out = []
        for m in msgs:
            if m[0] == "calls":
                out.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in m[1]]})
            elif m[0] == "result":
                out.append({"role": "tool", "tool_call_id": m[1], "content": m[2]})
            else:
                out.append({"role": m[0], "content": m[1]})
        b = {"model": "m", "messages": out, "max_tokens": limit}
        if tools:
            b["tools"] = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": READ}}]
        if "stop" in kw:
            b["stop"] = kw.pop("stop")
        return dict(b, **kw)

    def whole(self, j):
        r = Reply(); r.raw = j
        c = j["choices"][0]; m = c["message"]
        eq(j["object"], "chat.completion"); eq(m["role"], "assistant")
        r.text, r.think = m.get("content") or "", m.get("reasoning_content") or ""
        for t in m.get("tool_calls") or []:
            eq(t["type"], "function")
            r.calls.append((t["function"]["name"], json.loads(t["function"]["arguments"]))); r.ids.append(t["id"])
        r.end = {"tool_calls": "tool"}.get(c["finish_reason"], c["finish_reason"])
        u = j["usage"]; r.n_in, r.n_out = u["prompt_tokens"], u["completion_tokens"]
        eq(u["total_tokens"], r.n_in + r.n_out, "total_tokens")
        r.n_cached = j["timings"]["cache_n"]
        return r

    def folded(self, frames):
        r = Reply(); r.raw = frames
        calls, ids = {}, set()
        for i, (_, f) in enumerate(frames):
            if f == "ping":
                r.pings += 1; continue
            if f == "[DONE]":
                eq(i, len(frames) - 1, "[DONE] is last"); continue
            if "error" in f:
                r.error = f["error"]["message"]; continue
            assert not r.end, "a chunk after the finish_reason"
            ids.add(f["id"]); eq(f["object"], "chat.completion.chunk")
            c = f["choices"][0]; d = c["delta"]
            r.text += d.get("content") or ""; r.think += d.get("reasoning_content") or ""
            for t in d.get("tool_calls") or []:
                if t["index"] not in calls:
                    eq(t["index"], len(calls), "calls in order"); eq(t["type"], "function")
                    calls[t["index"]] = [t["id"], t["function"]["name"], ""]
                calls[t["index"]][2] += t["function"].get("arguments") or ""
            if c["finish_reason"]:
                r.end = {"tool_calls": "tool"}.get(c["finish_reason"], c["finish_reason"])
                r.n_in, r.n_out = f["usage"]["prompt_tokens"], f["usage"]["completion_tokens"]; r.n_cached = f["timings"]["cache_n"]
        eq(len(ids), 1, "one id a stream"); eq(frames[-1][1] == "[DONE]" or r.error is not None, True, "[DONE]")
        r.half = [c[2] for c in calls.values()]
        if r.error is None:
            r.calls = [(c[1], json.loads(c[2])) for c in calls.values()] if r.end == "tool" else []
            r.ids = [c[0] for c in calls.values()][:len(r.calls)]
        return r

    def error_ok(self, j):
        return isinstance(j["error"]["message"], str) and j["error"]["message"] and "type" in j["error"]


class Responses:
    path = "/v1/responses"

    def body(self, msgs, tools=False, limit=400, **kw):
        out = []
        for m in msgs:
            if m[0] == "calls":
                out += [{"type": "function_call", "call_id": i, "name": n, "arguments": json.dumps(a)} for i, n, a in m[1]]
            elif m[0] == "result":
                out.append({"type": "function_call_output", "call_id": m[1], "output": m[2]})
            else:
                out.append({"role": m[0], "content": m[1]})
        b = {"model": "m", "input": out, "max_output_tokens": limit, "store": False}
        if tools:
            b["tools"] = [{"type": "function", "name": "read", "description": "Read a file", "parameters": READ}]
        kw.pop("stop", None)   # the API has none
        return dict(b, **kw)

    def of(self, j):
        r = Reply(); r.raw = j
        eq(j["object"], "response")
        for it in j["output"]:
            if it["type"] == "message":
                eq(it["role"], "assistant"); r.text += "".join(p["text"] for p in it["content"])
            elif it["type"] == "reasoning":
                r.think += "".join(p["text"] for p in it["content"])
            elif it["type"] in ("function_call", "custom_tool_call"):
                if it["status"] != "completed":
                    continue
                r.calls.append((it["name"], json.loads(it["arguments"]) if it["type"] == "function_call" else {"input": it["input"]}))
                r.ids.append(it["call_id"])
        r.end = "tool" if r.calls and j["status"] == "completed" else {"completed": "stop", "incomplete": "length"}.get(j["status"], j["status"])
        if j["status"] == "incomplete":
            eq(j["incomplete_details"], {"reason": "max_output_tokens"})
        if j["error"]:
            r.error = j["error"]["message"]
        if j["usage"]:
            u = j["usage"]; r.n_in, r.n_out, r.n_cached = u["input_tokens"], u["output_tokens"], u["input_tokens_details"]["cached_tokens"]
            eq(u["total_tokens"], r.n_in + r.n_out, "total_tokens")
        return r

    whole = of

    def folded(self, frames):
        """builds the reply from the events alone, and holds it against the last event's response object"""
        pings = sum(1 for _, f in frames if f.get("type") == "keepalive")
        ev = [(n, f) for n, f in frames if f.get("type") != "keepalive"]
        eq([f["sequence_number"] for _, f in ev], list(range(len(ev))), "sequence numbers")
        for n, f in ev:
            eq(n, f["type"], "event name")
        eq([n for n, _ in ev[:2]], ["response.created", "response.in_progress"], "first events")
        last = ev[-1][1]
        assert ev[-1][0] in ("response.completed", "response.incomplete", "response.failed"), f"last event {ev[-1][0]}"
        eq(ev[-1][0], "response." + last["response"]["status"]); eq(last["response"]["id"], ev[0][1]["response"]["id"])
        items, open_ = [], None
        for n, f in ev[2:-1]:
            if n == "response.output_item.added":
                eq(f["output_index"], len(items)); eq(f["item"]["status"], "in_progress")
                if open_ is not None:   # a call that was never finished
                    items[open_]["cut"] = True
                items.append({"id": f["item"]["id"], "type": f["item"]["type"], "text": "", "done": None}); open_ = len(items) - 1
                continue
            it = items[f["output_index"]]
            eq(f["output_index"], open_, f"{n} belongs to the open item")
            if n == "response.output_item.done":
                eq(f["item"]["id"], it["id"]); eq(f["item"]["status"] in ("completed", "incomplete"), True); it["done"] = f["item"]; open_ = None
                continue
            eq(f["item_id"], it["id"], n)
            if n.endswith(".delta"):
                it["text"] += f["delta"]
            elif n.endswith("_text.done"):
                eq(f["text"], it["text"], n)
            elif n.endswith("arguments.done"):
                eq(f["arguments"], it["text"], n); json.loads(f["arguments"])
            elif n.endswith("input.done"):
                eq(f["input"], it["text"], n)
        out = last["response"]["output"]
        if last["response"]["status"] == "completed":   # a call that broke after a whole one: seen in the events, never offered
            items = [i for i in items if i["done"] or not i["type"].endswith("_call")]
        eq([(o["id"], o["type"]) for o in out], [(i["id"], i["type"]) for i in items], "output items against events")
        for o, i in zip(out, items):
            if i["done"]:
                eq(o, i["done"], "final item against its done event")
            else:
                eq(o["status"], "incomplete", "an item without a done event")
        r = self.of(last["response"]); r.raw = frames; r.pings = pings
        return r

    error_ok = Chat.error_ok


class Anthropic:
    path = "/v1/messages"

    def body(self, msgs, tools=False, limit=400, **kw):
        out, sys_ = [], None
        for m in msgs:
            if m[0] == "calls":
                out.append({"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in m[1]]})
            elif m[0] == "result":
                part = {"type": "tool_result", "tool_use_id": m[1], "content": m[2]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(part)
                else:
                    out.append({"role": "user", "content": [part]})
            elif m[0] == "system":
                sys_ = m[1]
            else:
                out.append({"role": m[0], "content": m[1]})
        b = {"model": "m", "messages": out, "max_tokens": limit, "thinking": {"type": "enabled", "budget_tokens": 1024}}
        if sys_:
            b["system"] = sys_
        if tools:
            b["tools"] = [{"name": "read", "description": "Read a file", "input_schema": READ}]
        if "stop" in kw:
            b["stop_sequences"] = kw.pop("stop")
        return dict(b, **kw)

    END = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool", "stop_sequence": "stop"}

    def whole(self, j):
        r = Reply(); r.raw = j
        eq((j["type"], j["role"]), ("message", "assistant"))
        for b in j["content"]:
            if b["type"] == "text":
                r.text += b["text"]
            elif b["type"] == "thinking":
                r.think += b["thinking"]
            else:
                eq(b["type"], "tool_use"); r.calls.append((b["name"], b["input"])); r.ids.append(b["id"])
        r.end = self.END[j["stop_reason"]]
        u = j["usage"]; r.n_in, r.n_out, r.n_cached = u["input_tokens"] + u["cache_read_input_tokens"], u["output_tokens"], u["cache_read_input_tokens"]
        return r

    def folded(self, frames):
        r = Reply()
        ev = []
        for n, f in frames:
            eq(n, f["type"], "event name")
            if n == "ping":
                r.pings += 1
            elif n == "error":
                r.error = f["error"]["message"]
            else:
                ev.append(f)
        eq(ev[0]["type"], "message_start")
        msg, blocks, open_ = dict(ev[0]["message"]), [], None
        for f in ev[1:]:
            t = f["type"]
            if t == "content_block_start":
                eq((f["index"], open_), (len(blocks), None), "block order"); open_ = f["index"]; blocks.append(dict(f["content_block"], _json=""))
            elif t == "content_block_delta":
                eq(f["index"], open_); b, d = blocks[-1], f["delta"]
                if d["type"] == "text_delta": b["text"] += d["text"]
                elif d["type"] == "thinking_delta": b["thinking"] += d["thinking"]
                elif d["type"] == "input_json_delta": b["_json"] += d["partial_json"]
            elif t == "content_block_stop":
                eq(f["index"], open_); open_ = None
            elif t == "message_delta":
                eq(open_, None, "blocks closed"); msg.update(f["delta"]); msg["usage"] = f["usage"]
        r.half = [b["_json"] for b in blocks if b["type"] == "tool_use"]
        if r.error is not None:
            r.raw = frames
            return r
        eq(ev[-1]["type"], "message_stop")
        if msg["stop_reason"] != "tool_use":
            blocks = [b for b in blocks if b["type"] != "tool_use"]   # what the SDK's caller must not run
        for b in blocks:
            j = b.pop("_json")
            if b["type"] == "tool_use":
                b["input"] = json.loads(j or "{}")
        msg["content"] = blocks
        w = self.whole(msg); w.pings, w.half, w.raw = r.pings, r.half, frames
        return w

    def error_ok(self, j):
        return j["type"] == "error" and isinstance(j["error"]["message"], str) and j["error"]["message"] and j["error"]["type"]


class Ollama:
    path = "/api/chat"

    def body(self, msgs, tools=False, limit=400, **kw):
        out = []
        for m in msgs:
            if m[0] == "calls":
                out.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": n, "arguments": a}} for _, n, a in m[1]]})
            elif m[0] == "result":
                out.append({"role": "tool", "tool_name": "read", "content": m[2]})
            else:
                out.append({"role": m[0], "content": m[1]})
        o = {"num_predict": limit}
        if "stop" in kw:
            o["stop"] = kw.pop("stop")
        b = {"model": "m", "messages": out, "options": o, "stream": False}
        if tools:
            b["tools"] = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": READ}}]
        return dict(b, **kw)

    def whole(self, j):
        r = Reply(); r.raw = j
        eq(j["done"], True); m = j["message"]; eq(m["role"], "assistant")
        r.text, r.think = m["content"], m.get("thinking") or ""
        r.calls = [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]
        r.ids = list(range(len(r.calls)))   # Ollama has no call ids
        r.end = "tool" if r.calls else j["done_reason"]
        r.n_in, r.n_out = j["prompt_eval_count"], j["eval_count"]
        return r

    def folded(self, frames):
        lines = [f for _, f in frames]
        if "error" in lines[-1]:
            r = Reply(); r.error = lines[-1]["error"]; r.raw = frames
            assert not any(l.get("message", {}).get("tool_calls") for l in lines), "a broken call was sent"
            return r
        assert all(l["done"] is False for l in lines[:-1]), "done before the last line"
        j = dict(lines[-1], message={"role": "assistant", "content": "", "thinking": "", "tool_calls": []})
        for l in lines:
            m = l["message"]
            j["message"]["content"] += m["content"]; j["message"]["thinking"] += m.get("thinking") or ""; j["message"]["tool_calls"] += m.get("tool_calls") or []
        r = self.whole(j); r.raw = frames
        return r

    def error_ok(self, j):
        return isinstance(j["error"], str) and j["error"] != ""


APIS = {"chat": Chat(), "responses": Responses(), "anthropic": Anthropic(), "ollama": Ollama()}


def ask(api, body, status=200):
    j = S.post(api.path, dict(body, stream=False), status)
    return api.whole(j) if status == 200 else j


def ask_broken(api, body):
    """a whole reply that breaks off inside a call. With the tool features on, Chat and Responses may answer with an error"""
    st, _, d = S.raw("POST", api.path, dict(body, stream=False))
    if FEATURES and st == 500:
        assert api.error_ok(json.loads(d)) and "tool" in d.decode(), d[:300]
        return None
    assert st == 200, f"HTTP {st} {d[:300]!r}"
    return api.whole(json.loads(d))


def ask_stream(api, body):
    return api.folded(S.stream(api.path, body))


def both(api, k, body, text, **script):
    """the same script whole and streamed: two equal replies"""
    E.say(k, text, times=2, **script)
    w, s = ask(api, body), ask_stream(api, body)
    w.same(s)
    return w, s


def for_apis(names="chat responses anthropic ollama", **opts):
    """one check an API: f(api)"""
    def deco(f):
        for n in names.split():
            def g(api=APIS[n]):
                f(api)
            g.__name__ = f"{n}__{f.__name__}"
            check(g, **opts)
        return f
    return deco


# ======================================================================================= replies
@for_apis()
def plain(api):
    k = key()
    w, s = both(api, k, api.body([("system", "Be brief."), ("user", k)]), "Hello, world. Caf\u00e9 \U0001F600\u200d\U0001F525 \u4f60\u597d <b>&amp;</b>\n\n- a\n- b")
    eq(w.text, "Hello, world. Caf\u00e9 \U0001F600\u200d\U0001F525 \u4f60\u597d <b>&amp;</b>\n\n- a\n- b"); eq((w.think, w.calls, w.end), ("", [], "stop"))
    a, b = E.log(k)
    eq((w.n_in, w.n_out), (a["n_prompt"], a["n_gen"]), "usage against the engine"); eq(a["prompt"], b["prompt"], "same prompt streamed or not")
    assert a["prompt"].index("Be brief.") < a["prompt"].index(k), "system before user"
    deltas = [f for _, f in s.raw if isinstance(f, dict)]
    assert len(deltas) > 8, f"streamed in {len(deltas)} pieces only"


@for_apis()
def reasoning(api):
    k = key()
    w, _ = both(api, k, api.body([("user", k)]), "The answer is 4.", think="Two and two.\n\nIs it 4? Yes.")
    eq((w.think, w.text, w.end), ("Two and two.\n\nIs it 4? Yes.", "The answer is 4.", "stop"))


@for_apis()
def one_call(api):
    k = key()
    w, _ = both(api, k, api.body([("user", k)], tools=True), "Reading.\n" + call("read", path="src/a b.txt", n=12), think="I need the file.")
    eq(w.calls, [("read", {"path": "src/a b.txt", "n": 12})]); eq((w.think, w.text.strip(), w.end), ("I need the file.", "Reading.", "tool"))
    for r in E.log(k):
        assert r["grammar"] and r["grammar_ok"] and r["grammar_end_ok"], f"the tool grammar refuses a right call at {r['grammar_refused']!r}"


@for_apis()
def two_calls(api):
    k = key()
    v = "line 1\n  \"two\" \\ {x} </b>\n\nlast"
    w, _ = both(api, k, api.body([("user", k)], tools=True), call("read", path=v, n=1) + "\n" + call("read", path="b"))
    eq(w.calls, [("read", {"path": v, "n": 1}), ("read", {"path": "b"})]); eq(w.end, "tool"); eq(len(set(w.ids)), 2, "ids")
    assert all(r["grammar_ok"] for r in E.log(k)), "the grammar refuses a second call"


@for_apis()
def call_results(api):
    """a turn with two calls, their results, the answer: what the model is shown, in order, once"""
    k = key()
    first = [("user", k)]
    E.say(k, call("read", path="A") + "\n" + call("read", path="B"))
    w = ask(api, api.body(first, tools=True))
    ids = w.ids if api is not APIS["ollama"] else ["x", "y"]
    turn2 = first + [("calls", [(i, n, a) for i, (n, a) in zip(ids, w.calls)]), ("result", ids[0], "RESULT-ONE"), ("result", ids[1], "RESULT-TWO"), ("user", "And now?")]
    E.say(k, "Both read.", times=2)
    a, b = ask(api, api.body(turn2, tools=True)), ask_stream(api, api.body(turn2, tools=True))
    a.same(b); eq((a.text, a.end), ("Both read.", "stop"))
    p = E.log(k)[1]["prompt"]
    at = [p.index(x) for x in (k, "<parameter=path>\nA\n", "<parameter=path>\nB\n", "RESULT-ONE", "RESULT-TWO", "And now?")]
    eq(at, sorted(at), "order in the prompt")
    eq([p.count(x) for x in ("RESULT-ONE", "RESULT-TWO", "And now?")], [1, 1, 1], "each once")


@for_apis("chat anthropic ollama")
def stop_text(api):
    k = key()
    w, _ = both(api, k, api.body([("user", k)], stop=["END OF IT", "never"]), "One two three END OF IT four")
    eq((w.text.rstrip(), w.end), ("One two three", "stop"))
    if api is APIS["anthropic"]:
        eq((w.raw["stop_reason"], w.raw["stop_sequence"]), ("stop_sequence", "END OF IT"))
    eq(E.log(k)[0]["stop_word"], "END OF IT")


@for_apis()
def token_limit(api):
    k = key()
    w, _ = both(api, k, api.body([("user", k)], limit=9, **({"thinking": {"type": "disabled"}} if api is APIS["anthropic"] else {"think": False} if api is APIS["ollama"]
                else {"reasoning": {"effort": "none"}} if api is APIS["responses"] else {"enable_thinking": False})), "a b c d e f g h i j k l m n o p q r s t")
    eq((w.end, w.n_out), ("length", 9)); eq(w.text, "a b c d e f g h i")


@for_apis()
def limit_in_thinking(api):
    k = key()
    body = api.body([("user", k)], limit=6)
    E.say(k, "answer", think="one two three four five six seven eight nine", times=2)
    w, s = ask(api, body), ask_stream(api, body)
    w.same(s); eq((w.text, w.end), ("", "length")); assert w.think.startswith("one two"), w.think


@for_apis()
def limit_in_call(api):
    """a call cut by the limit is never given as a call"""
    k = key()
    body = api.body([("user", k)], tools=True, limit=22)
    E.say(k, call("read", path="a/very/long/path/that/goes/on/and/on/and/on.txt"), think="", times=2)
    w, s = ask(api, body), ask_stream(api, body)
    for r in (w, s):
        eq((r.end, r.calls), ("length", []))


@for_apis()
def broken_call(api):
    """the model stops inside a call: whole, its text and no call; streamed, an error and no finished call"""
    k = key()
    body = api.body([("user", k)], tools=True)
    E.say(k, "Now.\n" + call("read", path="abc")[:-32], times=2)
    if w := ask_broken(api, body):
        eq(w.calls, []); assert "abc" in w.text, w.text
    s = ask_stream(api, body)
    assert s.error and ("tool" if FEATURES else "tool call") in s.error, f"no error in the stream: {s.raw[-2:]}"
    eq(s.calls, [], "calls after an error")


@for_apis("chat responses anthropic ollama")
def broken_call_reasoning(api):
    k = key()
    E.say(k, "Now.\n" + call("read", path="abc")[:-32], think="SECRET-PLAN")
    w = ask_broken(api, api.body([("user", k)], tools=True))
    if w is None:
        return
    eq(w.calls, []); assert "</think>" not in w.text and "SECRET-PLAN" not in w.text, f"reasoning in the content: {w.text!r}"


@for_apis()
def unknown_tool(api):
    k = key()
    w, _ = both(api, k, api.body([("user", k)], tools=True), "Trying.\n" + call("write", path="x"))
    eq(w.calls, []); eq(w.end, "stop"); assert "write" in w.text, "the text the model wrote is lost"
    assert not E.log(k)[0]["grammar_ok"], "the grammar let an undeclared tool through"


@for_apis()
def no_tools_no_calls(api):
    """without tools, call markup is text"""
    k = key()
    w, _ = both(api, k, api.body([("user", k)]), "Write " + call("read", path="x") + " to call it.")
    eq((w.calls, w.end), ([], "stop")); assert "read" in w.text


# ======================================================================================= failures and recovery
@for_apis()
def engine_error(api):
    for after in (0, 4):
        k = key()
        E.say(k, "one two three four five six", fail="scripted failure", fail_after=after, times=2)
        body = api.body([("user", k)])
        j = S.post(api.path, dict(body, stream=False), 500)
        assert api.error_ok(j) and "scripted failure" in json.dumps(j), j
        s = ask_stream(api, body)
        assert s.error and "scripted failure" in s.error, f"stream: {s.raw[-2:]}"
        E.say(k, "Back again.")
        eq(ask(api, body).text, "Back again.", "the next request")


@for_apis()
def engine_error_in_call(api):
    k = key()
    E.say(k, call("read", path="abcdefgh ijkl mnop"), fail="scripted failure", fail_after=18)
    s = ask_stream(api, api.body([("user", k)], tools=True))
    assert s.error, s.raw[-2:]
    eq(s.calls, [])


@for_apis()
def bad_requests(api):
    n0 = len(E.log())
    for body in (b"{not json", b"[]", b"", {"model": "m"}, dict(api.body([("user", "x")]), messages="x", input=7)):
        st, ct, d = S.raw("POST", api.path, body)
        if body == {"model": "m"} and api is APIS["ollama"]:   # no messages: Ollama loads the model
            assert st == 200 and json.loads(d)["done_reason"] == "load", f"{body!r}: HTTP {st} {d[:200]!r}"
            continue
        assert st == 400 and "json" in ct and api.error_ok(json.loads(d)), f"{body!r}: HTTP {st} {d[:200]!r}"
    bad = {"temperature": "hot"} if api is not APIS["ollama"] else {"options": {"temperature": "hot"}}
    assert api.error_ok(ask(api, dict(api.body([("user", "x")]), **bad), 400))


@for_apis()
def too_long(api):
    k = key()
    body = api.body([("user", k + " word" * (S.ctx + 100))])
    for stream in (False, True):
        j = S.post(api.path, dict(body, stream=stream), 400)
        assert api.error_ok(j), j
        m = json.dumps(j)
        assert {"chat": "context_length_exceeded", "responses": "context_length_exceeded", "anthropic": "prompt is too long", "ollama": "context"}[
            next(n for n, a in APIS.items() if a is api)] in m, m[:300]
    eq(E.log(k), [], "the engine must not see it")


@for_apis()
def not_found(api):
    base = {"/v1/messages": "/v1/messages/nope", "/api/chat": "/api/nope"}.get(api.path, "/v1/nope")
    assert api.error_ok(S.post(base, {}, 404))


@for_apis()
def no_key(api):
    k = key()
    for h in ({"Authorization": None}, {"Authorization": "Bearer wrong"}, {"Authorization": None, "x-api-key": S.key[:-1]}):
        assert api.error_ok(S.post(api.path, api.body([("user", k)]), 401, h))
    S.post(api.path, dict(api.body([("user", k)]), stream=False), 200, {"Authorization": None, "x-api-key": S.key})
    eq(len(E.log(k)), 1, "requests that reached the engine")


# ======================================================================================= clients that leave
@for_apis()
def leave(api):
    """whole and streamed, before the first token, in the reasoning, in the text and inside a call: the engine is told
    within the server's one-second look (whole) or at the next write, the slot is free, the next request is fine"""
    text = "Reading.\n" + call("read", path="some/long/path/of/a/file.txt")
    cases = [(stream, stage) for stream in (False, True) for stage in ("prefill", 3, 13, 30)
             if not (api is APIS["ollama"] and stream)]   # the ollama.leave-* checks below
    runs, held = [], []
    try:
        leave_cases(api, text, cases, runs, held)
    finally:   # a server that misses it must not lose the slots for the other checks as well
        for sid in held:
            E.release(sid)
    k = key()
    E.say(k, "Still here.")
    eq(ask(api, api.body([("user", k)])).text, "Still here.")


def leave_cases(api, text, cases, runs, held):
    for stream, stage in cases:
        k = key()
        kw = {"hold_prefill": True} if stage == "prefill" else {"hold_after": stage}
        held.append(E.say(k, text, think="Let me think about this file now", **kw))
        c = S.open(api.path, dict(api.body([("user", k)], tools=True), stream=stream))
        runs.append((k, stream, stage, c))
        if len(runs) == 4 or (stream, stage) == cases[-1]:   # four at a time: other checks need slots too
            t0 = {}
            for k, stream, stage, c in runs:
                E.wait(k, "prefill-held" if stage == "prefill" else "held", timeout=15)
                if stream and stage != "prefill":
                    next(c.frames())
                c.drop(); t0[k] = time.time()
            for k, stream, stage, _ in runs:
                r = E.wait(k, "cancelled", timeout=t0[k] + 3 - time.time())
                eq(r["n_gen"], 0 if stage == "prefill" else stage, "tokens after the client left")
            runs.clear()


OL = "a streamed /api/chat or /api/generate request has no look at its client (the other APIs' KeepAlive has): "


@check(known=("did not reach cancelled", OL + "one that leaves while its prompt waits or is read is not noticed before the first token"))
def ollama__leave_before_the_first_token():
    api, k = APIS["ollama"], key()
    sid = E.say(k, "never", hold_prefill=True)
    c = S.open(api.path, dict(api.body([("user", k)]), stream=True))
    E.wait(k, "prefill-held"); c.drop()
    try:
        E.wait(k, "cancelled", timeout=2.5)
    finally:
        E.release(sid)


def ollama_leave(text, tools):
    api, k = APIS["ollama"], key()
    E.say(k, text, delay_ms=10)
    c = S.open(api.path, dict(api.body([("user", k)], tools=tools, limit=4000), stream=True))
    while (E.log(k) or [{"n_gen": 0}])[0]["n_gen"] < 20:
        time.sleep(0.005)
    c.drop()
    E.wait(k, "cancelled", timeout=2.5)


@check
def ollama__leave_in_the_text():
    ollama_leave("word " * 400, False)


@check(known=("did not reach cancelled", OL + "one that leaves while a tool call is written (nothing is sent until its end) is not noticed: the call is written to its end"))
def ollama__leave_inside_a_call():
    ollama_leave(call("read", path="word " * 400), True)


@check(alone=True)
def leave__while_queued():
    """every slot taken: a waiting client that leaves never gets one, and the waiting ones that stay do, in order"""
    hs = []
    for _ in range(S.slots):
        k = key("busy"); hs.append((k, E.say(k, "done", hold_prefill=True)))
    cs = [S.open("/v1/chat/completions", dict(Chat().body([("user", k)]), stream=True)) for k, _ in hs]
    for k, _ in hs:
        E.wait(k, "prefill-held")
    for name, api in APIS.items():
        for stream in (False, True)[:1 if name == "ollama" else 2]:   # ollama.leave-before-the-first-token
            k = key("queued"); E.say(k, "never")
            c = S.open(api.path, dict(api.body([("user", k)]), stream=stream))
            E.wait(k, "queued"); c.drop()
            r = E.wait(k, "cancelled", timeout=3)
            eq((r["slot"], r["n_gen"]), (-1, 0), f"{name}: a client that left the queue")
    stay = [key("stay") for _ in range(3)]
    sc = []
    for k in stay:
        E.say(k, "mine " + k)
        sc.append(S.open("/v1/chat/completions", dict(Chat().body([("user", k)]), stream=True))); E.wait(k, "queued")
    m = S.raw("GET", "/metrics")[2].decode()
    assert re.search(r"^llamacpp:requests_deferred 3$", m, re.M), "requests_deferred is not 3"
    eq(sum(s["is_processing"] for s in S.get("/slots")), S.slots)
    E.release(hs[0][1])
    for k, c in zip(stay, sc):
        eq(Chat().folded(list(c.frames())).text, "mine " + k)
    eq([E.wait(k, "done")["slot"] for k in stay], [E.log(hs[0][0])[0]["slot"]] * 3, "the one free slot")
    for _, s in hs[1:]:
        E.release(s)
    for c in cs:
        eq(Chat().folded(list(c.frames())).text, "done")


# ======================================================================================= several clients at once
@check
def sessions__interleaved():
    """two chats, token by token in turn: each gets its own words, on its own slot"""
    for a, b in itertools.combinations(APIS.values(), 2):
        ka, kb = key("alice"), key("bob")
        sa, sb = E.say(ka, "ALICE " * 12, hold_after=6, think="A"), E.say(kb, "BOB " * 12, hold_after=6, think="B")
        ca = S.open(a.path, dict(a.body([("user", ka)]), stream=True)); cb = S.open(b.path, dict(b.body([("user", kb)]), stream=True))
        ra, rb = E.wait(ka, "held"), E.wait(kb, "held")
        assert ra["slot"] != rb["slot"], "two running chats share a slot"
        E.release(sb); E.release(sa)
        fa, fb = a.folded(list(ca.frames())), b.folded(list(cb.frames()))
        eq((fa.text.split(), fb.text.split()), (["ALICE"] * 12, ["BOB"] * 12)); eq((fa.think, fb.think), ("A", "B"))
        assert kb not in ra["prompt"] and ka not in rb["prompt"], "a prompt holds the other chat"
        assert "BOB" not in json.dumps(fa.raw) and "ALICE" not in json.dumps(fb.raw)


@check(alone=True)
def sessions__crowd():
    """64 requests of 16 clients over all APIs, more than the slots: every reply is its own"""
    def one(i):
        api = list(APIS.values())[i % 4]
        k = key("crowd")
        E.say(k, f"reply for {k} " + "x " * (i % 7) + (call("read", path=k) if i % 3 == 0 else ""), think="t " + k)
        body = api.body([("user", k)], tools=True)
        r = ask_stream(api, body) if i % 2 else ask(api, body)
        assert r.text.startswith("reply for " + k) and r.think == "t " + k and r.calls == ([("read", {"path": k})] if i % 3 == 0 else []), (k, r.text, r.think, r.calls)
        return set(r.ids) if api is not APIS["ollama"] else set()
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        ids = list(ex.map(one, range(64)))
    eq(sum(map(len, ids)), len(set().union(*ids)), "call ids are unique over all requests")


@check(alone=True)
def sessions__reuse_is_counted():
    """the next turn of a chat reuses its slot; each API reports the tokens the engine reused"""
    for name in ("chat", "responses", "anthropic"):
        api, k = APIS[name], key("long " + "word " * 300)
        E.say(k, "First."); E.say(k, "Second.")
        a = ask(api, api.body([("user", k)]))
        b = ask(api, api.body([("user", k), ("assistant", "First."), ("user", "More?")]))
        r1, r2 = E.log(k)
        eq((a.n_in, b.n_in), (r1["n_prompt"], r2["n_prompt"])); eq((a.n_cached, b.n_cached), (r1["n_reused"], r2["n_reused"]), name)
        assert r2["n_reused"] >= 300 and r1["slot"] == r2["slot"], (name, r2["n_reused"])


@check(alone=True)
def sessions__a_header_keeps_chats_apart():
    """X-Ruby-Session on every API that writes a reply: the same chat is never reused across sessions, and is within one"""
    gem = "/v1beta/models/ruby-testbed:generateContent"
    routes = [(n, a.path, lambda k, a=a: dict(a.body([("user", k)]), stream=False)) for n, a in APIS.items()]
    routes += [("gemini", gem, lambda k: {"contents": [{"role": "user", "parts": [{"text": k}]}]}),
               ("ollama generate", "/api/generate", lambda k: {"model": "m", "prompt": k, "stream": False}),
               ("completions", "/v1/completions", lambda k: {"model": "m", "prompt": k, "stream": False, "max_tokens": 20})]
    for name, path, body in routes:
        k = key("private")   # first in the text: two APIs' chats share only the template's opening
        E.say(k, "Yes.")
        for h in ("a", "b", "b", None):
            S.post(path, body(k + " word" * 300), 200, {"X-Ruby-Session": h * 64} if h else None)
        got = [r["n_reused"] for r in E.log(k)]
        assert max(got[0], got[1], got[3]) < 40 and got[2] >= 300, f"{name}: tokens reused by session a, b, b again and none: {got}"
        S.post(path, body(k), 400, {"X-Ruby-Session": "not-a-session"})


# ======================================================================================= keep-alives and slow tokens
@check
def keepalive__while_reading():
    """nothing to send for 1.3 s (G9_SSE_PING=1): each API's own keep-alive, and the reply after it is whole"""
    runs = []
    for name in ("chat", "responses", "anthropic", "ollama"):
        api, k = APIS[name], key("slow")
        E.say(k, "Finally.", prefill_ms=1300)
        runs.append((name, api, S.open(api.path, dict(api.body([("user", k)]), stream=True))))
    for name, api, c in runs:
        r = api.folded(list(c.frames()))
        eq((r.text, r.end), ("Finally.", "stop"), name)
        assert (r.pings > 0) == (name != "ollama"), f"{name}: {r.pings} pings"


@check
def slow__tokens_arrive_one_by_one():
    k = key("slow")
    E.say(k, "one two three four five six", delay_ms=40)
    seen = []
    with S.open("/v1/chat/completions", dict(Chat().body([("user", k)]), stream=True)) as c:
        for _, f in c.frames():
            if isinstance(f, dict) and f["choices"][0]["delta"].get("content"):
                seen.append(time.time())
    assert len(seen) == 6 and seen[-1] - seen[0] > 0.15, f"{len(seen)} deltas in {seen[-1] - seen[0]:.2f} s: held back"


# ======================================================================================= Chat only
@check
def chat__logprobs():
    k = key(); E.say(k, "Yes, it is.", think="hm", times=2)
    b = Chat().body([("user", k)], logprobs=True, top_logprobs=3)
    w = ask(APIS["chat"], b)
    lp = w.raw["choices"][0]["logprobs"]["content"]
    eq(len(lp), w.n_out); assert all(len(x["top_logprobs"]) == 3 for x in lp)
    assert b"".join(bytes(x["bytes"]) for x in lp).endswith("Yes, it is.".encode())
    st = [f["choices"][0]["logprobs"]["content"] for _, f in S.stream("/v1/chat/completions", b) if isinstance(f, dict) and f["choices"][0].get("logprobs")]
    eq(st, [lp], "streamed logprobs")
    ask(APIS["chat"], dict(b, top_logprobs=21), 400)


@check
def chat__sampling_reaches_the_engine():
    k = key(); E.say(k, "ok")
    ask(APIS["chat"], Chat().body([("user", k)], temperature=0.25, top_p=0.5, top_k=7, seed=1234, stop="zz", max_completion_tokens=77))
    r = E.log(k)[0]
    eq((r["temperature"], r["top_p"], r["top_k"], r["seed"], r["stop"], r["max_tokens"]), (0.25, 0.5, 7, 1234, ["zz"], 77))


@check
def chat__json_schema():
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}
    for text, ok in (('{"name": "Ann", "age": 4}', True), ('{"name": "Ann"}', False), ('{"name": "Ann", "age": "4"}', False), ("Sure! {", False)):
        for api, extra in ((APIS["chat"], {"response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}}),
                           (APIS["responses"], {"text": {"format": {"type": "json_schema", "name": "p", "schema": schema}}})):
            k = key(); E.say(k, text, think="hm")
            ask(api, api.body([("user", k)], **extra))
            r = E.log(k)[0]
            eq(r["grammar"], True); eq(r["grammar_ok"] and r["grammar_end_ok"], ok, f"grammar on {text}")


@check
def chat__json_schema_strict_preflight():
    for api in (APIS["chat"], APIS["responses"]):
        for flag in ("true", True):
            k = key()
            E.say(k, '{"x":1}')
            f = {"name": "strict", "strict": flag, "schema": {"type": "object"}}
            extra = ({"response_format": {"type": "json_schema", "json_schema": f}} if api is APIS["chat"] else
                     {"text": {"format": dict(f, type="json_schema")}})
            path = "/v1/chat/completions" if api is APIS["chat"] else "/v1/responses"
            status, content, data = S.raw("POST", path, api.body([("user", k)], stream=True, **extra))
            if flag is True:
                eq(status, 200)
                eq(E.log(k)[0]["grammar"], True)
            else:
                eq(status, 400, "reject invalid strict before opening stream")
                eq("strict" in data.decode(), True)
                eq(E.log(k), [])


@check
def chat__json_schema_beside_tools():
    schema = {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}, "required": ["path", "n"], "additionalProperties": False}
    chat = {"response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}, "tools": [{"type": "function", "function": {"name": "read", "parameters": READ}}]}
    resp = {"text": {"format": {"type": "json_schema", "name": "p", "schema": schema}}, "tools": [{"type": "function", "name": "read", "parameters": READ}]}
    for text, ok in (('{"path": "a", "n": 4}', True), (call("read", path="a"), True), ('{"path": "a"}', False), ("Sure, I will look.", False), (call("read", n=3), False)):
        for api, extra in ((APIS["chat"], chat), (APIS["responses"], resp)):
            k = key(); E.say(k, text, think="hm")
            ask(api, api.body([("user", k)], **extra))
            r = E.log(k)[0]
            eq(r["grammar"], True); eq(r["grammar_ok"] and r["grammar_end_ok"], ok, f"grammar beside tools on {text}")
            eq(r["prompt"].count("It must match this JSON schema"), 1, "the model is told the form of the answer")
    for choice, text, ok in (("required", call("read", path="a"), True), ("required", '{"path": "a", "n": 4}', False), ("none", '{"path": "a", "n": 4}', True)):
        k = key(); E.say(k, text)
        ask(APIS["chat"], APIS["chat"].body([("user", k)], tool_choice=choice, **chat))
        r = E.log(k)[0]
        eq(r["grammar_ok"] and r["grammar_end_ok"], ok, f"tool_choice {choice} beside a schema on {text}")
        eq("It must match this JSON schema" in r["prompt"], False, f"tool_choice {choice}: no such line")
    k = key(); E.say(k, '{"path": "a", "n": 4}')   # a system prompt of the client's own stays first
    ask(APIS["chat"], APIS["chat"].body([("system", "Be brief."), ("user", k)], **chat))
    p = E.log(k)[0]["prompt"]; eq(0 <= p.find("Be brief.") < p.find("It must match this JSON schema") < p.find(k), True, "the order in the prompt")


@check
def chat__tool_choice():
    T = {"tools": [{"type": "function", "function": {"name": n, "parameters": READ}} for n in ("read", "look")]}
    c = APIS["chat"]
    named = {"type": "function", "function": {"name": "look"}}
    for choice, text, ok in (("required", call("read", path="a"), True), ("required", "No call.", False), (named, call("look", path="a"), True), (named, call("read", path="a"), False),
                             ("auto", "No call.", True), ("auto", call("read", n=3), False)):
        k = key(); E.say(k, text)
        ask(c, dict(c.body([("user", k)]), tool_choice=choice, **T))
        r = E.log(k)[0]
        eq(r["grammar_ok"] and r["grammar_end_ok"], ok, f"grammar for tool_choice {choice} on {text!r} (refused {r['grammar_refused']!r})")
    k = key(); E.say(k, "Fine.")
    ask(c, dict(c.body([("user", k)]), tool_choice="none", **T)); eq(E.log(k)[0]["grammar"], False)
    ask(c, dict(c.body([("user", k)]), tool_choice={"type": "function", "function": {"name": "nope"}}, **T), 400)


# ======================================================================================= Responses only
def patch_tools():
    return [{"type": "custom", "name": "apply_patch", "description": "Edit files", "format": PATCH_FORMAT}]


@check
def responses__patch_call():
    api, k = APIS["responses"], key()
    b = api.body([("user", k)], tools=False, tools_=None); b.pop("tools_"); b["tools"] = patch_tools()
    w, s = both(api, k, b, call("apply_patch", input=PATCH), think="edit")
    eq(w.calls, [("apply_patch", {"input": PATCH})])
    names = [n for n, _ in s.raw]
    eq(names.count("response.custom_tool_call_input.done"), 1); assert not any("function_call" in (n or "") for n in names)
    # the call and its output come back as input: the model sees its own patch and the result
    it = next(i for i in w.raw["output"] if i["type"] == "custom_tool_call")
    E.say(k, "Done.")
    r = ask(api, dict(b, input=b["input"] + w.raw["output"] + [{"type": "custom_tool_call_output", "call_id": it["call_id"], "output": "PATCH-OK"}]))
    eq(r.text, "Done."); p = E.log(k)[-1]["prompt"]
    assert p.count("*** Begin Patch\n*** Add File: notes/a.txt") == 1 and p.index("*** End Patch") < p.index("PATCH-OK"), p[-900:]


@check
def responses__bad_patch():
    """a patch the client would refuse is its to refuse (Codex tells the model why); a call cut inside its JSON is never finished"""
    api = APIS["responses"]
    for text in ("*** Add File: a\n+x", PATCH[:60], PATCH + "\n\n"):
        k = key(); E.say(k, call("apply_patch", input=text), times=2)
        w, s = ask(api, b := dict(api.body([("user", k)]), tools=patch_tools())), ask_stream(api, b)
        eq((w.calls, s.calls), ([("apply_patch", {"input": text})],) * 2)
    k = key(); E.say(k, call("apply_patch", input=PATCH)[:-50], times=2)
    b = dict(api.body([("user", k)]), tools=patch_tools())
    s = ask_stream(api, b)
    assert s.error and s.calls == [], s.raw[-1]
    assert not any(n == "response.output_item.done" and f["item"]["type"] == "custom_tool_call" for n, f in s.raw)
    st, _, d = S.raw("POST", api.path, b)
    assert st == 500 or not [i for i in json.loads(d)["output"] if i["type"].endswith("_call")], d[:300]


@check
def responses__whole_call_then_broken():
    """Codex runs a call when it is done, and would run it again after a failed reply: the reply ends with it"""
    api, k = APIS["responses"], key()
    E.say(k, call("read", path="a") + "\n" + call("read", path="abc")[:-32])
    s = ask_stream(api, api.body([("user", k)], tools=True))
    if FEATURES:   # G9_TOOL_BATCH: all or none, and none was sent
        assert s.error and s.calls == []; return
    eq((s.raw[-1][0], s.calls), ("response.completed", [("read", {"path": "a"})]))


@check
def responses__developer_message_in_a_chat():
    """Codex adds them; Qwen3.8's template takes a system message only at the start"""
    api, k = APIS["responses"], key()
    E.say(k, "Fine.")
    items = [{"role": "user", "content": k}, {"role": "assistant", "content": "ok"}, {"role": "developer", "content": "MODE-NOW-READ-ONLY"}, {"role": "user", "content": "go"}]
    eq(ask(api, {"model": "m", "input": items, "max_output_tokens": 20}).text, "Fine.")
    p = E.log(k)[0]["prompt"]; assert p.index(k) < p.index("MODE-NOW-READ-ONLY") < p.rindex("go"), p


@check
def every_route__needs_the_key():
    """each route of the server's source, a WebSocket upgrade and an unknown path: 401 before anything else is looked at"""
    src = "".join((ROOT / "tools" / f).read_text(errors="replace") for f in ("g9-server.cpp", "g9-responses-ws.inc", "g9-native-runtime.h") if (ROOT / "tools" / f).exists())
    routes = {(m, p) for m, p in re.findall(r'svr\.(Get|Post|Delete)\("(/[^"]*)"', src) if p != "/health"}
    routes |= {("Get", "/v1/responses/resp_x"), ("Delete", "/v1/responses/resp_x"), ("Post", "/v1/responses"), ("Get", "/ruby/v1/models"), ("Get", "/ruby/v1/models/x"),
               ("Post", "/ruby/v1/models/x/load"), ("Get", "/v1beta/models/x"), ("Post", "/v1beta/models/x:generateContent"), ("Post", "/v1/models/x:generateContent"), ("Get", "/no/such/route")}
    assert len(routes) > 25, f"found only {len(routes)} routes in the source"
    up = {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13", "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}
    bad = []
    for m, path in sorted(routes) + [("Get", "/v1/responses+ws")]:
        for h in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": S.key[:-1]}, {"x-goog-api-key": S.key[:-1]}):
            c = http.client.HTTPConnection("127.0.0.1", S.port, timeout=10)
            c.request(m.upper(), path.replace("+ws", ""), b"{" if m == "Post" else None, dict(h, **(up if "+ws" in path else {})))
            st = c.getresponse().status; c.close()
            if st != 401: bad.append((m, path, sorted(h), st))
    assert not bad, bad


@check
def responses__websocket_off():
    if FEATURES:
        return
    up = {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13", "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}
    eq(S.raw("GET", "/v1/responses", headers=up)[0], 426); eq(S.raw("GET", "/v1/responses")[0], 404)
    eq(S.raw("GET", "/v1/responses", headers=dict(up, Authorization=None))[0], 401)


@check
def chat__strict_schema_we_cannot_enforce():
    """openai-agents sends strict: true with every tool, $ref for nested models: never a refusal"""
    api, k = APIS["chat"], key(); E.say(k, call("read", path="a"))
    tool = {"type": "function", "function": {"name": "read", "strict": True, "parameters": {"type": "object", "properties": {"path": {"$ref": "#/$defs/P"}},
            "required": ["path"], "additionalProperties": False, "$defs": {"P": {"type": "string", "minLength": 1}}}}}
    eq(ask(api, dict(api.body([("user", k)]), tools=[tool])).calls, [("read", {"path": "a"})])


@check
def ollama__show_says_insert():
    j = S.post("/api/show", {"model": "m"})
    assert "insert" in j["capabilities"] and ".Suffix" in j["template"], j


@check
def responses__input_tokens():
    api, k = APIS["responses"], key()
    b = api.body([("system", "S"), ("user", k), ("calls", [("c1", "read", {"path": "x"})]), ("result", "c1", "R")], tools=True)
    n = S.post("/v1/responses/input_tokens", b)
    eq(n["object"], "response.input_tokens"); eq(E.log(k), [], "counting runs nothing"); eq(n["input_tokens"], ask(api, b).n_in)


@check
def responses__limit_keeps_whole_calls():
    """one whole call, then the limit inside the second. Streamed, the first may already be running: the reply ends with it.
    Whole, nothing went out yet: it is only cut"""
    api, k = APIS["responses"], key()
    E.say(k, call("read", path="a") + "\n" + call("read", path="bbbb cccc dddd eeee ffff gggg hhhh"), times=2)
    b = api.body([("user", k)], tools=True, limit=48)
    s, w = ask_stream(api, b), ask(api, b)
    eq((s.end, w.end), ("length" if FEATURES else "tool", "length")); eq(len(s.calls), 0 if FEATURES else 1)


# ======================================================================================= Anthropic and Ollama only
@check
def anthropic__count_tokens():
    api, k = APIS["anthropic"], key()
    b = api.body([("system", "S"), ("user", k)], tools=True)
    n = S.post("/v1/messages/count_tokens", b)["input_tokens"]
    eq(E.log(k), []); eq(n, ask(api, b).n_in)


@check
def ollama__generate():
    k = key(); E.say(k, "Generated.", think="hm", times=2)
    b = {"model": "m", "prompt": k, "options": {"num_predict": 50}}
    w = S.post("/api/generate", dict(b, stream=False))
    eq((w["response"], w["thinking"], w["done"], w["done_reason"]), ("Generated.", "hm", True, "stop"))
    ls = [f for _, f in S.stream("/api/generate", b)]
    eq("".join(l["response"] for l in ls), "Generated."); eq([l["done"] for l in ls], [False] * (len(ls) - 1) + [True])
    k = key(); E.say(k, "raw out")
    eq(S.post("/api/generate", {"model": "m", "prompt": k, "raw": True, "stream": False})["response"], "raw out"); eq(E.log(k)[0]["prompt"], k, "raw prompt")


@check
def models__and_health():
    eq(S.raw("GET", "/health", headers={"Authorization": None})[0], 200)
    m = S.get("/v1/models")["data"][0]
    eq((m["id"], m["n_ctx"]), ("ruby-testbed", S.ctx)); eq(S.get("/api/tags")["models"][0]["name"], "ruby-testbed")
    t = S.post("/tokenize", {"content": "h\u00e9llo <think>"})["tokens"]
    eq(S.post("/detokenize", {"tokens": t})["content"], "h\u00e9llo <think>")


# ======================================================================================= the feature branches' own modules
MODULE_SCRIPTS = []


def modules(srv, only):
    """each tests/api81_*_smoke.py through the shared runner's client"""
    runner = runpy.run_path(str(ROOT / "tests/api81_smoke.py"))
    os.environ["RUBY_API_KEY"] = srv.key
    ws = Path(srv.binary).with_name("g9-responses-ws-test")
    if ws.is_file():
        os.environ["RUBY_WS_TEST_BIN"] = str(ws)
    out = []
    for slug in ["codex"] + sorted(p.name[6:-9] for p in (ROOT / "tests").glob("api81_*_smoke.py")):
        name = f"module.{slug}"
        if only and only not in name:
            continue
        t0 = time.time()
        srv.engine.reset()
        client = runner["Client"](srv.port, srv.key)
        try:
            if runner["select"](slug)[slug](client) is False:
                raise AssertionError("returned false")
            out.append((name, None, time.time() - t0))
        except Exception:
            out.append((name, traceback.format_exc(limit=-3), time.time() - t0))
        finally:
            client.conn.close()
    return out


def deep_json(srv):
    """200 000 nested arrays in an unknown field: refused or ignored on every route, never the end of the server"""
    deep = "[" * 200000 + "]" * 200000
    say = lambda role, text, more="": '{"role":"%s","content":"%s"%s}' % (role, text, more)
    items = "[" + ",".join([say("user", "one"), say("assistant", "Progress note. " * 600, ',"z":' + deep), say("user", "two"), say("user", "three")]) + "]"
    for path, body in (("/v1/chat/completions", '{"model":"m","messages":' + items), ("/v1/messages", '{"model":"m","max_tokens":20,"messages":' + items),
                       ("/api/chat", '{"model":"m","stream":false,"messages":' + items), ("/v1/responses", '{"model":"m","store":false,"input":' + items),
                       ("/v1/responses/compact", '{"model":"m","store":false,"input":' + items),
                       ("/v1/responses", '{"model":"m","store":false,"context_management":[{"type":"compaction","compact_threshold":1000}],"input":' + items)):
        try:
            st = srv.raw("POST", path, body + "}", {"X-Ruby-Session": "ab" * 32})[0]
        except (OSError, http.client.HTTPException) as e:
            st = repr(e)
        time.sleep(0.02)
        assert srv.p.poll() is None, f"{path}{' with context_management' if 'context_management' in body else ''}: the server is gone, code {srv.p.poll()}"
        assert st in (200, 400, 404, 413, 501), f"{path}: {st}"


def main():
    global S, E, FEATURES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", default="", help="only checks whose name holds this")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-modules", action="store_true")
    ap.add_argument("--features", action="store_true", help="the checks, too, with every opt-in feature on")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="a setting for the server")
    ap.add_argument("--bin"); ap.add_argument("--model"); ap.add_argument("--keep-log")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(n for n, _ in CHECKS + ALONE)); return 0
    t0 = time.time()
    res = {"PASS": 0, "FAIL": 0, "KNOWN": 0}
    lock = threading.Lock()

    def report(name, err, dt):
        kind = "PASS" if err is None else "FAIL"
        if name in KNOWN:
            sign, what = KNOWN[name]
            if err is None:
                if not FEATURES:   # a feature may well mend it
                    kind, err = "FAIL", "fixed: take it off the KNOWN list (" + what + ")"
            elif sign in err:
                kind, err = "KNOWN", what
        with lock:
            res[kind] += 1
            print(f"{kind:5} {name} ({dt:.2f} s)" + (": " + err.strip() if err else ""), flush=True)

    def run(item):
        name, f = item
        t = time.time()
        try:
            f(); err = None
        except Exception:
            err = traceback.format_exc(limit=-3)
        report(name, err, time.time() - t)

    env = dict(e.split("=", 1) for e in a.env)
    FEATURES = a.features
    if a.features:
        env = dict(SWITCHES, **env)
    with Server(binary=a.bin, model=a.model, env=env, log=a.keep_log) as S:
        E = S.engine
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, [c for c in CHECKS if a.k in c[0]]))
        for c in ALONE:
            if a.k in c[0]:
                run(c)
        def quiet():   # nothing left running, nothing crashed
            eq([r["state"] for r in E.log() if r["state"] not in ("done", "cancelled", "error")], [], "requests left")
            eq([s for s in S.get("/slots") if s["is_processing"]], [], "busy slots")
            m = S.raw("GET", "/metrics")[2].decode()
            assert re.search(r"^llamacpp:requests_processing 0$", m, re.M), "requests_processing is not 0"
            eq(S.p.poll(), None, "server exit code")
        run(("server.quiet-at-the-end", quiet))
        start = S.start_s
    if not a.no_modules:
        with Server(binary=a.bin, model=a.model, env=dict(SWITCHES, **env), log=a.keep_log and a.keep_log + ".features") as S:
            E = S.engine
            for m in modules(S, a.k):
                report(*m)
            run(("features.quiet-at-the-end", quiet))
        if a.k in "features.deep-json":
            with Server(binary=a.bin, model=a.model, env=dict(SWITCHES, **env)) as srv:   # its own: a server that fails this is dead
                run(("features.deep-json", lambda: deep_json(srv)))
    total = sum(res.values())
    print(f"{'FAILED' if res['FAIL'] else 'OK'}: {res['PASS']} passed, {res['FAIL']} failed, {res['KNOWN']} known of {total} in {time.time() - t0:.1f} s (server start {start:.2f} s)")
    return 1 if res["FAIL"] or not total else 0


from pathlib import Path
if __name__ == "__main__":
    sys.exit(main())
