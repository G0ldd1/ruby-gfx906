#!/usr/bin/env python3
"""A full, stuck or stopping server, and chat options Ruby does not have (tools/g9-server-guard.h). CPU test server only."""
import json, os, signal, socket, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "testbed"))
from harness import Server

fails = 0


def check(ok, what, got=""):
    global fails
    fails += not ok
    print("%s %s%s" % ("PASS" if ok else "FAIL", what, "" if ok else ": %s" % (got,)), flush=True)


def wait(f, s=10):
    end = time.time() + s
    while time.time() < end:
        if f():
            return True
        time.sleep(0.02)
    return False


def body(text="hi", **k):
    return {"model": "ruby-testbed", "messages": [{"role": "user", "content": text}], "max_tokens": 50, **k}


def req(s, path, b, method="POST"):
    """status, headers, body, whatever way the connection ends"""
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
    try:
        c.request(method, path, json.dumps(b) if b is not None else None,
                  {"Content-Type": "application/json", "Authorization": "Bearer " + s.key})
        r = c.getresponse()
        h = {k.lower(): v for k, v in r.getheaders()}
        try:
            return r.status, h, r.read().decode("utf-8", "replace")
        except http.client.IncompleteRead as e:
            return r.status, h, e.partial.decode("utf-8", "replace") + "<cut>"
    finally:
        c.close()


def bg(s, path, b):
    out = []

    def go():
        try:
            out.append(req(s, path, b))
        except Exception as e:
            out.append((0, {}, repr(e)))
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t, out


def health(s):
    r = req(s, "/health", None, "GET")
    return r[0], json.loads(r[2])


def script(s, **k):
    return s.engine.say(**k)


GEM = "/v1beta/models/ruby-testbed:generateContent"
PATHS = {"chat": ("/v1/chat/completions", body(), 429), "responses": ("/v1/responses", {"model": "ruby-testbed", "input": "hi"}, 429),
         "anthropic": ("/v1/messages", body(), 529), "ollama": ("/api/chat", body(), 503),
         "completions": ("/v1/completions", {"model": "ruby-testbed", "prompt": "hi", "max_tokens": 5}, 429),
         "gemini": (GEM, {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, 429)}


def options():
    with Server(slots=1) as s:
        P = "/v1/chat/completions"
        for k, ok in (({"n": 1}, True), ({"n": None}, True), ({"logit_bias": {}}, True), ({"logit_bias": None}, True),
                      ({"n": 2}, False), ({"n": 0}, False), ({"n": "2"}, False), ({"logit_bias": {"42": -100}}, False)):
            st, _, t = req(s, P, body(**k))
            check(st == (200 if ok else 400) and (ok or next(iter(k)) in json.loads(t)["error"]["message"]), "chat %s: %s" % (k, "answered" if ok else "refused by name"), (st, t[:200]))


def full():
    with Server(slots=1, env={"G9_QUEUE_MAX": "2"}) as s:
        script(s, match="HOLD", text="done here", hold_prefill=True, times=0)
        run = [bg(s, "/v1/chat/completions", body("HOLD %d" % i, stream=i == 1)) for i in range(3)]
        check(wait(lambda: len(s.engine.log()) == 3), "one running, two waiting")
        for name, (p, b, want) in PATHS.items():
            st, h, t = req(s, p, b)
            check(st == want and h.get("retry-after") == "5" and "busy" in t, "full: %s gets %d with Retry-After" % (name, want), (st, h, t[:200]))
        check(health(s) == (200, {"status": "ok"}), "full: /health still answers ok")
        check(req(s, "/tokenize", {"content": "a"})[0] == 200, "full: other routes answer")
        s.engine.reset()
        for t, _ in run:
            t.join(15)
        check(all(o and o[0][0] == 200 for _, o in run), "the waiting ones are answered", [o[0][:1] for _, o in run if o])
        for i in range(5):   # bad requests, streams and clients that leave give their place back
            req(s, "/v1/chat/completions", b"x".decode())
            req(s, "/v1/chat/completions", body(stream=True))
        import socket
        for i in range(5):
            c = socket.create_connection(("127.0.0.1", s.port))
            d = json.dumps(body(stream=True)).encode()
            c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + s.key.encode() + b"\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(d) + d)
            c.close()
        check(wait(lambda: req(s, "/v1/chat/completions", body())[0] == 200, 5), "places come back after errors, streams and clients that left")
        time.sleep(0.5)
        r = [bg(s, "/v1/chat/completions", body("again")) for _ in range(3)]
        for t, _ in r:
            t.join(15)
        check([o[0][0] for _, o in r] == [200] * 3, "all three places are free again", [o[0][0] for _, o in r])


def crowd():
    """more waiting chats than the HTTP library's own thread limit: /health went silent before"""
    n = max(8, (os.cpu_count() or 1) - 1) * 4 + 8
    with Server(slots=1, env={"G9_QUEUE_MAX": str(n + 8)}) as s:
        script(s, match="HOLD", text="done", hold_prefill=True, times=0)
        run = [bg(s, "/v1/chat/completions", body("HOLD")) for _ in range(n)]
        check(wait(lambda: len(s.engine.log()) >= n, 20), "%d chats wait" % n, len(s.engine.log()))
        t0 = time.time()
        check(health(s)[0] == 200 and time.time() - t0 < 2, "/health answers beside them")
        s.engine.reset()
        for t, _ in run:
            t.join(20)
        check(all(o and o[0][0] == 200 for _, o in run), "all are answered")


def stuck():
    with Server(slots=1, env={"G9_HEALTH_STALL": "2"}) as s:
        time.sleep(2.5)
        check(health(s)[0] == 200, "idle for longer than the limit: ok")
        script(s, match="HOLD", text="done", hold_prefill=True)
        t, o = bg(s, "/v1/chat/completions", body("HOLD"))
        check(wait(lambda: len(s.engine.log()) == 1), "a request that makes no progress")
        check(health(s)[0] == 200, "just started: ok")
        check(wait(lambda: health(s)[0] == 503, 6) and health(s)[1]["status"] == "stuck", "no progress: 503 stuck", health(s))
        s.engine.reset()
        t.join(10)
        check(health(s) == (200, {"status": "ok"}), "moving again: ok")
        script(s, match="SLOW", text="one two three four five six seven eight nine ten", delay_ms=400)
        t, o = bg(s, "/v1/chat/completions", body("SLOW"))
        bad = 0
        while t.is_alive():
            bad += health(s)[0] != 200
            time.sleep(0.2)
        check(not bad and o[0][0] == 200, "slow but writing for longer than the limit: ok", (bad, o))


def stop():
    for name, stream in (("whole", False), ("stream", True)):
        with Server(slots=1, env={"G9_STOP_WAIT": "8"}) as s:
            script(s, match="SLOW", text="one two three four five six seven eight nine ten", delay_ms=150)
            t, o = bg(s, "/v1/chat/completions", body("SLOW", stream=stream))
            wait(lambda: len(s.engine.log()) == 1)
            time.sleep(0.3)
            s.p.send_signal(signal.SIGTERM)
            time.sleep(0.2)
            h, r = health(s), req(s, "/v1/chat/completions", body())
            check(h == (503, {"status": "stopping"}) and r[0] == 503 and "retry-after" in r[1], "stopping: /health and new chats get 503", (h, r))
            t.join(10)
            check(o and o[0][0] == 200 and "ten" in o[0][2] and "<cut>" not in o[0][2] and (not stream or "[DONE]" in o[0][2]), "stopping: the running %s reply is finished" % name, o)
            check(s.p.wait(5) == 0, "stopping: exit code 0", s.p.returncode)


def stop_cut():
    for name, (p, b, _) in PATHS.items():
        for stream in (False, True):
            if name == "gemini" and stream:
                p = p.replace(":generate", ":streamGenerate") + "?alt=sse"
            b2 = json.loads(json.dumps(b).replace('"hi"', '"HOLD"'))
            if name != "gemini":
                b2["stream"] = stream
            with Server(slots=1, env={"G9_STOP_WAIT": "1"}) as s:
                script(s, match="HOLD", text="one two three four", hold_after=2)
                t, o = bg(s, p, b2)
                wait(lambda: len(s.engine.log()) == 1)
                time.sleep(0.2)
                t0 = time.time()
                s.p.send_signal(signal.SIGTERM)
                rc = s.p.wait(10)
                t.join(5)
                st, _, txt = o[0]
                check(rc == 0 and time.time() - t0 < 4 and ("stopping" in txt or name == "gemini" and "generation failed" in txt) and (stream or st >= 500), "out of time: %s %s ends with an error, not as complete" % (name, "stream" if stream else "whole"), (rc, st, txt[-300:]))


def stop_now():
    with Server(slots=1) as s:
        t0 = time.time()
        s.p.send_signal(signal.SIGTERM)
        check(s.p.wait(5) == 0 and time.time() - t0 < 1.5, "idle: stops at once", time.time() - t0)
    with Server(slots=1, env={"G9_STOP_WAIT": "30"}) as s:
        script(s, match="HOLD", text="x", hold_prefill=True)
        bg(s, "/v1/chat/completions", body("HOLD"))
        wait(lambda: len(s.engine.log()) == 1)
        s.p.send_signal(signal.SIGINT)
        time.sleep(0.4)
        s.p.send_signal(signal.SIGINT)
        check(s.p.wait(3) == 130, "a second signal ends it at once", s.p.returncode)


def left():
    """a client that goes away from a request without a stream, on an engine that hears of it only through the callback"""
    with Server(slots=1) as s:
        for name in ("chat", "responses", "anthropic", "ollama", "completions", "gemini"):
            s.engine.reset()
            script(s, match="LEAVE", text="word " * 1500, delay_ms=10, callback_only=True)
            path, b, _ = PATHS[name]
            b = json.loads(json.dumps(b).replace('"hi"', '"LEAVE"'))
            if name == "ollama":
                b["stream"] = False
            b.pop("max_tokens", None)
            if name == "anthropic":
                b["max_tokens"] = 4000
            h = socket.create_connection(("127.0.0.1", s.port))
            data = json.dumps(b).encode()
            h.sendall(("POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nAuthorization: Bearer %s\r\nContent-Length: %d\r\n\r\n" % (path, s.key, len(data))).encode() + data)
            ok = wait(lambda: [r for r in s.engine.log() if r["state"] == "writing" and r["n_gen"] > 5])
            h.close()
            check(ok and wait(lambda: s.engine.log()[-1]["state"] == "cancelled", 4), "left: %s stops writing" % name, s.engine.log()[-1:])


HOSTED = {"chat": [], "responses": [{"type": "web_search"}], "anthropic": [{"type": "web_search_20250305", "name": "web_search"}]}


def rules():
    """a required call without a callable tool; a prompt that leaves no room; a template name; overlapping stops"""
    with Server(slots=1, ctx=4096) as s:
        for name, tools in HOSTED.items():
            path, b, _ = PATHS[name]
            for t in ([], tools):
                choice = {"type": "any"} if name == "anthropic" else "required"
                st, _, text = req(s, path, dict(b, tools=t, tool_choice=choice))
                check(st == 400 and "no tool that can be called" in text, "required call, no tool: %s refuses" % name, (st, text[:300]))
            st, _, text = req(s, path, dict(b, tools=tools, tool_choice={"type": "auto"} if name == "anthropic" else "auto"))
            check(st == 200, "no call needed: %s answers" % name, (st, text[:300]))
        got = {}
        for k in range(4060, 4096):   # the prompt's length one token at a time, over the point where it is refused
            st, _, text = req(s, "/v1/completions", {"model": "m", "prompt": " a" * k, "max_tokens": 5})
            got[k] = (st, json.loads(text)["usage"]["completion_tokens"] if st == 200 else 0)
        last = max((k for k in got if got[k][0] == 200), default=0)
        check(last == 4096 - 9 and got[last][1] == 1 and all(got[k][0] == 400 for k in got if k > last), "the last prompt taken still gets a token, the next is refused", {k: got[k] for k in range(4084, 4092)})
    for name in ("llama3", "chatglm4"):
        try:
            Server(slots=1, args=("--chat-template", name)).stop()
            check(False, "template %s: refused at start" % name, "it started")
        except SystemExit as e:
            check("unknown chat template '%s'" % name in str(e), "template %s: refused at start" % name, str(e)[-300:])
    for split in ("G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT"):   # a copy on each card and one model over both exclude each other
        try:
            Server(slots=1, args=("--cards", "0,1"), env={split: "0,1"}).stop()
            check(False, "--cards with %s: refused at start" % split, "it started")
        except SystemExit as e:
            check("not with " + split in str(e), "--cards with %s: refused at start" % split, str(e)[-300:])
    with Server(slots=1, args=("--chat-template", "chatml")) as s:
        check(req(s, "/v1/chat/completions", body())[0] == 200, "template chatml works")


jobs = {f.__name__: f for f in (left, rules, options, full, crowd, stuck, stop, stop_cut, stop_now)}
if sys.argv[1:] == ["--list"]:
    sys.exit(print(*jobs))
for n in sys.argv[1:] or jobs:
    jobs[n]()
print("serving224: %s" % ("%d FAILED" % fails if fails else "all passed"))
sys.exit(bool(fails))
