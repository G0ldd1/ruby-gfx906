#!/usr/bin/env python3
"""open_think.py PORT IMGDIR: picture questions as most clients send them, no word about thinking. A model that never closes
its thinking in a chat with a picture (Dory 2.0) must still give the client an answer: with the defaults, and with thinking
asked for, whole and streamed, and through the Anthropic API. 2.2.7 before the fix: no text in any of these. Exit 1: a reply
that ended by itself had no text."""
import base64, json, sys, urllib.request
port, d = int(sys.argv[1]), sys.argv[2]
bad = 0
def post(path, b):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(b).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=300)
def show(name, text, think, fin):
    global bad
    ok = bool(text.strip()) if fin in ("stop", "end_turn") else fin in ("length", "max_tokens")
    bad += not ok
    print("%s %s: %s, text %d, thinking %d characters | %s" % ("PASS" if ok else "FAIL", name, fin, len(text), len(think), text[:80].replace("\n", " ")), flush=True)
    return ok
ended = 0
for f, q in (("shapes.png", "What shapes are in this image? One sentence."), ("chart.png", "What kind of chart is it?")):
    b64 = base64.b64encode(open(d + "/" + f, "rb").read()).decode()
    msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}, {"type": "text", "text": q}]}]
    for name, kw in (("defaults", {}), ("thinking on", {"chat_template_kwargs": {"enable_thinking": True}})):
        b = dict(messages=msg, temperature=0, max_tokens=600, **kw)
        c = json.load(post("/v1/chat/completions", b))["choices"][0]
        m = c["message"]
        show(f + ", " + name, m.get("content") or "", m.get("reasoning_content") or "", c["finish_reason"])
        ended += c["finish_reason"] == "stop"
        if name == "defaults" and c["finish_reason"] != "stop":
            bad += 1; print("FAIL " + f + ": did not end by itself with the defaults")
        t = k = fin = ""
        for l in post("/v1/chat/completions", dict(b, stream=True)):
            if l.startswith(b"data: {"):
                x = json.loads(l[6:])
                for c in x.get("choices") or []:
                    t += c["delta"].get("content") or ""; k += c["delta"].get("reasoning_content") or ""; fin = c.get("finish_reason") or fin
        show(f + ", " + name + ", streamed", t, k, fin)
    a = json.load(post("/v1/messages", {"model": "m", "max_tokens": 600, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}, {"type": "text", "text": q}]}]}))
    show(f + ", Anthropic API", "".join(x.get("text", "") for x in a["content"]), "".join(x.get("thinking", "") for x in a["content"]), a["stop_reason"])
print("open_think: %d failed" % bad)
sys.exit(bool(bad))
