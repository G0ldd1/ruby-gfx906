#!/usr/bin/env python3
"""same_text.py PORT FILE [--compare]: three greedy replies of 300 tokens from the server on PORT. Without --compare they are
written to FILE; with it they must be the ones in FILE, character by character (another server of the same model file: a row
split against one card). Agnes's prose reply on a row split parted from one card's at its 46th character before 2.2.7's kernel
summed in one card's order. Exit 1: a reply differs or is empty."""
import json, sys, urllib.request
Q = {"prose": "Describe a harbour town waking up on a winter morning, in three paragraphs.",
     "code": "Write a Python class for a binary search tree with insert, delete, find and an in-order iterator, with tests.",
     "explain": "Explain how a matrix product is split over two graphics cards, by rows and by columns, and what has to be sent between them."}
port, path = int(sys.argv[1]), sys.argv[2]
out, bad = {}, 0
for k, q in Q.items():
    b = {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(b).encode(), {"Content-Type": "application/json"})
    out[k] = json.load(urllib.request.urlopen(r, timeout=300))["choices"][0]["message"].get("content") or ""
if "--compare" not in sys.argv:
    json.dump(out, open(path, "w"), indent=1)
    want = out
else: want = json.load(open(path))
for k in Q:
    ok = len(out[k]) > 100 and out[k] == want.get(k)
    bad += not ok
    n = next((i for i, (x, y) in enumerate(zip(out[k], want.get(k, ""))) if x != y), min(len(out[k]), len(want.get(k, ""))))
    print("%s %s: %d characters%s" % ("PASS" if ok else "FAIL", k, len(out[k]), "" if ok else ", differs from character %d: %r" % (n, out[k][n:n + 60])), flush=True)
print("same_text: %d of %d the same" % (len(Q) - bad, len(Q)))
sys.exit(bool(bad))
