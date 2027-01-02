#!/usr/bin/env python3
"""A chat joins another one that is writing: both replies are the ones they give alone.

On a layer split with MTP a lone chat's look-ahead exchanges the far card's buffers; two chats then run as two groups in
flight. 2.2.6 kept a commit table with the buffers of before, and the first group's chat changed its text (about half of
these pairs). Run it against a server with two or more slots: python3 tests/chat_joins.py PORT [ROUNDS]
"""
import json
import sys
import threading
import time
import urllib.request

PROMPTS = ("Write a Python class for a binary search tree with insert, delete, find and an in-order iterator, with tests.",
           "Write a JSON list of 12 fictional employees with name, role, age, city and skills.")
GAPS = (0, .01, .02, .05, .15)


def ask(port, prompt):
    body = dict(messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=200,
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main():
    port, rounds = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
    alone = [ask(port, p) for p in PROMPTS]
    if not all(alone) or alone != [ask(port, p) for p in PROMPTS]:
        print("joins: FAIL a reply alone is empty or not the same twice")
        return 1
    pairs = wrong = 0
    for _ in range(rounds):
        for first in (0, 1):
            for gap in GAPS:
                got = [None, None]

                def run(i):
                    time.sleep(0 if i == first else gap)
                    try:
                        got[i] = ask(port, PROMPTS[i])
                    except Exception as e:   # counted below: it is not the reply
                        got[i] = repr(e)
                threads = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                pairs += 1
                for i in (0, 1):
                    if got[i] != alone[i]:
                        at = next((k for k, (a, b) in enumerate(zip(got[i], alone[i])) if a != b), min(len(got[i]), len(alone[i])))
                        print(f"  chat {i}, chat {first} first, {gap} s apart: differs at {at}: {got[i][at:at + 40]!r} for {alone[i][at:at + 40]!r}")
                wrong += got != alone
    print(f"joins: {pairs} pairs, {wrong} with a reply that differs from alone")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
