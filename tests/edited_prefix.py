"""Check one idle, single-slot g9-server with its loaded model. Pass the server's base URL."""
import argparse
import json
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    with urlopen(base + "/v1/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]

    def send(messages, max_tokens=64):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "stream": False}
        req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=240) as response:
            res = json.load(response)
        choice = res["choices"][0]
        reply = (choice["message"], choice["finish_reason"], res["usage"]["completion_tokens"])
        return reply, res["usage"]["prompt_tokens"], res["timings"]

    def user(text):
        return [{"role": "user", "content": text}]

    def reference(messages):
        # A short intervening request overwrites the live slot. The template may still share its header.
        _, reset_tokens, _ = send(user("Reset."), max_tokens=1)
        reply, count, timing = send(messages)
        assert timing["cache_n"] <= reset_tokens + 1, ("reference reused the log", timing)
        return reply, count, timing

    for lines in (24, 1024):
        log = "".join(f"Step {i}: verified.\n" for i in range(lines))
        a = user(log + "Current status: pending. Reply with the status only.")
        b = user(log + "Current status: complete. Reply with the status only.")
        control, count, control_timing = reference(b)
        send(user("Reset."), max_tokens=1)
        _, prime_count, _ = send(a)
        warm, _, warm_timing = send(b)
        reused = warm_timing["cache_n"]
        minimum = max(1, prime_count // 3)
        if lines == 1024:
            minimum = min(prime_count, count) - 256
        assert minimum <= reused < min(prime_count, count), ("edited", reused, minimum)
        assert warm == control, ("edited reply differs from reference", warm, control)
        same, _, repeat_timing = send(b)
        exact = repeat_timing["cache_n"]
        assert exact == count - 1 and same == control, ("identical", exact, count)
        follow = b + [control[0], {"role": "user", "content": "Repeat the status."}]
        warm_append, _, append_timing = send(follow)
        appended = append_timing["cache_n"]
        assert appended >= count - 1, ("appended", appended, count)
        control_append, _, _ = reference(follow)
        assert warm_append == control_append, ("appended reply differs from reference", warm_append, control_append)
        print(f"{lines} log entries: {reused}/{count} reused after edit, {exact} on repeat, "
              f"{appended} on append. Prefill {control_timing['prompt_ms']:.0f} ms reference, "
              f"{warm_timing['prompt_ms']:.0f} ms edited. Greedy replies match.")


if __name__ == "__main__":
    main()
