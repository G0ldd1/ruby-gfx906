"""Issue #57. Disconnect mid-prefill, verify slot release and a new reply."""
import base64
import http.client
import struct
import zlib
import json
import sys
import time


def check(port):
    def call(path, payload=None, timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request("POST" if payload else "GET", path,
                         json.dumps(payload) if payload else None, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError((response.status, data[:300]))
            return json.loads(data)
        finally:
            conn.close()

    def prompt(text, stream):
        return dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=text)],
                    max_tokens=4, temperature=0.2, stream=stream)

    route = "/v1/chat/completions"
    if "--warm" in sys.argv:
        for task in ("Say hello", "Count to five", "Name three colours"):
            call(route, prompt(task, False), timeout=60)
        # Populate two more slots with distinct rendered prefixes before the image.
        system = prompt("Say hello.", False)
        system["messages"].insert(0, {"role": "system", "content": "Be concise."})
        call(route, system, timeout=60)
        tool = prompt("Call the time function.", False)
        tool["tools"] = [dict(type="function", function=dict(name="time",
                           parameters={"type": "object", "properties": {}}))]
        call(route, tool, timeout=60)
        if "--vision" in sys.argv:
            def chunk(kind, data):
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            header = struct.pack(">IIBBBBB", 800, 608, 8, 2, 0, 0, 0)
            pixels = (bytes([0]) + bytes([255, 0, 0]) * 800) * 608
            png = bytes.fromhex("89504e470d0a1a0a") + chunk(b"IHDR", header)
            png += chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            call(route, prompt([{"type": "text", "text": "Describe this image."},
                                {"type": "image_url", "image_url": {"url": url}}], False), timeout=120)
    check_kept_prefix = "--forward-n" in sys.argv
    # --same: short, middle and long questions answered before the client leaves must get the same replies after it, greedy
    asks = [("Say OK.", 4), ("Name three colours and say why you like each.", 48), ("word " * 700 + "\nWhat was that? Answer in one sentence.", 48)]

    def answers():
        got = []
        for text, n in asks:
            call(route, prompt("Unrelated " + str(len(got)) + ": say no.", False), timeout=60)
            reply = call(route, {**prompt(text, False), "temperature": 0, "max_tokens": n}, timeout=90)
            got.append((reply["choices"][0]["message"], reply["usage"]["completion_tokens"]))
        return got
    before = answers() if "--same" in sys.argv else None
    prefix = "Reply with only OK.\n\n"
    para = "long text used to occupy context and test GPU release after client abort"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        long_text = para * 800 if check_kept_prefix else para * 6000 + " a" * 30000   # about 108K tokens: under the 131072 context
        body = prompt(prefix + long_text, True)
        conn.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            active = [s for s in call("/slots") if s["is_processing"]
                      and 100 < s["n_prompt_tokens_processed"] < s["n_prompt_tokens"]]
            if active:
                print("Disconnecting slot", active[0]["id"], "at", active[0]["n_prompt_tokens_processed"], "tokens", flush=True)
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("No active long prefill observed")
    finally:
        conn.close()
    start = time.monotonic()
    while any(s["is_processing"] for s in call("/slots")):
        if time.monotonic() - start > 20:
            raise RuntimeError("Slot still busy after 20 seconds")
        time.sleep(0.1)
    print("Idle after", round(time.monotonic() - start, 2), "seconds", flush=True)
    if check_kept_prefix:
        # Run with G9_PREFILL_N=1 and the default G9_READ_KEEP=1. A shorter
        # retry shares the cancelled prefix without reading the original tail. It is longer than the
        # few hundred tokens read before the disconnect: a recurrent state cannot go back inside them.
        result = call(route, prompt(prefix + para * 200, False), timeout=50)
        reused = result["timings"]["cache_n"]
        if reused <= 100 or result["usage"]["completion_tokens"] <= 0:
            raise RuntimeError(f"Cancelled prefix was not resumed: {reused} cached tokens")
        print("PASS retry reused", reused, "tokens", flush=True)
    result = call(route, prompt("Say OK.", False), timeout=50)
    if not result.get("choices") or result["usage"]["completion_tokens"] <= 0:
        raise RuntimeError("No follow-up generation")
    if before is not None:
        after = answers()
        for (text, _), x, y in zip(asks, before, after):
            if x != y:
                raise RuntimeError(f"Reply changed after the client left ({len(text)} characters): {x} then {y}")
        print("PASS same replies before and after", flush=True)
    print("PASS follow-up generated tokens", flush=True)


if __name__ == "__main__":
    check(int(sys.argv[1]))
