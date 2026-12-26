"""Check ordinary media and request-type validation against an isolated local server."""
import argparse
import base64
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def data(mime, payload):
    return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("port", type=int)
    args.add_argument("video_dir", type=Path)
    args.add_argument("--still-avif", type=Path)
    p = args.parse_args()
    root = Path(__file__).resolve().parent / "img"
    http = build_opener(ProxyHandler({}))
    base = f"http://127.0.0.1:{p.port}"

    def ask(kind, url):
        content = [{"type": kind, kind: {"url": url}},
                   {"type": "text", "text": "Name one shape that you see."}]
        body = json.dumps({
            "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        try:
            with http.open(Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"}),
                           timeout=120) as response:
                return response.status, json.load(response)["choices"][0]["message"]["content"]
        except HTTPError as error:
            return error.code, error.read().decode(errors="replace")

    image = data("image/png", (root / "shapes.png").read_bytes())
    clip = data("video/mp4", (root / "still.mp4").read_bytes())
    text = data("application/octet-stream", b"This is ordinary plain text, not a media file.")
    fixtures = [("image", "image_url", image), ("video", "video_url", clip),
                ("video-dir", "video_url", str(p.video_dir / "still.mp4"))]
    if p.still_avif:
        fixtures.append(("avif", "image_url", data("image/avif", p.still_avif.read_bytes())))
    failed = False
    for name, kind, url in fixtures:
        code, answer = ask(kind, url)
        ok = code == 200 and bool(re.search(r"circle|triangle|square|rectangle|star", answer or "", re.I))
        print("PASS" if ok else "FAIL", name, code, repr(answer), flush=True)
        failed |= not ok
    for name, kind, url in (("video-as-image", "image_url", clip),
                            ("nonimage", "image_url", text), ("nonvideo", "video_url", text)):
        for _ in range(3 if name == "video-as-image" else 1):
            code, answer = ask(kind, url)
            ok = code == 400 and (name != "video-as-image" or "send videos using video_url" in answer)
            print("PASS" if ok else "FAIL", name, code, repr(answer)[:160], flush=True)
            failed |= not ok
    with http.open(base + "/health", timeout=5) as response:
        failed |= response.status != 200
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
