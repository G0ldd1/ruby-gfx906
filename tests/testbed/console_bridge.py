"""Loopback integration with the CPU testbed, no real inference or attached GPU."""

import http.client
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("scripts", "tests/testbed")]
import ruby_router
from ruby_kit import console
from harness import Server

with Server(key=False) as child:
    model = "ruby-testbed"
    entry = {
        "model": "qwen4",
        "file": child.model,
        "slots": child.slots,
        "ctx": child.ctx,
        "vram": {"weights_gb": 20, "buffers_gb": 2.4, "kv_kib": 26},
    }
    router = ruby_router.Router(
        {"models": {model: entry}},
        child.dir.name,
        [{"label": "fixture", "index": 0, "vram": 32 << 30}],
        "unused",
        child.dir.name,
        console_managed=True,
    )
    b = router.backends[model]
    b.proc, b.port, b.state, b.loaded_at, b.cards = child.p, child.port, "ready", time.time(), [0]
    handler = type(
        "TestHandler",
        (ruby_router.Handler,),
        dict(
            api_key="fixture-key",
            router=router,
            models_admin_enabled=True,
            models_admin_key="fixture-admin",
            console_enabled=True,
        ),
    )
    api = ruby_router.Server(("127.0.0.1", 0), handler)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    ui = console.start(router, api, handler, 0, simulated=True)

    def send(port, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            headers = {
                "Content-Type": "application/json",
                "Origin": "http://127.0.0.1:%d" % port,
                "Authorization": "Bearer fixture-key",
                "X-Ruby-Model-Admin-Key": "fixture-admin",
            }
            conn.request(
                "POST" if body is not None else "GET",
                path,
                json.dumps(body) if body is not None else None,
                headers,
            )
            with conn.getresponse() as response:
                return response.status, response.read()
        finally:
            conn.close()

    try:
        st, raw = send(ui.server_port, "/ruby/v1/overview")
        assert st == 200
        before = json.loads(raw)["models"][0]
        assert before["generated"] is not None, before
        child.engine.say("checkstream", "ready")
        body = dict(
            model=model, messages=[dict(role="user", content="checkstream")], stream=True, max_tokens=120
        )
        st, raw = send(ui.server_port, "/ruby/v1/play", body)
        assert st == 200 and b"[DONE]" in raw, (st, raw[:60])
        chunks = [
            json.loads(s[5:]) for s in raw.splitlines() if s.startswith(b"data:") and b"[DONE]" not in s
        ]
        assert "ready" in "".join(
            (c.get("delta", {}).get("content") or "") for x in chunks for c in x.get("choices", [])
        )
        time.sleep(1.1)
        st, raw = send(ui.server_port, "/ruby/v1/overview")
        view = json.loads(raw)
        rec = view["ops"]["recent"][-1]
        assert rec["state"] == "finished" and rec["first_token_ms"] is not None
        assert view["models"][0]["generated"] > before["generated"]
        assert b"checkstream" not in raw and b"fixture-admin" not in raw
        print("PASS real router -> native CPU server -> streamed console, counters and first token")
        st, raw = send(ui.server_port, "/ruby/v1/support")
        assert st == 200 and b"checkstream" not in raw and model.encode() not in raw
        assert send(api.server_port, "/ruby/v1/overview")[0] == 404
        assert send(api.server_port, "/ruby/unload", {"model": "missing"})[0] == 404
        print("PASS owner key on legacy manual route, listener isolation and report redaction")
        for route in ("profiles", "doctor", "install", "turn", "stop"):
            assert send(api.server_port, "/ruby/v1/" + route, {})[0] == 404, route

        def ticket():
            status, raw = send(ui.server_port, "/ruby/v1/turn", {})
            assert status == 200
            return json.loads(raw)["ticket"]

        child.engine.say("followup224", "again")
        follow = dict(
            body,
            ticket=ticket(),
            messages=body["messages"]
            + [dict(role="assistant", content="ready"), dict(role="user", content="followup224")],
        )
        st, raw = send(ui.server_port, "/ruby/v1/play", follow)
        assert st == 200 and b"[DONE]" in raw
        prompt = child.engine.log("followup224")[-1]["prompt"]
        assert "checkstream" in prompt and "ready" in prompt
        assert send(ui.server_port, "/ruby/v1/play", follow)[0] == 409
        print("PASS native server saw both turns, rejects replayed ticket on console")
        held = child.engine.say("stopturn224", "do not finish", hold_prefill=True)
        pending = dict(body, ticket=ticket(), messages=[dict(role="user", content="stopturn224")])
        results = []
        waiting = threading.Thread(
            target=lambda: results.append(send(ui.server_port, "/ruby/v1/play", pending))
        )
        waiting.start()
        try:
            child.engine.wait("stopturn224", "prefill-held")
            assert send(ui.server_port, "/ruby/v1/stop", {"ticket": pending["ticket"]})[0] == 200
            child.engine.wait("stopturn224", "cancelled", timeout=4)
            waiting.join(4)
            assert results and b"[DONE]" not in results[0][1]
        finally:
            child.engine.release(held)
            waiting.join(3)
        child.engine.say("afterstop224", "recovered")
        after = dict(body, ticket=ticket(), messages=[dict(role="user", content="afterstop224")])
        st, raw = send(ui.server_port, "/ruby/v1/play", after)
        assert st == 200 and b"[DONE]" in raw
        print("PASS stop reached held native prompt and next request completed")
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "test", "strict": "true", "schema": {"type": "object"}},
        }
        assert send(ui.server_port, "/ruby/v1/play", body)[0] == 400
        print("PASS strict error reaches the browser before streaming")
    finally:
        for server in (api, ui):
            server.shutdown()
            server.server_close()
