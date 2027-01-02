"""A task keeps its turn while its tools run (RUBY_ADMISSION_QUEUE_HOLD). CPU only: a loopback fixture stands in for the model."""
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby
import ruby_ops
from ruby_router import Handler, Router, Server


class Process:
    returncode = None

    def poll(self):
        return self.returncode


class Model(Handler):
    """Answers "who" and, when asked to, ends the reply in a tool call."""
    order, gate, lock, count = None, None, None, None

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_json(200, {"data": [{"n_ctx": 100}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.lock:
            self.order.append(body["who"])
            self.count[0] += 1
            call = "call_%032d" % self.count[0]
        if body.get("wait"):
            self.gate.wait(5)
        shape = body.get("shape", "openai")
        if not body.get("tools"):
            out = {"id": "chatcmpl-1", "choices": [{"finish_reason": "stop", "message": {"content": 'not a call: "id":"call_x"'}}]}
        elif shape == "anthropic":
            out = {"id": "msg_1", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": call, "name": "f", "input": {}}]}
        elif shape == "responses":
            out = {"id": "resp_1", "output": [{"type": "function_call", "id": "fc_1", "call_id": call, "name": "f", "arguments": "{}"}]}
        else:
            out = {"id": "chatcmpl-1", "choices": [{"finish_reason": "tool_calls",
                                                    "message": {"tool_calls": [{"id": call, "function": {"name": "f", "arguments": "{}"}}]}}]}
        if not body.get("stream"):
            return self.send_json(200, out)
        # one byte a chunk: an id or a finish reason cut anywhere must still be seen
        data = b"data: " + json.dumps(out).encode() + b"\n\ndata: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for byte in data:
            self.wfile.write(b"1\r\n" + bytes([byte]) + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")


class QueueHold(unittest.TestCase):
    def start(self, hold="0.6", turns=None, slots=1, queue="1"):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        env = {"RUBY_ADMISSION_QUEUE": queue}
        if hold is not None:
            env["RUBY_ADMISSION_QUEUE_HOLD"] = hold
        if turns is not None:
            env["RUBY_ADMISSION_QUEUE_HOLD_TURNS"] = str(turns)
        self.enterContext(patch.dict(os.environ, env))
        self.order, self.gate = [], threading.Event()
        self.addCleanup(self.gate.set)
        entry = {"file": "m.gguf", "ctx": 1024, "slots": slots, "vram": {"weights_gb": 1, "buffers_gb": 0, "kv_kib": 0}}
        cards = [{"index": 0, "label": "fixture", "vram": 16 * ruby.GB}]
        self.router = Router({"models": {"m": entry}}, directory, cards, "fixture", directory)
        model = type("M", (Model,), {"order": self.order, "gate": self.gate, "lock": threading.Lock(), "count": [0]})
        self.router.backends["m"].port = self.server(model).server_port
        self.enterContext(patch.object(self.router, "_spawn", side_effect=lambda b: setattr(b, "proc", Process())))
        self.enterContext(patch.object(self.router, "_kill"))
        self.front = self.server(type("F", (Handler,), {"router": self.router, "api_key": "", "request_timeout": 5}))

    def server(self, handler):
        srv = Server(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def ask(self, who, results=(), **extra):
        """One request. Returns the ids of the tool calls its reply ends in."""
        body = dict({"model": "m", "who": who, "messages": [{"role": "tool", "tool_call_id": i, "content": "ok"} for i in results]}, **extra)
        conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=8)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            self.assertEqual(resp.status, 200, data)
        finally:
            conn.close()
        return [i.decode() for i in ruby_ops.ToolCalls.ID.findall(data) if i.startswith(b"call_0")]

    def later(self, *args, **extra):
        result = {}
        thread = threading.Thread(target=lambda: result.update(ids=self.ask(*args, **extra)), daemon=True)
        thread.start()
        return thread, result

    def until(self, predicate):
        end = time.monotonic() + 3
        while not predicate():
            self.assertLess(time.monotonic(), end, "the expected state did not come")
            time.sleep(0.005)

    def queued(self):
        return sum(r["state"] == "queued" for r in ruby_ops.snapshot(self.router)["requests"])

    def held(self):
        return ruby_ops.snapshot(self.router)["models"]["m"]["held"]

    def agent_and_other(self, **extra):
        """The agent is answered with a tool call while another client waits."""
        agent, got = self.later("agent", tools=True, wait=True, **extra)
        self.until(lambda: self.order == ["agent"])
        other, _ = self.later("other")
        self.until(lambda: self.queued() == 1)
        self.gate.set()
        agent.join(3)
        return got["ids"], other

    def test_the_follow_up_goes_first(self):
        for extra in ({}, {"stream": True}, {"shape": "anthropic"}, {"shape": "anthropic", "stream": True}, {"shape": "responses"}):
            with self.subTest(**extra):
                self.start(hold="3")
                ids, other = self.agent_and_other(**extra)
                self.until(lambda: self.held() == 1)   # kept just after the reply's last byte
                time.sleep(0.1)
                self.ask("agent again", ids)
                other.join(3)
                self.assertEqual(self.order, ["agent", "agent again", "other"])
                self.assertEqual(self.held(), 0)

    def test_the_other_client_gets_in_once_the_time_is_up(self):
        self.start(hold="0.6")
        ids, other = self.agent_and_other()
        began = time.monotonic()
        other.join(4)
        self.assertEqual(self.order, ["agent", "other"])
        self.assertGreater(time.monotonic() - began, 0.4)
        self.ask("late", ids)           # too late, but still served
        self.assertEqual(self.order[-1], "late")

    def test_a_task_cannot_keep_the_slot_for_ever(self):
        self.start(hold="3", turns=3)
        ids, other = self.agent_and_other()
        for turn in (2, 3):
            ids = self.ask("agent %d" % turn, ids, tools=True)
        other.join(1)                   # the third turn kept nothing: no wait for the time limit
        self.assertEqual(self.order, ["agent", "agent 2", "agent 3", "other"])

    def test_somebody_elses_ids_open_nothing(self):
        self.start(hold="0.6")
        _, other = self.agent_and_other()
        stranger, _ = self.later("stranger", ["call_not_yours"])
        time.sleep(0.2)
        self.assertEqual(self.order, ["agent"])
        for t in (other, stranger):
            t.join(4)
        self.assertEqual(self.order, ["agent", "other", "stranger"])

    def test_a_final_reply_keeps_nothing(self):
        self.start(hold="3")
        self.ask("chat")
        self.until(lambda: not ruby_ops.snapshot(self.router)["requests"])
        self.assertEqual(self.held(), 0)

    def test_a_free_slot_stays_open_to_others(self):
        self.start(hold="3", slots=2)
        ids = self.ask("agent", tools=True)
        began = time.monotonic()
        self.ask("other")
        self.assertLess(time.monotonic() - began, 1)
        self.until(lambda: self.held() == 1)   # kept just after the reply's last byte
        self.ask("agent again", ids)
        self.assertEqual(self.held(), 0)

    def test_off_by_default_and_without_the_queue(self):
        for settings in ({"hold": None}, {"hold": "3", "queue": "0"}):
            with self.subTest(**settings):
                self.start(**settings)
                self.ask("agent", tools=True)
                self.assertEqual(self.held(), 0)
                self.ask("other")
                self.assertEqual(self.order, ["agent", "other"])

    def test_stopping_the_model_lets_go(self):
        self.start(hold="3")
        self.ask("agent", tools=True)
        self.until(lambda: self.held() == 1)
        with self.router.cond:
            self.router.ops.rotate("m")
        self.assertEqual(self.held(), 0)


if __name__ == "__main__":
    unittest.main()
