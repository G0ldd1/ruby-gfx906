"""Shared warm-server intake checks. No inference, commands or side effects."""
from copy import deepcopy


def run(client):
    items = [
        {"role": "user", "content": "Look up A and B."},
        {"type": "function_call", "namespace": "files", "name": "read", "call_id": "a", "arguments": "{}"},
        {"type": "custom_tool_call", "namespace": "files", "name": "note", "call_id": "b", "input": "B"},
        {"type": "custom_tool_call_output", "call_id": "b", "output": "result B"},
        {"type": "function_call_output", "call_id": "a", "output": "result A"},
    ]
    count = "/v1/responses/input_tokens"
    body = {"model": "m", "input": items, "parallel_tool_calls": False}
    reverse = client.expect("POST", count, body)
    ordered = client.expect("POST", count, dict(body, input=items[:3] + items[3:][::-1]))
    if reverse["input_tokens"] <= 0 or reverse["input_tokens"] != ordered["input_tokens"]:
        raise AssertionError("unexpected parallel result token count")
    for field, value in (("call_id", "b"), ("call_id", "missing"), ("type", "custom_tool_call_output")):
        invalid = deepcopy(body)
        invalid["input"][-1][field] = value
        client.expect("POST", count, invalid, status=400)
    client.expect("POST", "/v1/responses", dict(body, input=items[:-1], max_output_tokens=1), status=400)
    client.expect("POST", "/v1/chat/completions", {
        "model": "m", "parallel_tool_calls": True, "max_tokens": 1,
        "messages": [items[0], {"role": "tool", "tool_call_id": "orphan", "content": "A"}],
    }, status=400)
