# Parallel client tools

Chat Completions and Responses accept `parallel_tool_calls`. Set it to
`true` to allow several calls, or `false` for at most one new call.
Omitting it leaves the existing template defaults in effect. A prior turn can
contain multiple calls even when this turn sets the flag to false.

The server never runs a tool. Wait for a successful final response or stream
terminator before executing anything. For Chat, collect each tool delta by
`index` and use its `id` for the result. For Responses, use the item's
`call_id`, not the output item ID. Text and reasoning can stream immediately.
Tool deltas wait until the complete batch passes validation. A token limit,
failure or disconnected stream is not authorization to run any calls.
A fresh request may choose different IDs. Clients remain responsible for
idempotence across retries.

## Chat history with reversed results

Send this body to `POST /v1/chat/completions`. The previous assistant turn
issued two calls. The result for B arrived first.

```json
{
  "model": "m",
  "parallel_tool_calls": false,
  "messages": [
    {"role":"user","content":"Read A and B."},
    {"role":"assistant","content":null,"tool_calls":[
      {"id":"a","type":"function","function":{"name":"read","arguments":"{\"file\":\"A\"}"}},
      {"id":"b","type":"function","function":{"name":"read","arguments":"{\"file\":\"B\"}"}}
    ]},
    {"role":"tool","tool_call_id":"b","content":"green"},
    {"role":"tool","tool_call_id":"a","content":"blue"}
  ]
}
```

## Namespaced Responses history

Send the complete prior output back in `input`. This example for
`POST /v1/responses` uses a function and a freeform custom tool. Preserve
their namespace and match each output type to its call.

```json
{
  "model":"m", "parallel_tool_calls":true, "stream":true,
  "tools":[{"type":"namespace","name":"files","tools":[
    {"type":"function","name":"read","parameters":{"type":"object","properties":{}}},
    {"type":"custom","name":"note"}
  ]}],
  "input":[
    {"role":"user","content":"Read the file and note B."},
    {"type":"function_call","namespace":"files","name":"read","call_id":"a","arguments":"{}"},
    {"type":"custom_tool_call","namespace":"files","name":"note","call_id":"b","input":"B"},
    {"type":"custom_tool_call_output","call_id":"b","output":"saved"},
    {"type":"function_call_output","call_id":"a","output":"blue"}
  ]
}
```

Return exactly one result per call before the next turn. Results can arrive in
any order within that group. Ruby renders them in call order. Unknown, blank,
repeated or missing call IDs and mismatched result types return HTTP 400.
Separate calls to the same function remain distinct. No results are stored
by this feature.

The existing CPU target `g9-api-test` includes deterministic batch and
stream regressions. The shared warm-server runner can select `parallel`
for token-count and rejection checks. It never invokes a real tool.
