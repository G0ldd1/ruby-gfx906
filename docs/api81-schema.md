# Strict function calls

Set `strict: true` on a function. On Chat Completions the flag belongs inside
`tools[].function`. On Responses it belongs on the function tool itself, including
a function inside a namespace. Example for POST /v1/responses

```json
{
  "model":"ruby", "input":"Look up parcel 24", "stream":true,
  "tools":[{"type":"function","name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{
      "parcel":{"type":"integer"},"unit":{"type":["string","null"]}},
      "required":["parcel","unit"],"additionalProperties":false}}],
  "tool_choice":{"type":"function","name":"lookup"},
  "parallel_tool_calls":false
}
```

Equivalent POST /v1/chat/completions request

```json
{
  "model":"ruby","messages":[{"role":"user","content":"Look up parcel 24"}],
  "tools":[{"type":"function","function":{"name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{
      "parcel":{"type":"integer"},"unit":{"type":["string","null"]}},
      "required":["parcel","unit"],"additionalProperties":false}}}],
  "tool_choice":{"type":"function","function":{"name":"lookup"}},
  "parallel_tool_calls":false
}
```

Use the configured model alias. Valid arguments include `{"parcel":24,"unit":null}`.
Omitting unit or quoting 24 fails. Ruby keeps its previous behavior for an
omitted, null or false flag. This differs from the automatic normalization
OpenAI Responses may attempt on omission. See the
[function calling guide](https://developers.openai.com/api/docs/guides/function-calling/)
and [Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs/).

## Supported subset

The root must be an object. Every object needs properties, additionalProperties
set to false and required listing all keys exactly once. For an empty object
use properties {} and required []. Use arrays with one items schema, strings,
booleans, numbers, integer JSON tokens, null, a two-type nullable union, nested
anyOf or scalar enum. Title and description are annotations. Limits are ten
levels, 512 schema nodes across strict tools and 1,000 entries per enum.
Other keywords, including $ref, pattern, numeric bounds and oneOf, fail with
HTTP 400 and a schema location. Unsupported tool grammars also fail before
generation. Inkling requires a required or named choice for constrained calls.
Glimmer lacks a tool grammar.

Auto permits text, none forbids calls, required needs a call on normal completion
and a named choice restricts the name. Parallel count and ordering follow the
request policy. Strict mode validates each strict function in the batch against
its own schema. Other functions retain their own argument policy.

For an explicitly strict request, SSE setup and keepalives continue while the
answer is buffered. The whole batch is checked before any call delta. Invalid
strict output produces a server error or a stream error (response.failed for
Responses). At a token limit no call is delivered, even if a prefix looks valid.
Never execute partial arguments. The server does not execute functions.

## Checks

The existing g9-api-test CPU target covers both wire shapes, nested values,
duplicate argument keys, invalid definitions, choices and SSE atomicity.
For opt-in live qualification send both examples with streaming on and off,
then repeat with a one-token output cap and check that no call completes.
Use max_output_tokens for Responses and max_tokens for Chat. Check a supported
tool template and an unsupported one before claiming model coverage.
