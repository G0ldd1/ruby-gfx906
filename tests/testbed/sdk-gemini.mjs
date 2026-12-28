// sdk-gemini.mjs PORT: the Google GenAI JS SDK (the one pi ships) against the Gemini routes, scripted by clients.py.
// G9_TEST_GENAI: path of the SDK's index.mjs.
const { GoogleGenAI } = await import(process.env.G9_TEST_GENAI);
const ai = new GoogleGenAI({ apiKey: "x", httpOptions: { baseUrl: `http://127.0.0.1:${process.argv[2]}` } });
const say = (ok, name, detail) => console.log(`${ok ? "PASS" : "FAIL"} D.sdk-gemini.${name} ${String(detail).replace(/\n/g, "\\n").slice(0, 200)}`);
const model = "ruby-testbed";
try {
  const q = "What is the capital of France? One word.";
  const a = await ai.models.generateContent({ model, contents: q });
  say(a.text === "Paris" && a.candidates[0].finishReason === "STOP", "create", a.text);
  let t = "", last;
  for await (const c of await ai.models.generateContentStream({ model, contents: q })) { t += c.text ?? ""; last = c; }
  say(t === "Paris" && last.usageMetadata.candidatesTokenCount === a.usageMetadata.candidatesTokenCount, "stream-equal", t);
  const config = { tools: [{ functionDeclarations: [{ name: "get_weather", description: "Current weather for a city",
    parametersJsonSchema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }] }] };
  const contents = [{ role: "user", parts: [{ text: "What is the weather in Paris right now?" }] }];
  let parts = [];
  for await (const c of await ai.models.generateContentStream({ model, contents, config })) parts.push(...(c.candidates?.[0]?.content?.parts ?? []));
  const fc = parts.find((p) => p.functionCall)?.functionCall;
  say(fc?.name === "get_weather" && fc.args.city === "Paris", "stream-function-call", JSON.stringify(fc));
  contents.push({ role: "model", parts }, { role: "user", parts: [{ functionResponse: { id: fc.id, name: fc.name, response: { temp_c: 18 } } }] });
  const r = await ai.models.generateContent({ model, contents, config });
  say(/18/.test(r.text ?? ""), "tool-round-trip", r.text);
  const n = await ai.models.countTokens({ model, contents });
  say(n.totalTokens > 0, "count-tokens", n.totalTokens);
} catch (e) { say(false, "error", e.message ?? e); }
