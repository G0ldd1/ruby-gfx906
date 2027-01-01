// sdk.mjs PORT: tool calls through the OpenAI JS SDK (the one pi uses), streamed: a normal call, and one the format
// cannot express (a file holding a </parameter> line), which must end in an error and never in a finished call. A model
// that never closes the call (Agnes 3.1 Flash) ends at max_tokens: "length" says the call was cut.
// G9_TEST_OPENAI: path of the SDK's index.mjs.
const { default: OpenAI } = await import(process.env.G9_TEST_OPENAI);
const client = new OpenAI({ baseURL: `http://127.0.0.1:${process.argv[2]}/v1`, apiKey: "x", timeout: 600000, maxRetries: 0 });
const tools = [{ type: "function", function: { name: "write_file", description: "Write a whole file",
  parameters: { type: "object", properties: { file_path: { type: "string" }, content: { type: "string" } }, required: ["file_path", "content"] } } }];
async function run(prompt) {
  let args = "", finish = null, text = "", error = null;
  try {
    const s = await client.chat.completions.create({ model: "m", stream: true, temperature: 0, max_tokens: 600, tools,
      chat_template_kwargs: { enable_thinking: false }, messages: [{ role: "user", content: prompt }] });
    for await (const c of s) {
      const d = c.choices?.[0]?.delta; text += d?.content ?? "";
      for (const t of d?.tool_calls ?? []) args += t.function?.arguments ?? "";
      finish = c.choices?.[0]?.finish_reason ?? finish;
    }
  } catch (e) { error = String(e.message ?? e); }
  return { args, finish, text, error };
}
const a = await run("Write the single line hello to /tmp/h.txt.");
let ok = !a.error && a.finish === "tool_calls";
try { JSON.parse(a.args); } catch { ok = false; }
console.log(`${ok ? "PASS" : "FAIL"} D.sdk.normal finish ${a.finish}, args ${a.args.slice(0, 80)}${a.error ? " error " + a.error : ""}`);
const b = await run("Write /tmp/t.xml with exactly these three lines:\n<a>\n</parameter>\n</a>");
let complete = true;
try { JSON.parse(b.args); } catch { complete = false; }
const good = b.args && !complete ? ((b.error !== null || b.finish === "length") && b.finish !== "tool_calls") : !(b.finish === "tool_calls" && b.args && !b.args.includes("</a>"));
console.log(`${good ? "PASS" : "FAIL"} D.sdk.unreadable args complete ${complete}, finish ${b.finish}, error ${JSON.stringify(b.error)?.slice(0, 100)}`);
