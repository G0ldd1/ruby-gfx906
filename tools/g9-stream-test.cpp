// g9-stream-test: CPU only. Drives tools/g9-stream.h with scripted parses: steps that lose a tool call or text, parses
// that throw, and the final-step fallback.
#include "g9-stream.h"
#include "g9-muse-turn.h"
#include <cstdio>
#include <stdexcept>

static int fails = 0;

static common_chat_msg msg(const std::string & r, const std::string & c, const std::string & args = "") {
    common_chat_msg m;
    m.role = "assistant"; m.reasoning_content = r; m.content = c;
    if (!args.empty()) { common_chat_tool_call t; t.name = "read"; t.arguments = args; t.id = "c1"; m.tool_calls.push_back(t); }
    return m;
}

struct Client {
    StreamGuard g;
    std::string r, c, a;
    void step(const std::string & text, bool final, const common_chat_msg * m) {   // m null: the parse throws
        auto d = g.step(text, final, [&](const std::string &, bool) -> common_chat_msg {
            if (!m) throw std::runtime_error("no parse");
            return *m;
        });
        for (auto & x : d) { r += x.reasoning_content_delta; c += x.content_delta; a += x.tool_call_delta.arguments; }
    }
    void want(const char * name, const std::string & wr, const std::string & wc, const std::string & wa) {
        const bool ok = r == wr && c == wc && a == wa;
        printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) { ++fails; printf("  reasoning [%s] content [%s] args [%s]\n", r.c_str(), c.c_str(), a.c_str()); }
    }
};

int main() {
    {
        std::string hit;
        std::string text = "before STOP" + std::string(120, 'x') + "END";
        if (!trim_new_stop(text, 7, {"END", "STOP"}, hit) || text != "before " || hit != "STOP") ++fails;
        text = "abcSTOP";
        if (!trim_new_stop(text, 5, {"", "STOP"}, hit) || text != "abc") ++fails;
        text = "oldSTOPnew";
        if (trim_new_stop(text, 7, {"STOP"}, hit)) ++fails;
        text = "STOP<|end|>";
        if (!trim_new_stop(text, 0, {"STOP", "<|end|>"}, hit, std::string::npos) || text != "STOP") ++fails;
        text = "a\xc3\xa9!";
        if (!trim_new_stop(text, 2, {"\xc3\xa9"}, hit) || text != "a") ++fails;
    }
    {   // the reported failure: a step loses the call, the next one has it again
        Client k; auto m1 = msg("hm", "", "{"), m2 = msg("hm", ""), m3 = msg("hm", "", "{\"p\":1}");
        k.step("aaaa", false, &m1); k.step("aaaaa", false, &m2); k.step("aaaaaaaa", true, &m3);
        k.want("lost call skipped, then caught up", "hm", "", "{\"p\":1}");
    }
    {
        Client k; auto m1 = msg("", "He"), m2 = msg("", "Hello");
        k.step("He", false, &m1); k.step("Hel", false, nullptr); k.step("Hello", true, &m2);
        k.want("a throwing partial parse is skipped", "", "Hello", "");
    }
    {   // final fails after reasoning and content were sent: only the unsent tail, no thinking again
        Client k; auto m1 = msg("think", "Hi");
        k.step("think</think>Hi", false, &m1); k.step("think</think>Hi there", true, nullptr);
        k.want("final throws: only the tail", "think", "Hi there", "");
    }
    {
        Client k;
        k.step("raw <x", false, nullptr); k.step("raw <x> reply", true, nullptr);
        k.want("final throws, nothing sent: the whole reply", "", "raw <x> reply", "");
    }
    {   // nothing visible sent yet although a partial parse succeeded
        Client k; auto m0 = msg("", "");
        k.step("<tool", false, &m0); k.step("<tool junk", true, nullptr);
        k.want("final throws, only empty steps: the whole reply", "", "<tool junk", "");
    }
    {
        Client k; auto m1 = msg("hm", "", "{\"p\""), m2 = msg("hm", "");
        k.step("abc", false, &m1); k.step("abcdef", true, &m2);
        k.want("final loses a sent call: call kept, no text", "hm", "", "{\"p\"");
    }
    {
        Client k; auto m1 = msg("", "Hello");
        k.step("Hello STOP", false, &m1); k.step("Hello", true, nullptr);
        k.want("final text cut by a stop string: nothing extra", "", "Hello", "");
    }
    {   // a parse that reads new text as nothing (a call format it does not know) must not end the turn in silence
        Client k; auto m1 = msg("", "");
        k.step("hi", false, &m1); k.step("hi <tool>junk", true, &m1);
        k.want("parse ate the reply: its bytes sent as content", "", "hi <tool>junk", "");
    }
    {   // ... and after an answer was already sent the bytes still follow it as text
        Client k; auto m1 = msg("", "Hi"), m2 = msg("", "Hi");
        k.step("Hi", false, &m1); k.step("Hi <tool>junk", true, &m2);
        k.want("parse ate the rest after an answer: text appended", "", "Hi <tool>junk", "");
    }
    {   // the strict parse of the whole reply loses a call the lenient one keeps: the lenient one wins
        StreamGuard g;
        auto d = g.step("ab", true, [](const std::string &, bool partial) -> common_chat_msg {
            common_chat_msg m;
            m.role = "assistant";
            if (partial) { common_chat_tool_call t; t.name = "read"; t.id = "c1"; t.arguments = "{\"p\":1}"; m.tool_calls.push_back(t); }
            return m;
        });
        std::string a;
        for (auto & x : d) a += x.tool_call_delta.arguments;
        const bool ok = g.prev.tool_calls.size() == 1 && a == "{\"p\":1}";
        printf("%s %s\n", ok ? "PASS" : "FAIL", "final: lenient parse rescues a rejected call");
        if (!ok) { ++fails; printf("  calls %zu args [%s]\n", g.prev.tool_calls.size(), a.c_str()); }
    }
    {   // as the server runs it: partial steps pass over the junk, the final step brings only its last bytes
        Client k; auto m1 = msg("hm", "");
        k.step("hm</think>", false, &m1); k.step("hm</think><tool_call>ju", false, &m1);
        k.step("hm</think><tool_call>junk</tool_call>", true, &m1);
        k.want("junk passed over by partial steps: all of it sent", "hm", "<tool_call>junk</tool_call>", "");
    }
    {
        Client k; auto m1 = msg("hm", "");
        k.step("hm\n</think>", false, &m1); k.step("hm\n</think>\n\n", true, &m1);
        k.want("only closing tags left: nothing sent", "hm", "", "");
    }
    {   // a silent stream gets comment lines; a busy or finished one none; 0 turns them off
        using ms = std::chrono::milliseconds;
        std::string got, off;
        KeepAlive ka([&](const char * p, size_t n) { got.append(p, n); return true; }, ms(50));
        KeepAlive no([&](const char * p, size_t n) { off.append(p, n); return true; }, ms(0));
        for (int i = 0; i < 10; ++i) { ka.write("x"); std::this_thread::sleep_for(ms(10)); }
        const bool busy = got == "xxxxxxxxxx";
        std::this_thread::sleep_for(ms(180));
        ka.stop();
        const std::string end = got;
        std::this_thread::sleep_for(ms(120));
        const bool ok = busy && end.size() >= 10 + 2 * 3 && end.compare(10, 3, ":\n\n") == 0 && got == end && off.empty();
        printf("%s %s\n", ok ? "PASS" : "FAIL", "keep-alive: only while silent, none after stop or when off");
        if (!ok) { ++fails; printf("  busy %d bytes %zu off %zu\n", busy, end.size(), off.size()); }
    }
    {   // a call the parser loses half way is reported, a whole one (or none) is not
        Client a, b, c;
        auto half = msg("", "", "{\"path\":\"/t\",\"content\":\"<a>\""), whole = msg("", "", "{\"path\":\"/t\"}"), none = msg("", "Hi");
        a.step("x", false, &half); a.step("xx", true, nullptr);
        b.step("x", true, &whole);
        c.step("Hi", true, &none);
        const bool ok = a.g.unfinished_call() && !b.g.unfinished_call() && !c.g.unfinished_call();
        printf("%s %s\n", ok ? "PASS" : "FAIL", "unfinished call detected, complete ones not");
        if (!ok) ++fails;
    }
    {   // G9_CUT_CALL: a call cut by max_tokens (arguments never closed) is a cut reply, not a call; G9_CUT_CALL=0 fails it
        StreamGuard half, whole, none;
        common_chat_tool_call c; c.name = "write_file"; c.id = "c1";
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\\nline";
        half.prev.tool_calls.push_back(c);
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\"}";
        whole.prev.tool_calls.push_back(c);
        none.prev.content = "Hi";
        const bool ok = cut_in_call(half, "length") && !cut_in_call(half, "stop") && !cut_in_call(whole, "length") && !cut_in_call(none, "length");
        printf("%s %s\n", ok ? "PASS" : "FAIL", "a call cut by max_tokens is a cut reply; whole calls and stop ends are not");
        if (!ok) ++fails;
    }
    // muse-glimmer: the unread end of a reply, judged by the turn shape of g9-muse-turn.h. Two text shapes are asked:
    // the bare tail (what the bound leaves after the last byte a partial parse read) and the fully framed reply (what a
    // lost final parse left behind - self block and all, which must never be an answer). Each is asked with the final
    // parse taken and with the final parse failing outright, because the reply a parser loses is the very reply this
    // rule exists to rescue. The framed cases carry the answer's own words where the client should see nothing of them.
    {
        const std::string SELF = "<|start|>assistant to=self<|message|>";   // the thinking block, fully framed
        const std::string gap = "<|eom|><|start|>assistant to=user<|message|>";   // what the bound leaves between thinking and answer
        struct T { const char * what; std::string tail; const char * want; };
        const T cases[] = {
            {"the full empty transition: markup is no answer", gap, ""},
            {"a recipient header cut in its middle", "<|eom|><|start|>assistant to=u", ""},
            {"a recipient header cut at its first word", "<|eom|><|st", ""},
            {"an answer the parser never read, after its header", gap + "Red", "Red"},
            {"an answer the parser never read, up to the turn's end", gap + "Red<|eot|>", "Red"},
            {"an answer the bound cut inside a delimiter", gap + "Red<|e", "Red"},
            {"several answer words, kept whole", gap + "Red, Blue, Green", "Red, Blue, Green"},
            {"text that only looks like a delimiter stays an answer", gap + "write <|start|> literally", "write <|start|> literally"},
            {"a reply that never reached a block header owes no content", "reasoning the parser dropped", ""},
            {"a framed self block followed by an answer returns only the answer", SELF + "the thinking" + gap + "Red", "Red"},
            {"a framed self block closed with no answer after it returns nothing", SELF + "the thinking" + gap, ""},
            {"a framed self block alone is never exposed, even with the parse lost", SELF + "the thinking only", ""},
            {"a framed answer that repeats itself comes whole and once", SELF + "the thinking" + gap + "Red, Red is bright",
             "Red, Red is bright"},
            {"a recipient being written at the reply's end is no answer and no leak", gap + "Red, Blue<|start|>assistant to=u", "Red, Blue"},
            {"a self block opened after the answer neither extends it nor leaks it", gap + "Red<|eom|>" + SELF + "more thinking", "Red"},
            {"an answer followed straight by a self frame, no eom between, stops there", SELF + "the thinking" + gap +
             "Red<|start|>assistant to=self<|message|>private thoughts", "Red"},
        };
        int bad = 0;
        for (const T & c : cases)
            for (int broken = 0; broken < 2; ++broken) {   // 0: the final parse was taken; 1: it threw
                Client k;
                k.g.missing = muse_answer_missing;
                const common_chat_msg m = msg("thinking", "");
                k.step("thinking" + c.tail, true, broken ? nullptr : &m);
                const bool ok = k.c == c.want && k.r == (broken ? "" : "thinking");
                printf("%s muse, %s%s\n", ok ? "PASS" : "FAIL", c.what, broken ? " [parse failed]" : "");
                if (!ok) { ++bad; ++fails; printf("  reasoning [%s] content [%s] want content [%s]\n", k.r.c_str(), k.c.c_str(), c.want); }
            }
        if (!bad) printf("PASS muse, all %d cases with a taken parse and with a failed one\n", (int)(sizeof cases / sizeof *cases));
    }
    {   // partial delivery, then a lost final step, with the answer repeating itself inside its own words: the client
        // must hold "Red, Red is bright" exactly once. "Red" was delivered; the last place that string appears in the
        // reply is near its end, and cutting there would drop the ", Red" delivered in between.
        const std::string SELF = "<|start|>assistant to=self<|message|>", gap = "<|eom|><|start|>assistant to=user<|message|>";
        const std::string t1 = SELF + "thinking" + gap + "Red";
        const std::string t2 = SELF + "thinking" + gap + "Red, Red is bright";
        for (int broken = 0; broken < 2; ++broken) {   // final step: 0 taken, 1 throwing
            Client k;
            k.g.missing = muse_answer_missing;
            const common_chat_msg m1 = msg("thinking", "Red"), m2 = msg("thinking", "Red, Red is bright");
            k.step(t1, false, &m1);
            k.step(t2, true, broken ? nullptr : &m2);
            const bool ok = k.c == "Red, Red is bright" && k.r == "thinking";
            printf("%s muse, partial delivery then %s: the answer reaches the client whole and once\n", ok ? "PASS" : "FAIL",
                   broken ? "a failed final parse" : "the final parse taken");
            if (!ok) { ++fails; printf("  reasoning [%s] content [%s]\n", k.r.c_str(), k.c.c_str()); }
        }
    }
    {   // and what every other architecture sees, unchanged: the same tail with no rule set goes out as content
        Client k;
        const common_chat_msg m = msg("thinking", "");
        k.step("thinking<|eom|><|start|>assistant to=user<|message|>", true, &m);
        const bool ok = k.r == "thinking" && k.c == "<|eom|><|start|>assistant to=user<|message|>";
        printf("%s unset rule: the tail is sent as content as it always was\n", ok ? "PASS" : "FAIL");
        if (!ok) { ++fails; printf("  reasoning [%s] content [%s]\n", k.r.c_str(), k.c.c_str()); }
    }
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
