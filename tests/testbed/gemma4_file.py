#!/usr/bin/env python3
"""tests/testbed/gemma4_file.py OUT.gguf: a made-up Gemma 4 file for the CPU test server. It has the real model's sizes, a tokenizer of
the words in docs/ and of plug.py, characters and bytes, with Gemma 4's control tokens, and a short chat template in its format. No weights: the data is a hole."""
import re, struct, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import kit_test
from kit_test import write_gguf

TEMPLATE = """{%- set think = enable_thinking is defined and enable_thinking -%}
{{- bos_token -}}
{%- if think or tools or messages[0].role == "system" -%}
{{- "<|turn>system\\n" -}}
{%- if think -%}{{- "<|think|>" -}}{%- endif -%}
{%- if messages[0].role == "system" -%}{{- messages[0].content -}}{%- endif -%}
{%- for t in tools or [] -%}{{- "<|tool>" + (t.function | tojson) + "<tool|>" -}}{%- endfor -%}
{{- "<turn|>\\n" -}}
{%- endif -%}
{%- for m in messages if m.role != "system" -%}
{{- "<|turn>" + ("model" if m.role == "assistant" else "user") + "\\n" -}}
{%- if m.content is string -%}{{- m.content -}}{%- elif m.content -%}{%- for c in m.content -%}{{- c.text -}}{%- endfor -%}{%- endif -%}
{%- for c in m.tool_calls or [] -%}{{- '<|tool_call>call:' + c.function.name + (c.function.arguments | tojson) + "<tool_call|>" -}}{%- endfor -%}
{{- "<turn|>\\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|turn>model\\n" -}}{%- if not think -%}{{- "<|channel>thought\\n<channel|>" -}}{%- endif -%}{%- endif -%}
"""
CONTROL = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>", "<|think|>", "<|tool>", "<tool|>"]
USER = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|\"|>"]   # these stay in the reply's text, for its parser


class Int32s(list): pass   # llama.cpp takes the token types in this form only


def enc(v, plain=kit_test.enc): return (9, struct.pack("<IQ%di" % len(v), 5, len(v), *v)) if isinstance(v, Int32s) else plain(v)
kit_test.enc = enc


def words():
    """every start of a common word, for merges that grow a word a character at a time from its space"""
    root = Path(__file__).resolve().parents[2]
    text = "".join((root / f).read_text("utf-8") for f in ("docs/api.md", "docs/faq.md", "tests/testbed/plug.py"))
    out = {}
    for w in re.findall(r"[A-Za-z]{2,14}", text): out.update((("\u2581" + w[:i], w[i]), 1) for i in range(len(w)))
    return list(out)


def write(path, layers=30, embd=2816):
    chars = ["\u2581", "\n"] + [chr(c) for c in range(33, 127)]
    grown = words()
    toks = CONTROL + USER + ["<0x%02X>" % b for b in range(256)] + chars + [a + b for a, b in grown]
    kind = Int32s([3] * len(CONTROL) + [4] * len(USER) + [6] * 256 + [1] * (len(chars) + len(grown)))
    swa = [(i + 1) % 6 != 0 for i in range(layers)]
    p, t = "gemma4.", "tokenizer.ggml."
    meta = {"general.architecture": "gemma4", "general.name": "made-up Gemma 4", p + "block_count": layers, p + "embedding_length": embd,
            p + "context_length": 262144, p + "attention.head_count": 16, p + "attention.key_length": 512, p + "attention.key_length_swa": 256,
            p + "attention.value_length": 512, p + "attention.value_length_swa": 256, p + "attention.sliding_window": 1024,
            p + "attention.layer_norm_rms_epsilon": 1e-6, p + "final_logit_softcapping": 30.0, p + "rope.freq_base": 1e6, p + "rope.freq_base_swa": 1e4,
            p + "expert_count": 128, p + "expert_used_count": 8, p + "expert_feed_forward_length": 704, p + "feed_forward_length": [2112] * layers,
            p + "attention.head_count_kv": [8 if s else 2 for s in swa], p + "attention.sliding_window_pattern": swa,
            t + "model": "gemma4", t + "tokens": toks, t + "scores": [0.0] * len(toks), t + "token_type": kind, t + "merges": [a + " " + b for a, b in grown],
            t + "bos_token_id": 2, t + "eos_token_id": 5, t + "unknown_token_id": 3, t + "padding_token_id": 0, t + "add_bos_token": True,
            "tokenizer.chat_template": TEMPLATE}
    # the server's start asks for the embedding only; one layer's output is there for the LoRA case of plug.py
    write_gguf(path, meta, [("token_embd.weight", "Q8_0", (embd, len(toks))), ("blk.0.attn_output.weight", "Q8_0", (4096, embd))])
    return path


if __name__ == "__main__": write(sys.argv[1])
