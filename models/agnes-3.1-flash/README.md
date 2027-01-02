# Agnes 3.1 Flash 42B-A4B on gfx906

[Agnes-AI/Agnes-3.1-Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) (Apache 2.0) has the layers of
[Qwen4-35B-A3B](../qwen4-35b-a3b/README.md), 48 of them instead of 40, so it runs on the same kernels: text, pictures, tool calls,
several chats at once, the MTP head in the file, and long context with the KV cache in system RAM.

## Run it

Download `Agnes-3.1-Flash-Q4_K_M.gguf` (38.7 GB) from [Preyazz/Agnes-3.1-Flash-GGUF](https://huggingface.co/Preyazz/Agnes-3.1-Flash-GGUF),
and for pictures `mmproj-Agnes-3.1-Flash-BF16.gguf` (0.9 GB).

```bash
build/bin/g9-server ./Agnes-3.1-Flash-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx 65536 --mtp auto
# with pictures
build/bin/g9-server ./Agnes-3.1-Flash-Q4_K_M.gguf --mmproj ./mmproj-Agnes-3.1-Flash-BF16.gguf --host 127.0.0.1 --port 8080 --ctx 65536 --mtp auto
```

## What fits

26.4 GB of the file goes on the card. Another 11.5 GB, the n-gram table, stays in system RAM.

| One 32 GB card | Setting |
|---|---|
| One chat | `CTX` up to 172,032 |
| 4 chats | `SLOTS=4`, `CTX` up to 40,960 each |
| 8 chats | `SLOTS=8`, `CTX` up to 17,408 each |
| Up to 1,048,576 tokens | `G9_KV_HOST=1`: the KV cache moves to system RAM |

It doesn't fit one 16 GB card.

## Speed

Q4_K_M, one chat on one MI50 32 GB at 150 W, 2 January 2027, tok/s:

| | Ruby | llama.cpp | |
|---|--:|--:|--:|
| **Writing with MTP**, six tasks of up to 400 tokens | **178** | | 3.5× |
| **Writing without MTP** | **114** | 50.5 | 2.3× |
| **Reading** 512 tokens | **1,738** | 849 | 2.0× |

llama.cpp is upstream 80d05b1 (`llama-bench`, n-gram table in system RAM), without MTP, its best run. By task, Ruby with MTP wrote 242 tok/s rewriting a file,
203 on JSON, 179 on a tool call, 174 on code, 161 on maths and 142 on prose.

**Faster with Hotrod:** `--engine hotrod` wrote 295 tok/s where Ruby's own engine wrote 209, over six longer tasks (700 to 1,800 tokens) at 128K context,
with the same replies, and 301 at 64K. It's off by default and for one chat. [What it needs](../../engines/hotrod/README.md)

Without the faster kernels (`G9_FAST=0`) nine replies took 136 to 187 tok/s instead of 156 to 220.

## Checks

- **Accuracy** against llama.cpp on the CPU, 8 × 512 tokens, same file: mean KLD 0.0087 and the same top token 96.6 % of the time. Reading in batches: 0.0084 and 96.5 %.
- **Same replies** with and without the faster kernels: nine of nine.
- **Several chats at once:** 4 chats with 48 requests and 8 chats with 64 requests, every reply the same as when asked alone.
- **Tools and agents:** 282 of 287 tool requests, all 37 short ones, and a main chat with three subagents at once. The five that failed are the first limit below.
- **Chats kept between turns**, with and without pictures: read again only from where they changed, with the same replies.
- **Long context:** two facts found in a text of 100,000 tokens, with the KV cache in system RAM.
- **Two cards:** the layer split (`G9_SPLIT=0,1`) gives the same replies as one card on 13 test requests, nine of them with pictures and one with a prompt of 24,510 tokens.

## Limits

- Only Q4_K_M was run. Preyazz's IQ4_XS has the same layers and the same kernels, but nobody has tested it on Ruby yet.
- Asked to write a file that contains its own tool-call tags (`</parameter>`), it can repeat itself until the token limit. This happens with the faster kernels on or off.
- With thinking off, it sometimes thinks out loud in the reply instead of answering, for example about a picture with a long text beside it. That is the model too: it does the same with the faster kernels off.
- The row split over two cards (`G9_RSPLIT`) has not been tested with this model yet.
