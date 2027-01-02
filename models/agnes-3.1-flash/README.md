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

One MI50 32 GB at 150 W, one chat, MTP on: **156 to 220 tok/s** over nine replies (code, maths, a tool call, a summary of 4,300 tokens, two
pictures). Without the faster kernels (`G9_FAST=0`) the same replies took 136 to 187 tok/s. It hasn't been compared with llama.cpp yet.

## Checks

- **Accuracy** against llama.cpp on the CPU, 8 × 512 tokens, same file: mean KLD 0.0087 and the same top token 96.6 % of the time. Reading in batches: 0.0084 and 96.5 %.
- **Same replies** with and without the faster kernels: nine of nine.
- **Several chats at once:** 4 chats with 48 requests and 8 chats with 64 requests, every reply the same as when asked alone.

## Limits

- Only Q4_K_M was run. Preyazz's IQ4_XS has the same layers and the same kernels, but nobody has tested it on Ruby yet.
- Asked to write a file that contains its own tool-call tags (`</parameter>`), it can repeat itself until the token limit. This happens with the faster kernels on or off.
- Two cards (`G9_SPLIT`, `G9_RSPLIT`) have not been tested with this model yet.
