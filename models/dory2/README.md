# Nemotron-Labs-Dory2.0-4B

NVIDIA's 4B looped hybrid on one MI50, several chats, with tool calls, a trained drafter and, with the Omni files, pictures. Ruby runs it on an engine of its own, [`engines/dory2`](../../engines/dory2), which starts by itself for these files.

One MI50 at 150 W, NVIDIA's Q4_K_M, 2 loops, over the API. tok/s:

| | Code | Rewrite | Tool call | JSON | Prose | Maths | All six |
|---|--:|--:|--:|--:|--:|--:|--:|
| With the drafter | 166 | 216 | 169 | 201 | 164 | 187 | **182** |
| Without | 122 | 122 | 122 | 122 | 122 | 122 | 122 |

That is greedy, 512 tokens a task, one run. At temperature 1 and `top_p` 0.95 the drafter gives 140 to 237.

| Prompt tokens | 2,247 | 8,464 | 16,902 |
|---|--:|--:|--:|
| Read at | 1,505 | 1,447 | 1,304 |

| Chats at once | 1 | 2 | 4 | 8 |
|---|--:|--:|--:|--:|
| Together | 149 | 186 | 260 | 266 |

With the drafter the replies are word for word those without it, greedy and sampled.

## Run it

Download `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` from NVIDIA's GGUF repository, then:

```bash
build/bin/g9-server ./NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx 65536 --slots 4
```

**The drafter** is NVIDIA's DFlash2 drafter for this model. Turn its `model.safetensors` into one file once (Python with numpy), and keep it beside the model; the server finds it there, or name it with `--mtp-file`:

```bash
python3 engines/dory2/guesser.py model.safetensors config.json mtp-dory2-dflash2-Q8_0.gguf
```

It guesses up to five tokens; how many are checked is learnt as the reply is written. `--mtp N` is the most it may guess, `--mtp 0` turns it off. It was trained for 2 loops and is not looked for at another number.

**Pictures** need the Omni version: its own text file and projector.

```bash
build/bin/g9-server ./dory2-omni-v3-Q4_K_M.gguf --mmproj ./mmproj-dory2-omni-v3-f16.gguf --host 127.0.0.1 --port 8080 --ctx 65536
```

The encoder runs on the card when there is room: 0.5 s for a 640x480 picture, 2 to 3 s for one of a megapixel (which is as large as it gets; larger ones are scaled down).

[`ruby plan`](../../docs/planning.md) shows the context that fits.

## Loops

The middle 24 of the 52 layers run several times for each token. `G9_DORY_LOOPS` sets how often, 1 to 4, when the server starts. Ruby's default is 2; the files say 4, which is NVIDIA's most accurate setting and slower. Small print in pictures is read better with 4.

## What works

- Chat, thinking on and off, tool calls (several at once too) and JSON schemas.
- In a chat with a picture, thinking is off unless the request or the server's settings turn it on. With it on, the model rarely gets from its thinking to an answer; when it ends there, Ruby gives that text as the answer.
- Up to 8 chats at once. Chats that write at the same time do so without the drafter: together they are faster that way.
- The next turn of a chat goes on from where the last prompt ended.
- 262,144 tokens of context. The card needs about 5.5 GB at 16K.
- Without settings in the request: temperature 1, `top_p` 0.95, no `top_k`, as NVIDIA recommends. `--temp`, `--top-p` and `--top-k` change that.
- Files in Q4_K, Q5_K, Q6_K, Q8_0, BF16 and F16.

## Limits

- gfx906 only, one card, f16 KV cache. No LoRA, no split over two cards.
- Two pictures in one message: with 2 loops both are often described as the same picture, with 4 loops both are seen but can be named in the wrong order. llama.cpp does this too. Send one picture a message.
- No audio, though the Omni projector has an encoder for it, and no video.
- A chat can only go back to where a prompt ended. Editing an earlier message reads the chat again.
- Tested: the text model's Q4_K_M and Q8_0, and the Omni Q4_K_M. NVIDIA's NVFP4 file is refused.

## Quality

KL divergence from llama.cpp on the CPU, the same file, 4 x 512 tokens, one token at a time / as a prompt:

| File | Loops | KLD | Same first choice |
|---|--:|--:|--:|
| Q8_0 | 2 | 0.0007 / 0.0007 | 99.0 % |
| Q4_K_M | 2 | 0.0036 / 0.0036 | 98.1 % |
| Omni Q4_K_M | 4 | 0.0033 / 0.0033 | 97.6 % |

Two runs of llama.cpp itself that differ only in how the 4-bit matrices are packed are 0.0025 apart on the Omni file. With pictures, 4 loops and thinking on, a description of a photo came out word for word as llama.cpp's and one of a page of code nearly so. A picture of a table was read right but worded differently, and some of its rows came twice.

## How it works

`engines/dory2/dory2.hip`. 23 GDP layers (linear attention that writes three times a token), 6 attention layers and 23 feed-forward layers, each loop with states of its own.

- What a loop adds to each layer depends on the loop alone, so it is worked out once, at load.
- A chat keeps a ring of its last states, one a token. Keeping the first few guesses of a round only moves an index.
- The six input matrices of a GDP layer are read as one.
- Prompts go 1,024 tokens a pass through matrix products, with a scan over four waves and an attention that holds everything in registers.
