# Changelog

## 2.2.7

### Security

Update if other people or programs can reach your server.

- **Fixed:** a very long run of one letter in a request could crash the server on Muse Glimmer and Inkling. Reported by randomdreft.
- **Fixed:** a small picture file with huge sides could take up gigabytes of RAM. The size is now checked before a picture is opened: at most 16,384 pixels a side and 100 million in all, and 400 million for all pictures of one request (`G9_IMAGE_TOTAL_MP`). Reported by randomdreft.
- **Fixed:** `/v1/messages`, Gemini and Ollama ignored `X-Ruby-Session`, so the count of reused tokens could show that another session had sent the same text. They now keep sessions apart, as the OpenAI routes do, and like those refuse the header on a server without an API key. Reported by randomdreft.
- **Fixed in 2.2.6:** `ruby serve` read the body of a GET or HEAD request as a second request. Behind a proxy that shares connections between clients, answers could reach the wrong client. Reported by MivraDev.

### A new model: Nemotron-Labs-Dory2.0-4B

- **[Nemotron-Labs-Dory2.0-4B](models/dory2/README.md)**, NVIDIA's 4B looped hybrid, runs on an engine of its own that starts by itself: up to 8 chats on one card, tool calls, 262,144 tokens of context and, with the Omni files, pictures. On one MI50 at 150 W it writes 182 tok/s over six tasks with NVIDIA's DFlash2 drafter and 122 without, with the same replies, and reads 8,464 tokens at 1,447 (Q4_K_M).
- `G9_DORY_LOOPS` sets how often its middle layers run for a token. Ruby's default is 2, NVIDIA's files say 4.
- The [engine plug-in point](docs/engine-slot.md) takes pictures for models without a position grid (`in_line()`) and asks an engine for the weight of a whole row, so `top_p` needs no whole rows in RAM.

### Qwen4: a trained MTP head

- **A smaller MTP head, trained further for Ruby** ([how to use it](docs/mtp-head.md#the-trained-head-optional)). With Hotrod it writes prose about 7 % faster, and all six tasks together at about the same speed. It takes 352 MiB less room, and replies are the same. Optional: `ruby pull` still gets the 1207 head.
- When several of Ruby's own head files lie next to the model, the latest one is used. Before, none was.

### Hotrod

- The fast steps work with the 8-bit KV cache (`--kv q8_0`), so a context above 200K fits on one card with them on. Idea by MivraDev.
- They stay on with more than one slot, as long as one chat is writing. Before, `--slots 2` turned them off.
- Replies after a picture can use up to seven drafted tokens instead of four.
- At `--ctx 196608` pictures are read on the card instead of the CPU. `G9_VISION_GPU_KEEP_MB` sets how much VRAM stays free beside the encoder.
- When its fast steps can't run, `--engine hotrod` now starts Ruby's own engine and the log says why. That is faster: on a layer split over two cards, two chats write 360 to 402 tok/s together instead of 271. It also covers the row split, 1M context and Unsloth's newer Qwen4 files.
- **Fixed:** after a step that stopped with an error, a prompt of 9 to 26 tokens could start from that step's leftover state.
- **Fixed:** with a long context or pictures, every request could fail (`18 space`), and a message with more than one picture could end in a server error. The fast steps now reserve their room while the model loads. By MivraDev ([#183](https://github.com/G0ldd1/ruby-gfx906/pull/183)).
- **Fixed:** with more than one slot, a request that arrived right after two chats wrote in the same step could fail with a server error (`PLE906 prompt`).

### Inkling 2 Mini

- One chat writes 12 % faster on IQ3_S (80 to 90 tok/s) and 6 % faster on UD-Q4_K_XL (92 to 98 tok/s), with the same replies. One MI50 at 150 W.
- `G9_INK_IQ=1 G9_INK_GEMM=1` reads prompts faster on IQ3_S. Off by default, because it changes the sums slightly, within the accuracy limit ([switches](docs/env.md)).

### More than one card

- **Agnes 3.1 Flash** is tested on a layer split over two cards, with the same replies as on one. It now runs on a row split (`G9_RSPLIT=0,1`) too, also with the same replies. In 2.2.6 it stopped there with `these expert types are not supported`.
- **Fixed:** on a layer split with MTP and two or more slots, Qwen4 could write a different text from the point where a second chat started. The first chat then kept part of its state from older rows. It happened in about half of the tests made for it, in 2.2.6 as well. One card, a row split and `G9_PIPE_MTP=0` were never affected.

### Muse Glimmer

- Prompts of Q4_K files are read 19 to 21 % faster on one card. The accuracy is as before, but replies can be worded differently. `G9_GL_ATTN_PF2=0` turns off the new attention kernel. By zk35-de ([#178](https://github.com/G0ldd1/ruby-gfx906/pull/178)).

### Pictures

- A 1920×1080 picture is read on the card in 1.5 s instead of 2.8 on Qwen4, 1.8 instead of 3.3 on Gemma 4 and 0.7 instead of 0.9 on Inkling 2 Mini, measured by MivraDev on one MI50 at 150 W. `G9_VISION_ATTN=0`, `G9_VISION_MM=0` and `G9_VISION_NORM=0` go back. By MivraDev ([#180](https://github.com/G0ldd1/ruby-gfx906/pull/180)).

### Several agents

- `RUBY_ADMISSION_QUEUE_HOLD=30` keeps a task's slot while its tools run ([how](docs/router.md)). Off by default. By MivraDev ([#181](https://github.com/G0ldd1/ruby-gfx906/pull/181)).

### Base prompts

- **Fixed:** with `--base-cache`, a server that was stopped right after its first reply could lose the system prompt, which was then read again after the restart. It now finishes writing first.

### Console and error messages

- The console is also in German, read by a native speaker. By zk35-de ([#182](https://github.com/G0ldd1/ruby-gfx906/pull/182)).
- **Settings** shows drafting, pictures and an adapter as parts of their own in each card's memory bar, where they take any. **Performance** shows what share of the prompts came from the cache.
- A wrong request gets an answer that names the field, such as `temperature must be a number`. Before, it was the JSON library's own text. An empty `messages` list is refused, except by Ollama's `/api/chat`, where it loads the model; it used to get a made-up reply.
- Autocomplete on a model that has none says so, and which models do.

### Measuring

- **Fixed:** `g9-gen` ignored `G9_VRAM_LIMIT_GB` for Muse Glimmer, Gemma 4, NemoChonk and Flint. Reported by zk35-de.
- [CONTRIBUTING.md](CONTRIBUTING.md) has rules for the noise floor, controls, step times and picture encoders (#184, zk35-de).

## 2.2.6

[Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.6) · [All the docs](docs/README.md)

### A new model: Agnes 3.1 Flash

- **[Agnes 3.1 Flash 42B-A4B](models/agnes-3.1-flash/README.md)** runs with text, pictures, tool calls, several chats, its MTP head and up to 1M tokens of context. Q4_K_M needs one 32 GB card. On one MI50 at 150 W it writes 178 tok/s with its MTP head and 114 without, against 50 in llama.cpp, and reads 512 tokens at 1,738 against 849. It uses the faster Qwen4 kernels from the start; `G9_FAST=0` goes back.
- Agnes runs some layers three times. Ruby stores such layers once, which saves 0.4 GB of VRAM. `G9_SHARE_LAYERS=0` goes back.

### Hotrod, an optional faster engine for Qwen4 and Agnes

- **[Hotrod](engines/hotrod/README.md)** is a second engine for Qwen4-35B-A3B and Agnes 3.1 Flash. Off unless you start the server with `--engine hotrod`; Ruby's own engine stays the default.
- Over six tasks it writes 396 tok/s instead of 248 on Qwen4 (UD-Q4_K_XL with the separate MTP head) and 295 instead of 209 on Agnes (Q4_K_M), with the same replies. One chat on one MI50 at 150 W.
- Its code is in `engines/hotrod`, under MIT like the rest of Ruby. Two chats at once on a two-card layer split are slower with it than with Ruby's own engine.
- The [engine plug-in point](docs/engine-slot.md) can now pass pictures, a layer split over two cards and a KV cache in system RAM to engines that say they take them.

### Faster models

- **Nemotron Cascade-3** writes 223 tok/s instead of 153 over six tasks, with the same replies. Measured by MivraDev on one MI50 at 150 W with IQ4_NL. `G9_CASCADE_ONE=0` goes back. By MivraDev ([#162](https://github.com/G0ldd1/ruby-gfx906/pull/162)).
- **Gemma 4 26B-A4B** writes 259 tok/s instead of 216 with its MTP head, and 129 instead of 119 without. It reads 8,358 tokens at 2,223 tok/s instead of 1,933. Measured by MivraDev on one MI50 at 150 W with UD-Q4_K_XL. Replies can be worded differently from 2.2.5's. By MivraDev ([#168](https://github.com/G0ldd1/ruby-gfx906/pull/168)). Its MTP head drafts a little further: `G9_GEMMA_DRAFT_WORTH` is 0.5 instead of 0.6.
- **Qwen4-35B-A3B** in g9-server keeps its launch arguments in VRAM and fetches kernel code ahead. In MivraDev's test that gave 277 tok/s instead of 261 with MTP. `G9_R23_KARG=0` and `G9_R23_CODE=0` go back. Found by MivraDev ([#163](https://github.com/G0ldd1/ruby-gfx906/pull/163)).
- **Inkling 2 Mini** can write with [Inco's DFlash2 drafter](models/inkling-2-mini/README.md#faster-writing-with-a-dflash2-drafter): 110 tok/s instead of 93 on a story and 166 instead of 94 on maths, Measured by MivraDev on one MI50 at 150 W with UD-Q4_K_XL, with the same replies. A long reply can still come out differently from one run to the next, as with the copied drafts since 2.2.5. One chat, off unless you give it the file with `--dflash`. Checking drafts also costs less without it. By MivraDev ([#176](https://github.com/G0ldd1/ruby-gfx906/pull/176)).

### Pictures, and closer to the exact result

- **Pictures are read on the card by default** for every model when there is room, which shortens the wait for the first word several times over. Qwen used the CPU before. `G9_VISION_GPU=0` goes back. `ruby configure` and `ruby serve` plan for it.
- **Pictures read on the card** for Qwen4, Gemma 4 and Inkling 2 Mini: the encoder's output is 0.1 to 1.4 % from the CPU's instead of 2 to 21 %. Encoding takes up to 40 % longer. By MivraDev ([#173](https://github.com/G0ldd1/ruby-gfx906/pull/173)).
- **Q4_1 and Q5_1 matrices** no longer lose digits where the numbers are small. It changes two matrices of Cascade-3 IQ4_NL; replies can be worded differently. By MivraDev ([#174](https://github.com/G0ldd1/ruby-gfx906/pull/174)).

### More than one card

- A layer split can use three or four cards: `G9_SPLIT=a,b,c[,d]`. By randomdreft ([#164](https://github.com/G0ldd1/ruby-gfx906/pull/164)). With several requests it keeps as many groups working as there are cards. In randomdreft's test on MI50s at 225 W, Qwen4 read 8,192 tokens at 2,545 tok/s on one card, 4,109 on two, 4,745 on three and 5,140 on four; one chat doesn't write faster.
- NemoChonk can run on two cards with `G9_RSPLIT=0,1`, so larger files fit, such as UD-Q4_K_XL. By brabsmit ([#172](https://github.com/G0ldd1/ruby-gfx906/pull/172)). UD-IQ2_XXS fits on two 16 GB cards. `ruby plan` and `g9-info --fit` show what fits. Replies can be worded differently from one card's.
- **Fixed:** on a layer split with MTP, a waiting request could stop every chat that was writing ([#166](https://github.com/G0ldd1/ruby-gfx906/issues/166)). Found and fixed by lailalaod ([#167](https://github.com/G0ldd1/ruby-gfx906/pull/167)), with MivraDev's rule for when a round may end early.

### Fixed

- With thinking off, Qwen4 could write a stray `</think>` in the middle of an answer. It's left out now, streamed or not.
- **g9-server** could quit at start-up with Qwen4-type models when several chats and a large context left too little VRAM for the prompt reader. It now reads prompts in turns instead, as the docs say.
- `G9_SPLIT_P2P=1` (off by default): the first card could overwrite rows the second was still copying. It now waits.

### Console

- It works on a phone, and has a button for the light or dark theme ([#154](https://github.com/G0ldd1/ruby-gfx906/pull/154)), a menu for French ([#155](https://github.com/G0ldd1/ruby-gfx906/pull/155)) and the thinking level for each chat in the Playground ([#156](https://github.com/G0ldd1/ruby-gfx906/pull/156)). By MivraDev. Spanish, Italian, German and Greek wait for a native speaker to read them.
- The speed panel shows the real speed of finished requests. It used to show a spike when a long reply ended. By lailalaod ([#175](https://github.com/G0ldd1/ruby-gfx906/pull/175)).

### Docs and tests

- The pages catch up with 2.2.1 to 2.2.5 ([#169](https://github.com/G0ldd1/ruby-gfx906/pull/169)), the README's speeds come from one file, `models/speeds.json` ([#170](https://github.com/G0ldd1/ruby-gfx906/pull/170)), and `g9-cascade3-test` no longer counts a near tie as a wrong token and has an accuracy limit ([#171](https://github.com/G0ldd1/ruby-gfx906/pull/171)). By MivraDev.
- New automatic checks: cutting a model over three and four cards, waiting requests on a split, NemoChonk's two-card split, Inkling's drafts, and the README's figures and links.

## 2.2.5

[Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.5) · [All the docs](docs/README.md)

### A new model: Gemma 4 26B-A4B

Text and pictures, one chat, on one 32 GB card. By MivraDev ([#144](https://github.com/G0ldd1/ruby-gfx906/pull/144), [#145](https://github.com/G0ldd1/ruby-gfx906/pull/145), [#146](https://github.com/G0ldd1/ruby-gfx906/pull/146)). [Model page](models/gemma4/README.md)

- It writes 216 tok/s with its MTP head and 119 without, against 135 and 81 for llama.cpp. It reads 8,192 tokens at 1,933 tok/s, against 1,153. Measured by MivraDev on one MI50 at 150 W with UD-Q4_K_XL.
- How many tokens the head drafts is learnt as the reply is written, which made a story 4 % faster. `G9_GEMMA_DRAFT_WORTH=0` always drafts the full depth.
- The whole context of 262,144 tokens fits, with pictures too (`--mmproj`).
- Thinking, tool calls and JSON schemas work, and a chat is kept between turns.
- `ruby plan`, `ruby inspect` and `g9-info --fit` know it. E2B, E4B, 12B and 31B are refused.

### Faster prompts

- **NemoChonk** reads a prompt of 5,115 tokens in 9.4 s, down from 20.1 s, and one of 512 at 616 tok/s instead of 289. Without the MTP head, new text is written about 3 % slower than in 2.2.4 (68.7 instead of 70.8 tok/s). Replies can be worded slightly differently from 2.2.4's. `G9_NEMO_UB=64` goes back.
- **Nemotron Cascade-3** reads a prompt of 512 tokens at 1,039 tok/s instead of 612, and no longer slows down in long chats. In MivraDev's test on 2.2.4, reading 29,481 tokens went from 114 s to 30 s, and writing after them from 43.5 to 115 tok/s. Replies can be worded differently from 2.2.4's. `G9_CASCADE_GEMM=0` and `G9_CASCADE_KEYS=0` go back. By MivraDev ([#147](https://github.com/G0ldd1/ruby-gfx906/pull/147)).
- **Nemotron Cascade-3** writes faster where a reply repeats part of the chat, such as a file being edited: 306 tok/s instead of 128 on MivraDev's rewrite test. New text is about 1 % slower. `G9_CASCADE_LOOKUP=0` goes back. By MivraDev ([#148](https://github.com/G0ldd1/ruby-gfx906/pull/148)).
- **Nemotron Cascade-3** reads prompts closer to how it writes: `ssm_out` stays in full precision and rounding matches. In akashskypatel's test the top token agreed 95.98 % of the time, up from 95.49 %. It uses 42 MB more VRAM. `G9_CASCADE_SSM_OUT_F32=0` goes back to half precision. By akashskypatel ([#147](https://github.com/G0ldd1/ruby-gfx906/pull/147#issuecomment-8244325029)).
- The kernels for IQ2 and IQ3 experts behind both are by glock2how.
- **NemoChonk in long chats:** past 2,048 tokens it chooses the earlier tokens to look at 4 to 6 times faster, for prompts and for every reply token, with the same choice. Prompts score them in one matrix product (`G9_NEMO_SCORES`). Both by akashskypatel ([#126](https://github.com/G0ldd1/ruby-gfx906/pull/126)).
- **NemoChonk's attention** reads each earlier token once for 16 heads. With it and a new expert grouping that 2.2.5 does not take, akashskypatel read 8,650 tokens in 19.2 s instead of 24.4 s. Replies can be worded differently. `G9_NEMO_KEYS=0` goes back. By akashskypatel ([#126](https://github.com/G0ldd1/ruby-gfx906/pull/126#issuecomment-8246023296)).
- **Qwen3.5 4B and 9B** keep the chat between turns with thinking off. They used to read all of it again. At 20,000 tokens the next turn is read in 1.0 s instead of 15.3 s on the 4B, and 1.5 s instead of 27.6 s on the 9B. The reply is the same as after reading everything again. In prompts over 1,024 tokens it can be worded differently from 2.2.4's. `G9_TOOL_CHECKPOINT=0` goes back.

### Faster Muse Glimmer on one card

On my MI50 at 150 W, Q4_K_M writes 70.1 tok/s with the DFlash-2 drafter instead of 58.9 (2.2.3) and reads 512 tokens at 412 tok/s instead of 309 (2.2.2). By zk35-de, with the figures below from their MI50 at 150 W.

- With the DFlash-2 drafter it writes 6 to 14 % faster ([#132](https://github.com/G0ldd1/ruby-gfx906/pull/132)), and another 4 to 8 % on top ([#134](https://github.com/G0ldd1/ruby-gfx906/pull/134)). The replies stay the same.
- The drafter works out only as many drafts as the text takes, and pauses only when drafting clearly doesn't pay. Over seven requests that wrote 14 % faster on Q4_K_M and 17 % on UD-Q4_K_XL, with the same replies. `G9_GL_DRAFT_LEN=0` always works out all of them ([#139](https://github.com/G0ldd1/ruby-gfx906/pull/139)).
- Without a drafter it writes up to 2 % faster ([#137](https://github.com/G0ldd1/ruby-gfx906/pull/137)).
- Prompts of Q4_K and Q5_K files are read 11 to 17 % faster ([#135](https://github.com/G0ldd1/ruby-gfx906/pull/135)), and 11 to 46 % faster again ([#136](https://github.com/G0ldd1/ruby-gfx906/pull/136)). The first takes up to about 450 MB more VRAM. The second makes the start 3 to 7 s longer. Replies can be worded differently from 2.2.4's. `G9_MMQ_Q4S=0` and `G9_MMQ_Q4V=0` go back.
- Long prompts are read 3 to 8 % faster, and 30 % or more at 88,000 tokens with `G9_PCHUNK=2048`. Replies can be worded differently. `G9_GL_PF_SMT=0` and `G9_GL_TRPAD=0` go back ([#138](https://github.com/G0ldd1/ruby-gfx906/pull/138)).
- Short follow-ups of 25 to 64 tokens start sooner: 251 ms instead of 529 for 26 tokens on UD-Q4_K_XL. Replies can be worded differently. `G9_PF_MIN=25` goes back ([#142](https://github.com/G0ldd1/ruby-gfx906/pull/142)).

### Faster chats on Muse Glimmer

- With one chat on one card, a request no longer waits until the chat is saved to system RAM. That takes about 30 ms off each request. It uses one checkpoint more VRAM (142 MB in the test), and is skipped when less than 1 GB would be left. `G9_GL_CKPT_BG=0` goes back. By zk35-de ([#143](https://github.com/G0ldd1/ruby-gfx906/pull/143)).
- New chats that start with the same long text, such as a system prompt, no longer read all of it again from the third chat on: 2.0 s instead of 21.4 s in zk35-de's test. It needs no setting. `G9_GL_CKPT_FORK=0` goes back. By zk35-de ([#150](https://github.com/G0ldd1/ruby-gfx906/pull/150)).
- Writing without a drafter is 4 to 6 % faster in zk35-de's test, with the same replies. By zk35-de ([#151](https://github.com/G0ldd1/ruby-gfx906/pull/151)).
- `G9_GL_ATTN_V2=1` (off by default) is about 1 % faster with 3, 5, 6 or 9 tokens a pass. By zk35-de ([#152](https://github.com/G0ldd1/ruby-gfx906/pull/152)).

### Faster Inkling 2 Mini

- With one chat, it writes faster where a reply repeats part of the chat, such as a text being corrected: 108 to 178 tok/s instead of 87 in MivraDev's test. New text is about as fast as before, and the replies stay the same. `G9_INK_SPEC=0` goes back. By MivraDev ([#159](https://github.com/G0ldd1/ruby-gfx906/pull/159)).
- Short prompts are read faster, such as the next turn of a chat or a tool result: 233 instead of 163 tok/s at 32 tokens and 343 instead of 258 at 64 in MivraDev's test. Long prompts are about as fast as before. By MivraDev ([#161](https://github.com/G0ldd1/ruby-gfx906/pull/161)).

### System prompts kept in RAM and on the disk

- `--base-cache MB` keeps each agent's system prompt and tools apart from the chats, and `--base-dir DIR` keeps them after a restart. A new chat then reads only its own words. In zk35-de's test, the first word of a new Muse Glimmer chat with an 11,808-token system prompt came after 0.7 seconds instead of 41. For Qwen models and Muse Glimmer, off by default. By zk35-de ([#160](https://github.com/G0ldd1/ruby-gfx906/pull/160)). [Base prompts](docs/base-prompts.md)

### Fixed

- NemoChonk with MTP read prompts a token at a time near its longest context. At `--ctx 335872`, 2,087 tokens now take 7.3 s instead of 30.2 s.
- A JSON schema that can't be enforced is no longer dropped in silence. The reply says so in the `X-Ruby-Warning` header, and chat completions list it in `warnings`. [API](docs/api.md#structured-output)
- Qwen4 says at the start when there is too little free RAM for its n-gram table, and names the setting that helps.
- Numbers in JSON replies and tool calls have a digit limit again, so a model that keeps writing digits no longer runs to the token limit. Whole numbers can have 20 digits, enough for any 64-bit ID. Found by MivraDev ([#124](https://github.com/G0ldd1/ruby-gfx906/issues/124)).
- With `RUBY_ADMISSION_QUEUE=1`, `ruby top` and other status reads no longer wait behind a running reply or take a place in the queue. By MivraDev ([#157](https://github.com/G0ldd1/ruby-gfx906/pull/157)).
- `ruby doctor --fix` removes a missing MTP head completely, `ruby profile import` keeps numbers as numbers, `ruby pull` no longer waits before the checksum, and `ruby add --env` and `--vram` explain a wrong value. By MivraDev ([#157](https://github.com/G0ldd1/ruby-gfx906/pull/157)).
- The console's "Check fit" works with up to eight cards. It refused more than two. Found by MivraDev ([#157](https://github.com/G0ldd1/ruby-gfx906/pull/157)).

### Smaller things

- Less work for each token in the sampler and the reply stream, and less when weights are loaded. By brabsmit ([#141](https://github.com/G0ldd1/ruby-gfx906/pull/141)).
- `G9_QSA_AUDIT=1`, a check for Qwen4's attention, no longer crashes on two cards. By brabsmit ([#140](https://github.com/G0ldd1/ruby-gfx906/pull/140)).

### Qwen3.8 27B on a tensor split

By iskyun ([#125](https://github.com/G0ldd1/ruby-gfx906/pull/125)). The settings are off by default. [Settings and speeds](models/qwen3.8-27b/README.md#two-mi50-cards-q8_0-q4_k_m-q4_k_xl)

- `G9_DRAFT_SHORTLIST=1` works on a tensor split, for faster replies with MTP.
- `G9_TS_EXCH=bf16` moves less data between the cards, for faster prompts. It can change the wording of a reply. `G9_TS_KB` sets how much is moved at a time.
- `G9_ATTN_PF_MAX=0` reads prompts over 4,096 tokens with the faster attention of `G9_ATTN_PF_Q8`. It needs about 4 KiB of memory a token.
- Two chats at once take turns, on by default. The second used to wait for the first.
- Experimental, for layer splits: `G9_PF_PIPE` and `G9_SPLIT_P2P`. Neither was faster when measured.

### Your own engine, for every chat model

- The [engine plug-in point](docs/engine-slot.md) takes every chat model Ruby runs. It was Qwen and Flint only. Now also Muse Glimmer, NemoChonk, Nemotron Cascade-3, Inkling and Gemma 4, with their own thinking, tool calls and message ends.
- Tested on a card with Qwen4, and on the CPU with a made-up engine for the others.

### Several models

- `RUBY_BACKEND_KEY=1` makes the prompt cache by session, stored Responses and compaction work behind `ruby serve`. By iskyun ([#125](https://github.com/G0ldd1/ruby-gfx906/pull/125)). [Router](docs/router.md)
- `ruby add --args` records extra `g9-server` arguments for a model.

### Two cards, off by default

Both by urani-dev, for Qwen4. The replies stay the same.

- `G9_RS_FFN6=1`: a row split's expert kernel that needs fewer registers ([#122](https://github.com/G0ldd1/ruby-gfx906/pull/122)).
- `G9_WARM=10000`, or `2500` without MTP: a layer split keeps both cards' memory busy while they wait. It adds power and heat ([#123](https://github.com/G0ldd1/ruby-gfx906/pull/123)).

### Muse Glimmer on two cards, off by default

For `G9_TSPLIT`. [Settings](docs/muse-glimmer.md)

- `G9_GL_TS_LM=1` splits the output head over both cards, for less memory on the first and faster replies. The replies stay the same. By brabsmit ([#128](https://github.com/G0ldd1/ruby-gfx906/pull/128)).
- `G9_DFL_TS=1` with it splits the DFlash-2 drafter too, with the same replies. By brabsmit ([#129](https://github.com/G0ldd1/ruby-gfx906/pull/129)).
- `G9_GL_PF_TS16=1` sends half as much between the cards while a prompt is read, and `G9_GL_TS_OVERLAP=13` with it sends both ways at once. In urani-dev's test, prompts were read 17 % faster with the first and 25 % with both. Replies can be worded differently. By urani-dev ([#131](https://github.com/G0ldd1/ruby-gfx906/pull/131)).
- `G9_GL_W4_DISP=1` launches the decode kernel the way it was before 2.2. In short runs on randomdreft's two-card build, code was written at 139.8 tok/s instead of 128.6 and prose at 63.3 instead of 59.9. Replies can differ in the last bits. By randomdreft ([#153](https://github.com/G0ldd1/ruby-gfx906/pull/153)).

### Memory planner

Found by brabsmit on 16 GB cards.

- `ruby configure --layout row` and `--layout tensor`, and the server's own check, counted chat checkpoints on the cards. On a split they are in system memory.
- A row split's estimate counts every matrix that is halved. It was up to about 1 GiB too high a card.
- `ruby configure` plans Muse Glimmer with a q8_0 cache, several chats, images and a tensor split.
- A Qwen4 n-gram table kept in another folder (`G9_PLE`) no longer makes the planner refuse the model.

### Building

- A repeated `docker build` reuses compiled code through ccache. By akashskypatel ([#127](https://github.com/G0ldd1/ruby-gfx906/pull/127)).

### Release checks

- NemoChonk and Nemotron Cascade-3 have their own part of the release tests: the server, tool calls and accuracy.
- `tests/card/tool_prefix.py --grid` checks that a Qwen3.5 chat kept between turns gives the same reply as one read again.

## 2.2.4

[Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.4) · [All the docs](docs/README.md)

### Two new models

Text, one chat, on one 32 GB card. Both keep the chat between turns, call tools and follow JSON schemas. Thanks to akashskypatel for the engines.

- [NemoChonk Nano 95B-A7B](models/nemochonk/README.md), with its MTP head ([#112](https://github.com/G0ldd1/ruby-gfx906/pull/112)).
- [Nemotron-Labs-Cascade-3 30B-A3B](models/nemotron-cascade3/README.md) ([#111](https://github.com/G0ldd1/ruby-gfx906/pull/111)).
- `ruby plan`, `ruby inspect` and `g9-info --fit` know both.

### Faster Qwen4

Faster kernels, and less work before a prompt is read. The replies stay the same. Thanks to Bram Mittendorff ([@pescheck-bram](https://github.com/pescheck-bram)) for [#119](https://github.com/G0ldd1/ruby-gfx906/pull/119).

- Prompts are read 18 to 20 % faster than in 2.2.3 (UD-Q4_K_XL on one MI50, 2,048 and 8,192 tokens, and 2,048 more at 32,768). Replies in long chats are a little faster.
- A follow-up in a long chat starts sooner: only the new part is turned into tokens (`G9_TOK_CACHE`), the place where the system prompt ends is remembered (`G9_SYS_CACHE`), and the chat template runs twice a request instead of three times.
- An edited last reply no longer copies the whole old chat to RAM first (`G9_ARCH_TAIL`).
- Each part has [its own switch](docs/env.md).

### Web console and `ruby serve`

- **A dashboard in the browser**, off by default: `ruby serve --console-port 8090`. Models, requests, speeds, cards, a playground, planning and checks. Changes need a separate admin key. [Guide](docs/console.md)
- **Switching models** at one address, with the old one restored if the new one fails, a request queue, and recovery after a crash. [Settings](docs/router.md)
- Unloading several models pauses requests once, and waits until the memory is really back.
- The queue limit no longer counts the time a model takes to load. Load and unload need a model name.
- With the console or an admin key on, the older load and unload addresses need the admin key too.
- Large requests are dropped from the router's memory while the reply runs.
- A model with a tensor or row split is no longer given the layer split as well, which kept it from starting.

### Server

- `docker stop` and Ctrl-C let running replies finish for `G9_STOP_WAIT` seconds (8), then end the rest with an error.
- `/health` answers 503 when a running request makes no progress for `G9_HEALTH_STALL` seconds (300), and while the server stops.
- More than `G9_QUEUE_MAX` (256) waiting requests are refused with `Retry-After`.
- `n` above 1 and `logit_bias` give an error instead of being ignored.
- A `strict` JSON schema that can't be enforced gives an error before the reply starts. A `minLength` or `minItems` over 2000 is enforced.
- `/infill`, `/fim/completions` and `/v1/fim/completions` for editors. [Guide](docs/fim.md)
- The loader checks a GGUF byte by byte before it uses it, and refuses a card the kernels weren't built for. Thanks to akashskypatel for [#113](https://github.com/G0ldd1/ruby-gfx906/pull/113) and [#114](https://github.com/G0ldd1/ruby-gfx906/pull/114).
- Errors carry a request ID. A reply that isn't streamed is no longer copied at every token.
- `G9_TOOL_CHECKPOINT=1` covers ordinary chats on Qwen3.5 and Qwen3.8 too, not only requests with tools. Off by default.

### Fixed

From a check of the whole code. Most of these bugs are in 2.2.3 too.

- A reply that isn't streamed ends when its client leaves, on every model. It used to run to its end.
- A reply cut off inside a tool call no longer repeats its thinking in the answer, when it isn't streamed.
- `tool_choice: "required"` without a tool that can be called gives an error instead of an endless or empty reply.
- Tool calls that a grammar forces keep to it when every likely token is refused. With a `seed`, such a reply can differ from 2.2.3's. `G9_GRAMMAR_FULL=0` goes back.
- A JSON answer that contains `</parameter>` keeps its schema.
- The last prompt that fits still gets a token. Longer ones are refused.
- Stop texts that overlap end a Flint or Glimmer reply at the first one.
- `--chat-template` with a name Ruby doesn't know is refused at start. Glimmer uses `--chat-template-kwargs`.
- An engine plug-in that dies no longer takes the server with it.
- Memory checks before loading count an adapter, each card of a tensor split, checkpoints kept in VRAM (`G9_GL_CKPT_VRAM`) and a host KV cache that a short context doesn't use.
- Embeddings beside a chat model: a text that doesn't fit gets an error. It could take the chat model's memory, and the next long chat ended the server.
- Split models: a missing part no longer shifts the parts after it, a moved n-gram table opens (`G9_PLE`), and the tokenizer needs only the first file.
- An adapter that changes only one of a layer's two gate matrices works.
- `--cards` with `G9_RSPLIT` is refused at start. Inkling with `--kv tq4` reports the 8-bit cache it uses. `--dflash` without drafting isn't loaded.
- `G9_R23_KARG=1` works on systems that refused it with "invalid argument", and `g9-gen --pp` counts its prompt in the context. Thanks to pescheck-bram for both reports ([#118](https://github.com/G0ldd1/ruby-gfx906/issues/118)).
- `g9-gen` fills the context to its end with drafting on, and checks images against it first.
- `ruby pull` and `ruby add` at the same time no longer lose each other's models, and names that differ only in capitals stay apart.
- `ruby configure` and `ruby plan` refuse a context outside 4,096 to 4,194,304, and count a full card as full.
- Prefill kernels are kept apart by weight format when their code is loaded ahead.
- `g9-gen`, `g9-kld` and the other tools end with a message on a file they can't run. They used to crash.
- The image reports its real version and commit.
- Loading pins 64 MiB of RAM instead of a buffer as large as the largest matrix (`G9_LOAD_STAGE_MB`).

### Ruby-Harness

- Each project has its own chats and its own search index.
- A reply you stop isn't saved, and its tool calls don't run. Nor do those of a reply that was cut off at its length limit.
- An empty spreadsheet cell keeps its column.
- The search index is built again when the embedding model changes or the file is damaged.

### Release checks

- A check that crashed, stopped early or skipped a case can't pass any more. The tool test compares exactly the cases of its reference.
- New from [#113](https://github.com/G0ldd1/ruby-gfx906/pull/113) by akashskypatel: made-up model files that have to be refused, a check of every layer kind, pinned accuracy records and a model test runner.
- `tests/solo_server.py` tests the two new models through the server.

### The `ruby` commands

New: `update`, `library`, `compare`, `plan` and `--version`. `ruby top --all` watches every model, and `ruby doctor --support` writes a report without private data. [Guide](docs/utilities.md)

### Docker image

About 2 GB instead of 9.8 GB: Ubuntu, Ruby and the part of ROCm it loads, without compilers. It has a health check.

### Muse Glimmer

- Tool calls and JSON schemas are enforced, including `tool_choice` and `strict`, and a client can set how long the model thinks. Thanks to brabsmit for [#120](https://github.com/G0ldd1/ruby-gfx906/pull/120).
- 8-bit KV cache, `--kv q8_0` and `--kv f16-q8_0`. Thanks to akashskypatel for [#108](https://github.com/G0ldd1/ruby-gfx906/pull/108).
- DFlash-2 drafts only as far as the reply has room, with a compact body and head. Thanks to akashskypatel for [#110](https://github.com/G0ldd1/ruby-gfx906/pull/110).
- Off by default: attention kernels for long contexts (`G9_GL_ATTN_V2=1`, brabsmit and randomdreft, [#121](https://github.com/G0ldd1/ruby-gfx906/pull/121)), a prompt start copied from another chat (`G9_GL_PREFIX_SHARE`, randomdreft, [#107](https://github.com/G0ldd1/ruby-gfx906/pull/107)), one image on two cards (`G9_VISION_DUAL=1`, brabsmit, [#106](https://github.com/G0ldd1/ruby-gfx906/pull/106)), and recorded GPU steps (`G9_GL_GRAPH=1`, akashskypatel, [#109](https://github.com/G0ldd1/ruby-gfx906/pull/109)). Also from #109: `G9_GL_IQ2_ROW` and `G9_GL_IQ3_LM_V4`, two memory layouts for the IQ2 and IQ3 files.

### Also

- `ruby configure` presets: chat, coding, agents, long and throughput.
- Prompts with Q2_0 weights have a kernel, and reads of a few tokens can use fused ones (`G9_GEMM_SKINNY=1`, off by default). Thanks to akashskypatel for [#114](https://github.com/G0ldd1/ruby-gfx906/pull/114).
- `g9-ggufscan` checks a GGUF without a card, and `g9-device` says whether a card is supported.
- `G9_R23_KARG=1` and `G9_R23_CODE=1`, off by default: launch arguments in VRAM and kernel code loaded ahead. Thanks to aberthondeleo for [#65](https://github.com/G0ldd1/ruby-gfx906/pull/65).
- `mv.hip` is split into 53 parts that compile side by side. Thanks to brabsmit for [#105](https://github.com/G0ldd1/ruby-gfx906/pull/105).
- Chat templates: a sign after `else` is read correctly. Thanks to akashskypatel for [#112](https://github.com/G0ldd1/ruby-gfx906/pull/112).

## 2.2.3

[Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.3) · [All the docs](docs/README.md)

### Apps and APIs

- **OpenAI Responses API.** `POST /v1/responses` for Codex and the OpenAI SDKs, streamed or not, with function, custom and namespace tools, reasoning items and `text.format`. `/v1/responses/input_tokens` counts a request's tokens. Thanks to randomdreft for [#81](https://github.com/G0ldd1/ruby-gfx906/pull/81). [Fields and limits](docs/api.md#openai-responses-v1responses)
- **Gemini API.** `generateContent`, `streamGenerateContent`, `countTokens` and the model list, with tools and thinking. [Guide](docs/gemini.md)
- **Autocomplete in an editor.** `/v1/completions` with `suffix`, and Ollama's `/api/generate` with `suffix`. [Guide](docs/fim.md)
- **Tools and JSON together.** With `tools` and a JSON schema in one request, as `codex exec --output-schema` sends, the reply is either tool calls or the JSON answer.
- **Several tool calls.** `parallel_tool_calls` turns them on or off, and results that come back in another order are put in call order.
- **`seed` on `/v1/messages`.** Thanks to urani-dev for [#87](https://github.com/G0ldd1/ruby-gfx906/pull/87).
- **Your own chat template.** `--chat-template`, `--chat-template-file` and `--chat-template-kwargs`. Thanks to glock2how for [#95](https://github.com/G0ldd1/ruby-gfx906/pull/95). [Guide](docs/chat-templates.md)
- **`timings.draft`** in each reply says how it was drafted.

Off until you turn them on:

- [Strict tool arguments](docs/strict-tools.md) with `G9_STRICT_TOOLS=1`, and [all calls or none](docs/tool-batches.md) with `G9_TOOL_BATCH=1`.
- For the Responses API: [history](docs/responses-state.md) with `G9_RESPONSES_STATE=1`, [WebSocket](docs/responses-websocket.md) with `G9_RESPONSES_WS=1` and [compaction](docs/responses-compaction.md) with `G9_RESPONSES_COMPACT=1`.
- [A prompt cache for each person](docs/prompt-cache.md) on a shared server, with an `X-Ruby-Session` header.
- [Server status](docs/native-runtime.md) and the [model list](docs/model-management-api.md) as JSON under `/ruby/v1/`. They need an API key.

### The `ruby` commands

Nine new ones: `catalog`, `inspect`, `configure`, `doctor`, `client`, `bench`, `top`, `transcript` and `profile`. They need only Python and use no GPU. [Guide](docs/utilities.md)

`ruby serve` counts every slot's KV cache when it works out how much memory a model needs, and shows each model's context size.

### LoRA adapters

For Qwen4-35B-A3B and Qwen3.8-27B, off until you name one. `--adapter` takes one GGUF and also works on two cards. `--lora` takes up to eight PEFT or GGUF adapters on one card. Thanks to glock2how for [#96](https://github.com/G0ldd1/ruby-gfx906/pull/96). [Guide](docs/adapters.md)

### Qwen4 and Qwen3.8-27B

On by default:

| Setting | What it does | From |
|---|---|---|
| `G9_R27_HC` | Mixer rewritten for 1 to 3 columns | aberthondeleo, [#66](https://github.com/G0ldd1/ruby-gfx906/pull/66) |
| `G9_R25_ASM` | Q6_K expert down projection in assembly | aberthondeleo, [#69](https://github.com/G0ldd1/ruby-gfx906/pull/69) |
| `G9_Q6_EXACT` | The all-Q6_K experts fused, with the same output | aberthondeleo, [#76](https://github.com/G0ldd1/ruby-gfx906/pull/76) |
| `G9_FAST` | The faster Qwen4 kernels cover five more files: UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS and UD-IQ2_M | |
| `G9_FAST_SPLIT` | Most of those kernels on a layer split too | |
| `G9_PIPE_MTP` | Layer split: MTP while several chats write | |
| `G9_PNXT_A` | Layer split, one chat: the first card starts on the next drafts early. Same replies | urani-dev, [#86](https://github.com/G0ldd1/ruby-gfx906/discussions/86) |
| `G9_PEN_MTP`, `G9_PEN_DRAFT` | MTP stays on for requests with penalties. Same replies | aberthondeleo, [#64](https://github.com/G0ldd1/ruby-gfx906/pull/64) |
| `G9_RS_TAG` | Row split: a faster exchange between the cards | |
| `G9_MMQK_SHARE`, `G9_GDN_SOPT`, `G9_MOE_DEV` | Prompt reading: each expert weight decoded once for more rows, a shorter recurrent scan, expert rows grouped on the card | |
| `G9_MV_KQ` | Qwen3.8-27B: own readers for Q4_K and Q5_K matrices | |
| `G9_LOOKUP_TRAIL` | Prompt lookup keeps copying after a changed line. The idea is from the [gfx900 fork](https://github.com/vega-bench/ruby-gfx900) | brabsmit |
| `G9_DRAFT_SPECIAL` | MTP can draft special tokens such as `<tool_call>` when its vocabulary is cut. Same replies | |
| `G9_MTP_FILL` | MTP skips work for tokens nobody drafts from. `0` runs the whole layer | |
| `ROC_ACTIVE_WAIT_TIMEOUT` | Ruby waits for the card by polling for up to 2 ms. This keeps one CPU core busy while it writes. `0`: as in 2.2.2 | |

Off by default, with the reason:

- **`--kv tq4`** is a 4-bit KV cache, about a quarter the size of f16. It changes replies, so use it when you need a longer context. Thanks to glock2how for [#94](https://github.com/G0ldd1/ruby-gfx906/pull/94), which also adds [Q8 attention kernels, checked on `q8_0` and experimental on `tq4`, a combined expert kernel for UD-IQ4_XS, HIP graphs, an index for prompt lookup and n-gram loading past the page cache](docs/env.md#added-in-223-off-by-default).
- **`G9_TOOL_CHECKPOINT=1`** lets Qwen3.5 and Qwen3.8 read only what is new after a tool call. The next reply can differ slightly, so it stays off.
- **`G9_DRAFT_SHORTLIST=1`**, **`G9_QSA_TK=1`** and **`G9_PLE_PIPE=1`** are experiments that showed no steady gain. [Settings](docs/env.md)

### Muse Glimmer

- Going back to an earlier point in a chat no longer reads it all again, and `--chat-resume` works. Thanks to brabsmit for [#90](https://github.com/G0ldd1/ruby-gfx906/pull/90).
- Images are read on the GPU when it has the room, else on the CPU (`G9_VISION_GPU=0`: always the CPU). Thanks to brabsmit for [#91](https://github.com/G0ldd1/ruby-gfx906/pull/91) and [#106](https://github.com/G0ldd1/ruby-gfx906/pull/106).
- Better drafts from the prompt when it edits a file with line numbers ([#99](https://github.com/G0ldd1/ruby-gfx906/pull/99)), and a tool call that is cut off is no longer closed as if it were complete ([#98](https://github.com/G0ldd1/ruby-gfx906/pull/98)). Thanks to brabsmit.
- `g9-kld` measures its accuracy. Thanks to brabsmit for [#89](https://github.com/G0ldd1/ruby-gfx906/pull/89).
- A faster decode kernel, `G9_GL_W4_DOT4` ([#100](https://github.com/G0ldd1/ruby-gfx906/pull/100)), and draft lengths that adapt, `G9_GL_DRAFT_ADAPT` ([#101](https://github.com/G0ldd1/ruby-gfx906/pull/101)). Thanks to randomdreft.
- Several chats at once with `--slots` ([#102](https://github.com/G0ldd1/ruby-gfx906/pull/102)), and prompts read as a pipeline on two cards with `G9_GL_PF_PIPE`, off by default because it takes about 4.8 GB more on each card ([#103](https://github.com/G0ldd1/ruby-gfx906/pull/103)). Thanks to randomdreft.
- `G9_GL_BATCH_Q8_ATTN=1` lets several chats share a pass on files such as Q4_K_M. Off by default.

### Inkling 2 Mini

`G9_MMQ_K` reads K-quant and IQ3 prompts faster. On by default. Thanks to brabsmit for [#92](https://github.com/G0ldd1/ruby-gfx906/pull/92).

### Fixes

- **A stuck GPU wait ends with an error.** The waits between the blocks of a launch have a limit of 30 seconds (`G9_WAIT_LIMIT`). The message names the kernel.
- **Two cards.** A timeout names the card and what it was waiting for, and an error clears both cards. Thanks to iskyun for reporting [#57](https://github.com/G0ldd1/ruby-gfx906/issues/57).
- **Qwen3.8-27B on a tensor split** stops reading a prompt when the client leaves.
- **Muse Glimmer** checks an image's size before it decodes it, and one image no longer holds up the others. It also no longer keeps drafted text past the end of a reply. Both found by brabsmit.
- **Chat template settings** sent as `null` count as not given, and a request can turn thinking off when the server has its own effort set.
- **A long prompt** is no longer held up without end by shorter ones.
- **Shorter pauses** when eight Qwen4 chats run at once.

### For developers

- [A plug-in point for engines](docs/engine-slot.md) written for one model file and one card. This release has none.
- An engine can keep [its own generation loop](docs/engine-slot.md#an-engine-with-its-own-generation-loop), with drafting and rollback (`G9_ENGINE_LOOP=1`, off by default). Tested on the CPU only.
- [A test server](tests/testbed) runs the whole HTTP API without a GPU.

## 2.2.2

[Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.2) · [Before and after, with settings](bench/2.2.2.md)

### Faster Qwen4 by default

Qwen4-35B-A3B UD-Q4_K_XL and UD-Q5_K_XL on one card now use these decode kernels without any setting. Ruby recognises the two files by their contents. Other files, other models and anything on two cards run as before. `G9_FAST=0` goes back to the 2.2.1 defaults, and a single setting you give yourself wins. [What it needs](docs/env.md#faster-qwen4-kernels) · [Tests](bench/2.2.2.md#faster-qwen4-by-default)

Thanks to aberthondeleo for all of them.

| Setting | What it does | From |
|---|---|---|
| `G9_R11_PACK`, `G9_R3_MOE`, `G9_R9_VER` | Expert weights packed for faster reading, with faster paths for layers that aren't packed | [#53](https://github.com/G0ldd1/ruby-gfx906/pull/53) |
| `G9_R8_FUSE` | Small attention steps combined into fewer launches | [#53](https://github.com/G0ldd1/ruby-gfx906/pull/53) |
| `G9_R12_DOWN` | Stages the packed expert down projection for 2–5 columns | [#58](https://github.com/G0ldd1/ruby-gfx906/pull/58) |
| `G9_R17_COMMIT`, `G9_R17_KV`, `G9_R17_ATTN` | Fewer launches while MTP checks its drafts | [#67](https://github.com/G0ldd1/ruby-gfx906/pull/67) |
| `G9_R19_CAP`, `G9_R19_IC`, `G9_R19_HEAD` | Fewer resident groups, smaller code, and an output head that loads earlier | [#68](https://github.com/G0ldd1/ruby-gfx906/pull/68) |
| `G9_R22_SEG` | Q8_0 projections request the next weights early | [#70](https://github.com/G0ldd1/ruby-gfx906/pull/70) |
| `G9_R13_ATTN`, `G9_R13_GDN`, `G9_R20_ATTN`, `G9_R20_GDN` | Shorter attention and recurrent verify kernels | [#71](https://github.com/G0ldd1/ruby-gfx906/pull/71) |
| `G9_R23_QGRID`, `G9_R23_TAIL4` | Q, K, V and the index key in one launch, and shorter prompt padding | [#72](https://github.com/G0ldd1/ruby-gfx906/pull/72) |

Four parts stay off. `G9_R5_ROUTER` and `G9_R6_HC` were both on when a long Q5 rewrite stalled on 21 December, and I haven't found the cause. The mixer path from #67 is disabled because its workgroups can wait on each other without a limit. `G9_Q6_FUSE` is disabled because it changed replies.

### New model: Muse Glimmer 1.5 30B

Thanks to Bryan Smith (brabsmit). [Setup and limits](docs/muse-glimmer.md).

- Text engine with its own Q4_K kernel, on one card or a tensor split over two with `G9_TSPLIT` ([#60](https://github.com/G0ldd1/ruby-gfx906/pull/60)).
- DFlash-2 drafter with `--dflash-file`, up to 15 drafts a cycle (`--dflash-n-max`), and prompt lookup ([#61](https://github.com/G0ldd1/ruby-gfx906/pull/61)).
- Chat, reasoning levels and tool calls in `g9-server` ([#62](https://github.com/G0ldd1/ruby-gfx906/pull/62)).
- Still images with `--mmproj`, encoded on the CPU ([#63](https://github.com/G0ldd1/ruby-gfx906/pull/63)).
- `g9-info` and the `ruby serve` planner know its memory needs. Added a [server test](tests/glimmer_server.py) for chat, tool calls, queued requests and images.

### Fixes

- **Qwen4 chat resume after images.** A slot that has read an image can save and restore text chats again. Before, it stopped until the server restarted. Ruby rebuilds the pool positions of the restored text. Prompts with images still aren't kept. Thanks to randomdreft for [#82](https://github.com/G0ldd1/ruby-gfx906/pull/82). [Test](tests/resume_image.py).
- **Qwen4 row split, memory check.** Ruby checks both cards and counts only the KV rows and recurrent state each one holds. Six slots on two 32 GB cards were refused and now load (262,144 context, Q8 KV, MTP 2: 41.0 GB estimated per card before, 30.9 GB now). Thanks to iskyun for [#79](https://github.com/G0ldd1/ruby-gfx906/issues/79). [Test](tests/fit_row_cpu.py).
- **Qwen4 row split, disconnects.** The `forward_n` prompt path checks for a client that has left, frees the slot and keeps the processed prefix for a retry. Thanks to iskyun for [#57](https://github.com/G0ldd1/ruby-gfx906/issues/57). [Test](tests/row_abort.py).
- **Qwen3.5 4B and 9B, images.** With a vision projector and one slot, a long system prompt followed by a short first text message is saved, so adding an image next can reuse it. It applies with thinking set off and without tools. [Test](tests/image_prefix.py).
- **ROCm 10.4 (ROCr 1.22).** Ruby asks for driver-backed host memory in the way the newer runtime expects. Without this, HIP reported out of memory at startup. ROCr 1.18 and values you set yourself are left alone. I haven't run it on 10.4 myself. Thanks to aberthondeleo for [#74](https://github.com/G0ldd1/ruby-gfx906/pull/74).
- **`G9_RS_HC` and `G9_RS_HC_FN`** are ignored outside a row split.

### Server and tools

- **[Clef-2](models/clef-2/README.md).** Up to 128 fields and 256 options in total (64 and 128 before), `--host` for the listen address (loopback by default), and a log line for each rejected record without its contents. Thanks to tolylee for [#85](https://github.com/G0ldd1/ruby-gfx906/pull/85).
- **`ruby serve`.** The router checks the API key and the request's framing before it reads a body. Bodies over 100 MiB get HTTP 413 and malformed framing gets HTTP 400.
- **Ruby-Harness.** The approval prompt for `run_command` shows the complete final arguments, with terminal control characters escaped. It used to cut them at 300 characters.

### Optional settings, off by default

- **Qwen4.** `G9_Q6_STATIC_PAIR` is a [fixed-layout HIP launch](docs/env.md#q6_k-gate-and-up-projections) for Q6_K gate and up. I wrote it separately after aberthondeleo's idea in [#65](https://github.com/G0ldd1/ruby-gfx906/pull/65).
- **Inkling 2 Mini.** `G9_INK_GROUP_MASK` lets two to eight active writers that pick the same expert [share its weight reads](models/inkling-2-mini/README.md#optional-expert-reuse), and `G9_INK_GROUP` sets the group size. Thanks to Abe Indoria (AIndoria) for [#77](https://github.com/G0ldd1/ruby-gfx906/pull/77).
- **Qwen3.5 and Qwen3.8.** `G9_TOOL_CHECKPOINT` saves an extra checkpoint for tool requests with thinking off. It can change replies on 4B.

### Known issues

- With thinking off, Qwen4-35B-A3B UD-Q5_K_XL can write a few sentences before the JSON when asked in plain text to reply with only JSON. 2.2.1 gives the same reply. Use [structured output](docs/api.md#structured-output) if you need only JSON.
- A Q4 run also stopped while loading the model on 21 December, with R5 and R6 off. I haven't found the cause. [What to do if the server stops answering](docs/troubleshooting.md#qwen4-stops-answering)
- The rest are in [#24](https://github.com/G0ldd1/ruby-gfx906/issues/24).

### Builds, diagnostics and docs

- `RUBY_HIP_ARCH` picks the HIP target, gfx906 by default. Thanks to aberthondeleo for [#73](https://github.com/G0ldd1/ruby-gfx906/pull/73).
- `G9_LOGIT_HASH=1` with `g9-gen --check-n` prints one hash of all decode logits, to compare two runs. Thanks to aberthondeleo for [#75](https://github.com/G0ldd1/ruby-gfx906/pull/75).
- The defaults of `G9_RS_PF`, `G9_RS_OUT` and `G9_RS_FFN3` are documented correctly (all off). Thanks to urani-dev for [#78](https://github.com/G0ldd1/ruby-gfx906/pull/78).
- New CPU tests cover the HIP target, ROCr startup and Inkling grouping settings. The model-switching test no longer picks ports that other programs can take.

## 2.2.1

- **Media security.** Ruby restricts FFmpeg and FFprobe input for uploads and files under `--video-dir`. Thanks to [Ranga-Prasath-22](https://github.com/ggml-org/llama.cpp/pull/35296) for the upstream buffer policy. Read the [security notice](docs/security-2.2.1.md). Video sent as a still image now returns HTTP 400 without leaving pipes or child processes behind.
- **Image caching.** Adding or removing an image preserves the shared text prefix. Thanks to Nequrim for [#54](https://github.com/G0ldd1/ruby-gfx906/issues/54) and AIndoria for [#56](https://github.com/G0ldd1/ruby-gfx906/pull/56).
- **Structured output.** Tool calls and `response_format` preserve exponent notation and long integers. Ruby bounds schema pattern compilation and rejects excessively nested Clef records.
- **Qwen4.** Thanks to aberthondeleo for [#53](https://github.com/G0ldd1/ruby-gfx906/pull/53). Added the [six-task benchmark](bench/bench6.py), optional reply space with `G9_CTX_ROOM` and [opt-in kernels](docs/env.md#faster-qwen4-kernels). Q6 fusion remains disabled. Avoid combining R5 and R6 on Q5.
- **Inkling.** AIndoria improved the residual mixer and attention bias reads and added cross-build logit checks in [#55](https://github.com/G0ldd1/ruby-gfx906/pull/55). All 102,429,696 values matched at eight slots across F16 and Q8 KV.
- **Two GPUs.** Corrected DFlash2 row-split documentation and added a [disconnect test](tests/row_abort.py) for iskyun’s [#57](https://github.com/G0ldd1/ruby-gfx906/issues/57). The reported hang with built-in MTP remains open.

## 2.2.0

**Inkling 2 Mini.** [@AIndoria](https://github.com/AIndoria) shared work across active chat slots in the router, expert projections and top-k selection ([#40](https://github.com/G0ldd1/ruby-gfx906/pull/40)). Greedy replies matched solo runs at 2, 3, 4 and 8 slots over 64 tokens per slot.

**Experimental models**

- **[Flint 40B](models/flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](models/clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

Ruby packs inputs for dense verification, writes small top-k results directly and combines the last row operations on Qwen4. Overall decode speeds stayed close to 2.1.3.

**Tool calls.** Ruby tokenizes the rendered history together to avoid splitting a tool name differently
when a client sends it back ([#48](https://github.com/G0ldd1/ruby-gfx906/issues/48), reported by @urani-dev).
The parser accepts spaces before a closing tool tag, by @aberthondeleo
([#43](https://github.com/G0ldd1/ruby-gfx906/pull/43)). Requests without `parallel_tool_calls` follow the
template. The Qwen tool grammar checks required and duplicate arguments for tools with up to eight arguments.

**Thinking.** @aberthondeleo added an optional thinking limit
([#44](https://github.com/G0ldd1/ruby-gfx906/pull/44)). Ruby also reads Anthropic's `thinking.budget_tokens`
when the limit is active. Qwen3.5 4B reserves room for structured JSON by default when thinking is on.
[Settings](docs/clients.md#thinking-budgets)

**Running several chats.** Qwen4 row split lets other slots run between prompt chunks. Qwen3.8-27B
uses depth 3 with `--mtp auto` and its built-in head. [Qwen3.5 9B and 4B](models/qwen3.5/README.md)
passed eight-slot tests at 8,192 tokens per slot with a 16 GiB software limit. Both passed image and video checks.

[2.2.0 measurements and limits](bench/2.2.0.md) · [Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.0)

## 2.1.3

Faster Qwen4 prompt reading and row split, better handling of long requests and retries, pinned uploads
and shared verification rows by @AIndoria, and live prefill gauges by @glock2how.
[Full 2.1.3 notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.1.3)

## 2.1.2

Bug fixes, most of them from the community. The GPU code is the same as in 2.1.1, and so are the replies.

**A stopped reply frees the card at once**, by glock2how ([#31](https://github.com/G0ldd1/ruby-gfx906/pull/31)). When a client
left while its long prompt was being read, Ruby read the prompt to the end for nobody. It now stops within a second, on
the OpenAI, Ollama and Anthropic endpoints, and a request that was still waiting is dropped. The chat keeps what it had from before.
One MI50, Qwen4-35B-A3B, prompts of up to 49K tokens left 0.35 to 1.5 s in: the card is free again after
0.6 to 0.7 s. Before, it took 26 to 35 s.

**Long chats stay in memory** ([#35](https://github.com/G0ldd1/ruby-gfx906/issues/35), reported by aCarr0t). With the checkpoint
memory full, Ruby threw away the newest checkpoint instead of the oldest, so a chat could be read again in full on every turn.

**A prompt read that fails no longer spoils the next reply** in the same slot.

**Host KV without the long pauses.** The part of a host KV cache that did not fit the driver's pool of pinned memory could be moved by
Linux, and the driver stopped the GPU each time. The server now pins that part itself. In Docker this needs `--ulimit memlock=-1`;
the log says so when it is missing. One MI50, two slots of 256K, 13.3 GB outside the pool,
while another program kept filling and fragmenting the memory, two runs each of about 170 s: the GPU stood still for 74 s
of each run before, and for 0.1 s or less now. `G9_KV_HOST_PIN=0`: off.

**The n-gram table can stay in RAM** (`G9_PLE_LOCK=1`, opt-in, Qwen4, 11.5 GB): no prompt waits for the disk again after other
programs have filled the memory. Also needs `--ulimit memlock=-1`.

**Edits and copies of numbered files** (Qwen4 and Qwen3.8-27B with MTP, same replies), by Bryan Smith
([#32](https://github.com/G0ldd1/ruby-gfx906/pull/32), reviewed by Tan-Kayon; [#33](https://github.com/G0ldd1/ruby-gfx906/pull/33)): coding agents show files
with line numbers, which the edit does not repeat. Ruby now finds the copied lines anyway and drafts from them, and long copies are
checked without the MTP head. One MI50, Qwen4-35B-A3B UD-Q4_K_XL, against 2.1.1 with the other fixes, alternated runs from a cool
card: edits of numbered files 5 to 13 % faster, other edits 4 %; chat, code and Chinese 1 to 2.5 % slower (the check without the head
makes copying look faster than it is, so it is picked a little too often; a fix is next). `G9_LOOKUP_STRIP=0`, `G9_LOOKUP_RUN=0`: off.

**Claude Code and dashboards**, by Bryan Smith ([#34](https://github.com/G0ldd1/ruby-gfx906/pull/34)): `/v1/messages` takes `system` and
`developer` messages, tool references in tool results and `output_config.effort`, and skips Anthropic's server-side tools, which do
not exist here (the log names them). `GET /slots` shows what each slot is doing, in llama-server's format, and counts up while a
prompt is read.

## 2.1.1

**One chat on two cards** (`G9_RSPLIT=0,1`, opt-in, Qwen4-35B-A3B): both cards work on every token, and one chat is now
faster on two cards than on one. Each matrix is cut by its output rows and the halves are exchanged whole, so the replies
are the one-card replies, byte for byte. Against one card: an 8K prompt read 22 % faster, edits written 23 %
faster and chat 11 %. See [docs/multi-gpu.md](docs/multi-gpu.md).

**The whole model on each card** (`--cards 0,1` / `G9_CARDS=0,1`, opt-in): requests run on separate cards behind one
server, so they do not slow each other down.

**One chat on one card, faster** (Qwen4 with MTP, same replies):
- `--mtp auto` drafts up to 4 tokens with the 12-07 head. The model checks them with fewer passes over the weights: the
  hyper-connection mixer and attention take one launch each, 5 and 6 columns of a matrix one launch, experts shared by
  several tokens are read once, and the GDN head is spread over more blocks (`G9_HC_FN`, `G9_ATTN_COLS`, `G9_MV_NC6`, `G9_GDN_COLS`).
- File edits and rewrites: when the reply repeats an earlier stretch of the chat, the next tokens there are the drafts (up to 7),
  wherever that measures faster than the MTP head's own drafts. `G9_LOOKUP=0`: off.
- **A DFlash2 drafter** (`--dflash FILE`, opt-in) works beside the MTP head. It was no faster overall than the MTP head in
  our tests, so it stays off unless you ask for it.

**Qwen3.8-27B, edits and rewrites faster** (with MTP, same replies): when the reply repeats an earlier stretch of the chat, the next
tokens there are the drafts, 3, 4 or 7 of them, by how often such copies broke off in this reply; and 5 to 8 tokens are checked in
fewer passes over the weights. One MI50, `--mtp 3`, against 2.1.0, alternated runs:
- UD-IQ3_XXS: edits 73.0 -> 83.1 tok/s, rewrites 73.4 -> 81.3, tool calls 74.3 -> 75.8.
- Q4_K_M: edits 60.9 -> 66.9, rewrites 61.0 -> 64.6, tool calls 61.7 -> 62.8, code 54.2 -> 54.9, chat unchanged (44.7 and 44.9).
- `G9_LOOKUP=0`, `G9_MV_WIDE=0` and `G9_MV_Q4KN=0` turn the parts off.

**First prompts, up to 6x faster** (Qwen4): when the n-gram table (11.5 GB on disk) is not in RAM, after a restart or on a
machine with little free memory, its rows were read one page fault at a time. Ruby now asks for a whole prompt's rows ahead.
One MI50, UD-Q4_K_XL, table out of RAM: an 8K-token prompt 33.8 -> 5.6 s, 28K tokens 55.0 -> 20.6 s, the same replies; about
as fast as with the table in RAM. `G9_PLE_AHEAD=0`: off.

**Prompts past 2K tokens, faster** (Qwen4, f16 KV, same replies): new attention kernels for reading. One MI50, against the
old ones on a development build, alternated runs: a 31K prompt 9 % faster, and the turns of 3 subagents at 45K context 14 to
15 % shorter than without them. `G9_QSA_RD=0`: off. Choosing which blocks to attend to is faster too: a 77K prompt with
host KV about 2 % faster (`G9_QSA_SC=0`: off).

**Long pauses: fixed for memory that fits the pinned pool.** When Linux moved pages of Ruby's host buffers, for example while
another program read large files, the GPU driver stopped all work until they were mapped again, at times for seconds. The
buffers are now pinned (`HSA_USERPTR_FOR_PAGED_MEM=1`: the old way). Steps over 0.25 s are logged with what they waited for
(`G9_SLOW_MS`).
- **Known limit:** all cards and programs share one pool of pinned memory, about half of the RAM. The part of a host KV
  cache that does not fit stays movable, and replies can still stop for seconds (the longest in our tests: 16.5 s). The log
  says when this applies; a smaller context or fewer slots avoids it.

**`--edit-checkpoint` on Inkling with several slots:** it had no effect there. An edited or replaced last message now reuses the
prompt up to the checkpoint in each slot, by [@AIndoria](https://github.com/AIndoria)
([#30](https://github.com/G0ldd1/ruby-gfx906/pull/30)).

**Fixed:** with 6 to 8 slots on short chats, batched attention wrote past its scratch buffer.

**Slots, building on 2.1.0's:** a reply goes on while another slot reads its prompt, with MTP. Before, every other slot waited
for the whole prompt and MTP stayed off while requests shared the card.
- One MI50, Qwen4-35B-A3B UD-Q4_K_XL, a long reply in one slot and an agent doing 12 short read/write turns in the
  other (`bench/agent_slots.py`), the 2.1.0 image against this one: the long reply 21 -> 104 tok/s with short chats in VRAM
  and 21 -> 85 with a 90K-token chat and host KV; both slots together 40 -> 122 and 41 -> 101; the reply's longest pause
  4.3 s -> 0.1 s and 12.2 s -> 0.1 s. The agent's turns get longer (2.5 -> 3.1 s and 3.1 -> 3.8 s): the reply no longer stops
  for them. With a 30K-token chat and three agents: the main chat 9 -> 68 tok/s, an agent's turn 8.1 -> 10.5 s.
  `G9_DECODE_SHARE` (default 0.5) sets the split.
- A short question sent while a 100K-token prompt is read: 96 s -> 0.5 s.
- Every reply equals the same request run alone, greedy and seeded. In 2.1 a later turn of a chat could differ after a
  turn that had shared the card.
- **Fixed:** with host KV, going back to a checkpoint after a long reply could read wrong KV rows and change the
  text.
- `G9_SLOT_SCHED=0` brings back 2.1's scheduling.

**Parts of that** (same replies; one MI50, development builds, each with against without it):
- A prompt is read beside decode, not in turns with it: a second set of buffers on the same weights, on its own stream
  and 40 of the 60 compute units while other slots write. `bench/agent_slots.py`: 98 -> 104 tok/s with short chats, 83 ->
  93 with three agents, 85 -> 95 with a 90K-token chat and host KV; the long reply's longest pause 0.2 s -> 0.05 s. It
  takes about 1.3 GB more VRAM; without room for it prompts are read in turns as before. `G9_OVERLAP=0`: off.
- Two replies at once share one MTP pass (a draft each, checked together): 197 -> 238 tok/s in total on short chats, 179
  -> 196 at 8K tokens. Four and eight slots are unchanged (293 and 349). `G9_MTP_BATCH=0`: off.
- That pass is now tried for longer before it is judged, so it is not dropped after a few unlucky drafts: two 512-token replies
  at once, six pairs of mixed prompts, 192 -> 207 tok/s in total in a first round and 170 -> 185 in a second (4 runs each,
  alternated). `G9_PAIR_TRY=0`: off.

This is a step, not the end: chats that share a card still slow each other down. The goal is a main chat and its subagents each
running as fast as alone, and that work goes on after this release (drafting with 3 or more chats, shorter waits when several
chats read prompts).

## 2.1

**v2.1.0:** several chats at once get faster and exact, seeds become reliable, and going back to a chat is instant.
- **Qwen4-35B-A3B slots:** the router, the GDN head, the hc mixer, the QSA block selection (also with host KV and a
  q8_0 KV cache) and the indexer cache writes run batched for all slots. One MI50, release image, 190 W: `SLOTS=4`
  about 285 tok/s total, `SLOTS=8` about 340; every reply equals the same request run alone.
- **Inkling 2 Mini slots** (`--slots N`, up to 8): per-slot state and one captured decode step a batch size; images
  work with slots. `SLOTS=4`: 156 tok/s total vs 79 for one chat. Inkling decode is also about 6 % faster (one launch
  for the q, gate, k and v matvecs, the argmax on the device, top-K on the device for sampled replies).
- **Seeded sampling** ([#24](https://github.com/G0ldd1/ruby-gfx906/issues/24)): a request with a `seed` gives the same
  text alone, alongside other requests, or with MTP on or off. A sampled token comes from a draw keyed on the seed
  and the token's place in the reply, and sampled MTP keeps a draft only when it is that same draw. The text for a
  given seed differs from 2.0.1's; temperature 0 is unchanged.
- **`--chat-resume MB`** (`G9_CHAT_RESUME_MB`, opt-in, Qwen): when a slot moves to another conversation, the one it
  leaves is kept in up to MB of host RAM (KV rows and recurrent state; the server logs the size of each, e.g. about
  1.4 GB for a 16K-token Qwen3.8-27B chat); going back to it restores it instead of reading it again. A 12K-token
  Qwen4 chat: 13.4 s -> 0.9 s to the first word. The switching request pays the copy; the oldest conversation goes
  first when the budget is full. Off with host KV, a layer or tensor split, and image prompts.
- **`--sys-checkpoint`** (`G9_SYS_CHECKPOINT`, opt-in, Qwen): a checkpoint where the system prompt and tools end, so a
  new conversation with the same ones reads only its own messages.
- **Qwen4 prefill:** experts read 4 tokens' activations behind one wait, and the GDN conv window slides over 8 tokens
  a block; both bit-exact. pp512 1718 -> 1808 tok/s.

## 2.0

**v2.0.1:** Qwen4-35B-A3B's MTP gets a speculation controller. With the MTP head built into the model file,
`MTP=auto` now drafts 1 or 2 tokens a step depending on how often recent drafts were accepted, and adds drafts copied
from the prompt when the reply repeats it (edits, tool calls, rewrites). The text is the same as plain decode. One
request through the server, one MI50: an edit 169 -> 209 tok/s. With g9-gen: tool calls 170 -> 188, code 164 -> 173,
proofreading 169 -> 218, chat 140 -> 144. With the separate 12-07 head file (`mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`), the
file's own settings run, unchanged from 2.0 (see [docs/mtp-head.md](docs/mtp-head.md)). Also:
- Qwen tool calls: a string argument holding a `</parameter>` line no longer splits the call.
- `--edit-checkpoint` (opt-in): a client that edits or replaces the last message of a long prompt no longer makes
  the server read the whole prompt again (a 19K-token Qwen4 prompt: 17.6 s -> 0.24 s). By
  [@AIndoria](https://github.com/AIndoria) ([#17](https://github.com/G0ldd1/ruby-gfx906/pull/17)).
- Still images on Inkling 2 Mini (`--mmproj`, `image_url`), by [@AIndoria](https://github.com/AIndoria)
  ([#21](https://github.com/G0ldd1/ruby-gfx906/pull/21)).
- Docs from [#22](https://github.com/G0ldd1/ruby-gfx906/issues/22), thanks to @TFas: MTP with shared slots, the
  server-wide sampling defaults, and PCIe 3.0 x8 does not hold the layer split back.

## 1.1

**v1.1.8:** the Docker image now ships the per-model tune tables (`tune/`); every earlier image ran without them.
Reported, with the fix, by [@wlatic](https://github.com/wlatic) ([#13](https://github.com/G0ldd1/ruby-gfx906/issues/13)).

**v1.1.7:** Inkling replies no longer end in a literal `<|end_message|>` (v1.1.4 to v1.1.6); fix by
[@AIndoria](https://github.com/AIndoria).

**v1.1.6 (tool calls):** with tools in a request, a Qwen tool call can now only be written well formed and with a
tool that exists (a grammar on the sampler, `G9_TOOL_GRAMMAR`); thinking that merely mentions `<tool_call>` no
longer breaks the reply, and a call that cannot be read to its end is never handed to the client to run.

**v1.1.5:** Qwen4-35B-A3B reads [images](docs/qwen4-vision.md) (`--mmproj`; `G9_VISION_GPU=1` encodes them on
the GPU), thanks to @kamuiun-source. Long chats no longer time out while the server reads the prompt, Qwen tool calls
accept Python `True` / `False`, and `GET /` answers like `/health` (for llama-swap); thanks to @andyelka-creator for
the last two.

**v1.1.4 (fix):** a chat could stop right after the thinking when the model wrote a broken tool call: the reply was
lost without an error. It now arrives as text and is logged. Qwen tool-call parameters are accepted in any order, and
the first request after the server starts is no longer slower.

**v1.1.3 (fix):** a streamed reply with tool calls could stop partway with `Invalid diff: now finding less tool
calls!`, which ended a coding agent's turn. v1.1.3 fixes it.

**v1.1.2 (fix):** with thinking on (the default), the server put Qwen4's whole reply in the reasoning and its tool
calls never arrived as tool calls, so coding agents such as Qwen Code stopped. v1.1.2 fixes it. It also adds
`GET /metrics` (Prometheus, llama-server's metric names) and long context through the server: `-e G9_KV_HOST=1`
keeps Qwen4's KV cache in host RAM, tested to about 800K tokens. Other models are unchanged.

**v1.1.1 (fix):** v1.1 stopped with an error once a Qwen4 conversation passed 2051 tokens. v1.1.1 adds Qwen4's
sparse attention (QSA block selection, as in llama.cpp), so long prompts and chats work; 6 more Qwen4 quants are
tested; and the `g9-gen` option `--kv-host` (an alias for `G9_KV_HOST=1`) keeps the KV cache in host RAM for up to 1M tokens of context. Speed below 2051
tokens and every other model are unchanged.
