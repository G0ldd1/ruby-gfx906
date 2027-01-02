# Hotrod: a fast engine for Qwen4-35B-A3B and Agnes 3.1 Flash

Hotrod is an engine for two files, `Qwen4-35B-A3B-UD-Q4_K_XL` and `Agnes-3.1-Flash-Q4_K_M`, on one MI50 32 GB, behind Ruby's server ([how that works](../../docs/engine-slot.md)). It writes the same greedy replies as Ruby's own engine, faster.
It is **off unless you ask for it**:

```sh
g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --engine hotrod
```

In Docker: `-e ARGS="--engine hotrod"`, and add `--ulimit memlock=-1`. Needed next to Qwen4: [the separate MTP head file](../../docs/mtp-head.md). Agnes has its head in the file. Leave `--mtp` unset: the engine then guesses up to seven tokens ahead and decides how many each time.

**Which Qwen4 file:** Unsloth uploaded new files under the same names on 28 December 2026, and the fast steps do not run on those. Use `ruby pull qwen4`, or download revision `85a51187d937d87d799be9a10fa30732ee31432c` yourself. At the start, `hotrod: fast steps on` says that it is the right one.

## Speed

One MI50 at 150 W, greedy, one chat, replies of 700 to 1,800 tokens, over the API, both engines in Ruby 2.2.6's server on the same card:

| tok/s | Ruby's own | `--engine hotrod` |
|---|--:|--:|
| Code | 232 | 356 |
| Rewrite | 293 | 542 |
| Tool call | 233 | 350 |
| JSON | 251 | 403 |
| Prose | 186 | 268 |
| Maths | 259 | 413 |
| **All six** | 248 | 396 |

Agnes 3.1 Flash, the same way, with 128K context:

| tok/s | Ruby's own | `--engine hotrod` |
|---|--:|--:|
| Code | 201 | 275 |
| Rewrite | 252 | 404 |
| Tool call | 201 | 265 |
| JSON | 218 | 308 |
| Prose | 161 | 208 |
| Maths | 195 | 266 |
| **All six** | 209 | 295 |

With 64K context it is 301: at 128K one of the fast steps has no room on the card for its copy of the weights, and the log says so.

A prompt of 21,000 tokens is read at about 2,115 tok/s, the same as Ruby's own.

## When the fast steps run

The log says `hotrod: fast steps on`. Otherwise it says why not, and Ruby's own engine runs instead, because it is the faster one then. The fast steps need all of these:

- one of these two exact files (Ruby compares their layout); for Qwen4 the separate MTP head, for Agnes the one in its file
- one chat writing at a time. More may be open (`--slots 2`): while two write together, both go at Ruby's own speed
- a card with 60 compute units and 32 GB, the first one the server sees. Tested on the MI50 only
- no `G9_SPLIT`, `G9_RSPLIT` or `G9_KV_HOST`
- 0.52 GB of room on the card beside the model and its context

So on two cards, with 1M context and with other files of these models, `--engine hotrod` starts Ruby's own engine. You don't have to change anything. On a layer split it writes 315 tok/s with one chat and 360 to 402 with two (a coding task and a JSON list of 300 tokens, two MI50s at 150 W).

## Room on the card

The fast steps need VRAM beside the model, and reserve it while it loads:

- 0.52 GB for the scores of the words. Without this room there are no fast steps: the log says so and names a `--ctx` that has it, and Ruby's own engine runs.
- up to 1.40 GB (Qwen4) or 1.67 GB (Agnes) for a copy of some weights in the order the kernels read them. A long context leaves room for a part of it or none: the same replies, a little slower.

With `--mmproj` the picture encoder comes before the copy, because it is many times faster on the card. Where there is no room for both, as at `--ctx 196608`, there is no copy. If it doesn't fit even without the copy, it runs on the CPU. `G9_VISION_GPU=1` puts it on the card in any case, `G9_VISION_GPU=0` leaves its room to the copy.

`--kv q8_0` halves the chat memory and keeps the fast steps on, with the replies Ruby's own kernels give with that cache. Use it for a context above 200K on one card, or to give Agnes room for the whole copy at 128K.

It keeps the file's 11.5 GB n-gram table locked in RAM, which is what `--ulimit memlock=-1` is for. Without it the log says so, and a pass can wait for the disk.

## Switches

| Variable | Default | |
|---|---|---|
| `G9_HOTROD_FAST` | 1 | `0`: this engine without its fast steps, for comparisons |
| `G9_HOTROD_RULE` | 1 | `0`: Ruby's rule for how many tokens to guess, not the learned one |
| `G9_HOTROD_TRACE` | 0 | `1`: prints each round: time, guesses, how many were right |
| `G9_HOTROD_KEEP_MB` | 768 | VRAM left free after loading for what the first chats still take |
| `G9_HOTROD_LINES_MB` | as much as fits | At most this much for the line copy of the weights, `0`: none. The replies are the same |
| `G9_PLE_LOCK` | 1 | `0`: do not lock the n-gram table in RAM |

`-DG9_HOTROD=OFF` leaves the engine out of the build.

## What is in the folder

| | |
|---|---|
| `plug/` | The adapter to Ruby's plug-in point, and the learned rule for how many tokens to guess |
| `fast/` | The fast kernels and the steps around them |
| `ruby/` | The Ruby code the kernels were tuned on, kept as it was. It is an older copy of `src/`, so a change there does not reach this engine |
| `build.py`, `code_fetch.py`, `engine.cmake` | The build. Everything ends up in one object in which two names are visible, so the two copies of Ruby never meet |

It's open: change it, and send what you find as a pull request. It builds on Ruby's Qwen4 kernels, several of them by
[@aberthondeleo](https://github.com/aberthondeleo) ([changelog](../../CHANGELOG.md)).

Licence: MIT, as Ruby. Parts that follow other MIT projects say so at the top of the file, and their licences are in [`third_party/`](../../third_party).
