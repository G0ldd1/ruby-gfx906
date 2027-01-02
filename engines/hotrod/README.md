# Hotrod: a fast engine for Qwen4-35B-A3B and Agnes 3.1 Flash

Hotrod is an engine for two files, `Qwen4-35B-A3B-UD-Q4_K_XL` and `Agnes-3.1-Flash-Q4_K_M`, on one MI50 32 GB, behind Ruby's server ([how that works](../../docs/engine-slot.md)). It writes the same greedy replies as Ruby's own engine, faster.
It is **off unless you ask for it**:

```sh
g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --engine hotrod
```

In Docker: `-e ARGS="--engine hotrod"`, and add `--ulimit memlock=-1`. Needed next to Qwen4: [the separate MTP head file](../../docs/mtp-head.md). Agnes has its head in the file. Leave `--mtp` unset: the engine then guesses up to seven tokens ahead and decides how many each time.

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

The log says `hotrod: fast steps on`, or `off` and why. They need all of these:

- one of these two exact files (Ruby compares their layout); for Qwen4 the separate MTP head, for Agnes the one in its file
- one chat: `--slots 1`
- a card with 60 compute units and 32 GB, the first one the server sees. Tested on the MI50 only
- no `--kv q8`, `G9_SPLIT` or `G9_KV_HOST`

Otherwise the engine still runs, with Ruby's own kernels and Ruby's own speed: several chats, a layer split over two cards, 1M context with `G9_KV_HOST=1`, and other files of these models. There is no reason to choose it for those. Two chats at once on a layer split are slower with it: 201 tok/s together, where Ruby's own engine wrote 269 by keeping both cards busy.

After a picture it guesses at most four tokens ahead, so replies about pictures are a little slower than the table.

It keeps the file's 11.5 GB n-gram table locked in RAM, which is what `--ulimit memlock=-1` is for. Without it the log says so, and a pass can wait for the disk.

## Switches

| Variable | Default | |
|---|---|---|
| `G9_HOTROD_FAST` | 1 | `0`: none of the fast steps |
| `G9_HOTROD_RULE` | 1 | `0`: Ruby's rule for how many tokens to guess, not the learned one |
| `G9_HOTROD_TRACE` | 0 | `1`: prints each round: time, guesses, how many were right |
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
