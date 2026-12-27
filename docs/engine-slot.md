# Plugging an engine into Ruby

An engine written for one model file on one kind of card can run behind Ruby's server. Ruby keeps the APIs, chat templates, tool
calls, stop strings, slots, queue and streaming. Ruby normally samples each token. A plug-in can optionally own greedy generation.

No engine uses this yet. It has been tested on the CPU with a made-up one, not yet on a card.

## What the server does

At the start it looks at the file and the card and asks each registered engine whether it takes them. The first that does and loads
runs. If none does, or loading fails, Ruby's own engine runs as always, and the log says why.

| Option | Meaning |
|---|---|
| `--engine auto` | The default: engines that are on by default (rank above 0), the highest rank first |
| `--engine NAME` | This engine, also when it is not on by default |
| `--engine off` | Ruby's own |
| `--engine-check` | Test the engine's rules, print the result and end |

`G9_ENGINE` sets the same as `--engine`.

A plugged-in engine is not used with `--mmproj`, `--adapter`, `--lora`, `--kv tq4`, `--dflash`, `--chat-resume`, `--sys-checkpoint`, `--edit-checkpoint`, two
or more cards, or `G9_KV_HOST`. It is for Qwen and Flint files so far: a model Ruby cannot read at all needs its configuration added first.

## What an engine writes

A folder `engines/NAME/` with its code, assembly and licence as they are, and an `engine.cmake`:

```cmake
target_sources(g9-server PRIVATE ${CMAKE_CURRENT_LIST_DIR}/plug.cpp)
```

`plug.cpp` implements `g9plug::Engine` from [`src/engine/engine.h`](../src/engine/engine.h) and registers it:

```cpp
#include "../../src/engine/engine.h"
static g9plug::Offer check(const g9plug::Want & w) {
    if (w.print != "0123456789abcdef") return {"another file"};
    if (w.card.isa != "gfx906" || w.card.vram_free < NEEDED) return {"another card, or too little room on it"};
    if (w.slots > 1) return {"one chat at a time"};
    return {"", w.ctx_given ? w.n_ctx : std::min(w.n_ctx, 32768)};
}
static std::unique_ptr<g9plug::Engine> load(const g9plug::Want & w, const g9plug::Offer & o) { return std::make_unique<Mine>(w, o); }
static g9plug::Register r({"mine", g9plug::API, 0, check, load});
```

`Want::print` identifies the file's layout: architecture, sizes and every tensor's name, type, shape and place. Fine-tunes saved the
same way share it. The log prints it whenever an engine was asked.

| Call | What it does |
|---|---|
| `read` | Reads the next chunk of a prompt |
| `step`, `commit` | Runs the next token with drafts after it, for one or more chats; keeps the ones that were right |
| `logits`, `top` | Whole rows, or their largest values. Sampling is the server's |
| `draft` | Guesses the next tokens, by whatever means the engine has |
| `can_go_back`, `go_back` | Keeps the start of a chat when the next prompt shares it |
| `save`, `load` | A chat's state to host memory and back, for models that cannot go back |

Only `read`, `step`, `commit`, `logits`, `go_back` and `info` are required.

An engine without HIP sets `Info::own_gpu`: the server then makes no HIP call in that process, neither before the choice nor later.
The server and the engine share one process, so a crash in one ends both.

## Optional native generation loop

An engine that already selects tokens and verifies drafts internally can implement both
`g9plug::Engine` and `g9plug::NativeLoop`. Existing engines need no changes. To try it, pass
`--engine NAME --slots 1` on the command line and set `G9_ENGINE_LOOP=1`. Automatic selection and
selecting an engine through `G9_ENGINE` alone keep the ordinary loop.

Ruby reads the prompt as usual, including prefix reuse. After the last `read`, Ruby calls
`generate_native(request, sink, result)` once on the engine thread. The engine selects the first token
and runs its own decoding, drafting, verification and rollback until the reply ends. It can keep all
logits and draft buffers on the card. Ruby needs only verified token IDs.

The pilot accepts one configured slot, greedy text and no penalties, grammar, log probabilities,
fill-in-the-middle or forced thinking budget. A request outside this scope uses the selected engine's
ordinary `step` and `commit` calls. An engine can also decline by returning false before it changes
state or sends a token. After generation starts, throw on error. Ruby resets the failed slot and
never retries a partially delivered reply.

1. Honour `request.max_new` and `request.drafts`. Zero drafts means plain decode. On equal logits,
   choose the lowest token ID. Never send a rejected guess.
2. Call `sink.push(token)` in order, including an end token. Ruby handles detokenisation, streaming,
   stop strings, length and cancellation. Stop immediately on false. Check `sink.cancelled()` between
   rounds, even if no token has been delivered. Do not retain the sink after the call.
3. Keep exactly the tokens for which `push` returned true. Discard the terminal token and any remaining
   speculative state, including the draft model's state. Set `result.committed` to that count, excluding
   the prompt. Count only rounds that made a proposal in `cycles`, all draft tokens proposed in
   `proposed`, and only verified drafts kept in the committed prefix in `accepted`. Return true.

With the loop enabled, check the real engine using the same model and head that it will serve.

```sh
G9_ENGINE_LOOP=1 g9-server MODEL.gguf --engine NAME --slots 1 --engine-check
```

The check interrupts native generation at several lengths, compares token IDs with plain greedy
generation and compares the next row of logits bit for bit. Logprob requests over HTTP use ordinary
decoding, so those alone cannot validate the loop. Confirm the `native loop` log on eligible requests
and check the next turn after cancellation, a partial draft and a changed prefix.
Verify both zero and nonzero draft limits. Use the CPU test in
[`tests/testbed/plug.py`](../tests/testbed/plug.py) as a reference. It cannot establish hardware speed.

## Before it is on by default

1. `g9-server MODEL.gguf --engine NAME --engine-check --slots N` passes. It tests bit for bit that drafts, going back, saved states and
   other chats never change a reply.
2. `tests/engine_match.py` passes against `--engine off` on the same file and card. It compares the replies with Ruby's own.
3. The release gate passes with the engine on: tools, agents, long chats, several slots.
4. It is faster in the same test, on the same card at the same power.

Then its rank goes above 0. Of two engines for one file, the faster one gets the higher rank. `--engine off` stays.

`tests/testbed/plug.py` tests the server's side on the CPU; `tests/testbed/fake_plug.h` is a complete small example.
