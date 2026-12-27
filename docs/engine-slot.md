# Plugging an engine into Ruby

An engine written for one model file on one kind of card can run behind Ruby's server. Ruby keeps the APIs, chat templates, tool
calls, sampling, stop strings, slots, queue and streaming. The engine only runs the model.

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

## Before it is on by default

1. `g9-server MODEL.gguf --engine NAME --engine-check --slots N` passes. It tests bit for bit that drafts, going back, saved states and
   other chats never change a reply.
2. `tests/engine_match.py` passes against `--engine off` on the same file and card. It compares the replies with Ruby's own.
3. The release gate passes with the engine on: tools, agents, long chats, several slots.
4. It is faster in the same test, on the same card at the same power.

Then its rank goes above 0. Of two engines for one file, the faster one gets the higher rank. `--engine off` stays.

`tests/testbed/plug.py` tests the server's side on the CPU; `tests/testbed/fake_plug.h` is a complete small example.
