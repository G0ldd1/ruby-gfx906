# Working on Ruby with a coding agent

For agents such as Claude Code and Codex, and the people running them. The full rules are in [CONTRIBUTING.md](CONTRIBUTING.md); this is the short way in.

## Before you start

1. Read the [project board](https://github.com/users/G0ldd1/projects/2). Don't start on something another person has in *In progress*. To read it from a terminal (needs `gh auth refresh -s read:project` once):
   `gh project item-list 2 --owner G0ldd1 --format json`
2. Ask your person which card to take and which graphics cards they have. Moving a card, commenting and opening a pull request are their decisions, not yours.
3. Work in their fork, on a branch from the latest `main`. Don't rebase it for each release.

## Find your way

| | |
|---|---|
| How it fits together | [docs/architecture.md](docs/architecture.md) |
| Each model's engine | `src/models/` |
| Shared kernels | `src/kernels/` |
| The server and the command-line tools | `tools/` |
| Engines that plug in | `engines/`, [docs/engine-slot.md](docs/engine-slot.md) |
| Every switch | [docs/env.md](docs/env.md) |
| Known bugs | [issue 24](https://github.com/G0ldd1/ruby-gfx906/issues/24) |

Read the model's own page in `models/` first. It says what has been measured.

## Build and test

- Build: `scripts/build.sh`. Run a program from the build: `scripts/run.sh build/bin/NAME`.
- Tests that need no graphics card: `G9_CPU_TEST=1 scripts/run.sh build/bin/NAME`, `python3 tests/kit_test.py` and `python3 tests/readme_test.py`.
- Accuracy: `g9-kld` against a llama.cpp reference made from the same file.
- Speed changes: `g9-gen --check-n` shows no column that differs, and the same greedy text with and without MTP.

## Rules that save a round of review

- Test a kernel on its own before you build it into the engine.
- Numbers come from a run. Never estimate one, and say when it was a single run or the card was throttled.
- Compare old and new in the same session, on the same file and at the same power limit.
- Show once that a new check can fail. A test that never fails proves nothing.
- If replies or numbers change, put it behind a switch and add the switch to `docs/env.md`.
- Never change power limits, clocks or fans.
- Don't copy code whose licence doesn't fit MIT, such as GPL or AGPL.
- Some source files aren't UTF-8 and `tools/g9-server.cpp` has Windows line endings. Keep both as they are.

## When it's finished

Update the card: what changed, before and after, the graphics card, the power limit, the model file, and what didn't work. Then your person opens **one** pull request with:

- what it does and how to turn it off
- what was tested, what wasn't, and how to run it again
- commits that do one thing each
