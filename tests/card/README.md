# Card tests

Correctness tests for work that comes after 2.2.2. They need one graphics card and run through gpuq; none of them submits a job, and none
reports a speed. **None has run on a card yet.** Each has `--dry-run`, writes `SUMMARY.txt` and `result.json`, and exits 0 PASS, 1 FAIL,
3 INCOMPLETE.

| Script | What it answers | Tree it needs |
|---|---|---|
| `qualify.py FEATURE --quant q4\|q5` | one kernel switch off against on: logits, replies with MTP, two chats, tools, memory, and which kernels really ran | a build with that switch: r27 (PR 66), r25 (PR 69), penalty (PR 64), q6exact (PR 76), fast (`G9_FAST`) |
| `api_tools_live.py` | the four APIs, cancelling, cache isolation, tool calls, the ruby tools and Codex on a live server | this branch or later |
| `spec_observe.py` | tokens drafted, accepted, rejected and emitted per MTP cycle | any |
| `launch_args_safety.py --lib FILE` | whether launch arguments in card memory change text, leak or hang | any, plus the library from `launch-args` |

`qualify.py --part soak` runs `do/soak.py` with the switch on. `observe.so` (`build.sh`, CPU only) counts the kernels a program launches.

Tests of the tests, without a card: `selftest.py [ANY_FILE]` (a stand-in engine; planted mistakes must be found) and
`api_tools_live.py --testbed build-testbed/g9-testbed` (the CPU test server).
