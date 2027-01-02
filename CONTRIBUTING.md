# Contributing

Working with a coding agent? Point it to [AGENTS.md](AGENTS.md) first.

## Quality

Every kernel or numerics change must pass the KLD gate: decode-path KLD against a frozen llama.cpp reference on the
same GGUF. Report mean KLD before and after in the pull request.

- Build: `scripts/build.sh` (Docker, no ROCm on the host) or the native CMake lines in the [quickstart](docs/quickstart.md#2-get-the-image).
- Reference, once per GGUF, with upstream llama.cpp:
  `llama-perplexity -m MODEL.gguf -f TEXT.txt -c 512 --chunks 4 -ub 1 --kl-divergence-base MODEL.kldbase`.
  Keep it and the text file: every later run compares against the same reference.
- Gate: `build/bin/g9-kld MODEL.gguf MODEL.kldbase` passes at mean KLD <= 0.01 and same top token >= 95 %. Qwen4-35B-A3B and
  Gemma 4 have their own bounds, relative to llama.cpp's noise ([Qwen4](models/qwen4-35b-a3b/README.md), [Gemma 4](models/gemma4/README.md#quality)).

Two things make these numbers easier to judge:

- Noise: llama.cpp against itself on the same file, for example with another `-ub`. A KLD near that isn't a difference.
- A control: show once that the check can fail, for example with the picture's rows set to zero.

Changes to an image encoder: compare its rows first (relative error and cosine against the CPU encoder), then the model's
replies (KLD). For Qwen `g9-vkld` does the second part: make the reference with `G9_VISION_GPU=0` and test with
`G9_VISION_GPU=1`, or the encoder on the card isn't checked.

Speed changes also need token identity: `g9-gen --check-n` (0 columns differ), MTP greedy output identical to
plain greedy, and a fresh process fed a prompt longer than one prefill chunk (over 1024 tokens) giving the same
greedy text with `--mtp 1` and `--mtp 0`. The first chunk of a cold process runs a different GEMM path from the
chunks after it, and a short prompt never reaches the second.

## Benchmarks

- Run only on an idle GPU (no other jobs, `gpu_busy_percent` under 10).
- Cool down 120 s, one warm-up run, then two measured runs. Report both.
- Compare against a same-day llama.cpp baseline on the same file and the same power cap.
- Report decode (tok/s), pp512 and pp8192, plus the power cap and clocks if prefill is power-bound.
- Name the commit of both sides and the settings that differ. A wrong "before" build can look like a large gain.
- Next to tok/s give the time of one step (ms a token, or ms a pass with the number of drafts), with the lowest and highest run.
  Times add up, and small gains show.

New speeds go into `models/speeds.json`, and a script writes the README from it: [Updating the README](docs/updating-the-readme.md).

## Commits

One change a commit, with the measured effect in the message.

## Contributors

Thank you to everyone whose work is in Ruby.

**Code and docs:** [@aberthondeleo](https://github.com/aberthondeleo),
Abe Indoria ([@AIndoria](https://github.com/AIndoria)),
[@akashskypatel](https://github.com/akashskypatel),
Bram Mittendorff ([@pescheck-bram](https://github.com/pescheck-bram)),
Bryan Smith ([@brabsmit](https://github.com/brabsmit)),
[@glock2how](https://github.com/glock2how),
[@iskyun](https://github.com/iskyun),
[@lailalaod](https://github.com/lailalaod),
[@MivraDev](https://github.com/MivraDev),
[@randomdreft](https://github.com/randomdreft),
[@tolylee](https://github.com/tolylee),
[@urani-dev](https://github.com/urani-dev) and
[@zk35-de](https://github.com/zk35-de).

**Bug reports, fixes and testing:** [@aCarr0t](https://github.com/aCarr0t),
[@andyelka-creator](https://github.com/andyelka-creator),
[@kamuiun-source](https://github.com/kamuiun-source),
[@Nequrim](https://github.com/Nequrim),
[@TFas](https://github.com/TFas) and
[@wlatic](https://github.com/wlatic).

The [changelog](CHANGELOG.md) credits each change.

## Licence

Contributions are accepted under the repository's [MIT licence](LICENSE).
