# Tools

`ruby` has nine tools beside `pull`, `list`, `add`, `remove` and `serve`. They need only Python, use no GPU, and send nothing
anywhere except to the server you name. From a checkout: `python3 scripts/ruby.py inspect FILE`. In Docker, the `ruby` alias of
[models.md](models.md) runs them too: add `--network host` for `doctor`, `bench` and `top`. Run `client` and `transcript` from a
checkout: a container's home folder is gone afterwards.

| Command | What it does | What it changes |
|---|---|---|
| `ruby catalog [MODEL]` | the tested models: quants, sizes, what fits which cards, MTP head, projector | nothing |
| `ruby inspect FILE` | what a GGUF is, whether Ruby runs it, the most context that fits | nothing |
| `ruby configure MODEL` | picks layout, context, KV cache and MTP for your cards; prints the server command | `--save NAME`: records it for `ruby serve`; `--write FILE.sh` |
| `ruby doctor` | checks the machine, the models folder and a running server, and says what to change | `--fix`: `ruby-models.json`, after asking |
| `ruby client NAME` | sets up `pi`, `opencode`, `codex`, `claude-code` or `hermes` for a server | that client's config file, after showing the change |
| `ruby bench` | a short speed test through a running server, ready to paste into a discussion | takes a slot: a conversation kept there is read again |
| `ruby top` | slots, speeds, VRAM and temperature in the terminal (`--once`: one reading) | nothing |
| `ruby transcript` | keeps a conversation's messages in a file; `restore` has a server read them again | its own folder, `~/.local/state/ruby` |
| `ruby profile` | shares a model's settings as a data file: `export`, `check`, `import` | `import`: `ruby-models.json`, after asking |

Every file that is replaced is first copied to `FILE.ruby-backup-DATE`. `--yes` answers the questions for you.

## What fits

`inspect` and `configure` read the GGUF's header and use the engine's own fit formula, so their answer is the one `g9-server`
gives when it starts on an idle card:

```
$ ruby inspect Qwen3.8-27B-UD-IQ3_XXS.gguf
  ...
                       MTP         f16 KV       q8_0 KV   weights + buffers a card
    one 16 GB card     on             18K           34K   11.9 + 3.8 GB
    one 16 GB card     off            24K           46K   11.6 + 3.8 GB
    one 32 GB card     on            256K          256K   11.9 + 3.8 GB
    two 16 GB cards    on            221K          256K   6.5 + 3.0 GB, second from layer 36
```

```bash
ruby configure Qwen3.8-27B-UD-IQ3_XXS.gguf                        # for the cards here
ruby configure Qwen3.8-27B-UD-IQ3_XXS.gguf --vram 16              # for another machine
ruby configure qwen4 --slots 2 --save qwen4-agents                # two requests at once, for ruby serve
```

With no `--ctx` it aims for 131072 tokens (or what the model was trained for): first one card, then a layer split over two; f16
before q8_0. If nothing reaches that, it takes the first way that holds 32K, then the longest. The row split (`G9_RSPLIT`) is
not planned.

## Clients

```bash
ruby client pi --url http://192.168.1.20:8080 --dry-run           # show the change only
ruby client claude-code --url http://127.0.0.1:8080
```

The model's name and context come from the server. Logins and keys are never read or written: if the server wants a key, put
it in an environment variable and name it (`--key-env RUBY_KEY`); the config then refers to the variable. Claude Code and Codex
get a file of their own, used with `claude --settings FILE` and `codex --profile ruby`, so your normal setup stays as it is. A
JSON file with comments and an existing Hermes YAML file are not rewritten; you get the lines to add.

pi and Claude Code were run against the files this writes. The OpenCode, Codex and Hermes files follow their documentation.

## Bench

```bash
ruby bench                                                        # 16 requests, a minute or two
```

It refuses to start while the server is busy, and prints card, power cap, temperature, commit, model file, settings and a table.
Fill in the cooling yourself. These are server figures; `models/*/bench.sh` measures with `g9-gen` and is another test.

## Transcripts and profiles

`ruby transcript save NAME REQUEST.json` keeps the messages and tools of a chat request, and `restore` sends them so the server
has read them before your next question. **It is not a saved KV cache:** the server reads every token again. The file is plain text
with everything that was said. Ruby-Harness keeps its own conversations (`ruby-harness -c`).

A profile holds a file name and size, context, KV cache, slots, MTP, split, and a few switches from [env.md](env.md) in fixed ranges.
Anything else in it is refused. `import` checks it against your file and your cards first. The speed it promises is its author's
word: run `ruby bench` before and after.
