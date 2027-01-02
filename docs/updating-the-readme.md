# Updating the README

For whoever keeps the numbers right, a person or an agent. Every speed and quality figure is written **once**, in
[`models/speeds.json`](../models/speeds.json). A script puts it everywhere else.

```bash
python3 scripts/readme.py            # write the tables and the chart
python3 scripts/readme.py --check    # change nothing, exit 1 if a page is out of step
python3 scripts/readme.py --stale    # which figures are older than this release
```

It needs Python and nothing else: no card, no packages.

| It writes | Where |
|---|---|
| The chart and every model's table | [README.md](../README.md), between `<!-- speeds: ... -->` marks |
| Decode against llama.cpp | [models/README.md](../models/README.md), between its marks |
| Ruby against other engines | [docs/faq.md](faq.md), between its marks |
| What `ruby catalog` shows | `"speed"` in [models/manifest.json](../models/manifest.json) |
| The picture, wide and for a phone | `assets/look/versus.svg`, `assets/look/versus-narrow.svg` |

Don't edit between the marks: the next run overwrites it. Everything outside them is written by hand, and the script leaves it alone.

## A new speed

1. Find the model in `models/speeds.json`, then its file under `files`.
2. Change `ruby` in `write` (no drafts), `draft` (with MTP or DFlash-2) or `read` (a prompt).
3. Say which version it was measured with. `"ruby"` on the model holds for all of its figures, `"with"` on one figure for that one only.
4. Run `python3 scripts/readme.py`, look at `git diff`, and commit both.

```json
"read": {"ruby": 2207, "llama": 1102, "with": "2.2.5"}
```

`llama` is llama.cpp's speed on the same file and card, and the script works out the "2.0×". Where only the ratio is known, write `"times": 2.0` instead.
**Never raise a version without measuring again.**

| Key | What it is |
|---|---|
| `main` | The file shown in the model list and the chart. One a model |
| `note` | A footnote under the table. Files with the same note share its number |
| `by` | Who measured it, if it wasn't G0ldd1. On the model for all of its figures, on one figure (with `with`) for that one |
| `text`, `thanks` | The lines under the table, in Markdown |
| `prompt` | The prompt's length, if it isn't 512 tokens |
| `headline` | `"write"`: show the speed without the drafter, for a head nobody can download |
| `chart` | `true` puts the model in the README's chart |
| `hotrod`, on a file | The chart's Hotrod bar. `own` is what Ruby's own engine wrote in the same test |
| `experimental` | Labels the model |
| `pull` | The model's name in `ruby pull` |
| `faq` | More rows for the FAQ's table: against, Ruby, the other engine |

## A new model

Copy an entry, put it where its number of parameters belongs (largest first), and fill it in. It also needs, by hand:

- its page, `models/NAME/README.md`
- a line in [docs/models.md](models.md), [models/README.md](../models/README.md) and the lists of supported models in [docs/faq.md](faq.md)
- the sentence at the top of the README that names the models

## A release

1. Put the new version at the top of `CHANGELOG.md`. `--stale` compares with that.
2. Rewrite the README's **New in** line: one sentence, what people will notice.
3. Run `--stale`. Measure what the release made faster, and leave the rest with its old version. An old figure with its version is right, a new version on an old figure isn't.
4. Run `python3 scripts/readme.py`, then `python3 tests/readme_test.py`. The test also finds broken links in the docs.
