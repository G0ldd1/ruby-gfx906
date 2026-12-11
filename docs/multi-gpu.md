# Two GPUs

Ruby can run one model across two cards in two ways. Both are switched on with an environment variable; with Docker,
pass it with `-e` (the container sees every card by default).

| | Layer split (`G9_SPLIT`) | Tensor split (`G9_TSPLIT`), opt-in |
|---|---|---|
| How | Card A holds the first layers, card B the rest and the output head | Every layer is cut in half: each card holds half of every matrix |
| Models | Qwen3.8-27B, Qwen4-35B-A3B | Qwen3.8-27B only (not Qwen4 in 2.0, see below) |
| Replies | The same as one card, byte for byte (checked by the release gate) | Not byte-identical to one card (KLD within the release bound) |
| Two 16 GB cards | **Yes: the recommended mode** (Qwen4 UD-Q4_K_XL needs both) | Works, but not recommended (below) |
| Best for | Long prompts and several requests at once | Faster single-chat decode on Qwen3.8-27B |
| Separate MTP head file (`--mtp-file`) | Yes | No (the built-in head works) |
| Slots (`SLOTS`) | As on one card | At most 4 |

## Layer split

```
docker run ... -e G9_SPLIT=1,0 ...          # card 1 holds the first layers, card 0 the rest; Ruby picks where to cut
docker run ... -e G9_SPLIT=1,0:22 ...       # or say where: layers 0-21 on card 1
```

- `G9_SPLIT=far,home[:K]`: `home` holds the output head and the layers from `K` on. Without `K`, Ruby fits the cut to
  the free memory of both cards.
- `G9_VRAM_LIMIT_GB=16` caps every card at 16 GB (to plan for, or test, 16 GB cards on bigger ones).
- With two or more requests at once, both cards work at the same time (two groups of requests in flight);
  `G9_SPLIT_PIPE=0` turns that off. Prefill of long prompts also keeps both cards busy.
- No peer-to-peer copies between the cards: state goes through host memory, so it works on boards where one card has a
  small (16 GB) BAR.

Measured on two MI50 32 GB, 2026-12-09, same session, cool cards, current power cap. Qwen4-35B-A3B UD-Q4_K_XL:

| | One card | Layer split |
|---|---|---|
| Prefill, 4,096 tokens | 1,574 tok/s | 2,320 tok/s |
| Decode, one chat, MTP 1 | 151.6 tok/s | 144.2 tok/s |
| Server, 8 requests at once (total) | 276 tok/s | 423 tok/s |

Qwen3.8-27B UD-IQ3_XXS:

| | One card | Layer split | Tensor split |
|---|---|---|---|
| Prefill, 4,096 tokens | 347 tok/s | 504 tok/s | 446 tok/s |
| Decode, one chat, MTP 1 | 55.7 tok/s | 57.2 tok/s | 74.7 tok/s |
| Decode, one chat, no MTP | 39.7 tok/s | 39.0 tok/s | 57.1 tok/s |
| Server, 4 requests at once (total) | 91.7 tok/s | 101.6 tok/s | 105.7 tok/s |

A single chat does not get faster: each token still passes every layer one after the other. The split pays off for
long prompts, for several chats at once and for models or contexts that do not fit one card.

## Tensor split (opt-in)

```
docker run ... -e G9_TSPLIT=0,1 ...         # Qwen3.8-27B: half of every layer on card 0, half on card 1
```

Each card reads half of every weight matrix, so a single chat decodes faster on the dense Qwen3.8-27B (UD-IQ3_XXS,
MTP 1: 55.7 tok/s on one card, 74.7 with the tensor split, 1.34x; same session, 2026-12-09). The two halves are added
after every layer, so the replies are not byte-identical to one card; the release checks hold it to the same KLD bound
as one card, MTP equal to plain decode, and concurrent replies equal to solo ones.

**Not on Qwen4 in 2.0.** Ruby refuses `G9_TSPLIT` with Qwen4-35B-A3B. With two or more slots its replies differed from
solo replies (and with eight, requests failed), and with one slot it was slower than one card (MTP 1: 146.5 vs
151.6 tok/s), since Qwen4 reads only about 3 B parameters a token and the extra synchronisation outweighs the halved
reads. Use the layer split for Qwen4; what's planned is in [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24).

**16 GB cards:** use the layer split. It is the mode the release gate checks on two cards capped at 16 GB, its replies
match one card, and it fits Qwen4 UD-Q4_K_XL on two 16 GB cards. The tensor split is not available for Qwen4 and
has not been tested with 16 GB limits.

**PCIe link:** the layer split passes only a small activation between the cards at the cut, so a slower link barely
matters. A user report on 2 × Radeon Pro VII 16 GB at PCIe 3.0 x8 each (150 W) measured Qwen4-35B-A3B prefill at
2,116–2,141 tok/s on a 21k-token prompt, in the same range as PCIe 4.0 x16. Measure prefill with a warm page cache:
the first prompt after the model files were pushed out of RAM is slower (1,348 tok/s in that report).
