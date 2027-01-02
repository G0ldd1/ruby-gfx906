# Two GPUs

Ruby can split one model across two cards in three ways, or put a whole copy on each ([`--cards`](#the-whole-model-on-each-card---cards-opt-in)).
[Muse Glimmer](muse-glimmer.md) supports `G9_TSPLIT=0,1`. Its optional drafter stays on the first card unless you set `G9_GL_TS_LM=1` and `G9_DFL_TS=1`. A long prompt can be read as a pipeline of the two cards with
[`G9_GL_PF_PIPE`](muse-glimmer.md#optional-settings), off by default.

The table compares two Qwen splits. The third, the [row split](#row-split-g9_rsplit-opt-in-qwen4-agnes-and-nemochonk), makes a single Qwen4 chat faster.
All are switched on with an environment variable; with Docker, pass it with `-e` (the container sees every card by default).

| | Layer split (`G9_SPLIT`) | Tensor split (`G9_TSPLIT`), opt-in |
|---|---|---|
| How | Card A holds the first layers, card B the rest and the output head | Every layer is cut in half: each card holds half of every matrix |
| Models | Qwen3.8-27B, Qwen4-35B-A3B, Agnes 3.1 Flash | Qwen3.8-27B only (not Qwen4, see below) |
| Replies | The same as one card, byte for byte (checked by the release gate) | Not byte-identical to one card (KLD within the release bound) |
| Two 16 GB cards | **Yes: the recommended mode** (Qwen4 UD-Q4_K_XL needs both) | Works, but not recommended (below) |
| Best for | Long prompts and several requests at once | Faster single-chat decode on Qwen3.8-27B |
| Separate MTP head file (`--mtp-file`) | Yes | No (the built-in head works) |
| Slots (`SLOTS`) | As on one card | At most 4 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/v2-gpus-dark.svg">
  <img alt="Two GPUs, one model: Qwen4-35B-A3B prefill 2320 tok/s on two cards vs 1574 on one; one Qwen4 chat 144 vs 152; one Qwen3.8-27B chat 75 vs 56 with the tensor split." src="../assets/v2-gpus-light.svg" width="100%">
</picture>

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
- Since 2.2.3, Qwen4 uses most of the [faster kernels](env.md#faster-qwen4-kernels) on a layer split too (`G9_FAST_SPLIT=0`: off), and chats that write at the same
  time keep drafting with MTP (`G9_PIPE_MTP=0`: off).
- While one Qwen4 chat writes with MTP, the first card starts on the next drafts while the second still checks the last ones. The replies are the same
  (`G9_PNXT_A=0`: off). Thanks to @urani-dev ([#86](https://github.com/G0ldd1/ruby-gfx906/discussions/86)).
- [`--adapter`](adapters.md) works on a layer split. `--lora` needs one card.
- The layer split makes no peer-to-peer copies: state goes through host memory, so it works on boards where one card has a
  small (16 GB) BAR.

### Three and four cards

```
docker run ... -e G9_SPLIT=2,1,0 ...            # three cards in layer order; the last one (0) holds the output head
docker run ... -e G9_SPLIT=3,2,1,0 ...          # four cards; Ruby picks the three cuts
docker run ... -e G9_SPLIT=2,1,0:14,27 ...      # or say where: layers 0-13 on card 2, 14-26 on card 1, 27 on and the head on card 0
```

- `G9_SPLIT=a,b[,c[,d]][:K1[,K2[,K3]]]`: two to four cards, named in the order the layers run. The last card is `home`:
  it holds the output head and the embeddings, and the MTP head when one is loaded. A card runs the layers from its cut
  up to the next one, so `n` cards take `n - 1` cuts, each higher than the one before. Every card runs at least one layer;
  on Qwen4 the first cut lies past the PLE layer. `far,home` and `far,home:K` are the two-card form of the same.
- Without cuts Ruby picks them from the free memory of all the cards: the cuts that fit the largest context, and among
  those the ones with the most even weights. The log names them (`fit: layer split: cuts 14,27 chosen`).
- The state crosses once at each cut, through host memory as with two cards. Each cut has its own buffer, so the chunks
  of a long prompt can be on different cards at the same time.
- With several requests at once there are as many groups of requests in flight as there are cards (two cards: two, as
  before). `G9_SPLIT_PIPE=0` turns that off.
- What a two-card layer split refuses, three and four cards refuse too (the DFlash2 drafter, `--cards`, the other splits).
- Chats that write at the same time do not draft with MTP in flight: that is for two cards, and three and four take the
  rounds of `G9_PIPE_MTP=0`. One Qwen4 chat that writes with MTP starts early as with two cards: the first card starts on
  the next drafts while the others still check the last ones (`G9_PNXT_A=0`: off).
- `ruby` (its planner, `ruby serve`, `ruby run`) sets up two cards only; for three or four, start the container or
  g9-server with `G9_SPLIT` yourself.

Measured on four MI50 32 GB, 2027-01-01, same session, 225 W power cap, no peer-to-peer copies. Qwen4-35B-A3B UD-Q4_K_XL, 120 s
idle before each configuration, one warm-up, then two runs (both shown where they differ):

| | One card | Two cards | Three cards | Four cards |
|---|---|---|---|---|
| Reading, pp512 | 2,598 / 2,609 tok/s | 2,573 / 2,568 | 2,512 / 2,529 | 2,481 / 2,493 |
| Reading, pp8192 | 2,546 / 2,545 tok/s | 4,105 / 4,113 | 4,746 / 4,745 | 5,141 / 5,140 |
| Writing, one chat, MTP | 163 / 162 tok/s | 149 / 148 | 149 / 150 | 144 / 148 |
| 32 requests from 8 clients, `--slots 8`, MTP | 31 s | 30 s | 26 s | 24 s |
| First 351-token prompt of a fresh process | 1.4 s | 2.3 to 2.6 s | 2.9 to 3.2 s | 3.7 to 4.0 s |

Greedy replies, `--check-n` and the server's replies (alone and eight at once) were identical to one card on all of them. So
three and four cards are for a model or context that does not fit two, and for long prompts; one chat does not write faster.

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

## The whole model on each card (`--cards`, opt-in)

```
docker run ... -e G9_CARDS=0,1 ...          # or --cards 0,1 on g9-server
```

Each card holds the whole model and half of the slots (`--slots 8`: 4 a card), so requests on different cards do not slow
each other down. A request runs on one card from start to end, and its reply is that card's reply. The server sends it
where it is expected to finish first: a chat stays on the card that still holds its last turn, unless that card is busy
enough that reading the prompt again on the other one is faster (`G9_CARDS_SHARE`).

- The model and the context have to fit one card: for two 16 GB cards, or a model over 32 GB, use the layer split.
- In 2.1.3 at 190 W, 8 Qwen4 chats wrote 567 tok/s in total.
- One chat alone runs at one card's speed, and so does reading one long prompt (the layer split reads it faster).
- Qwen3.8-27B and Qwen4-35B-A3B; only Qwen4 has been tested. Not together with `G9_SPLIT` or `G9_TSPLIT`.

## Row split (`G9_RSPLIT`, opt-in, Qwen4, Agnes and NemoChonk)

```
docker run ... -e G9_RSPLIT=0,1 ...         # Qwen4-35B-A3B, Agnes 3.1 Flash or NemoChonk: both cards work on every token
```

Both cards run every layer together. Each matrix is cut by its output rows and each card keeps half of the attention and
GDN heads, so every number is computed on one card with the one-card arithmetic and the halves are exchanged whole: the
replies are the one-card replies, byte for byte. The small hyper-connection mixers, the router, the shared experts and the
MTP block's experts run on both cards. Where one card can reach the other's memory, part of the exchange goes
straight there; otherwise it all goes through host memory (`G9_RS_P2P=0` forces that).

Two MI50 32 GB, 2.2.0, MTP 4: 181.6 tok/s on chat, 220.0 on code and 328.3 on edits ([test details](../bench/2.2.0.md)). It needs
two 32 GB cards.

Against one card, in 2.1.3 at 190 W: an 8K prompt was read about 21 % faster (1717 to 2073 tok/s), edits were written 28 % faster
(305 to 390 tok/s) and chat 19 % faster (159 to 189 tok/s).

- Qwen4-35B-A3B (with separate MTP head and several slots), [Agnes 3.1 Flash](../models/agnes-3.1-flash/README.md) Q4_K_M and [NemoChonk Nano 95B-A7B](../models/nemochonk/README.md) (one slot, with optional MTP sidecar).
- On NemoChonk, `G9_RSPLIT=0,1` halves attention heads, GDP heads, FFN/expert widths and the output head across both cards (including the MTP sidecar), with graph-safe all-reduces using the same `G9_RS_P2P` / host-memory exchange. This fits UD-IQ2_XXS on two 16 GB cards and larger quants such as UD-Q4_K_XL + MTP on two 32 GB cards.
- Works with the DFlash2 drafter (`--dflash`) on Qwen4 too.
- Not together with `G9_SPLIT`, `G9_TSPLIT` or `--cards`.
- Since 2.2.3, a card that waits 30 seconds for the other stops the server with [an error that names the card](troubleshooting.md#a-gpu-kernel-gave-up-waiting).
- Since 2.2.2, Ruby checks for a disconnect during `forward_n` prompt processing. A retry can reuse the processed prefix ([#57](https://github.com/G0ldd1/ruby-gfx906/issues/57)).
- The fit check counts each card’s KV rows and recurrent state separately. Both cards must have enough free memory ([#79](https://github.com/G0ldd1/ruby-gfx906/issues/79)).
- `G9_RS_PF`, `G9_RS_OUT` and `G9_RS_FFN3` default to off. See [two-GPU settings](env.md#two-gpus).

## Tensor split (opt-in)

```
docker run ... -e G9_TSPLIT=0,1 ...         # Qwen3.8-27B: half of every layer on card 0, half on card 1
```

Each card reads half of every weight matrix, so a single chat decodes faster on the dense Qwen3.8-27B (UD-IQ3_XXS,
MTP 1: 55.7 tok/s on one card, 74.7 with the tensor split, 1.34x; same session, 2026-12-09). The two halves are added
after every layer, so the replies are not byte-identical to one card; the release checks hold it to the same KLD bound
as one card, MTP equal to plain decode, and concurrent replies equal to solo ones.

**Not on Qwen4.** Ruby refuses `G9_TSPLIT` with Qwen4-35B-A3B. With two or more slots its replies differed from
solo replies (and with eight, requests failed), and with one slot it was slower than one card (MTP 1: 146.5 vs
151.6 tok/s), since Qwen4 reads only about 3 B parameters a token and the extra synchronisation outweighs the halved
reads. Use the row split (two 32 GB cards) or the layer split for Qwen4; what's planned is in [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24).

**16 GB cards:** use the layer split. It is the mode the release gate checks on two cards capped at 16 GB, its replies
match one card, and it fits Qwen4 UD-Q4_K_XL on two 16 GB cards. The tensor split is not available for Qwen4 and
has not been tested with 16 GB limits.

**PCIe link:** the layer split passes only a small activation between the cards at the cut, so a slower link barely
matters. A user report on 2 × Radeon Pro VII 16 GB at PCIe 3.0 x8 each (150 W) measured Qwen4-35B-A3B prefill at
2,116–2,141 tok/s on a 21k-token prompt, in the same range as PCIe 4.0 x16. Measure prefill with a warm page cache:
the first prompt after the model files were pushed out of RAM is slower (1,348 tok/s in that report).
