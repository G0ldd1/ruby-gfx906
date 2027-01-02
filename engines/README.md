# Engines for one model file

Each folder here is an engine written for one model file on one kind of card, with its own code and licence.
[How to add one](../docs/engine-slot.md). Ruby's own engines are in [`../src/`](../src).

| Engine | For | Option |
|---|---|---|
| [Hotrod](hotrod/README.md) | Qwen4-35B-A3B UD-Q4_K_XL and Agnes 3.1 Flash Q4_K_M on one MI50 32 GB, one chat | `--engine hotrod` |
| [`dory2`](../models/dory2/README.md) | Nemotron-Labs-Dory2.0-4B, text and Omni files, on one gfx906 card, up to 8 chats | starts by itself: Ruby has no other engine for this model |
