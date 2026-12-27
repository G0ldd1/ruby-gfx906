# Source

| Folder | What it holds |
|---|---|
| [`models/qwen3.8-27b/`](models/qwen3.8-27b) | Qwen3.8-27B and Qwen3.5 forward pass: Gated DeltaNet, attention, MTP, images |
| [`models/qwen4-35b-a3b/`](models/qwen4-35b-a3b) | What Qwen4-35B-A3B adds to that pass: MoE, hyper-connections, sparse attention, row split, DFlash2 |
| [`models/inkling-2-mini/`](models/inkling-2-mini) | Inkling 2 Mini forward pass: convs, depth attention, MoE |
| [`models/muse-glimmer/`](models/muse-glimmer) | Muse Glimmer 1.5 30B: `glimmer.hip` is the forward pass, the three KV cache formats (`f16`, `f16-q8_0`, `q8_0`) and HIP-graph decode; `dflash2.hip` is the DFlash-2 drafter, its compact body and head, and the depth that adapts between 3 and 15 drafts; `gl_w4.hip` is the `G9_GL_W4` verify and decode path; `glimmer_ts.h` and `tsplit.inc` split it over two cards |
| [`models/nemotron-cascade3/`](models/nemotron-cascade3) | Nemotron-Labs-Cascade-3-30B-A3B forward pass in `cascade.hip`: packed DP4A decode, HIP-graph replay and grouped MoE prefill |
| [`models/nemochonk/`](models/nemochonk) | NemoChonk-Nano-95B-A7B: `nemochonk.hip` is the forward pass (indexed MQA, GDP, the indexer on the GPU), `nemochonk_config.cpp` reads the file's geometry and plans its weight layouts and memory, `nemochonk_mtp.hip` drives the depth-1 MTP verifier and its rollback |
| [`models/flint/`](models/flint), [`models/clef/`](models/clef) | The experimental Flint 40B and Clef-2 |
| [`models/qwen3-embed/`](models/qwen3-embed) | Qwen3 embedding and reranker models |
| [`kernels/`](kernels) | Shared GPU kernels: decode matvecs for the GGUF quant types (`mv.hip`, `mv_row.inc`, `mv_fast.inc`), `mv_wide.inc` for a 5 to 8 column draft check in one launch, MoE expert kernels (`mv_mmq.inc`), int8 prefill GEMMs (`gemm.hip`) and `gemm_skinny.inc` for a GEMM with few rows |
| [`core/`](core) | GGUF reader, model config, lossless weight repacking, memory fit check and planner, state checkpoints, device helpers, and `dgraph.hip` for the HIP graphs every engine replays a step through (`G9_GRAPH`) |
| [`text/`](text) | Tokenizer, chat templates and sampler (through llama.cpp's CPU code), and the CPU image encoder |

The programs that use them (server, KLD gate, command-line generation, tests) are in [`../tools/`](../tools).
Results per model, and how to reproduce them, are in [`../models/`](../models).
