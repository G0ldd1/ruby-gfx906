# Source

| Folder | What it holds |
|---|---|
| [`models/qwen3.8-27b/`](models/qwen3.8-27b) | Qwen3.8-27B and Qwen3.5 forward pass: Gated DeltaNet, attention, MTP, images |
| [`models/qwen4-35b-a3b/`](models/qwen4-35b-a3b) | What Qwen4-35B-A3B adds to that pass: MoE, hyper-connections, sparse attention, row split, DFlash2 |
| [`models/inkling-2-mini/`](models/inkling-2-mini) | Inkling 2 Mini forward pass: convs, depth attention, MoE |
| [`models/muse-glimmer/`](models/muse-glimmer) | Muse Glimmer 1.5 forward pass, its DFlash-2 drafter and the two-card tensor split |
| [`models/nemochonk/`](models/nemochonk) | NemoChonk Nano 95B-A7B forward pass and its MTP head |
| [`models/nemotron-cascade3/`](models/nemotron-cascade3) | Nemotron Cascade-3 forward pass: Mamba and attention layers, MoE |
| [`models/flint/`](models/flint), [`models/clef/`](models/clef) | The experimental Flint 40B and Clef-2 |
| [`models/gemma4/`](models/gemma4) | Gemma 4 26B-A4B forward pass: sliding and global attention, MoE beside a dense FFN, its MTP drafter |
| [`models/qwen3-embed/`](models/qwen3-embed) | Qwen3 embedding and reranker models |
| [`kernels/`](kernels) | Shared GPU kernels: decode matvecs for the GGUF quant types (`mv.hip` picks and launches them; `mv_row.inc`, `mv_fast.inc`, `mv_generic.cuh`, built by type in `mv/`), MoE expert kernels (`mv_mmq.inc`), int8 prefill GEMMs (`gemm.hip`) |
| [`core/`](core) | GGUF reader, model config, lossless weight repacking, memory fit check and planner, state checkpoints, device helpers |
| [`engine/`](engine) | The plug-in point for engines written for one model file ([docs](../docs/engine-slot.md)) |
| [`text/`](text) | Tokenizer, chat templates and sampler (through llama.cpp's CPU code), and the CPU image encoder |

The programs that use them (server, KLD gate, command-line generation, tests) are in [`../tools/`](../tools).
Results per model, and how to reproduce them, are in [`../models/`](../models).
