# Qwen4 image input

Start Ruby with the Qwen4 model and its matching BF16 vision projector:

```sh
G9_PLE=/path/to/MODEL-ple.gguf build/bin/g9-server /path/to/MODEL-trunk.gguf \
  --ctx 131072 --kv f16 --mtp 2 --no-think \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-BF16.gguf
```

The example uses the Japanese-tuned MXFP4 model with a split PLE file.
With Ruby's Docker entrypoint, `MMPROJ` can supply the same projector
path inside the container. The server accepts PNG or JPEG attachments
as base64 data URLs in OpenAI-compatible `image_url` content parts. See
the [client examples](clients.md) for the request format.

OpenCode can send an image attachment through the custom OpenAI-compatible
provider. The selected model needs `image` in its input capabilities.
OpenCode v2 accepts `"capabilities": {"input": ["text", "image"]}` in
the model's entry in `opencode.json` when an explicit override is needed.

The encoder runs on the card when there is room, else on the CPU. The Qwen4 image prefill uses the model's
PLE image token for each embedding row and applies the encoder's
M-RoPE grid in both attention and the QSA indexer. MTP also consumes
the image rows before generating text. Repeated images can reuse the
encoder output and matching prompt prefixes while Ruby is running.

## GPU image encoder

Configure the existing build directory with ggml's HIP backend, then
rebuild the server. Run these commands in the same ROCm environment used
to configure the build directory.

```sh
cmake -S . -B build -DGGML_HIP=ON
cmake --build build --target g9-server
```

With `--mmproj`, the vision encoder and projector run on the card since 2.2.6
when there is room. `G9_VISION_GPU=0` always uses the CPU and `G9_VISION_GPU=1`
always the card. The card's output is 0.1 to 0.3 % from the CPU's for Qwen4's F16
projector (5.7 to 21 % before 2.2.6), so a reply can be worded differently
([#173](https://github.com/G0ldd1/ruby-gfx906/pull/173)). That took longer in 2.2.6; since 2.2.7 encoding is fast again
([#180](https://github.com/G0ldd1/ruby-gfx906/pull/180)).
The default, `G9_VISION_GPU=auto`, uses the GPU when, after the model is loaded, the free
VRAM holds the projector file plus about 2 GB, else the CPU with a note in the log
(with Docker, `-e G9_VISION_GPU=1`). `GGML_HIP` controls which backend
is built, and defaults to `OFF` in a fresh build; without it the encoder
runs on the CPU. Image loading and preprocessing still run on the CPU.
Ruby logs the encoder backend and the time spent encoding uncached
images separately from the full image preparation time.

On one MI50, the GPU encoder used at most 925 MiB more VRAM (a
2048×2048 image, the largest Qwen3-VL input), and cut the time to first
token on an image 4 to 15 times (measured before 2.2.6):

| Model | Image | CPU encoder | GPU encoder |
|---|---|---:|---:|
| Qwen4-35B-A3B Q4_K_XL | 512×512 | 7.3 s | 0.53 s |
| | 1024×1024 | 22.5 s | 1.6 s |
| | 1920×1080 | 58.7 s | 3.8 s |
| Qwen3.8-27B IQ3_XXS | 512×512 | 5.5 s | 1.3 s |
| | 1024×1024 | 22.2 s | 4.1 s |
| | 1920×1080 | 51.1 s | 8.6 s |

### gfx906 head-dimension-72 Flash Attention

The encoder has an attention kernel of its own on gfx906 (`G9_VISION_ATTN`,
on by default), and the setting below has no effect beside it. It is for
`G9_VISION_ATTN=0`.

With the HIP image encoder enabled, set `G9_VISION_FA72=1` before
starting Ruby to use the gfx906 specialization of the 72-dimensional
tile kernel. Set it to `0` or leave it unset to use the original path.
In Docker, pass `-e G9_VISION_FA72=1`. The tuned path applies to unmasked,
single-image attention with equal query and key lengths of at least
4,096 patches, head dimension 72, FP32 queries, and FP16 keys and
values. It removes mask and attention-sink handling from the compiled
kernel, and preserves the reference tile geometry and key splits. The
first tuned launch is logged as `G9_VISION_FA72`.

## MI50 verification

On one MI50 32 GiB, tested the Qwen4 MXFP4 trunk and split PLE at a
131,072-token context with F16 KV and greedy sampling. MTP widths 0
and 2 gave the same responses in all of these cases:

| Input | Response |
|---|---|
| Red triangle | `red triangle` |
| Blue circle | `blue circle` |
| Red triangle and blue circle in one turn | `Red triangle, blue circle` |
| Follow-up to the red triangle image | `The symbol is a red triangle.` |
| Alternate follow-up from the same image turn | `red triangle` |
| Blue circle after a long text prefix (2,947 prompt tokens) | `blue circle` |

The alternate follow-up restored 305 cached tokens at both widths,
including the image. The long-prefix case put the image beyond the
2,051-token threshold for QSA block selection. These were functional
checks with synthetic images.

OpenCode 2.4.2's session API attached a PNG to a prompt using the
`ruby/Qwen4-35B-A3B` provider and returned a reply identifying a
blue circle. Ruby recorded one image in the request and used MTP
width 2 for generation. The response also included a tool-call block
as plain text.

### MI50 CPU and GPU encoder A/B

Measured on 2026-12-06 with the same HIP-enabled Ruby binary and BF16
projector in both conditions, using a 131,072-token context, F16 KV,
and MTP width 2. Each condition started a fresh server and submitted
the same two PNG files in the same order. Both images were uncached.
Encoder times are from `mtmd_encode_chunk`. The VRAM peak is device-wide
usage sampled every 10 ms during each request.

| Image | CPU encode | MI50 encode | Speedup | CPU peak VRAM | MI50 peak VRAM |
|---|---:|---:|---:|---:|---:|
| 512 × 512 | 990.0 ms | 496.1 ms | 2.0× | 24.62 GiB | 25.70 GiB |
| 1920 × 1080 | 20,148.6 ms | 2,326.4 ms | 8.7× | 24.68 GiB | 25.96 GiB |

At 1920 × 1080, the full HTTP request took 26.20 s with CPU encoding
and 8.31 s with MI50 encoding. The highest observed VRAM usage was
1.28 GiB greater with MI50 encoding. Both modes identified the red
triangle and blue circle with the same responses.

### MI50 head-dimension-72 Flash Attention A/B

Measured on 2026-12-06 with the same MI50, HIP binary, FP16 `--mmproj`,
and 1920 × 1080 blue-circle PNG. Both settings used a 131,072-token
context, F16 KV, and MTP width 2. Each trial used a fresh server, with
a separate 512 × 512 image for warm-up. The 1920 × 1080 image was
uncached. The trial order was off, on, on, off.

| Metric | `G9_VISION_FA72=0` | `G9_VISION_FA72=1` | Change |
|---|---:|---:|---:|
| Image encoder, server mean | 1,983.7 ms | 1,923.2 ms | −3.05% |
| Language-model prefill, server mean | 5,942.7 ms | 5,951.4 ms | +0.15% |
| Full HTTP request, mean | 7,998.6 ms | 7,921.6 ms | −0.96% |
| Isolated Attention at 8,160 patches and 16 heads, median of 7 | 50.994 ms | 48.779 ms | −4.34% |

The isolated Attention benchmark used synthetic tensors with the same
shape. Its 9,400,320 FP32 outputs matched bit for bit. On the real
image, all 4,177,920 image embedding values and all 248,320 logits
from the first generation step also matched bit for bit. All four
server trials returned `blue circle`.
