# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/650bb539ba3bc336065efadd/kMhNB7BzPxsPBeg0Kc982.png" alt="Cloudflare" width="20" height="20" align="absmiddle"> Clef-2 experimental decision server

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Weights on GPU <img width="1000" height="0"> | Projector <img width="1000" height="0"> | Context tested <img width="1000" height="0"> | Labels matched <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **Q4_K_M** | 33.01 GB | 20.89 GB | BF16 · 903 MB | 32,768 | 39/39 |

Clef scores supplied choices with one inference at a time. The reference check includes a repeated record. The context, image and video checks ran separately.

The experimental single-card server accepts `Clef-2-Q4_K_M.gguf` and the optional `mmproj-Clef-2-BF16.gguf` from [ggml-org/Clef-2-GGUF](https://huggingface.co/ggml-org/Clef-2-GGUF). It scores allowed options jointly. It cannot generate chat completions. The decoder uses the Qwen4 trunk. The native scoring head uses FP32 GPU projections, attention, normalization and span pooling, plus host lexical lookup and short option reductions.

Start the server with `--clef` as its first argument:

```bash
g9-server --clef Clef-2-Q4_K_M.gguf --ctx 32768 --port 8080
```

It listens on 127.0.0.1 by default (`--host H` sets another address), has no authentication and accepts one inference at a time. In Docker, the default loopback address is inside the container. To reach it from the local host, publish only on host loopback with `-p 127.0.0.1:8086:8086` and pass `g9-server --clef /models/Clef-2-Q4_K_M.gguf --host 0.0.0.0 --port 8086` after the image name. Use a trusted network.

POST a JSON record to `/v1/systemone`. The `--stdin` option accepts one JSON record per line instead.

```json
{"model":"clef-2","state":"There are two apples.","questions":{"fruit":{"type":"noul","instructions":"Does the state mention fruit?"},"count":{"type":"choice","instructions":"How many apples?","criteria":{"one":"1","two":"2"}}}}
```

The score type takes a list of levels. Field order is preserved. Choice options are sorted by key. Input over the selected limit is truncated in the state, keeping all schema fields. The implementation accepts at most 128 fields and 256 options total. Each `noul` counts as two options. Each choice key or score level counts as one. The entire schema must still fit the selected context. Rejected records produce a short diagnostic without the submitted text. Confidence follows the Cloudflare reference (maximum option probability). Some llama.cpp versions normalize confidence differently.

For inline base64 images and videos, supply `--mmproj` with the matching Clef projector and set `G9_VISION_GPU=1` to require GPU encoding. The optional images and videos arrays accept base64 strings or matching data URLs. No filesystem or network media retrieval is supported. Video needs ffmpeg and ffprobe. The HTTP body limit is 4 MiB.

The diagnostic scripts `tests/clef_records.py` and `tests/clef_long.py` take the server executable and GGUF paths. `tests/clef_media.py` additionally needs the projector path. The latter uses simple color fixtures. These are smoke checks, not broad visual or probability validation. Multi-card execution and ordinary chat flags are unsupported.

The separate development build matched 39 of 39 reference labels including a repeated record. It also passed HTTP, invalid input, concurrent caller, image, video and reset checks. Concurrent callers share one inference at a time.

Thanks to @tolylee for demonstrating hidden-state extraction and a CPU decision head in the [phase-zero prototype](https://github.com/G0ldd1/ruby-gfx906/discussions/46). The native implementation uses the [Cloudflare joint schema formulation](https://huggingface.co/Cloudflare/clef-2) and ggml-org head layout.


For the larger schema checks, run `python3 tests/clef_records.py /path/to/g9-server /path/to/Clef-2-Q4_K_M.gguf --limits` on a card with room for a 32,768-token context. This checks explicit binding to 127.0.0.2, the HTTP boundaries, rejection messages and repeatability. Omit `--limits` for the default 127.0.0.1 smoke test.

Thanks to [@tolylee](https://github.com/tolylee) for the larger schemas, bind address option and rejection diagnostics in [#85](https://github.com/G0ldd1/ruby-gfx906/pull/85).
