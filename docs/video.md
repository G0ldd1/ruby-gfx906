# Video input

From 2.2.1, use `video_url` for videos. A video passed as `image_url` returns HTTP 400. Send the video as a data URL or use a file under the configured `--video-dir`. Remote URLs and playlists are unsupported. Common containers include MP4, WebM, Matroska and AVI. See the [security notice](security-2.2.1.md).

When adding or removing images in a chat, keep the shared text unchanged so Ruby can reuse that prefix.

Qwen4-35B-A3B, Qwen3.8-27B and [Qwen3.5 9B and 4B](../models/qwen3.5/README.md) read videos in g9-server. Use `--mmproj` with the projector for that model and size.

```json
{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,...", "fps": 1.0, "max_frames": 32}}
```

- `url`: a base64 `data:` URL, or a file path under the server's `--video-dir` (other paths are refused).
- `fps` (default `--video-fps`, 2) and `max_frames` (default `--video-max-frames`, 64; at most 768): per request.
- Needs `ffmpeg` and `ffprobe` on the server's PATH (the decoder is llama.cpp mtmd's subprocess one).
  `GET /v1/models` says whether video works: `data[0].meta.video` (with `--mmproj` only:
  `{"vision": true, "video": bool, "video_fps": F, "video_max_frames": N}`).

How a clip becomes a prompt (`src/text/video.cpp`), as Qwen3-VL's video processor and llama.cpp mtmd do:
frames `round(linspace(0, frames - 1, n))` with `n = int(seconds x fps)`, at least 4 (or all), at most `max_frames`;
one frame size for all of them (the processor's `smart_resize` over the whole clip); frames go through the encoder two
at a time (temporal patch 2), each pair after a `<T.T seconds>` text (the pair's middle time). A pair is an image to the
language model (one M-RoPE time position, rows x columns). If the frames would not fit in the context
(ctx - 1024 tokens), fewer are taken. At 2 fps and 768 frames the prompt is the same as llama.cpp mtmd's, encoder rows
included (`g9-video-test`, CPU).

Cost: a 640x360 clip is 220 tokens a pair; 8 s at 2 fps is 8 pairs, ~1850 prompt tokens.
