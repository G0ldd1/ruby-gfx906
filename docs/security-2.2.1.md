# Security notice for Ruby media requests

Ruby 2.2.1 restricts which FFmpeg protocols and input formats the server can use when processing images and videos. With media enabled, earlier versions could pass request-controlled input to FFmpeg or FFprobe without those restrictions. A caller with access to the API could cause the server to make network requests or read certain local media files within the server process's permissions.

**Affected releases** — Ruby 2.0, 2.0.1, 2.1.0, 2.1.1, 2.1.2, 2.1.3, and 2.2.0 when media processing is enabled. Earlier sources for 1.0.0 and 1.1.1 through 1.1.8 contain the same image-to-video fallback. Those older builds can be affected if built with subprocess video support, run with a media projector, and have FFmpeg and FFprobe available.

**What to do** — Update to Ruby 2.2.1. Until you can update, disable media processing or restrict access to callers you trust.

The patch limits both the protocols and the formats available to the decoder. Explicit video requests still accept supported video formats and approved files under a configured `--video-dir`. Image requests use the still-image path.

Thanks to Ranga-Prasath-22 for the [upstream llama.cpp buffer-input fix](https://github.com/ggml-org/llama.cpp/pull/35296).
