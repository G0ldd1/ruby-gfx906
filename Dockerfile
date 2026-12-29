# syntax=docker/dockerfile:1
#
# Ruby: LLM inference for gfx906 (Instinct MI50 / MI60, Radeon VII, Radeon Pro VII).
#
# The base image is a community ROCm 7.14 build that still ships gfx906 kernels (official ROCm has dropped
# gfx906). The host only needs the amdgpu kernel driver, which every recent Linux kernel has; no ROCm install.
#
# Prebuilt (CPU parts for any x86-64 CPU with AVX): docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
# Build (on the machine that will run it; the CPU side is compiled for this CPU):
#   docker build -t ruby .
#
# Run (see docs/quickstart.md):
#   docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
#     --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
#     -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf ruby
#
# Settings are env vars, read by docker/entrypoint.sh: MODEL, CTX, MTP, KV, MMPROJ, SLOTS, PORT, API_KEY, ALIAS, ARGS.
# Model management: docker run ... ruby pull qwen4 | list | serve (docs/models.md).

FROM mixa3607/rocm-gfx906:7.14-complete@sha256:2dfc7673bc16a68ad1b3b72d4e9ec9304f335f8a41c037143e58f1541538b3ae AS toolchain

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# scripts/build.sh image (ruby-dev): the toolchain plus ccache, for builds from a checkout
FROM toolchain AS dev
RUN apt-get update && apt-get install -y --no-install-recommends ccache \
    && rm -rf /var/lib/apt/lists/*

# the engine. RUBY_PORTABLE=ON: CPU parts for any x86-64 CPU with AVX (the published image); the default
# OFF tunes them for the CPU that builds the image.
FROM dev AS build
ARG RUBY_PORTABLE=OFF
ARG BUILD_JOBS=
WORKDIR /opt/ruby
COPY CMakeLists.txt ./
COPY third_party third_party
COPY src src
COPY engines engines
COPY tools tools
RUN --mount=type=cache,target=/root/.cache/ccache \
    CCACHE_DIR=/root/.cache/ccache \
    CCACHE_BASEDIR=/opt/ruby \
    CCACHE_SLOPPINESS=include_file_mtime,time_macros \
    CCACHE_MAXSIZE=10G \
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DGGML_CCACHE=ON \
      -DCMAKE_PREFIX_PATH=/opt/rocm -DRUBY_PORTABLE=${RUBY_PORTABLE} -DG9_GLIMMER_TESTS=OFF \
      -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 \
    && CCACHE_DIR=/root/.cache/ccache \
       CCACHE_BASEDIR=/opt/ruby \
       CCACHE_SLOPPINESS=include_file_mtime,time_macros \
       ninja -C build ${BUILD_JOBS:+-j$BUILD_JOBS} g9-server g9-gen g9-info \
    && CCACHE_DIR=/root/.cache/ccache ccache -s \
    && cp build/bin/g9-server build/bin/g9-gen build/bin/g9-info /usr/local/bin/ \
    && rm -rf build

COPY docker/runtime-files.sh docker/runtime-files.sh
RUN bash docker/runtime-files.sh /runtime

# the image people run: Ubuntu, the programs and the part of ROCm they load. No compiler. To build inside a container, use
# scripts/build.sh (the dev stage above)
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
LABEL org.opencontainers.image.source="https://github.com/G0ldd1/ruby-gfx906" \
      org.opencontainers.image.description="Ruby: LLM inference engine for AMD gfx906 GPUs (MI50, MI60, Radeon VII)" \
      org.opencontainers.image.licenses="MIT"
# ffmpeg / ffprobe: video input (docs/video.md; llama.cpp mtmd decodes video through them). curl: downloads and health checks
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg python3 ca-certificates curl libssl3t64 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=build /runtime/ /
COPY --from=build /usr/local/bin/g9-server /usr/local/bin/g9-gen /usr/local/bin/g9-info /usr/local/bin/
RUN ldconfig
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 ROCM_PATH=/opt/rocm PATH=/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/ruby

# per-model kernel tables, looked up at <exe dir>/../tune
COPY tune /usr/local/tune
COPY docker/entrypoint.sh /usr/local/bin/ruby-entrypoint
COPY docker/healthcheck.sh /usr/local/bin/ruby-healthcheck
# Ruby-Harness, the terminal chat: docker exec -it <container> ruby-harness (or chat)
COPY harness /tmp/ruby_harness
RUN python3 /tmp/ruby_harness/build_pyz.py /usr/local/share/ruby/ruby-harness.pyz && rm -rf /tmp/ruby_harness \
    && chmod +x /usr/local/bin/ruby-entrypoint /usr/local/bin/ruby-healthcheck \
    && ln -s ruby-entrypoint /usr/local/bin/ruby-harness && ln -s ruby-entrypoint /usr/local/bin/chat
# model management (docs/models.md): ruby pull / list / add / remove / serve; the tools (docs/utilities.md): ruby inspect ...
COPY scripts/ruby.py scripts/ruby_router.py scripts/ruby_ops.py scripts/ruby_models_api.py models/manifest.json /usr/local/lib/ruby/
COPY scripts/ruby_kit /usr/local/lib/ruby/ruby_kit
RUN chmod +x /usr/local/lib/ruby/ruby.py && ln -s /usr/local/lib/ruby/ruby.py /usr/local/bin/ruby

# reported by GET /v1/diag (bug reports): docker build --build-arg RUBY_VERSION=2.0.0 --build-arg RUBY_COMMIT=$(git rev-parse --short HEAD)
ARG RUBY_VERSION=dev
ARG RUBY_COMMIT=
ENV RUBY_VERSION=${RUBY_VERSION} RUBY_COMMIT=${RUBY_COMMIT}
ENV HOME=/tmp
EXPOSE 8080
VOLUME /models
# loading a big model takes minutes: failures count once it has answered, or after a quarter of an hour
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 CMD ["ruby-healthcheck"]
ENTRYPOINT ["ruby-entrypoint"]
