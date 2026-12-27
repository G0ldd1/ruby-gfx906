#!/bin/bash
# scripts/build.sh [targets...]: configure + build in a ROCm gfx906 container (cmake / ninja), at most 8 jobs.
# Same settings as scripts/run.sh (scripts/local.env, G9_MOUNT). The image is G9_BUILD_IMAGE, else G9_IMAGE, else
# ruby-dev: the Dockerfile's dev stage (its ROCm base plus cmake / ninja / ccache), built here on first use.
# ccache (when the image has it; G9_CCACHE=0: off): $G9_CCACHE_DIR (default ~/.cache/ruby-ccache), paths relative to
# G9_MOUNT, so worktrees and fresh checkouts reuse each other's objects.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
IMG=${G9_BUILD_IMAGE:-${G9_IMAGE:-ruby-dev}}
if [ "$IMG" = ruby-dev ] && ! docker run --rm ruby-dev sh -c "command -v ccache" > /dev/null 2>&1; then
  echo "building the ruby-dev image (the Dockerfile's dev stage), once"
  docker build -q --target dev -t ruby-dev . > /dev/null
fi
CCD=${G9_CCACHE_DIR:-$HOME/.cache/ruby-ccache}
mkdir -p build "$CCD"
docker run --rm --user "$(id -u):$(id -g)" -v "$MNT:$MNT" -v "$CCD:$CCD" -w "$ROOT" \
  -e CCACHE_DIR="$CCD" -e CCACHE_BASEDIR="$MNT" -e CCACHE_NOHASHDIR=1 -e CCACHE_COMPILERCHECK=content \
  -e CCACHE_MAXSIZE="${G9_CCACHE_SIZE:-20G}" -e G9_CCACHE="${G9_CCACHE:-1}" "$IMG" bash -c "
  set -e
  command -v cmake > /dev/null && command -v ninja > /dev/null ||
    { echo 'image $IMG has no cmake / ninja: unset G9_BUILD_IMAGE / G9_IMAGE to use ruby-dev, or use an image that has them'; exit 1; }
  L=
  if [ \"\$G9_CCACHE\" != 0 ] && command -v ccache > /dev/null; then
    L='-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache'
  fi
  if [ ! -f build/build.ninja ] || { [ -n \"\$L\" ] && ! grep -q '^CMAKE_HIP_COMPILER_LAUNCHER.*=ccache' build/CMakeCache.txt; }; then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm \$L > build/cmake.log 2>&1 || { tail -40 build/cmake.log; exit 1; }
  fi
  ninja -C build -j8 $*
  if [ -n \"\$L\" ]; then ccache -s | grep -iE 'hits|misses' | tr -s ' ' | head -3 | tr '\n' ' '; echo; fi
"
