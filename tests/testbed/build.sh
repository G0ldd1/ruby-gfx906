#!/bin/bash
# tests/testbed/build.sh: build the CPU test server (build-testbed/g9-testbed) in the machine's build queue. No GPU, no ROCm.
set -euo pipefail
cd "$(dirname "$0")/../.."
q=${BUILDQ:-$HOME/LLMs/gfx906-tooling/buildq/buildq}
run=(); [ -x "$q" ] && run=("$q" -n api81-testbed -p 10 --)
j=${JOBS:-12}
"${run[@]}" nice -n 10 bash -c "cmake -G Ninja -S tests/testbed -B build-testbed > build-testbed.log 2>&1 && ninja -C build-testbed -j $j g9-testbed >> build-testbed.log 2>&1" ||
    { grep -m 30 -E 'error|Error|undefined' build-testbed.log; tail -5 build-testbed.log; exit 1; }
ls -la build-testbed/g9-testbed
