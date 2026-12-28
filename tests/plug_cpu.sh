#!/bin/bash
# tests/plug_cpu.sh OUT: the plug-in point's tests on the CPU, one PASS / FAIL line each for tests/release.sh (layer EP).
# It builds the CPU test server and runs tests/testbed/plug.py with a made-up engine. No GPU and no ROCm; the model file is
# read for its tokenizer and chat template only.
set -u
OUT=$1; T=$(cd "$(dirname "$0")" && pwd)
M=${PLUG_MODEL:?set PLUG_MODEL to the Qwen4 GGUF}
if [ ! -f "$M" ]; then echo "FAIL EP.model no file $M"; exit 1; fi
if ! bash "$T/testbed/build.sh" > "$OUT/EP-build.log" 2>&1; then echo "FAIL EP.build the CPU test server did not build (EP-build.log)"; exit 1; fi
timeout 900 python3 -B "$T/testbed/plug.py" --model "$M" > "$OUT/EP-plug.txt" 2>&1; rc=$?
sed -nE 's/^(PASS|FAIL)  ([a-z0-9-]+) \(([0-9.]+ s)\).*/\1 EP.\2 \3 (EP-plug.txt)/p' "$OUT/EP-plug.txt"
n=$(grep -cE '^(PASS|FAIL)  ' "$OUT/EP-plug.txt"); want=$(grep -c '^@check$' "$T/testbed/plug.py")
if [ "$n" = "$want" ] && [ $rc -le 1 ]; then echo "PASS EP.complete $n of $want checks ran"; else echo "FAIL EP.complete $n of $want checks ran, exit $rc (EP-plug.txt)"; fi
