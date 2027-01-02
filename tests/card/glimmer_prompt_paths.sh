#!/bin/bash
# Muse Glimmer: a prompt read by the GEMMs against the same prompt token by token (--check-pf), on the prompt paths a setting reaches.
# One card, about three minutes. From the tree: bash tests/card/glimmer_prompt_paths.sh [MODEL]
#   skinny  G9_GEMM_SKINNY=1 left `up` out of SwiGLU (found by randomdreft in #178, fixed there)
#   pfmin   G9_PF_MIN above 512 left the prompt GEMMs without their outlier columns (from #136, found by randomdreft in #178):
#           a prompt above the bound takes the default's path, so its numbers are the default's
set -u
cd "$(dirname "$0")/../.."
G=${1:-/mnt/models/glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf}; rc=0 def=
short="Write one sentence about a lighthouse, a storm and the keeper who would not leave, and say why the lamp mattered so much to the ships that passed it that night, when no other light was to be seen for forty miles of open water and broken coast, and the radio had been silent since the morning."
long=$(for i in $(seq 1 80); do echo "Line $i: the keeper wrote $((i * 37 % 101)) ships and $((i * 53 % 97)) lamps in the book."; done)
t() { local l=$1 e=$2 p=$3 o
  o=$(G9_ENV="-v $(dirname "$G"):$(dirname "$G"):ro ${ROCR_VISIBLE_DEVICES:+-e ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES} $e" bash scripts/run.sh timeout -k 10 200 build/bin/g9-gen "$G" -p "$p" -n 1 --ctx 4096 --check-pf 2>&1)
  if [ "$l" = skinny ] && ! grep -qaE "fused skinny launches [1-9]" <<< "$o"; then
    echo "SKIP $l: $(basename "$G") has no such route (an IQ3_S file has: pass one as MODEL)"; return; fi
  o=$(grep -a "^check-pf" <<< "$o" || tail -2 <<< "$o")
  case $o in *PASS*) ;; *) echo "FAIL $l: $o"; rc=1; return;; esac
  if [ "$l" = default ]; then def=$o; elif [ "$l" = pfmin ] && [ "$o" != "$def" ]; then echo "FAIL $l: not the default's numbers: $o"; rc=1; return; fi
  echo "PASS $l: $o"; }
t default "" "$long"
t skinny "-e G9_GEMM_SKINNY=1 -e G9_GEMM_SKINNY_TRACE=1 -e G9_GL_VERIFY_GEMM=1 -e G9_PF_MIN=0" "The keeper of the"   # a few tokens, or the route is not taken
t pfmin "-e G9_PF_MIN=1024" "$long"
exit $rc
