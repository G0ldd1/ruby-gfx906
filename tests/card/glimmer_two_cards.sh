#!/bin/bash
# Muse Glimmer on two cards (G9_TSPLIT=0,1), under gpuq --gpus 0,1: the head and the DFlash-2 drafter whole or split give the replies
# of the plain tensor split, byte for byte.
#   tests/card/glimmer_two_cards.sh OUT [MODEL DRAFTER]     3 min: replies    WHAT=state: saved and restored chats too, 20 min more
# "lm draft" is the regression of a crash: the split head, the drafter on one card, on a pair where one card has a 16 GB BAR.
# "both long" is the regression of a hang: the split drafter and a prompt of more than 2,048 tokens.
set -u
cd "$(dirname "$0")/../.."
O=$1; mkdir -p "$O"
G=${2:-/mnt/models/glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf} D=${3:-/mnt/models/glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
[ -n "${GPUQ_JOB:-}" ] || { echo "run this through gpuq"; exit 9; }
P="Write a complete Python program implementing a priority queue with tests. Include every function and test."
bad=0
envs() {
    local x=""
    case $1 in lm) x="-e G9_GL_TS_LM=1" ;; both) x="-e G9_GL_TS_LM=1 -e G9_DFL_TS=1" ;; esac
    export G9_ENV="-v $(dirname "$G"):$(dirname "$G"):ro -e ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES -e G9_TSPLIT=0,1 $x -e G9_TEST_COOL=80 -e G9_PCHUNK=256"
}
say() { echo "$*"; [ "${1:-}" != FAIL ] || bad=1; }
run() {   # LABEL ARGS...
    local l=$1; shift
    bash scripts/run.sh timeout -k 10 "${LIMIT:-600}" "$@" > "$O/$l.out" 2> "$O/$l.log" || say FAIL "$l: exit $?: $(tail -2 "$O/$l.log" | cut -c1-300)"
}
same() { if [ -s "$O/$1.out" ] && cmp -s "$O/base-plain.out" "$O/$1.out"; then say PASS "$1 = plain"; else say FAIL "$1 differs from plain"; fi; }
for m in base lm both; do
    envs $m
    [ $m = both ] || run $m-plain build/bin/g9-gen "$G" --ctx 8192 --temp 0 -n 200 -p "$P"
    run $m-draft build/bin/g9-gen "$G" --ctx 8192 --temp 0 -n 200 -p "$P" --dflash-file "$D"
done
for l in base-draft lm-plain lm-draft both-draft; do same $l; done
# a prompt longer than the drafter's window: the second card used to wait for ever for a part the first one skipped
for m in base lm both; do
    envs $m
    LIMIT=180 run $m-long build/bin/g9-gen "$G" --ctx 8192 --temp 0 -n 60 -f tests/longprompt.txt $([ $m = base ] || echo --dflash-file "$D")
done
for m in lm both; do
    if [ -s "$O/$m-long.out" ] && cmp -s "$O/base-long.out" "$O/$m-long.out"; then say PASS "$m long prompt = plain"; else say FAIL "$m long prompt differs from plain"; fi
done
grep -q "G9_GL_TS_LM=1 (split" "$O/lm-plain.log" || say FAIL "the head was not split"
grep -q "tensor-split" "$O/both-draft.log" || say FAIL "the drafter was not split"
if [ "${WHAT:-}" = state ]; then
    for m in base lm both; do
        envs $m
        run $m-state build/bin/test_glimmer_state "$G" "$D" --n 6500
        grep "  FAIL" "$O/$m-state.out" && say FAIL "$m state"
        grep -q "  ok" "$O/$m-state.out" && say PASS "$m state: $(grep -c "  ok" "$O/$m-state.out") checks" || say FAIL "$m state ran no checks"
    done
fi
exit $bad
