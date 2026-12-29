# tests/lib.sh: helpers for tests/release.sh (sourced)
PORT=${G9_TEST_PORT:-18190}
# G9_GATE_LABEL: this run's container label and name prefix (two gate jobs at once, one a GPU, each its own)
TLAB=${G9_GATE_LABEL:-1}; TPRE=ruby-test${G9_GATE_LABEL:+-$G9_GATE_LABEL}
UNIT="g9-fast-test g9-iq3-items-test g9-read-order-test g9-read-cuts-test g9-sampler-test g9-release-units g9-clef-test g9-api-test g9-stream-test g9-inkstream-test g9-inktools-test g9-grammar-test g9-q4tools-test g9-q4fuzz g9-q4bool-test g9-loader-test g9-native-runtime-test g9-responses-ws-test g9-pipe-test g9-fit-test"
FAILS=0
# G9_GATE_PART: only these parts of the gate run, "A,B,T" (unset: all), so one gate can be many small jobs on two cards.
# A B C M R as the layers; D agent, SDKs, chat; T tools.py ("T:1/2": half its requests, judged by tools_merge.py); E G H;
# IE edits with slots, IS soak a model; IL long prompt, I4 I8 soaks, IA agents, ID desk, IK checkpoint spill; S.
part() { [ -z "${G9_GATE_PART:-}" ] || [[ ",$G9_GATE_PART," == *",$1,"* || ",$G9_GATE_PART," == *",$1:"* ]]; }
TPART=$(echo ",${G9_GATE_PART:-}," | grep -oE ",T:[0-9]+/[0-9]+," | tr -d ",T:")

res() {   # res NAME PASS|FAIL DETAIL: a FAIL that tests/waivers.txt lists (unexpired) becomes WAIVED
  local name=$1 st=$2 w; shift 2; local d="$*"   # w local: the D and E loops call res inside their own "for w"
  if [ "$st" = FAIL ] && w=$(waiver "$name"); then st=WAIVED; d="$d [waiver: $w]"; fi
  [ "$st" = FAIL ] && FAILS=$((FAILS + 1)) && echo 1 >> "$OUT/.fails"
  printf '%-6s %s: %s\n' "$st" "$name" "$d" | tee -a "$OUT/SUMMARY.txt"
  python3 -I -c 'import json,sys; print(json.dumps({"check": sys.argv[1], "status": sys.argv[2], "detail": sys.argv[3]}))' "$name" "$st" "$d" >> "$OUT/results.jsonl"
}
waiver() {   # "check  YYYY-MM-DD(expiry)  reason" lines; prints the reason of an unexpired match
  [ -f "$T/waivers.txt" ] || return 1
  awk -v c="$1" -v today="$(date +%F)" '$1 == c && $2 >= today { $1 = ""; $2 = ""; sub(/^ +/, ""); print; f = 1; exit } END { exit !f }' "$T/waivers.txt"
}
# A check program's lines count only when it also ended properly: a crash, a timeout or an empty log is a FAIL by itself.
ended() {   # ended NAME LOG EXIT
  local name=$1 log=$2 rc=$3
  if ! grep -qE '^(PASS|FAIL) ' "$log" 2>/dev/null; then res "$name" FAIL "no results, exit $rc ($(basename "$log"))"
  elif [ "$rc" -ge 124 ] || { [ "$rc" != 0 ] && ! grep -q '^FAIL ' "$log"; }; then res "$name" FAIL "stopped before its end, exit $rc ($(basename "$log"))"; fi
}
checks() {   # checks NAME LOG PREFIX COMMAND...: run it, report its lines as PREFIX<check>, and that it ended
  local name=$1 log=$2 pre=$3 rc st c detail; shift 3
  "$@" > "$log" 2> "$log.err" < /dev/null; rc=$?
  while read -r st c detail; do res "$pre$c" "$st" "$detail"; done < <(grep -E '^[A-Z]+ ' "$log")
  ended "$name" "$log" "$rc"
}
layer() { echo "-- $1. $2" | tee -a "$OUT/SUMMARY.txt"; }
finish() {
  docker ps -aq --filter label=ruby.test=$TLAB | xargs -r docker rm -f > /dev/null 2>&1
  local n; n=$( [ -f "$OUT/.fails" ] && wc -l < "$OUT/.fails" || echo 0)
  echo "== $(date '+%F %T') $([ "$n" = 0 ] && echo "GATE PASS" || echo "GATE FAIL: $n failed checks")" | tee -a "$OUT/SUMMARY.txt"
  rm -f "$OUT/.fails"; [ "$n" = 0 ]; exit $?
}
trap 'docker ps -aq --filter label=ruby.test=$TLAB | xargs -r docker rm -f > /dev/null 2>&1' EXIT

models_dir() { [ -f scripts/local.env ] && . scripts/local.env; echo "${G9_MODELS:-${G9_MOUNT:-$HOME/models}}"; }
models_conf() { if [ -f "$T/models.local" ]; then cat "$T/models.local"; else cat "$T/models.conf"; fi; }

gpu_card() {   # sysfs dir of this job's GPU (the first one in ROCR_VISIBLE_DEVICES; else card of GPU 0)
  local u=${ROCR_VISIBLE_DEVICES%%,*} c
  for c in /sys/class/drm/card[0-9]*/device; do
    [ -f "$c/gpu_busy_percent" ] || continue
    if [ -z "$u" ] || [ "GPU-$(cat "$c/unique_id" 2>/dev/null)" = "$u" ]; then echo "$c"; return; fi
  done
}
gpu_clean() {   # no test containers left, VRAM back under 1 GB (waits up to 60 s: freeing is a little late)
  local c u i; c=$(gpu_card)
  if [ -n "$(docker ps -aq --filter label=ruby.test=$TLAB)" ]; then res "clean.$1" FAIL "test containers still there"; return 1; fi
  [ -n "$c" ] || { res "clean.$1" FAIL "cannot find this job's GPU in sysfs"; return 1; }
  for i in $(seq 60); do u=$(cat "$c/mem_info_vram_used"); [ "$u" -lt 1000000000 ] && return 0; sleep 1; done
  res "clean.$1" FAIL "VRAM in use: $((u / 1048576)) MB on $(basename "$(readlink -f "$c")")"; return 1
}
srv_start() {   # srv_start NAME MODELDIR FILE [ENV=VAL ...]: a named, labelled server on 127.0.0.1:PORT; waits for ready
  local name=$1 d=$2 f=$3 e="" i want=""; shift 3
  for i in "$@"; do case "$i" in EXPECT_MTP=*) want=${i#*=} ;; *) e="$e -e $i" ;; esac; done   # EXPECT_MTP=N: for mtp_head below, not the server
  docker rm -f "$TPRE-$name" > /dev/null 2>&1
  docker run -d --name "$TPRE-$name" --label ruby.test=$TLAB --device=/dev/kfd --device=/dev/dri --group-add video \
    --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined ${SRV_DOCKER:-} -p 127.0.0.1:$PORT:8080 \
    -v "$d:/models:ro" ${SRV_VOL:-} -e MODEL="$f" -e CTX=${G9_TEST_CTX:-32768} $e "$IMG" > /dev/null || return 1
  SRV_S=0
  for i in $(seq 300); do
    docker logs "$TPRE-$name" 2>&1 | grep -q "g9-server: .* on http://" && { [ -z "$want" ] || mtp_head "$name" "$want"; return 0; }
    [ "$(docker inspect -f '{{.State.Running}}' "$TPRE-$name" 2>/dev/null)" = true ] || return 1
    sleep 2; SRV_S=$((SRV_S + 2))
  done
  return 1
}
# EXPECT_MTP=N on a model's line of models.conf: its servers must load an MTP head and draft N tokens a cycle, else every check
# on them runs without MTP and still passes (Flash-Next, 18 Dec: 23 server logs said "MTP head: none"). The check is named
# after the server, not the model: ruby-do then keeps it a FAIL for a model that is new to the gate (its other first FAILs WARN).
mtp_head() {   # mtp_head SERVER N
  local l h m; case "$1" in *-prev) return 0 ;; esac
  l=$(docker logs "$TPRE-$1" 2>&1); h=$(grep -am1 -o "MTP head: [^|]*[^| ]" <<< "$l"); m=$(grep -a "g9-server: .* on http://" <<< "$l" | grep -oE "mtp [0-9]+" | tail -1)
  if [[ -n "$h" && "$h" != "MTP head: none"* && "$m" = "mtp $2" ]]; then res "P.$1.mtp-head" PASS "$h, $m"
  else res "P.$1.mtp-head" FAIL "models.conf expects a head at depth $2; the server says ${h:-no MTP head line}, ${m:-no depth} ($1-server.log)"; fi
}
sw_args() { local i; for i in "$@"; do case "$i" in EXPECT_MTP=*) ;; *) printf ' -e %s' "$i" ;; esac; done; }   # a model line's switches as docker arguments
# the cards a run used, from its log, against the model line's switches (until 18 Dec g9-gen and g9-kld did not get them: the
# two-card entries' G ran on one card, unnoticed). Named like mtp-head: a FAIL stays a FAIL in ruby-do for a new model too.
card_layout() {   # card_layout CHECK "SWITCHES" LOG...
  local c=$1 want="one card" f got bad="" n=0; case " $2 " in *" G9_RSPLIT="*) want="row split" ;; *" G9_TSPLIT="*) want="tensor split" ;; *" G9_SPLIT="*) want="layer split" ;; esac; shift 2
  for f in "$@"; do
    [ -s "$f" ] || continue; n=$((n + 1))
    got=$(grep -aoE "^g9: (row|tensor|layer) split: (half|layers)" "$f" | head -1 | grep -oE "(row|tensor|layer) split"); got=${got:-one card}
    [ "$got" = "$want" ] || bad="$bad, $(basename "$f"): $got"
  done
  if [ $n = 0 ]; then res "$c" FAIL "no logs to read the card layout from"
  elif [ -z "$bad" ]; then res "$c" PASS "$want in $n logs"
  else res "$c" FAIL "models.conf says $want$bad"; fi
}
srv_stop() { docker logs "$TPRE-$1" > "$OUT/$1-server.log" 2>&1; docker rm -f "$TPRE-$1" > /dev/null 2>&1; pauses "$1"; }
# the server's own "slow step" lines (a step of the writing chats over 250 ms; the Qwen engines log them): one over 1.5 s
# fails. Not judged under the memory limit of I-ckpt, which starves the server on purpose.
pauses() {
  local l="$OUT/$1-server.log" m n; grep -aq "g9-server: .* on http://" "$l" || return 0
  case "$1" in *-prev|*-I-ckpt) return 0 ;; esac
  n=$(grep -ac "slow step:" "$l"); m=$(grep -a "slow step:" "$l" | grep -oE ", [0-9]+ ms \(" | grep -oE "[0-9]+" | sort -n | tail -1); m=${m:-0}
  if [ "$m" -gt 1500 ]; then res "P.$1.pauses" FAIL "$n slow steps, the longest $m ms ($1-server.log)"; else res "P.$1.pauses" PASS "$n slow steps, the longest $m ms"; fi
}
