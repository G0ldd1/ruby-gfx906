# tests/solo.sh, sourced by release.sh. Layer SO: the models with a short set of their own (tests/solo.conf: NemoChonk, Nemotron Cascade-3, Agnes, Dory 2.0).
# Their server checks (solo_server.py), tool calls at temperature 0 (tools.py --quick) and a short KLD against llama.cpp.
# The first two have one slot and no images, so the other layers' slot, golden-reply and vision checks do not apply to them.
# Agnes runs on the Qwen4 kernels, which those layers cover.
[ -x build/bin/g9-kld ] || bash scripts/build.sh g9-kld > "$OUT/SO-build.log" 2>&1 || res SO.build FAIL "g9-kld did not build (SO-build.log)"
while read -r name dir file kb kmax tmax lmax drafts env; do
  case "$name" in ""|\#*) continue ;; esac
  case "$dir" in /*) ;; *) dir=$(models_dir)/$dir ;; esac
  case "$kb" in /*) ;; *) kb=$(models_dir)/$kb ;; esac
  M=$dir/$file
  if [ ! -f "$M" ]; then res SO.$name.model FAIL "model file missing: $M"; continue; fi
  if ! srv_start "$name" "$dir" "$file" $env; then res SO.$name.start FAIL "server did not come up ($name-server.log)"; srv_stop "$name"; continue; fi
  res SO.$name.start PASS "ready in ${SRV_S}s"
  checks SO.$name.server-end "$OUT/SO-$name-server.txt" "SO.$name." timeout 900 python3 -I "$T/solo_server.py" $PORT --ctx ${G9_TEST_CTX:-32768} $([ "$drafts" = yes ] && echo --expect-drafts)
  timeout 1500 python3 -I "$T/tools.py" $PORT "$OUT/SO-$name-tools.json" --quick --max-tokens 8000 > "$OUT/SO-$name-tools.txt" 2>&1 < /dev/null
  # thinking on: the single requests and the tasks of several turns, each "failed total"
  for part in "tools $tmax" "tasks $lmax"; do
    set -- $part
    n=$(python3 - "$OUT/SO-$name-tools.json" "$1" 2> /dev/null << 'PY'
import json, sys
r = [bool(x["probs"]) for x in json.load(open(sys.argv[1])) if x["think"] and (x["kind"] == "loop") == (sys.argv[2] == "tasks")]
if r: print(sum(r), len(r))
PY
)
    if [ -z "$n" ]; then res SO.$name.$1 FAIL "no result (SO-$name-tools.txt)"
    elif [ "${n% *}" -le "$2" ]; then res SO.$name.$1 PASS "${n% *} of ${n#* } failed with thinking on (bound $2)"
    else res SO.$name.$1 FAIL "${n% *} of ${n#* } failed with thinking on (bound $2)"; fi
  done
  if [ "$name" = dory2 ]; then   # several chats: each reply as alone, with long prompts among them; then its Omni file with pictures
    timeout 1800 python3 -I "$T/soak.py" $PORT "$OUT/SO-$name-soak.json" 48 4 "$T/longprompt.txt" > "$OUT/SO-$name-soak.txt" 2>&1
    l=$(grep -E ^soak: "$OUT/SO-$name-soak.txt")
    [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res SO.$name.soak PASS "$l" || res SO.$name.soak FAIL "${l:-no result} (SO-$name-soak.txt)"
    srv_stop "$name"
    if srv_start "$name-omni" "$dir" omni/dory2-omni-v3-Q4_K_M.gguf MMPROJ=omni/mmproj-dory2-omni-v3-f16.gguf; then
      timeout 1200 python3 -I "$T/vision.py" $PORT "$OUT/SO-$name-pictures.json" "$T/img" > "$OUT/SO-$name-pictures.txt" 2>&1; rc=$?
      n=$(python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print(sum(bool(v) for v in d.values()), 'circle' in str(d).lower() and 'chart' in str(d).lower())" "$OUT/SO-$name-pictures.json" 2> /dev/null)
      if [ $rc = 0 ] && [ "$n" = "4 True" ] && ! grep -q "^FAIL" "$OUT/SO-$name-pictures.txt"; then res SO.$name.pictures PASS "four picture requests read right"
      else res SO.$name.pictures FAIL "exit $rc, ${n:-no result} (SO-$name-pictures.txt)"; fi
      if timeout 900 python3 -I "$T/open_think.py" $PORT "$T/img" > "$OUT/SO-$name-open-think.txt" 2>&1; then res SO.$name.picture-answers PASS "an answer to every picture question, whatever the client says about thinking"
      else res SO.$name.picture-answers FAIL "$(grep -c ^FAIL "$OUT/SO-$name-open-think.txt") without an answer (SO-$name-open-think.txt)"; fi
    else res SO.$name.pictures FAIL "the Omni server did not come up ($name-omni-server.log)"; fi
    srv_stop "$name-omni"
  fi
  [ "$name" = dory2 ] || srv_stop "$name"   # stopped above, before its Omni file
  gpu_clean "after $name" || break
  # the kernels of long chats on their own: the short KLD below never gets that far
  if [ "$name" = nemochonk ]; then
    [ -x build/bin/g9-nemochonk-test ] || bash scripts/build.sh g9-nemochonk-test > "$OUT/SO-build-kernels.log" 2>&1
    if timeout 300 bash scripts/run.sh build/bin/g9-nemochonk-test --gpu-math > "$OUT/SO-$name-kernels.txt" 2>&1 < /dev/null; then res SO.$name.kernels PASS "$(grep -c PASS "$OUT/SO-$name-kernels.txt") checks"
    else res SO.$name.kernels FAIL "$(tail -1 "$OUT/SO-$name-kernels.txt" | cut -c1-200)"; fi
  fi
  if [ ! -f "$kb" ]; then res SO.$name.kld FAIL "no KLD base $kb"; continue; fi
  G9_ENV="${G9_ENV:-} -v $dir:$dir:ro -v $(dirname "$kb"):$(dirname "$kb"):ro" timeout 1200 bash scripts/run.sh build/bin/g9-kld "$M" "$kb" --prefill --chunks 8 > "$OUT/SO-$name-kld.txt" 2>&1 < /dev/null
  k=$(grep -oE 'Mean KLD[^0-9]*[0-9.]+' "$OUT/SO-$name-kld.txt" | grep -oE '[0-9.]+$' | head -1)
  if [ -z "$k" ]; then res SO.$name.kld FAIL "no Mean KLD (SO-$name-kld.txt)"
  elif python3 -c "import sys; sys.exit(0 if $k <= $kmax else 1)"; then res SO.$name.kld PASS "mean KLD $k (bound $kmax)"
  else res SO.$name.kld FAIL "mean KLD $k over the bound $kmax"; fi
  # Agnes: a token at a time too. Its all-Q4_K expert layers have a step of their own there (qwen4_q4x.inc), which --prefill does not run
  if [ "$name" = agnes ] || [ "$name" = dory2 ]; then
    G9_ENV="${G9_ENV:-} -v $dir:$dir:ro -v $(dirname "$kb"):$(dirname "$kb"):ro $(for e in $env; do printf -- '-e %s ' "$e"; done)" timeout 1200 bash scripts/run.sh build/bin/g9-kld "$M" "$kb" --chunks 8 > "$OUT/SO-$name-kld1.txt" 2>&1 < /dev/null
    k=$(grep -oE 'Mean KLD[^0-9]*[0-9.]+' "$OUT/SO-$name-kld1.txt" | grep -oE '[0-9.]+$' | head -1)
    if [ -n "$k" ] && python3 -c "import sys; sys.exit(0 if $k <= $kmax else 1)"; then res SO.$name.kld1 PASS "a token at a time: mean KLD $k (bound $kmax)"
    else res SO.$name.kld1 FAIL "a token at a time: mean KLD ${k:-missing}, bound $kmax (SO-$name-kld1.txt)"; fi
  fi
  gpu_clean "after $name kld" || break
done < "$T/solo.conf"
