# tests/split.sh: layer S of tests/release.sh (sourced by full.sh, or alone with G9_GATE_ONLY_S=1). Needs two GPUs.
layer S "layer split: two cards capped at 16 GB each, golden replies as in C (Qwen3.8, Qwen4)"
if [ "$(echo "${ROCR_VISIBLE_DEVICES:-}" | tr , "\n" | grep -c .)" -lt 2 ]; then
  res S.gpus FAIL "the split layer needs two GPUs: run the gate with gpuq --gpus 0,1"
else
  for name in qwen38 qwen4; do
    [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
    read -r _ dir file env < <(models_conf | awk -v n=$name "\$1 == n")
    M=$(models_dir)/$dir/$file; [ -f "$M" ] || { res S.$name.model FAIL "model file missing: $M"; continue; }
    if ! srv_start "$name-S" "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=1,0 G9_VRAM_LIMIT_GB=16; then
      res S.$name.start FAIL "split server did not come up ($name-S-server.log)"; srv_stop "$name-S"; continue; fi
    timeout 3600 python3 -I "$T/contract.py" $PORT "$name" "$T/golden/$name.json" "$OUT" > "$OUT/S-$name-contract.txt" 2> "$OUT/S-$name-contract.txt.err" < /dev/null; rc=$?
    while read -r st c detail; do res "${c/C./S.}" "$st" "$detail"; done < "$OUT/S-$name-contract.txt"
    ended S.$name.contract-end "$OUT/S-$name-contract.txt" $rc
    srv_stop "$name-S"
    l=$(grep -E "layer split: layers" "$OUT/$name-S-server.log" | head -1)
    [ -n "$l" ] && res S.$name.on PASS "$l" || res S.$name.on FAIL "the server did not split ($name-S-server.log)"
    gpu_clean "after $name S" || break
  done
  # the pipelined split decode (two slot groups in flight, on by default with the split): concurrent = solo replies
  read -r _ dir file env < <(models_conf | awk '$1 == "qwen4"')
  M=$(models_dir)/$dir/$file
  if [ -z "$ONLY" ] || [[ ",$ONLY," == *",qwen4,"* ]]; then
    if srv_start qwen4-S-pipe "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=1,0 G9_VRAM_LIMIT_GB=16 CTX=16384 SLOTS=4; then
      timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/S-pipe-soak.json" 32 4 > "$OUT/S-pipe-soak.txt" 2>&1
      l=$(grep -E '^soak:' "$OUT/S-pipe-soak.txt")
      [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.qwen4.pipe-soak PASS "$l" || res S.qwen4.pipe-soak FAIL "${l:-no result} (S-pipe-soak.txt)"
      # a chat joins another that is writing with the head's look-ahead on: 2.2.6 changed the first one's text in half the pairs
      timeout 1200 python3 -I "$T/chat_joins.py" $PORT 3 > "$OUT/S-pipe-joins.txt" 2>&1; rc=$?
      l=$(grep -E "^joins:" "$OUT/S-pipe-joins.txt")
      # without two groups in flight nothing joins a look-ahead, and the check would prove nothing
      docker logs "$TPRE-qwen4-S-pipe" > "$OUT/S-pipe-joins-server.txt" 2>&1
      { grep -q "MTP with two groups in flight on" "$OUT/S-pipe-joins-server.txt" && ! grep -q "overlapped verifies off" "$OUT/S-pipe-joins-server.txt"; } || { rc=9; l="two groups in flight were not on. $l"; }
      [ $rc = 0 ] && res S.qwen4.pipe-joins PASS "$l" || res S.qwen4.pipe-joins FAIL "${l:-no result} (S-pipe-joins.txt)"
    else res S.qwen4.pipe.start FAIL "split server with SLOTS=4 did not come up"; fi
    srv_stop qwen4-S-pipe; gpu_clean "after qwen4 S pipe" || true
  fi
  # three and four cards (G9_SPLIT=2,1,0 / 3,2,1,0, the cuts picked by the fit check): the golden replies, and with 4 slots
  # (as many slot groups in flight as cards) concurrent = solo replies. Skipped when the job has fewer cards.
  NV=$(echo "${ROCR_VISIBLE_DEVICES:-}" | tr , "\n" | grep -c .)
  for nc in 3 4; do
    sp=$(seq -s, $((nc - 1)) -1 0)
    if [ "$NV" -lt $nc ]; then echo "SKIP   S.split$nc: needs $nc GPUs, this job has $NV" | tee -a "$OUT/SUMMARY.txt"; continue; fi
    for name in qwen38 qwen4; do
      [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
      read -r _ dir file env < <(models_conf | awk -v n=$name "\$1 == n")
      M=$(models_dir)/$dir/$file; [ -f "$M" ] || { res S.split$nc.$name.model FAIL "model file missing: $M"; continue; }
      if ! srv_start "$name-S$nc" "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=$sp G9_VRAM_LIMIT_GB=16; then
        res S.split$nc.$name.start FAIL "split server did not come up ($name-S$nc-server.log)"; srv_stop "$name-S$nc"; continue; fi
      timeout 3600 python3 -I "$T/contract.py" $PORT "$name" "$T/golden/$name.json" "$OUT" > "$OUT/S$nc-$name-contract.txt" 2> "$OUT/S$nc-$name-contract.txt.err" < /dev/null; rc=$?
      while read -r st c detail; do res "${c/C./S.split$nc.}" "$st" "$detail"; done < "$OUT/S$nc-$name-contract.txt"
      ended S.split$nc.$name.contract-end "$OUT/S$nc-$name-contract.txt" $rc
      srv_stop "$name-S$nc"
      l=$(grep -E "layer split: layers" "$OUT/$name-S$nc-server.log" | head -1)
      [ -n "$l" ] && res S.split$nc.$name.on PASS "$l" || res S.split$nc.$name.on FAIL "the server did not split ($name-S$nc-server.log)"
      gpu_clean "after $name S $nc cards" || break
    done
    if [ -z "$ONLY" ] || [[ ",$ONLY," == *",qwen4,"* ]]; then
      read -r _ dir file env < <(models_conf | awk '$1 == "qwen4"')
      M=$(models_dir)/$dir/$file
      if srv_start qwen4-S$nc-pipe "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=$sp G9_VRAM_LIMIT_GB=16 CTX=16384 SLOTS=4; then
        timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/S$nc-pipe-soak.json" 32 4 > "$OUT/S$nc-pipe-soak.txt" 2>&1
        l=$(grep -E '^soak:' "$OUT/S$nc-pipe-soak.txt")
        [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.split$nc.qwen4.pipe-soak PASS "$l" || res S.split$nc.qwen4.pipe-soak FAIL "${l:-no result} (S$nc-pipe-soak.txt)"
      else res S.split$nc.qwen4.pipe.start FAIL "split server over $nc cards with SLOTS=4 did not come up"; fi
      srv_stop qwen4-S$nc-pipe; gpu_clean "after qwen4 S $nc cards pipe" || true
    fi
  done
  if [ -z "$ONLY" ] || [[ ",$ONLY," == *",qwen4,"* ]]; then
    # row split (both cards on every token) and --cards (the whole model on each card): the golden replies, and concurrent = solo
    for kind in rsplit:G9_RSPLIT cards:G9_CARDS; do
      k=${kind%%:*}; v=${kind#*:}
      if srv_start "qwen4-S-$k" "$(dirname "$M")" "$(basename "$M")" $env $v=0,1 CTX=16384 SLOTS=4; then
        timeout 3600 python3 -I "$T/contract.py" $PORT qwen4 "$T/golden/qwen4.json" "$OUT" > "$OUT/S-$k-contract.txt" 2> "$OUT/S-$k-contract.txt.err" < /dev/null; rc=$?
        while read -r st c detail; do res "${c/C./S.$k.}" "$st" "$detail"; done < "$OUT/S-$k-contract.txt"
        ended S.$k.contract-end "$OUT/S-$k-contract.txt" $rc
        timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/S-$k-soak.json" 32 4 > "$OUT/S-$k-soak.txt" 2>&1
        l=$(grep -E ^soak: "$OUT/S-$k-soak.txt")
        [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.qwen4.$k-soak PASS "$l" || res S.qwen4.$k-soak FAIL "${l:-no result} (S-$k-soak.txt)"
      else res S.qwen4.$k.start FAIL "server with $v=0,1 did not come up"; fi
      srv_stop "qwen4-S-$k"; gpu_clean "after qwen4 S $k" || true
    done
    # Agnes on a row split: its all-Q4_K layers have one card's order of sums (rs_ffn5.inc, X4), so the text is one card's; then several chats
    read -r _ adir afile _ < <(awk '$1 == "agnes"' "$T/solo.conf")
    if [ -f "$adir/$afile" ]; then
      if srv_start agnes-S-one "$adir" "$afile" CTX=16384; then timeout 600 python3 -I "$T/same_text.py" $PORT "$OUT/S-agnes-one.json" > "$OUT/S-agnes-one.txt" 2>&1; fi
      srv_stop agnes-S-one; gpu_clean "after agnes S one card" || true
      if srv_start agnes-S-row "$adir" "$afile" G9_RSPLIT=0,1 CTX=16384 SLOTS=4; then
        if timeout 600 python3 -I "$T/same_text.py" $PORT "$OUT/S-agnes-one.json" --compare > "$OUT/S-agnes-row.txt" 2>&1; then res S.agnes.row-same PASS "$(tail -1 "$OUT/S-agnes-row.txt") as on one card"
        else res S.agnes.row-same FAIL "$(tail -1 "$OUT/S-agnes-row.txt" | cut -c1-200) (S-agnes-row.txt)"; fi
        timeout 1800 python3 -I "$T/soak.py" $PORT "$OUT/S-agnes-row-soak.json" 16 4 > "$OUT/S-agnes-row-soak.txt" 2>&1
        l=$(grep -E ^soak: "$OUT/S-agnes-row-soak.txt")
        [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.agnes.row-soak PASS "$l" || res S.agnes.row-soak FAIL "${l:-no result} (S-agnes-row-soak.txt)"
      else res S.agnes.row.start FAIL "row-split server did not come up (agnes-S-row-server.log)"; fi
      srv_stop agnes-S-row; gpu_clean "after agnes S row" || true
    fi
    # Issue #57: cancel between committed forward_n batches with the built-in MTP head.
    if srv_start qwen4-S-row-abort "$(dirname "$M")" "$(basename "$M")" $env G9_RSPLIT=0,1 G9_PREFILL_N=1 \
      CTX=16384 SLOTS=4 MTP=2 KV=q8_0 ALIAS=qwen4-35b-a3b; then
      if python3 -I "$T/row_abort.py" "$PORT" --forward-n > "$OUT/S-row-abort.txt" 2>&1; then
        res S.qwen4.row-abort PASS "slot released and kept prefix reused (S-row-abort.txt)"
      else
        res S.qwen4.row-abort FAIL "row-split cancellation or retry failed (S-row-abort.txt)"
      fi
    else res S.qwen4.row-abort.start FAIL "row-split forward_n server did not come up"; fi
    srv_stop qwen4-S-row-abort
    # the same on the default prompt route, 20 times: the test above reads with forward_n only
    if srv_start qwen4-S-row-abort-pf "$(dirname "$M")" "$(basename "$M")" $env G9_RSPLIT=0,1 \
      CTX=131072 SLOTS=4 MTP=2 KV=q8_0 ALIAS=qwen4-35b-a3b; then
      n=0
      for i in $(seq 20); do python3 -I "$T/row_abort.py" "$PORT" --same >> "$OUT/S-row-abort-pf.txt" 2>&1 || break; n=$i; done
      if [ "$n" = 20 ]; then res S.qwen4.row-abort-pf PASS "20 of 20: slot released, same replies before and after (S-row-abort-pf.txt)"
      else res S.qwen4.row-abort-pf FAIL "round $((n + 1)) of 20 failed (S-row-abort-pf.txt)"; fi
    else res S.qwen4.row-abort-pf.start FAIL "row-split server did not come up"; fi
    srv_stop qwen4-S-row-abort-pf
    gpu_clean "after qwen4 S row abort" || true
  fi
fi
