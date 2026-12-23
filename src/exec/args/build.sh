#!/bin/bash
# build.sh OUT: libruby-launch-args.so and its CPU tests. Small CPU compile, no card: run it through buildq.
ulimit -c 0; set -euo pipefail; cd "$(dirname "$0")"; O=$1; mkdir -p "$O"; R=${ROCM_PATH:-/opt/rocm}; F="-std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -fPIC -I$R/include"
g++ $F -shared -o "$O/libruby-launch-args.so" launch_args.cpp -ldl
g++ $F -shared -o "$O/libfakehsa.so" fakehsa.cpp -lpthread
t() { g++ $F "${@:3}" -rdynamic -o "$O/$1" args-test.cpp "$2" -L"$O" -lfakehsa -Wl,-rpath,'$ORIGIN' -ldl -lpthread; }
t args-test launch_args.cpp
for v in off on; do [ $v = on ] && E="G9_LAUNCH_ARGS=2" W=0.6 || { E="G9_LAUNCH_ARGS=0"; W=0; }; echo "== switch $v"; env $E timeout 300 "$O/args-test" 400 $W; done
echo "== no card memory left"; env FAKE_NO_MEMORY=1 G9_LAUNCH_ARGS=1 timeout 300 "$O/args-test" 60 0
# the test must notice each of these mistakes
m() {   # a mutant counts as caught when a launch got wrong bytes, or it crashed or hung
    sed "$2" launch_args.cpp > "$O/mut.cpp"; if cmp -s launch_args.cpp "$O/mut.cpp"; then echo "mutation $1: did not apply"; exit 1; fi
    t mut "$O/mut.cpp"; local e=0; env G9_LAUNCH_ARGS=1 timeout 60 "$O/mut" 400 0 > "$O/mut.txt" 2>&1 || e=$?
    if [ $e -ge 124 ]; then echo "caught: $1 (crash or hang, exit $e)"; elif grep -qE ' [1-9][0-9]* wrong' "$O/mut.txt"; then echo "caught: $1 ($(grep -oE '[0-9]+ wrong' "$O/mut.txt" | head -1))"; else echo "MISSED: $1"; exit 1; fi
}
m "a block used before its copy is done" 's/b->card = to + n;/b->card = to + n; b->ready = true;/'
m "no system acquire after the copy" 's/HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE/HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE/'
m "the guessed next launch not compared" 's/if (!g || g->size != n || memcmp(g->bytes.get(), a, n))/if (!g || g->size != n)/'
m "arguments read in whole 16-byte steps" 's/const uint64_t h = mix(a, n); g = nullptr;/const uint64_t h = mix(a, (n + 15) \& ~15u); g = nullptr;/'
m "our own signals sent through our own hook" 's/REAL(hsa_signal_store_relaxed)(c.copied, 1)/inside = false; hsa_signal_store_relaxed(c.copied, 1)/'
m "arguments on the card read by the host" 's/if (!in_host(s, a, k->second))/if (false)/'
echo "== thread checker"; g++ $F -fsanitize=thread -shared -o "$O/tsan/libfakehsa.so" fakehsa.cpp 2>/dev/null || { mkdir -p "$O/tsan"; g++ $F -fsanitize=thread -shared -o "$O/tsan/libfakehsa.so" fakehsa.cpp; }
g++ $F -fsanitize=thread -rdynamic -o "$O/tsan/args-test" args-test.cpp launch_args.cpp -L"$O/tsan" -lfakehsa -Wl,-rpath,'$ORIGIN' -ldl -lpthread
env G9_LAUNCH_ARGS=1 TSAN_OPTIONS="halt_on_error=0 exitcode=66" timeout 600 setarch -R "$O/tsan/args-test" 60 0.3 > "$O/tsan.txt" 2>&1 && tail -3 "$O/tsan.txt" || { grep -A12 "WARNING" "$O/tsan.txt" | head -40; tail -3 "$O/tsan.txt"; exit 1; }
