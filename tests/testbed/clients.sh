#!/bin/bash
# tests/testbed/clients.sh [cli|python|codex] [-k TEXT]: the real clients on this machine against the CPU test server.
# Each part runs in a container with no network at all, no view of the home folder and a HOME in memory: no client can
# read or change its owner's settings, logins or sessions, or reach its cloud service. Clients that are not here are
# skipped with a line. Nothing is downloaded: the images must be present.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
part=all; case "${1:-}" in cli|python|codex) part=$1; shift;; esac
model=${TESTBED_MODEL:-/mnt/models/qwen4/models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
node=${CLIENT_NODE:-$HOME/.local/opt/node}                  # holds bin/node and the global pi with its SDKs
claude=${CLIENT_CLAUDE:-$(readlink -f "$HOME/.local/bin/claude" 2>/dev/null || true)}
base=${CLIENT_BASE:-ubuntu:24.04}
extra=${CLIENT_EXTRA:-$HOME/LLMs/gfx906-engine/scratch/api81-clients}   # npm/codex, npm/opencode, npm/gemini-cli, py (a venv)
late=${CLIENT_LATE:-$HOME/LLMs/dust9b}                      # Qwen3.5-4B: a chat template that refuses late system messages
py=${CLIENT_PY:-ghcr.io/open-webui/open-webui:main}         # has the Python openai and anthropic packages
common=(--rm --pull never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)"
        --tmpfs /tmp:exec,mode=1777 --tmpfs /h:exec,mode=1777 -e HOME=/h -e "TESTBED_MODEL=/m/$(basename "$model")" -v "$(dirname "$model"):/m:ro" -v "$R:/ruby:ro" -w /tmp)
rc=0
if [ $part = codex ] || [ $part = all ]; then
    if [ -d "$extra/npm/codex" ]; then
        c=("${common[@]}" -v /usr:/usr:ro -v "$extra:/clients:ro" -e PATH=/usr/bin); [ -d "$late" ] && c+=(-v "$late:/m4:ro")
        docker run "${c[@]}" "$base" /usr/bin/python3 -B /ruby/tests/testbed/clients.py codex "$@" || rc=1
    else
        echo "SKIP  codex: not in $extra"
    fi
fi
if [ $part = cli ] || [ $part = all ]; then
    c=("${common[@]}" -v /usr:/usr:ro -e PATH=/opt/node/bin:/usr/bin)
    [ -d "$extra" ] && c+=(-v "$extra:/clients:ro")
    [ -d "$node" ] && c+=(-v "$node:/opt/node:ro")
    [ -n "$claude" ] && [ -f "$claude" ] && c+=(-v "$claude:/opt/claude:ro")
    docker run "${c[@]}" "$base" /usr/bin/python3 -B /ruby/tests/testbed/clients.py cli "$@" || rc=1
fi
if [ $part = python ] || [ $part = all ]; then
    if docker image inspect "$py" > /dev/null 2>&1; then   # the server is linked against this machine's libraries
        docker run "${common[@]}" -v /usr:/host/usr:ro -e TESTBED_HOST_LIBS=/host/usr --entrypoint python3 "$py" -B /ruby/tests/testbed/clients.py python "$@" || rc=1
    else
        echo "SKIP  python SDKs: no image $py"
    fi
fi
exit $rc
