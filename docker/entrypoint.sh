#!/bin/bash
# Ruby container entrypoint: env vars -> g9-server arguments.
#   MODEL    GGUF file name in /models (or a full path)                    required
#   CTX      context; unset = 32768, lowered to what fits the card
#   MTP      MTP draft depth, 0 = off. Default auto: the depth a head file recommends (an mtp-*.gguf next to the
#            model is picked up; ARGS="--mtp-file none" turns that off), else 1; files without an MTP head turn it off
#   KV       f16 (default), q8_0, or tq4
#   SLOTS    requests decoded at once (default 1; Qwen4, Qwen3.8-27B and Inkling up to 8; Qwen3.8-27B with G9_TSPLIT up to 4)
#   PORT     default 8080
#   API_KEY  require "Authorization: Bearer <key>" (recommended if the port is reachable from other machines)
#   ALIAS    model name shown on /v1/models (default: the file name)
#   ADAPTER  LoRA adapter GGUF in /models (or a full path), added to a Qwen model as it loads; off: none
#   MMPROJ   vision projector GGUF in /models (or a full path): accept images
#   CHAT_TEMPLATE_FILE   path to a Jinja chat template file (in /models or a full path)
#   CHAT_TEMPLATE        chat template override: file path, inline Jinja, or llama.cpp built-in name
#   CHAT_TEMPLATE_KWARGS default JSON object passed to chat_template_kwargs (e.g. '{"terse":false}')
#   EMBED    embedding GGUF in /models (or a full path): /v1/embeddings (Qwen3-Embedding); off when unset
#   RERANK   reranker GGUF in /models (or a full path): /v1/rerank (Qwen3-Reranker); off when unset
#   EMBED_CTX  the most tokens a text may have for EMBED / RERANK (default 8192)
#            MODEL unset with EMBED or RERANK set: an embeddings / reranking server only, no chat model
#   ARGS     anything else, passed through to g9-server
# Any arguments given to `docker run ... ruby <args>` replace all of the above: `docker run ... ruby g9-gen ...`.
# `ruby-harness`, or `chat` (also `docker exec -it <container> ruby-harness`): Ruby-Harness, a terminal chat with
# tools, against the server in this container.
# pull, list, add, remove and serve are model management: `docker run ... ruby pull qwen4` (docs/models.md).
# inspect, plan, configure, compare, library, doctor, client, bench, catalog, top, transcript, profile and update are tools (docs/utilities.md).
set -e

case "$(basename "$0")" in ruby-harness|chat) set -- ruby-harness "$@" ;; esac
if [ "${1:-}" = ruby-harness ] || [ "${1:-}" = chat ]; then
    shift
    exec python3 "${RUBY_HARNESS:-/usr/local/share/ruby/ruby-harness.pyz}" --url "http://127.0.0.1:${PORT:-8080}" "$@"
fi

# ---- model management (docs/models.md): docker run ... IMAGE pull MODEL | list | add | remove | serve
case "${1:-}" in
    --version) exec python3 /usr/local/lib/ruby/ruby.py "$@" ;;
    pull|list|add|remove|serve|inspect|configure|doctor|client|bench|catalog|top|transcript|profile|plan|compare|library|update) exec python3 /usr/local/lib/ruby/ruby.py "$@" ;;
esac
# ---- end model management

if [ $# -gt 0 ]; then exec "$@"; fi

RAG=()
for v in EMBED RERANK; do
    f=${!v}; [ -n "$f" ] || continue
    case "$f" in /*) ;; *) f="/models/$f" ;; esac
    [ -f "$f" ] || { echo "ruby: $f ($v) not found" >&2; exit 1; }
    RAG+=("--$(echo $v | tr A-Z a-z)" "$f")
done
[ -n "$EMBED_CTX" ] && [ ${#RAG[@]} -gt 0 ] && RAG+=(--embed-ctx "$EMBED_CTX")
if [ -z "$MODEL" ] && [ ${#RAG[@]} -gt 0 ]; then
    [ -e /dev/kfd ] || { echo "ruby: no /dev/kfd in the container; add --device=/dev/kfd --device=/dev/dri" >&2; exit 1; }
    set -- "${RAG[@]}" --host 0.0.0.0 --port "${PORT:-8080}"
    if [ -n "$API_KEY" ]; then printf '%s' "$API_KEY" > /tmp/.api-key; chmod 600 /tmp/.api-key; set -- "$@" --api-key-file /tmp/.api-key; fi
    exec g9-server "$@"
fi

if [ -z "$MODEL" ]; then
    echo "ruby: set MODEL to a GGUF file in /models, e.g. -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf" >&2
    echo "      (or download one picked for your GPUs: docker run ... IMAGE pull qwen4; see docs/models.md)" >&2
    echo "      files in /models:" >&2
    if ls /models/*.gguf > /dev/null 2>&1; then
        ls -1 /models/*.gguf | sed 's#^/models/#        #' >&2
    else
        echo "        (none; mount your model folder with -v ~/models:/models)" >&2
    fi
    exit 1
fi
case "$MODEL" in /*) M="$MODEL" ;; *) M="/models/$MODEL" ;; esac
if [ ! -f "$M" ]; then echo "ruby: $M not found (is the folder mounted with -v ~/models:/models?)" >&2; exit 1; fi

if [ ! -e /dev/kfd ]; then
    echo "ruby: no /dev/kfd in the container; add --device=/dev/kfd --device=/dev/dri" >&2
    exit 1
fi

set -- "$M" --host 0.0.0.0 --port "${PORT:-8080}" --mtp "${MTP:-auto}"
[ -n "$CTX" ] && set -- "$@" --ctx "$CTX"
case "${KV:-f16}" in
    f16) ;;
    q8_0|tq4) set -- "$@" --kv "$KV" ;;
    *) echo "ruby: KV=$KV is not f16, q8_0 or tq4; using f16" >&2 ;;
esac
[ -n "$SLOTS" ] && set -- "$@" --slots "$SLOTS"
[ -n "$ALIAS" ] && set -- "$@" --alias "$ALIAS"
if [ -n "$ADAPTER" ]; then
    case "$ADAPTER" in off|/*) P="$ADAPTER" ;; *) P="/models/$ADAPTER" ;; esac
    set -- "$@" --adapter "$P"
fi
if [ -n "$MMPROJ" ]; then
    case "$MMPROJ" in /*) P="$MMPROJ" ;; *) P="/models/$MMPROJ" ;; esac
    [ -f "$P" ] || { echo "ruby: $P not found" >&2; exit 1; }
    set -- "$@" --mmproj "$P"
fi
if [ -n "$CHAT_TEMPLATE_FILE" ]; then
    case "$CHAT_TEMPLATE_FILE" in /*) T="$CHAT_TEMPLATE_FILE" ;; *) T="/models/$CHAT_TEMPLATE_FILE" ;; esac
    [ -f "$T" ] || { echo "ruby: $T (CHAT_TEMPLATE_FILE) not found" >&2; exit 1; }
    set -- "$@" --chat-template-file "$T"
elif [ -n "$CHAT_TEMPLATE" ]; then
    set -- "$@" --chat-template "$CHAT_TEMPLATE"
fi
[ -n "$CHAT_TEMPLATE_KWARGS" ] && set -- "$@" --chat-template-kwargs "$CHAT_TEMPLATE_KWARGS"
if [ -n "$API_KEY" ]; then
    printf '%s' "$API_KEY" > /tmp/.api-key
    chmod 600 /tmp/.api-key
    set -- "$@" --api-key-file /tmp/.api-key
fi
# ARGS is split on spaces, not expanded as file patterns ("--alias *" stays "*")
set -f
# shellcheck disable=SC2086
exec g9-server "$@" "${RAG[@]}" $ARGS
