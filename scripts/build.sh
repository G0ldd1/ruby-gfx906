#!/bin/bash
# scripts/build.sh [targets...]: configure + build in a ROCm gfx906 container (cmake / ninja), at most 8 jobs.
# Same settings as scripts/run.sh (scripts/local.env, G9_MOUNT). The image is G9_BUILD_IMAGE, else G9_IMAGE, else
# ruby-dev: the Dockerfile's dev stage (its ROCm base plus cmake / ninja / ccache), built here only when it is confirmed
# absent on the resolved daemon. ccache (when the image has it; G9_CCACHE=0: off): $G9_CCACHE_DIR (default
# ~/.cache/ruby-ccache), paths relative to G9_MOUNT, so worktrees and fresh checkouts reuse each other's objects.
#
# Daemon binding. Every daemon contact goes through dk(), which uses the resolved docker executable, clears the selector
# variables in the child, and passes one validated local endpoint with --host. DOCKER_CONTEXT and DOCKER_HOST can both
# name a daemon and their precedence is not relied on here, so a run carrying competing selectors, a named context, a
# foreign host, an independently selected buildx builder or a BuildKit endpoint outside this socket is refused before any
# docker process starts. The identity of the daemon is re-read immediately before each operation; that narrows the window
# between deciding and acting, and the check and the launch remain separate operations - nothing here is atomic.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
IMG=${G9_BUILD_IMAGE:-${G9_IMAGE:-ruby-dev}}
CCD=${G9_CCACHE_DIR:-$HOME/.cache/ruby-ccache}

die() { echo "build.sh: $*" >&2; exit 1; }

fail() {
  echo "build.sh: $*" >&2
  echo "           Only a caller-owned rootless daemon on this machine is supported. A rootful build needs its own" >&2
  echo "           authorization and its own review; no variable in this script grants it." >&2
  exit 1
}

DOCKERBIN=$(command -v docker) || die "no docker CLI on PATH: refusing to build"

# An inherited rootful opt-in is not an escape hatch. It is refused by name, so a caller who sets it learns the route is
# gone instead of quietly getting a different mapping than they asked for.
[ -z "${G9_ROOTFUL_BUILD:-}" ] || fail "G9_ROOTFUL_BUILD is set ($G9_ROOTFUL_BUILD) and is not honoured; unset it"

if [ -n "${DOCKER_CONTEXT:-}" ] && [ -n "${DOCKER_HOST:-}" ]; then
  fail "DOCKER_CONTEXT=$DOCKER_CONTEXT and DOCKER_HOST=$DOCKER_HOST select different daemons and their precedence is" \
       "not relied on here; unset one of them"
fi
[ -z "${DOCKER_CONTEXT:-}" ] || fail "DOCKER_CONTEXT=$DOCKER_CONTEXT selects a daemon by name; this build needs the" \
                                     "explicit local socket, so unset it"
SOCK=/run/user/$(id -u)/docker.sock
if [ -n "${DOCKER_HOST:-}" ]; then
  [ "$DOCKER_HOST" = "unix://$SOCK" ] || fail "DOCKER_HOST=$DOCKER_HOST is not this caller's own rootless socket" \
                                       "unix://$SOCK; unset it or point it there"
fi
# A build that picks its own builder can end up building somewhere other than the endpoint every other call was bound to.
[ -z "${BUILDX_BUILDER:-}" ] || fail "BUILDX_BUILDER=$BUILDX_BUILDER selects a builder independently of the validated" \
                                     "endpoint; unset it and the default builder for that endpoint is used"
[ -z "${BUILDKIT_HOST:-}" ] || fail "BUILDKIT_HOST=$BUILDKIT_HOST points BuildKit somewhere other than the validated" \
                                    "endpoint; unset it"
[ -S "$SOCK" ] || die "no rootless docker socket at $SOCK: start the user daemon, or build outside a container"
SOCKUID=$(stat -c %u "$SOCK") || die "cannot stat $SOCK"
[ "$SOCKUID" = "$(id -u)" ] || die "$SOCK is owned by uid $SOCKUID, not by uid $(id -u): refusing to build through it"
EP=unix://$SOCK

# dk() is the only way this script reaches a daemon: same executable, every inherited destination selector removed from
# the child environment, same endpoint passed explicitly. Nothing else may resolve a destination on its own.
dk() {
  env -u DOCKER_HOST -u DOCKER_CONTEXT -u DOCKER_TLS_VERIFY -u DOCKER_CERT_PATH \
      -u BUILDX_BUILDER -u BUILDKIT_HOST \
    "$DOCKERBIN" --host "$EP" "$@"
}

# Rootless mapping: container uid 0 maps to the host user that owns this daemon, and a NONZERO container uid is mapped
# into that user's subordinate (subuid/subgid) range. Asking for --user $(id -u):$(id -g) against a rootless daemon
# therefore selects an id the mapping does not own for our trees and the build dies part way through; 0:0 writes them.
USERARG="--user"
USERVAL="0:0"

for d in "$ROOT/build" "$CCD"; do
  mkdir -p "$d" || die "cannot create $d"
  [ -w "$d" ] || die "$d is not writable by uid $(id -u), so the rootless 0:0 mapping cannot own its build output: refusing"
done

# One diagnostic file for every daemon query, read before it is removed and removed on any exit path - including a
# refusal, a drift detection and a failed build. Losing the reason is its own defect.
ERRFILE=$(mktemp) || die "cannot create a diagnostic file"
trap 'rm -f "$ERRFILE"' EXIT

# A structured reply, one field per line: the daemon id first, then every security option as its own line. No joining
# character is invented, so an option that itself contains a comma (name=seccomp,profile=default) cannot be split or
# merged, and an unexpected line cannot hide inside a flattened string.
query_identity() {
  dk info --format '{{.ID}}{{range .SecurityOptions}}
{{.}}{{end}}' 2>"$ERRFILE"
}

# Status first, then the reply. A query that exits nonzero is fatal even when it printed a usable identity, because the
# daemon said something was wrong and we are about to decide where to build.
read_identity() {
  local out rc=0
  out=$(query_identity) || rc=$?
  if [ $rc -ne 0 ]; then
    die "the identity query at $EP failed (status $rc): $(cat "$ERRFILE")"
  fi
  [ -n "$out" ] || die "the daemon at $EP returned an empty identity reply"
  case "$out" in
    *$'\n'*) ;;
    *) die "the daemon at $EP reported a daemon id with no security options; rootlessness cannot be established" ;;
  esac
  local id=${out%%$'\n'*} opts=${out#*$'\n'}
  [ -n "$id" ] || die "the daemon at $EP reported an empty daemon id"
  # An id is one field, not a sentence: any whitespace, any '=' or any character outside the narrow set the CLI uses
  # means the reply is not the reply this script asked for.
  case "$id" in
    *[!A-Za-z0-9._:-]*) die "the daemon id reported by $EP carries characters outside the accepted set ($id)" ;;
  esac
  [ ${#id} -le 128 ] || die "the daemon id reported by $EP is implausibly long (${#id} characters)"
  [ -n "$opts" ] || die "the daemon at $EP reported a daemon id with no security options"
  local n=0 line seen=""
  while IFS= read -r line; do
    [ -n "$line" ] || die "the daemon at $EP reported an empty security option line: refusing to build"
    case "$line" in
      name=*) ;;
      *) die "the daemon at $EP reported a security option that is not a name element ($line): refusing to build" ;;
    esac
    # Spaces are not in the accepted set at all: no real security option contains one, so any whitespace - including
    # padding - is caught by this check rather than by a second one.
    case "$line" in
      *[!A-Za-z0-9._:+=,/]*) die "the security option reported by $EP carries a character outside the accepted set" \
                                " ($line)" ;;
    esac
    # The option's own name has to be there: `name=` reports nothing and `name=,profile=default` names no policy, yet
    # either would otherwise sit harmlessly beside a valid rootless element and make the reply look well formed.
    local key=${line#name=}
    key=${key%%,*}
    [ -n "$key" ] || die "the security option reported by $EP carries an empty name after name= ($line): refusing to build"
    case "$seen" in *"|$line|"*) die "the daemon at $EP reported the same security option twice ($line)" ;; esac
    seen="$seen|$line|"
    n=$((n + 1))
  done <<EOF
$opts
EOF
  [ $n -gt 0 ] || die "the daemon at $EP reported no security options"
  local has_rootless=0 has_rootful=0
  while IFS= read -r line; do
    if [ "$line" = "name=rootless" ]; then has_rootless=$((has_rootless + 1)); fi
    if [ "$line" = "name=rootful" ]; then has_rootful=$((has_rootful + 1)); fi
  done <<EOF
$opts
EOF
  [ $has_rootless -eq 1 ] || die "the daemon at $EP did not report exactly one name=rootless option (found $has_rootless)"
  [ $has_rootful -eq 0 ] || fail "the daemon at $EP reports both rootless and rootful: a contradictory reply is not a" \
                                 "supported destination"
  DAEMON_ID=$id
  DAEMON_OPTS=$opts
}

# Re-read and compare immediately before each operation, so nothing acts on an identity that was never re-confirmed.
require_same_daemon() {
  local was_id=$DAEMON_ID was_opts=$DAEMON_OPTS
  read_identity
  [ "$DAEMON_ID" = "$was_id" ] && [ "$DAEMON_OPTS" = "$was_opts" ] ||
    die "the daemon at $EP changed mid-run (was $was_id, now $DAEMON_ID): refusing to build"
}

read_identity

# The image is built only when the probe reports exactly one thing: that this local tag is absent. A success with no
# usable id, a different tag, a mixed diagnostic or any infrastructure failure stops the run instead of being read as
# "no image", because the alternative is acquiring an image nobody asked for against a destination nobody re-confirmed.
if [ "$IMG" = ruby-dev ]; then
  require_same_daemon
  probe_rc=0
  img_id=$(dk image inspect --format '{{.Id}}' "$IMG" 2>"$ERRFILE") || probe_rc=$?
  diag=$(cat "$ERRFILE")
  if [ $probe_rc -eq 0 ]; then
    # A successful inspection must yield exactly one usable image id, and each way of failing gets its own diagnosis
    # rather than one catch-all: nothing reported at all, a value that is not a sha256 digest, a value with characters
    # outside lowercase hex (a newline here lands in this branch), and a digest that is not 64 digits long.
    if [ -z "$img_id" ]; then
      die "the image probe for $IMG reported success with no image id at all: refusing to build"
    fi
    case "$img_id" in
      sha256:*) hex=${img_id#sha256:} ;;
      *) die "the image probe for $IMG reported an image id that is not a sha256 digest ($img_id): refusing to build" ;;
    esac
    case "$hex" in
      "" | *[!0-9a-f]*) die "the image probe for $IMG reported an image id with characters outside lowercase hex" \
                         " ($img_id): refusing" ;;
    esac
    [ ${#hex} -eq 64 ] ||
      die "the image probe for $IMG reported an image id that is not a full sha256 digest (${#hex} characters): refusing"
  else
    # Absence is only absence when the reply is empty where the id would have been. A run that prints an image id AND the
    # missing-image line is a contradictory reply, and building on it would acquire an image on the strength of a daemon
    # that just said two opposite things.
    if [ -n "$img_id" ]; then
      die "the image probe for $IMG reported the missing-image diagnosis and an image id ($img_id) in the same call:" \
          " refusing to build"
    fi
    if [ "$diag" = "Error: No such image: $IMG:latest" ] || [ "$diag" = "Error: No such image: $IMG" ]; then
      echo "building the ruby-dev image (the Dockerfile's dev stage), once"
      require_same_daemon
      dk build --pull=false -q --target dev -t ruby-dev . > /dev/null ||
        die "the ruby-dev image build failed: refusing to run"
    else
      die "the image probe at $EP did not report the expected missing-image diagnosis for $IMG (status $probe_rc): $diag"
    fi
  fi
fi

require_same_daemon
dk run --rm $USERARG $USERVAL --pull never -v "$MNT:$MNT" -v "$CCD:$CCD" -w "$ROOT" \
  -e CCACHE_DIR="$CCD" -e CCACHE_BASEDIR="$MNT" -e CCACHE_NOHASHDIR=1 -e CCACHE_COMPILERCHECK=content \
  -e CCACHE_MAXSIZE="${G9_CCACHE_SIZE:-20G}" -e G9_CCACHE="${G9_CCACHE:-1}" "$IMG" bash -c "
  set -e
  command -v cmake > /dev/null && command -v ninja > /dev/null ||
    { echo 'image $IMG has no cmake / ninja: unset G9_BUILD_IMAGE / G9_IMAGE to use ruby-dev, or use an image that has them'; exit 1; }
  L=
  if [ \"\$G9_CCACHE\" != 0 ] && command -v ccache > /dev/null; then
    L='-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache'
  fi
  if [ ! -f build/build.ninja ] || { [ -n \"\$L\" ] && ! grep -q '^CMAKE_HIP_COMPILER_LAUNCHER.*=ccache' build/CMakeCache.txt; }; then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm \$L > build/cmake.log 2>&1 || { tail -40 build/cmake.log; exit 1; }
  fi
  ninja -C build -j8 $*
  if [ -n \"\$L\" ]; then ccache -s | grep -iE 'hits|misses' | tr -s ' ' | head -3 | tr '\n' ' '; echo; fi
"
