#!/usr/bin/env bash
# setup.sh — build the RDNA3 kernel library and generate a runnable config.
#
#   ./docs/port/setup.sh                       # detect the card, configure, build
#   ./docs/port/setup.sh --arch gfx1101        # override the detected architecture
#   ./docs/port/setup.sh --model /models/x.rad --ngram /var/lib/radiance/ngram
#
# It never downloads weights and never runs sudo. Anything it cannot do is printed as a
# "next" line at the end.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ARCH=""
MODEL=""
NGRAM="/var/lib/radiance/ngram"
PORT=8080
BUILD_DIR="build"
CONFIG_OUT="qwen4.yaml"
SKIP_BUILD=0

usage() {
  cat <<'EOF'
setup.sh — build the RDNA3 kernel library and generate a runnable config.

  ./docs/port/setup.sh                       detect the card, configure, build
  ./docs/port/setup.sh --arch gfx1101        override the detected architecture
  ./docs/port/setup.sh --model /models/x.rad --ngram /var/lib/radiance/ngram

  --arch ARCH      target architecture (default: detect; must be gfx11xx for this branch)
  --model PATH     .rad container path written into the config
  --ngram DIR      PLE spill directory (needs ~20 GiB)
  --port N         server port (default 8080)
  --build-dir DIR  cmake build directory (default build)
  --config FILE    generated config (default qwen4.yaml)
  --no-build       skip cmake/ninja

It never downloads weights and never runs sudo.
EOF
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)       ARCH="${2:?}"; shift 2 ;;
    --model)      MODEL="${2:?}"; shift 2 ;;
    --ngram)      NGRAM="${2:?}"; shift 2 ;;
    --port)       PORT="${2:?}"; shift 2 ;;
    --build-dir)  BUILD_DIR="${2:?}"; shift 2 ;;
    --config)     CONFIG_OUT="${2:?}"; shift 2 ;;
    --no-build)   SKIP_BUILD=1; shift ;;
    -h|--help)    usage 0 ;;
    *)            echo "unknown option: $1" >&2; usage 1 ;;
  esac
done

say()  { printf '  %s\n' "$*"; }
fail() { printf '\n✗ %s\n' "$*" >&2; exit 1; }
warn() { printf '  ! %s\n' "$*"; }

printf '\n== 1/5 environment ==\n'
[[ "$(uname -s)" == "Linux" ]] || fail "this branch targets Linux (ROCm)"

command -v hipcc >/dev/null || fail "hipcc not found — install ROCm, or add /opt/rocm/bin to PATH"
command -v cmake >/dev/null || fail "cmake not found"
command -v ninja >/dev/null || fail "ninja not found"
say "hipcc: $(hipcc --version | head -n1)"
say "cmake: $(cmake --version | head -n1)"

printf '\n== 2/5 GPU ==\n'
if [[ -z "$ARCH" ]]; then
  if command -v rocminfo >/dev/null; then
    ARCH="$(rocminfo 2>/dev/null | grep -o 'gfx[0-9a-f]\{3,4\}' | sort -u | head -n1 || true)"
  fi
  if [[ -z "$ARCH" ]] && command -v rocm-smi >/dev/null; then
    ARCH="$(rocm-smi --showproductname 2>/dev/null | grep -o 'gfx[0-9a-f]\{3,4\}' | head -n1 || true)"
  fi
fi
[[ -n "$ARCH" ]] || fail "cannot detect the GPU architecture — pass --arch gfx1100"
case "$ARCH" in
  gfx110*) say "card: $ARCH (RDNA3) — this branch targets it" ;;
  gfx120*) fail "card is RDNA4 ($ARCH): it uses libr4d upstream, this branch does not change it" ;;
  *)       warn "card is $ARCH, not gfx11xx — the RDNA3 library may still build but is untested" ;;
esac

if command -v rocm-smi >/dev/null; then
  vram="$(rocm-smi --showmeminfo vram 2>/dev/null | grep -o 'Total Memory.*: [0-9]*' | grep -o '[0-9]*$' | head -n1 || true)"
  if [[ -n "$vram" ]]; then
    gib=$(( vram / 1024 / 1024 / 1024 ))
    say "VRAM: ${gib} GiB"
    (( gib >= 23 )) || warn "the 320K config needs ~23 GiB of headroom for the ring; ${gib} GiB may only fit a shorter context"
  fi
fi

ram="$(awk '/MemAvailable/ {print int($2/1024/1024)}' /proc/meminfo)"
say "RAM available: ${ram} GiB"
(( ram >= 10 )) || warn "expects ~10 GiB free RAM (host KV mirror + experts)"

printf '\n== 3/5 build ==\n'
if (( SKIP_BUILD )); then
  say "skipped (--no-build)"
else
  cmake -G Ninja -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS="$ARCH"
  ninja -C "$BUILD_DIR" radiance_home/kernels/libr3d.so
  say "built: $BUILD_DIR/radiance_home/kernels/libr3d.so"
fi

printf '\n== 4/5 config ==\n'
template="docs/port/configs/qwen4-radiance.yaml"
[[ -f "$template" ]] || fail "missing $template"
sed -e "s#^\(server: {host: 0.0.0.0, port: \)[0-9]*#\1${PORT}#" \
    -e "s#/path/to/ngram#${NGRAM}#" \
    "$template" > "$CONFIG_OUT"
if [[ -n "$MODEL" ]]; then
  sed -i "s#/path/to/qwen4-35b-a3b-iq4r-v4.rad#${MODEL}#" "$CONFIG_OUT"
else
  warn "model path still /path/to/... — edit it before starting, or rerun with --model"
fi
say "wrote $CONFIG_OUT"
mkdir -p "$NGRAM" 2>/dev/null || warn "cannot create $NGRAM — create it yourself (needs ~20 GiB)"

case "$CONFIG_OUT" in /*) CFG_REF="$CONFIG_OUT" ;; *) CFG_REF="./$CONFIG_OUT" ;; esac

printf '\n== 5/5 next ==\n'
cat <<EOF
  1. model container (39.8 GiB, includes the PLE table):
       huggingface-cli download davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4 --local-dir /models/qwen4-35b-a3b-iq4r-v4
       then set  model: /models/qwen4-35b-a3b-iq4r-v4/<file>.rad  in $CONFIG_OUT

  2. run:
       export RADIANCE_HC_WRITE_READ=0
       export RADIANCE_API_KEY=<your key>     # optional
       ./$BUILD_DIR/bin/radiance --config $CFG_REF

  3. verify (expect "4"):
       curl -s -H "Authorization: Bearer \$RADIANCE_API_KEY" http://127.0.0.1:${PORT}/v1/chat/completions \\
         -H 'content-type: application/json' \\
         -d '{"model":"qwen4-35b-a3b-iq4r","max_tokens":64,"messages":[{"role":"user","content":"2+2 等于几？只回答数字。"}]}'

  Docs: docs/port/QUICKSTART.md (troubleshooting table), docs/port/PATCHES.md (what changed).
EOF
printf '\n'
