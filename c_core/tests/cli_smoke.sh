#!/bin/sh
# cli_smoke.sh BUILD_DIR - run the real gguf-inspect binary on fixture files
# and check exit codes, stdout/stderr separation, and JSON validity.
set -u

BUILD=${1:-build}
BIN="$BUILD/gguf-inspect"
FIX="$BUILD/fixtures"
OUT="$BUILD/smoke.out"
ERR="$BUILD/smoke.err"
fails=0
checks=0

mkdir -p "$FIX"
"$BUILD/run_tests" --write-fixtures "$FIX" || { echo "cannot write fixtures"; exit 1; }

if command -v python3 >/dev/null 2>&1; then HAVE_PY=1; else HAVE_PY=0; fi
[ "$HAVE_PY" = 1 ] || echo "  (python3 not found: skipping JSON validation)"

fail() { echo "    FAIL: $1"; fails=$((fails + 1)); }

# expect EXIT_CODE DESCRIPTION -- ARGS...
expect() {
    want=$1; desc=$2; shift 3
    checks=$((checks + 1))
    "$BIN" "$@" >"$OUT" 2>"$ERR"
    got=$?
    [ "$got" = "$want" ] || { fail "$desc: exit $got, expected $want"; return; }
    if [ "$want" = 0 ]; then
        [ -s "$ERR" ] && fail "$desc: unexpected stderr"
        if [ "$HAVE_PY" = 1 ] && ! python3 -m json.tool "$OUT" >/dev/null 2>&1; then
            fail "$desc: stdout is not valid JSON"
        fi
    else
        [ -s "$OUT" ] && fail "$desc: stdout must be empty on error"
        if [ "$HAVE_PY" = 1 ] && ! python3 -m json.tool "$ERR" >/dev/null 2>&1; then
            fail "$desc: stderr is not valid JSON"
        fi
    fi
}

contains() { # FILE TEXT DESCRIPTION
    checks=$((checks + 1))
    grep -q -- "$2" "$1" || fail "$3: missing '$2'"
}

echo "cli_smoke"
expect 0 "valid fixture" -- "$FIX/qwen2.gguf"
contains "$OUT" '"bytes_per_token": 36864' "valid fixture"
contains "$OUT" '"quantization": "Q4_K_M"' "valid fixture"
contains "$OUT" '"tensor_data_complete": true' "valid fixture"
contains "$OUT" '"context_length": 32768' "valid fixture"

expect 0 "--ctx" -- --ctx 512,1024 "$FIX/qwen2.gguf"
contains "$OUT" '"context_length": 512' "--ctx"
contains "$OUT" '"kv_bytes": 18874368' "--ctx"

expect 0 "--metadata" -- --metadata "$FIX/qwen2.gguf"
contains "$OUT" '"metadata": {' "--metadata"
contains "$OUT" '"count": 3' "--metadata"

expect 0 "truncated data section" -- "$FIX/truncated_data.gguf"
contains "$OUT" '"tensor_data_complete": false' "truncated data"
contains "$OUT" 'file is truncated' "truncated data"

expect 3 "truncated header" -- "$FIX/truncated_header.gguf"
contains "$ERR" '"TRUNCATED"' "truncated header"
expect 3 "not a GGUF file" -- "$FIX/not_gguf.bin"
contains "$ERR" '"BAD_MAGIC"' "not gguf"
expect 4 "GGUF v1" -- "$FIX/v1.gguf"
contains "$ERR" '"UNSUPPORTED_VERSION"' "v1"
expect 2 "missing file" -- "$FIX/nope.gguf"
contains "$ERR" '"IO_ERROR"' "missing file"

expect 1 "no arguments" --
expect 1 "two paths" -- "$FIX/qwen2.gguf" "$FIX/qwen2.gguf"
expect 1 "unknown option" -- --bogus "$FIX/qwen2.gguf"
expect 1 "--ctx without value" -- --ctx
expect 1 "--ctx 0" -- --ctx 0 "$FIX/qwen2.gguf"
expect 1 "--ctx -5" -- --ctx -5 "$FIX/qwen2.gguf"
expect 1 "--ctx abc" -- --ctx abc "$FIX/qwen2.gguf"
expect 1 "--ctx empty" -- --ctx "" "$FIX/qwen2.gguf"
expect 1 "--ctx trailing comma" -- --ctx 512, "$FIX/qwen2.gguf"
expect 1 "--ctx too large" -- --ctx 4294967297 "$FIX/qwen2.gguf"

checks=$((checks + 1))
"$BIN" --help >"$OUT" 2>&1 && grep -q "usage:" "$OUT" || fail "--help"

echo "$checks checks, $fails failures"
[ "$fails" = 0 ] && echo "CLI SMOKE PASSED"
[ "$fails" = 0 ]
