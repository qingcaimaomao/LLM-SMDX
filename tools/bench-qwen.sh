#!/bin/sh
set -eu
BIN="${BIN:-./build/llm-smdx-completion}"
MODEL="${1:-$HOME/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
N="${N:-40}"
THREADS="${THREADS:-4}"

[ -x "$BIN" ] || { echo "missing binary: $BIN" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing model: $MODEL" >&2; exit 1; }

echo "binary: $BIN"
echo "model : $MODEL"
echo "env   : MT_Q4_RUNTIME=${MT_Q4_RUNTIME:-1} MT_OUT_Q4=${MT_OUT_Q4:-0} MT_BIND=${MT_BIND:-0}"
echo

for t in $THREADS; do
    out="$(mktemp)"
    "$BIN" -m "$MODEL" --prompt '你好' -n "$N" --temp 0 -t "$t" -v >"$out" 2>&1 || true
    ms="$(sed 's/\x1b\[[0-9;]*m//g' "$out" \
        | awk '/^\[step\] pos=/ {for(i=1;i<=NF;i++) if($i=="ms") print $(i-1)}' \
        | tail -n 16 \
        | awk '{s+=$1; n++} END{if(n) printf "%.1f", s/n; else print "0"}')"
    if [ "$ms" = "0" ] || [ -z "$ms" ]; then
        echo "t=$t  FAILED (see $out)"
        continue
    fi
    tok="$(awk -v ms="$ms" 'BEGIN{printf "%.2f", 1000/ms}')"
    echo "t=$t  ${ms} ms/token  ${tok} tok/s  (steady, last 16 steps)"
    rm -f "$out"
done

echo
echo "quality baseline: MT_OUT_Q4=0 $BIN -m $MODEL --prompt '你好' -n 16 --temp 0 -t 4"
echo "bind old mode   : MT_BIND=1 $BIN -m $MODEL --prompt '你好' -n 16 --temp 0 -t 4"
