#!/bin/bash
# tools/run.sh: an engine run with every candidate measured again by MC-Measure as it appears.
# usage: tools/run.sh RUN_DIR ENGINE ARGS...      e.g. tools/run.sh runs/a1 anywhere profiles/sb/bounded/desert.prof 0 0 runs/a1 16
#        (RUN_DIR must be the run directory the engine writes; the engine's own arguments follow ENGINE)
# Writes RUN_DIR/engine.log (the engine's stderr) and RUN_DIR/verified.txt (one line a candidate: the candidate, then
# MC-Measure's answer). Stop with Ctrl-C or by killing the engine: the candidates found by then are still measured.
set -u
cd "$(dirname "$0")/.." || exit 1
[ $# -ge 2 ] || { sed -n 2,6p "$0" | cut -c3-; exit 2; }
DIR=$1; ENGINE=$2; shift 2
mkdir -p "$DIR"; touch "$DIR/candidates.txt"
verify() {   # candidates.txt lines: SEED X Z SB|LB Y BIOME BLOCKS2
    tail -n +1 -F "$DIR/candidates.txt" 2>/dev/null | while read -r seed x z world y biome blocks; do
        [ -z "$seed" ] && continue
        args=("$seed" "$x" "$z"); [ "$world" = LB ] && args+=(LB); [ "$y" != 256 ] && args+=("$y")
        echo "$seed $x $z $world $y $biome $blocks | $(cd build && ../bin/mcmeasure "${args[@]}")" >> "$DIR/verified.txt"
    done
}
verify & VPID=$!
trap '' INT
bin/"$ENGINE" "$@" 2>> "$DIR/engine.log" &
EPID=$!
trap "kill -INT $EPID 2>/dev/null" INT TERM
wait $EPID; while kill -0 $EPID 2>/dev/null; do wait $EPID; done   # (a signal ends a wait early; the engine still has its last lines to write)
sleep 2; n=$(wc -l < "$DIR/candidates.txt")
while [ "$(wc -l < "$DIR/verified.txt" 2>/dev/null || echo 0)" -lt "$n" ]; do sleep 2; done
kill $VPID 2>/dev/null; pkill -P $VPID 2>/dev/null
pkill -f "tail -n +1 -F $DIR/candidates.txt" 2>/dev/null   # (the watcher's tail, else orphaned)
exit 0
