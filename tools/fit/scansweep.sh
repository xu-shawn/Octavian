#!/bin/bash
# scansweep.sh PROFILE KNOWN SECS START < settings (a line each: NAME option option ..; PROFILE itself first if a line has only a NAME): what a whole-world scan's settings find and what they cost, some 30 s a setting on one card.
# KNOWN: a line "X R" (the largest known in millions of blocks, a patch's radius in quarts), then known patches "seed x z size" (quarts, millions). For each setting the engine scans the worlds of the known patches (seedlist=)
# and SECS of fresh seeds from START; tools/fit/scansweep.py prints the share of them found again, worlds a second, the card's shares, and the fresh finds. Known patches favour the searches that found them: compare new settings
# with each other by them, and with an old profile by the fresh finds
P=$1; K=$2; S=$3; A=$4; D=$(mktemp -d); E=${ENGINE:-bin/anywhere}; read -r X R < "$K"; tail -n +2 "$K" | cut -d' ' -f1 | sort -u > "$D/seeds"; hf=$(awk "BEGIN {print .5 * $X}")
while read -r name opt; do [ -n "$name" ] || continue; rm -rf "$D/r" "$D/s"; mkdir "$D/r" "$D/s"; read -r -a o <<< "$opt"
    timeout 120 "$E" "$P" 0 0 "$D/r" "${OMP_NUM_THREADS:-4}" gpu=1 seedlist="$D/seeds" worldlog=0 hitfine="$hf" "${o[@]}" 2> "$D/log" > /dev/null || { echo "$name: $(tail -n 1 "$D/log" | cut -c1-300)"; continue; }
    timeout -s INT -k 20 "$S" "$E" "$P" "$A" 0 "$D/s" "${OMP_NUM_THREADS:-4}" gpu=1 worldlog=0 hitfine="$hf" "${o[@]}" 2> "$D/slog" > /dev/null
    python3 "$(dirname "$0")/scansweep.py" "$name" "$K" "$D/r/hits.csv" "$D/s/hits.csv" "$D/slog" "${o[@]}"
done
rm -rf "$D"
