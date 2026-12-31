#!/bin/bash
# leancut.sh PROFILE PLACES [PLACES ...] [gap=CUT2-CUT1] [slack=S] [secs=10] [start=INDEX] [out=PREFIX] [key=value ... for bin/anywhere]: the lean scan's CUT1:CUT2 at which so many places a world of their own bucket pass
# (CUT2 - CUT1, the slack and the rest of the line stay the profile's unless given). New views need a new cut: a cut is in nats from the views' own ideal climate, and that zero moves with them; two sets of views
# at one cut can differ a thousandfold in the places they look at. Short runs of the engine, a secant in the logarithm of the places. Prints: PROFILE PLACES lean-line places-found full-lists;
# with out= also writes the profile with that line to PREFIX1.prof, PREFIX2.prof .. (one for each PLACES), for arms in the same job
P=$1; shift; N=(); X=(); OUT=; GAP=; SLACK=; SECS=10; START=1000000000000000000
for a in "$@"; do case $a in secs=*) SECS=${a#*=};; start=*) START=${a#*=};; out=*) OUT=${a#*=};; gap=*) GAP=${a#*=};; slack=*) SLACK=${a#*=};; *=*) X+=("$a");; *) N+=("$a");; esac; done
IFS=: read -r C1 C2 REST <<< "$(awk '$1 == "lean" {print $2}' "$P")"; [ -n "$GAP" ] || GAP=$(awk "BEGIN {print $C2 - $C1}"); if [ -n "$SLACK" ]; then case $REST in *:*) REST=$SLACK:${REST#*:};; *) REST=$SLACK;; esac; fi; D=$(mktemp -d)
seen() { # places a world and full lists at cut $1
    rm -rf "$D/r"; mkdir "$D/r"; timeout -s INT -k 20 "$SECS" bin/anywhere "$P" "$START" 0 "$D/r" "${OMP_NUM_THREADS:-4}" gpu=1 worldlog=0 "lean=$(awk "BEGIN {printf \"%.3f:%.3f\", $1 - $GAP, $1}")${REST:+:$REST}" "${X[@]}" 2> "$D/log" > /dev/null
    awk '/^lean scan:/ {for (i = 1; i < NF; i++) {if ($(i + 1) == "of" && $(i + 2) == "their") p = $i; if ($(i + 1) == "lists" || $(i + 1) == "list") f = $i}} END {print (p == "" ? -1 : p), f + 0}' "$D/log"; }
c=$C2; i=0
for n in "${N[@]}"; do
    lo=; hi=
    for k in 1 2 3 4 5 6 7; do
        read -r p f <<< "$(seen "$c")"; [ "$p" = -1 ] && { echo "$P $n FAILED: $(tail -n 1 "$D/log" | cut -c1-200)"; break; }
        awk "BEGIN {exit !($p > $n * .87 && $p < $n * 1.15)}" && break
        # the next cut: 1.08 nats a factor e as far as is known, at most 5 at a time; between two bounds the secant
        read -r c lo hi <<< "$(awk -v c="$c" -v p="$p" -v n="$n" -v lo="$lo" -v hi="$hi" 'BEGIN {l = log((p > .02 ? p : .02) / n); if (l < 0) lo = c ":" l; else hi = c ":" l; split(lo, a, ":"); split(hi, b, ":");
            if (lo != "" && hi != "") d = a[1] + (b[1] - a[1]) * (-a[2]) / (b[2] - a[2]); else {d = -l / 1.08; if (d > 5) d = 5; if (d < -5) d = -5; d += c} printf "%.3f %s %s", d, lo == "" ? "-" : lo, hi == "" ? "-" : hi}')"
        [ "$lo" = - ] && lo=; [ "$hi" = - ] && hi=
    done
    i=$((i + 1)); [ "$p" = -1 ] && continue
    L="$(awk "BEGIN {printf \"%.2f:%.2f\", $c - $GAP, $c}")${REST:+:$REST}"; echo "$P $n lean $L $p $f"
    [ -z "$OUT" ] || awk -v l="$L" '$1 == "lean" {$0 = "lean " l} {print}' "$P" > "$OUT$i.prof"
done
rm -rf "$D"
