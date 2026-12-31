#!/bin/bash
# tools/fit/origin_check.sh OUT BIOME Y X COARSE FINE RUNS SECS PROFILE...: a fresh sample (RUNS runs of the card sampler, PER worlds each, merged by tools/fit/synth_cat.py;
# sampler seeds S0+1.., S0=30 unless set: the same S0 gives the same worlds, so a new round of profiles needs a new S0; KNOWN=FILE: chains from known patches),
# then tools/fit/origin_judge.sh: each profile's share of those worlds found, the seeds a second of a real run of SECS, and per run the worlds found (OUT/BIOME.runs: ln P of the run, then found of PER for each profile)
O=$1; b=$2; y=$3; x=$4; c=$5; f=$6; R=$7; S=$8; shift 8; mkdir -p $O smp; g=$(python3 -c "print('%g' % $x)"); F=(); P=()
for s in $(seq $((${S0:-30} + 1)) $((${S0:-30} + R))); do bin/cardsample $b $y $s smp/c$s.$b $x coarse=$c fine=$f n=2048 sweeps=40 last=80 save=400 ${KNOWN:+start=$KNOWN from=${FROM:-.5}} 2> smp/c$s.$b.log; F+=(smp/c$s.${b}_$g.bin); P+=($(grep -o "ln P -*[0-9.]*, exact" smp/c$s.$b.log | tail -1 | awk '{print $3}' | tr -d ,)); done
k=$(python3 tools/fit/synth_cat.py smp/check_$b.bin ${PER:-200} ${F[@]}); echo "$b: $k runs, ln P ${P[*]}"
bash tools/fit/origin_judge.sh $O $b $x smp/check_$b.bin $S "$@"
i=0; for p in "$@"; do i=$((i+1)); awk -F, -v x=$x 'NR==1{for(j=1;j<=NF;j++){if($j=="exact")c=j; if($j=="index")d=j}; next} $c>=x*1e6{print int($d/'${PER:-200}')}' smp/j_$b.$i/s/hits.csv | sort -n | uniq -c | awk -v i=$i '{print i, $2, $1}'; done > $O/$b.found
echo "${P[*]}" > $O/$b.lnp; [ -n "$KEEP" ] && cp smp/check_$b.bin $O/; rm -f smp/c*.$b* smp/check_$b.bin
