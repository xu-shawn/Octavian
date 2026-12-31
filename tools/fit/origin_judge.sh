#!/bin/bash
# tools/fit/origin_judge.sh OUT BIOME X FILE.bin SECS PROFILE...: how fast each (0, 0) profile finds patches of X: the share of synthetic worlds with such a patch (tools/fit/cardsample.cpp) that
# come through the whole profile, times the seeds a second of a real run of SECS (0: none), one card. A line a profile: share, seeds/s, their product
O=$1; b=$2; X=$3; F=$4; S=$5; shift 5; T=${THREADS:-4}; mkdir -p $O; i=0
for p in "$@"; do i=$((i+1)); D=smp/j_$b.$i; rm -rf $D; mkdir -p $D/s $D/r; touch $D/s/candidates.txt $D/r/candidates.txt
  timeout 1500 bin/origin_synth $p 0 0 $D/s $T gpu=1 synth=$F candidate=$X 2> $D/s/engine.log
  n=$(python3 -c "import struct;print(struct.unpack('<i', open('$F','rb').read(12)[8:])[0])"); k=$(awk -F, -v x=$X 'NR==1{for(i=1;i<=NF;i++) if($i=="exact") c=i; next} $c>=x*1e6{n++} END{print n+0}' $D/s/hits.csv)
  r=0; if [ "$S" -gt 0 ]; then timeout -s INT $S bin/origin $p ${START:-1000000000000000} 0 $D/r $T gpu=1 hitfloor=0.5 2> $D/r/engine.log; r=$(tail -1 $D/r/progress.jsonl | python3 -c "import json,sys;d=json.loads(sys.stdin.readline());print(d['seeds']/d['t'])"); fi
  python3 -c "k,n,r=$k,$n,$r;print('%-24s X %g %-52s share %d / %d = %.3f  seeds/s %.4g  product %.4g' % ('$b',$X,'$p',k,n,k/n,r,r*k/n))" | tee -a $O/judge.txt
  { grep -h "passed\|share\|stage\| in .* out \|busy" $D/s/engine.log | tail -30; grep -h " in .* out \|busy" $D/r/engine.log 2>/dev/null | tail -16; } > $O/$b.$i.log 2>/dev/null
done
