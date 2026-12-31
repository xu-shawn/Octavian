#!/bin/bash
# tools/fit/origin_sample.sh OUT BIOME Y X[,X2] COARSE FINE [sampler options]: worlds with a patch of X at the origin (tools/fit/cardsample.cpp), their features (tools/fit/originfeat.cpp) and the
# profile fitted to them (tools/fit/origin_fit.py). Runs in the package folder; the results go to OUT (the whole .bin files stay here, some 120 worlds of each go). SAMPLER=bin/cardsample_cpu: without a card
O=$1; b=$2; y=$3; X=$4; c=$5; f=$6; shift 6; mkdir -p $O smp; R() { python3 -c "print('%.1f' % (($1 * 1e6 / 3.14159265) ** .5 / 4))"; }
${SAMPLER:-bin/cardsample} $b $y ${SEED:-1} smp/$b $X coarse=$c fine=$f "$@" 2> $O/$b.log || { tail -3 $O/$b.log; exit 1; }
for x in ${X//,/ }; do r=$(R $x); x=$(python3 -c "print('%g' % $x)"); [ -f smp/${b}_$x.bin ] || continue
  bin/originfeat smp/${b}_$x.feat $r synth smp/${b}_$x.bin; gzip -1 < smp/${b}_$x.feat > $O/${b}_$x.feat.gz; cp smp/${b}_$x.csv smp/${b}_$x.few.bin $O/; rm smp/${b}_$x.bin
  if [ -z "$NOFIT" ]; then bin/originfeat smp/null.feat $r random ${NULLS:-60000} > /dev/null; python3 tools/fit/origin_fit.py $b smp/null.feat $O/${b}_$x.prof profiles/sb/origin/$b.prof smp/${b}_$x.feat:smp/${b}_$x.csv radius=$r x=$x > $O/${b}_$x.fit 2>&1; fi
done
grep -h "climbed\|ln P" $O/$b.log | tail -2
