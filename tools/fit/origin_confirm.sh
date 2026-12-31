#!/bin/bash
# tools/fit/origin_confirm.sh OUT BIOME Y X COARSE FINE OLD.prof NEW.prof..: profiles that were chosen on one sample, judged on others: (1) tools/fit/origin_check.sh on fresh sampler worlds (S0, 500 unless set), (2) real seeds: REPS (2) times SECS (60) an arm in turn,
# every arm from the same start (SHIFT="D ..": the last profile also with each phase and disc limit D nats higher), patches of .4 .5 .6 .7 .8 X counted (floods scaled by .6; the count's and the cheap flood's limits are set for X, so what is far below X is found less often than X itself is)
O=$1; b=$2; y=$3; x=$4; c=$5; f=$6; shift 6; mkdir -p $O smp; A=("$@")
for D in $SHIFT; do q=$O/$b.shift$D.prof; python3 - "${@: -1}" $D > $q <<'X'
import re,sys
D=float(sys.argv[2])
for l in open(sys.argv[1]).read().split('\n'):
    if l.startswith('phasecost '): p=l.split(); p[1]='%.3f'%(float(p[1])+D); l=' '.join(p)
    elif l.startswith('disc '): l=re.sub(r'<= (-?[\d.]+)',lambda m:'<= %.3f'%(float(m[1])+D),l)
    print(l)
X
A+=($q); done; set -- "${A[@]}"
S0=${S0:-500} bash tools/fit/origin_check.sh $O $b $y $x $c $f ${RUNS:-8} 45 "$@"
for r in $(seq 1 ${REPS:-2}); do i=0; for p in "$@"; do i=$((i+1)); d=smp/rs_$b.$r.$i; rm -rf $d; mkdir -p $d; timeout -s INT ${SECS:-60} bin/origin $p $((${START:-1} + r))000000000000000 0 $d 4 gpu=1 hitfloor=0.4 floodscale=0.6 2> $d/log
  python3 - $d $x $p $r <<'X'
import csv,re,sys
d,x,p,r=sys.argv[1],float(sys.argv[2])*1e6,sys.argv[3],sys.argv[4]; t=open(d+'/log').read(); e=[float(q['exact']) for q in csv.DictReader(open(d+'/hits.csv')) if q.get('exact')]
print('real',r,p,'seeds/s',re.findall(r'\(([\d.e+]+)/s\), best',t)[-1],'finds at .4 .5 .6 .7 .8 X',*[sum(v>=f*x for v in e) for f in (.4,.5,.6,.7,.8)],'largest %.3g'%(max(e+[0])/x))
X
done; done | tee $O/$b.real
