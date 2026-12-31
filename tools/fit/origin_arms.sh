#!/bin/bash
# tools/fit/origin_arms.sh OUT REPS SECS START SIZES ARM.prof..: (0, 0) profiles side by side on real seeds, SECS an arm in turn, REPS times, every arm of a round from the same start: how many patches of each of SIZES (M blocks2, with commas) a run found.
# ARM.prof+key=value+..: with overrides. The logs' stage lines stay in OUT/log.R.I, the hits from the first size on in OUT/hits.R.I.csv. For biomes whose large worlds the sampler does not give (rivers), and for what a stage costs.
O=$1; REPS=$2; SECS=$3; START=$4; Z=$5; shift 5; mkdir -p $O smp
for r in $(seq 1 $REPS); do i=0; for a in "$@"; do i=$((i+1)); IFS=+ read -ra p <<< "$a"; d=smp/arm.$r.$i; rm -rf $d; mkdir -p $d
  timeout -s INT $SECS bin/origin ${p[0]} $((START + r))000000000000000 0 $d 4 gpu=1 hitfloor=0.4 ${p[@]:1} 2> $d/log; grep -v CANDIDATE $d/log > $O/log.$r.$i
  python3 - $d $Z "$a" $r $O/hits.$r.$i.csv <<'X'
import csv,re,sys
d,z,a,r,out=sys.argv[1:]; z=[float(v) for v in z.split(',')]; t=open(d+'/log').read(); H=[(float(q['exact']),q) for q in csv.DictReader(open(d+'/hits.csv')) if q.get('exact')]; m=re.findall(r'\(([\d.e+]+)/s\), best',t)
with open(out,'w') as f: f.write('seed,exact\n'); f.writelines(f"{q['seed']},{q['exact']}\n" for e,q in H if e>=z[0]*1e6)
print('real',r,a.split('/')[-1],'seeds/s',m[-1] if m else '?','finds from',' '.join(f'{v:g}M:{sum(e>=v*1e6 for e,_ in H)}' for v in z),'largest %.3g'%(max([e for e,_ in H]+[0])/1e6),flush=True)
X
done; done | tee $O/arms.txt
