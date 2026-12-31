#!/bin/bash
# tools/fit/origin_realfit.sh OUT BIOME Y X PATCHES.csv [fit options]: a (0, 0) profile fitted to the game's own large patches instead of the sampler's. PATCHES: "seed,x,z,M,.." (quarts) from whole-world searches, from as many
# runs as there are; a random cell of each becomes the origin (tools/fit/realworlds.cpp). (1) 7 of 10 patches: phases, discs (tools/fit/origin_fit.py) and the full floods' limits, from what every lattice step makes of them, (2) a count and a cheap
# flood before those (tools/fit/ladder_fit.py), (3) the other 3 of 10: the share found by today's profile, those in ALSO and the new ones.   N=600: patches used, CELLS=1 places of each.   BLUR=1: a profile with areablur too.   VARIANTS="tend=300:discs=7": more fits.   With GPU=1 (THREADS=4): (4) all of them side by side on real seeds, finds from .6 .. 1.1 X with every flood and the candidate lowered alike (tools/fit/origin_arms.sh); without a card only the share is judged
# LOOSE=SECS (with GPU=1; PATCHES then is not read): the patches come from the origin itself, a run of SECS of today's profile opened up (tools/fit/loosen_origin.py): the N largest finds, and all that follows is fitted and judged at the smallest of them
# OPEN=SECS (with GPU=1; PATCHES then is not read): the patches come from a whole-world run of SECS that chooses its worlds by wide phase windows only (tools/fit/loosen_anywhere.py, OWIDE=1.6 times today's, 0: none), from OLEAST=.8 X: patches
# of ordinary runs carry the choice that found them, and phases fitted to those come out too narrow
O=$1; b=$2; y=$3; x=$4; C=$5; shift 5; mkdir -p $O smp; XT=$x; Q0=profiles/sb/origin/$b.prof
if [ -n "$LOOSE" ]; then D=smp/lo_$b; rm -rf $D; mkdir -p $D; touch $D/candidates.txt; python3 tools/fit/loosen_origin.py $Q0 $D.prof $x floods=${FLOODS:-.55} wide=${WIDE:-1.5} room=${ROOM:-2}; timeout -s INT $LOOSE bin/origin $D.prof ${LSTART:-1000000000000000} 0 $D 4 gpu=1 2> $D.log; tail -3 $D.log
  C=smp/lo_$b.csv; x=$(python3 - $D/hits.csv $C ${N:-600} <<'P'
import csv,sys
H=sorted({(float(q['exact'])/1e6,q['seed']) for q in csv.DictReader(open(sys.argv[1])) if q.get('exact') and float(q['exact'])>0},reverse=True)[:int(sys.argv[3])]; open(sys.argv[2],'w').writelines(f'{s},0,0,{m:.6g},{i}\n' for i,(m,s) in enumerate(H)); print('%.4g'%H[-1][0] if H else 0)
P
); gzip -1 < $C > $O/$b.loose.csv.gz; echo "$b: $(wc -l < $C) finds of a loose run from ${x}M (X $XT)"; rm -rf $D; fi
if [ -n "$OPEN" ]; then D=smp/op_$b; rm -rf $D; mkdir -p $D; python3 tools/fit/loosen_anywhere.py ${WHOLE:-profiles/sb/bounded/$b.prof} $D.prof $(python3 -c "print(${OLEAST:-.8}*$x)") wide=${OWIDE:-1.6}; timeout -s INT $OPEN bin/anywhere $D.prof ${OSTART:-1000000000000000} 0 $D 4 gpu=1 2> $D.log; tail -1 $D.log
  C=smp/op_$b.csv; python3 - $D/hits.csv $C $x ${OLEAST:-.8} <<'P'
import csv,sys
H={}
for q in csv.DictReader(open(sys.argv[1])):
    try: m=float(q['exact'])/1e6
    except Exception: continue
    if m>=float(sys.argv[4])*float(sys.argv[3]): H[(q['seed'],round(m,4))]=(m,q['x'],q['z'])
H=sorted(((m,s,x,z) for (s,_),(m,x,z) in H.items()),reverse=True); open(sys.argv[2],'w').writelines(f'{s},{x},{z},{m:.6g},{i}\n' for i,(m,s,x,z) in enumerate(H)); print(f'{len(H)} patches of {sys.argv[4]} X and more from open worlds, {sum(h[0]>=float(sys.argv[3]) for h in H)} of X')
P
  gzip -1 < $C > $O/$b.open.csv.gz; rm -rf $D; fi
r=$(python3 -c "print('%.1f' % (($x * 1e6 / 3.14159265) ** .5 / 4))"); P0=$Q0; T=${THREADS:-1}; now() { echo "$(date +%T) $*"; }
read -r base MENU <<< "$(python3 -c "
import math
b=2**max(2,round(math.log2($r/48))); L=int(math.log2(b)); print(b, ' '.join(f'{int(b*q)}:{-(L+d)}:2' for q in (1,1.5,2,3,4) for d in (1,2,3) if L+d<=8), f'{8*b}:-8:2', f'{4*b}:-8:2')")"; echo "$b: R $r, full floods from step $base, menu $MENU"
if [ -n "$LOOSE" ]; then cp $C smp/$b.cells; else zcat -f $C | python3 -c "
import sys,random; random.seed(2); L=[l.strip().split(',') for l in sys.stdin]; big=[l for l in L if float(l[3])>=$x]; L=big if len(big)>=${N:-600}*.7 else L; n=len(L); L=L[:${N:-600}]
sys.stderr.write(f'{n} patches, {len(L)} taken, {min(float(l[3]) for l in L):.4g}-{max(float(l[3]) for l in L):.4g}M\n'); print('\n'.join(','.join(l[:3]) for l in L))" > smp/$b.places
bin/realworlds $b $y /dev/null cells=${CELLS:-1} step=$(python3 -c "print(2 if $x<2 else 4 if $x<10 else 8)") threads=$T < smp/$b.places > smp/$b.cells; fi
# (the shift that the game adds to a place reads its noise with x and z in turn on the same axis, so a moved world has another one: a cell near a patch's edge may be off it, a thin neck may break: such worlds, one in twenty, go)
bin/realworlds $b $y smp/$b.all.bin < smp/$b.cells; MENU=4:99:0 THREADS=$T bin/countfeat smp/$b.all $r $P0 -5 $base synth smp/$b.all.bin > /dev/null; gzip -1 -f smp/$b.all; python3 - smp/$b.all.gz smp/$b.cells $x <<'P'
import sys; sys.path.insert(0,'tools/fit'); from count_fit import load
S=load(sys.argv[1]); L=open(sys.argv[2]).read().split('\n')[:-1]; assert len(S)==len(L); K=[l for l,s in zip(L,S) if s[4+289]*256e-6>=.8*min(float(sys.argv[3]),float(l.split(',')[3]))]; open(sys.argv[2],'w').write('\n'.join(K)+'\n'); print(f'{len(K)} of {len(L)} moved worlds have their patch at the origin')
P
awk -F, '$5%10<7' smp/$b.cells > smp/$b.fit.csv; awk -F, '$5%10>=7' smp/$b.cells > smp/$b.jud.csv; for k in fit jud; do bin/realworlds $b $y smp/$b.$k.bin < smp/$b.$k.csv; done; cp smp/$b.cells $O/$b.cells.csv; now cells
bin/originfeat smp/$b.of $r synth smp/$b.fit.bin > /dev/null; FULLSTEPS="128:-8:1 128:-8:2 128:-7:1 64:-8:1 64:-7:1 32:-6:1 64:99:2 32:99:2 16:99:2 8:99:2 4:99:0"; MENU="$FULLSTEPS" THREADS=$T bin/countfeat smp/$b.st $r $P0 -5 $base synth smp/$b.fit.bin; gzip -1 -f smp/$b.st
python3 - smp/$b.st.gz smp/$b.fit.csv smp/$b.tab.csv "$FULLSTEPS" $x <<'P'
import sys; sys.path.insert(0,'tools/fit'); import numpy as np; from count_fit import load
S=load(sys.argv[1]); R=[l.strip().split(',') for l in open(sys.argv[2])]; M=[int(q.split(':')[0]) for q in sys.argv[4].split()]; assert len(S)==len(R)
H='128c8lp8n1,128c8lp8n2,128c8lp7n1,64c8lp8n1,64c8lp7n1,32c8lp6n1,64c8,32c8,16c8,8c8,4c8'.split(','); E=np.array([[S[i,4+289+2*k]*m*m*16e-6 for k,m in enumerate(M)] for i in range(len(S))]); e=np.array([float(q[3]) for q in R])
with open(sys.argv[3],'w') as f:
    f.write('root,exact,'+','.join(H)+',2c8,16c4,8c4,4c4,4c8w7\n')
    for i,q in enumerate(R): f.write(f'{q[4]},{e[i]:.6g},'+','.join('%.5g'%v for v in E[i])+(',%.5g'%e[i])*5+'\n')
print(f'{len(R)} patches; size by each lattice / exact at 2 10 50%: '+', '.join(h+' '+'/'.join('%.2f'%v for v in np.quantile(E[:,k]/e,[.02,.1,.5])) for k,h in enumerate(H)))
P
gzip -1 < smp/$b.tab.csv > $O/$b.steps.csv.gz; bin/originfeat smp/null.$b $r random ${NULL:-50000} > /dev/null; now features
V=(real); X=(${VARIANTS//:/ }); for q in "${X[@]}"; do V+=(real${#V[@]}); done; P=($P0 ${ALSO//,/ })
for k in ${!V[@]}; do o=(); [ $k -gt 0 ] && o=(${X[$((k-1))]//+/ }); OMP_NUM_THREADS=1 python3 -W ignore tools/fit/origin_fit.py $b smp/null.$b $O/$b.${V[$k]}.disc.prof $P0 smp/$b.of:smp/$b.tab.csv byrun=0 radius=$r x=$x "$@" "${o[@]}" > $O/$b.${V[$k]}.fit 2>&1 & [ $(((k + 1) % T)) = 0 ] && wait; done; wait; now fitted
if [ "${BLUR:-0}" = 1 ] && grep -q "^gate" $O/$b.real.disc.prof; then   # another kind of profile on the same gates and phase cost: the soft area over octaves blurred at 3 x 3 centres (areablur)
  export BLURS=${BLURS:-0.5:0.35,0.75:0.5,1:0.7,0:1.1}; python3 - $O/$b.real.disc.prof > smp/$b.lw.prof <<'P'
import sys
for l in open(sys.argv[1]):
    t=l.split('#')[0].split()
    if t and t[0]=='gate': t[4]='%.4f'%min(.4999,1.6*float(t[4])); print(' '.join(t))
    elif t and t[0] in ('target','world','region','y','seeds','flood','candidate','window'): print(l,end='')
P
  THREADS=$T bin/gridfeat smp/$b.ng $r gate smp/$b.lw.prof 40000 > smp/$b.ngt; python3 -c "import re; a,b=re.search(r'(\d+) of (\d+) seeds',open('smp/$b.ngt').read()).groups(); open('smp/$b.ng.share','w').write(str(int(a)/int(b)))"
  THREADS=$T bin/gridfeat smp/$b.xg $r synth smp/$b.fit.bin; OMP_NUM_THREADS=$T python3 -W ignore tools/fit/area_fit.py $O/$b.real.disc.prof smp/$b.ng $O/$b.blur.disc.prof smp/$b.xg x=$x grids=$(python3 -c "print(','.join('b%d'%i for i in range(len('$BLURS'.split(',')))))") tend=250 split=6 loose=1.6 > $O/$b.blur.fit 2>&1; V+=(blur); now blurred; fi
for k in ${!V[@]}; do v=${V[$k]}; d=$O/$b.$v.disc.prof
  grep -q "^gate" $d 2>/dev/null || { tail -3 $O/$b.$v.fit; continue; }; export MENU; SEEDS=smp/$b.fit.csv THREADS=$T bin/countfeat smp/$b.s $r $d -5 $base synth smp/$b.fit.bin > /dev/null; THREADS=$T bin/countfeat smp/$b.r $r $d -5 $base random ${SEEDS:-1500} 0 > smp/$b.rt; tail -1 smp/$b.rt; gzip -1 -f smp/$b.s smp/$b.r
  other=$(python3 - $O/$b.$v.fit smp/$b.rt <<'P'
import re,sys   # ns of a card a seed at the floods has cost: the fit's price of an index without its last part, over the share of the indices that come so far
m=re.findall(r'at (\d+) ps an index .*?gated ([\d.e-]+), phases pass [\d.]+, ([\d.]+) ns a gated seed, ([\d.e-]+) left',open(sys.argv[1]).read())[-1]; n,k=re.findall(r'(\d+) rows from (\d+) seeds',open(sys.argv[2]).read())[-1]; ps,a,t,l=map(float,m); print(int(max(50,(ps-1000*a*l*250)/1000*int(k)/int(n))))
P
); echo "$v: $other ns before the floods"; python3 tools/fit/ladder_fit.py smp/$b.s.gz smp/$b.r.gz $d $O/$b.$v.prof radius=$r x=$x menu="$MENU" other=$other full=$base per=20 2>&1 | tee $O/$b.$v.txt; [ -s $O/$b.$v.prof ] && P+=($O/$b.$v.prof); now "ladder $v"; done
for p in ${P[@]}; do D=smp/j_$b; rm -rf $D; mkdir -p $D; touch $D/candidates.txt; timeout 3000 bin/origin_synth $p 0 0 $D $T gpu=${GPU:-0} synth=smp/$b.jud.bin candidate=$(python3 -c "print(.88*$x)") 2> $D/log
  python3 - $b $p $D/hits.csv smp/$b.jud.csv <<'P' | tee -a $O/judge.txt
import csv,sys
n=sum(1 for _ in open(sys.argv[4])); k=len({q['index'] for q in csv.DictReader(open(sys.argv[3])) if q.get('exact') and float(q['exact'])>0}); print(f'{sys.argv[1]} {sys.argv[2]} share {k} / {n} = {k/n:.3f}')
P
  grep -h " in .* out " $D/log | tail -16 | sed "s#^#   #" >> $O/judge.stages.txt; done; now judged
Z=.6,.7,.8,.9,1,1.1; [ -n "$LOOSE" ] && Z=1,1.1,1.2,1.3,1.4,1.6
[ "${GPU:-0}" = 1 ] && bash tools/fit/origin_arms.sh $O ${REPS:-2} ${SECS:-40} ${START:-1} $(python3 -c "print(','.join('%.4g' % ($x * q) for q in ($Z)))") $(for p in ${P[@]}; do case ${LOOSE:+$p} in $O/*) echo $p;; *) [ -n "$LOOSE" ] && echo $p${LOOSE:++floodscale=$(python3 -c "print('%.3f' % ($x / $XT))")+candidate=$x} || echo $p+floodscale=.7+candidate=$(python3 -c "print('%.4g' % (.6 * $x))");; esac; done); now done; rm -rf smp/$b.* smp/j_$b smp/null.$b; exit 0
