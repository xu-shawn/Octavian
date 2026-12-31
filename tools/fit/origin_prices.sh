#!/bin/bash
# tools/fit/origin_prices.sh OUT SECS PROFILE[+key=value]..: what each stage of a (0, 0) profile costs the card, by runs of the profile cut short: every line after the k-th cost line gone and that line's limit under 0, so that nothing goes on.
# A line a run: ps an index, the share of the seeds that the gate lets through. The difference between two rows is what the later stage costs. (The log's own shares of the card split the time between kernels in flight at once: no guide to a small stage.)
O=$1; S=$2; shift 2; mkdir -p $O smp
for a in "$@"; do IFS=+ read -ra p <<< "$a"; n=$(basename ${p[0]} .prof); python3 - ${p[0]} smp/pr_$n <<'P'
import sys
L=[l for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]; c=[i for i,l in enumerate(L) if l.split()[0] in ('phasecost','disc')]; k=0
def limit(l,v):
    t=l.split(); i=1 if t[0]=='phasecost' else t.index('<=')+1; t[i]=v; return ' '.join(t)+'\n'
for j in c: open(f'{sys.argv[2]}.{k}.prof','w').writelines(limit(l,'-1') if i==j else l for i,l in enumerate(L) if i<=j or i>c[-1]); k+=1
open(f'{sys.argv[2]}.{k}.prof','w').writelines(L)
P
for q in $(ls smp/pr_$n.*.prof | sort -t. -k2 -n); do d=smp/pr_run; rm -rf $d; mkdir -p $d; timeout -s INT $S bin/origin $q ${START:-1000000000000000} 0 $d 4 gpu=1 hitfloor=0.5 ${p[@]:1} 2> $d/log
python3 - $a $q $d/log <<'P'
import re,sys
t=open(sys.argv[3]).read(); m=re.findall(r'done: ([\d.e+]+) seeds in ([\d.]+) s .*card busy ([\d.]+)%',t)[-1]; g=re.findall(r'\n  gate +in ([\d.e+]+) out ([\d.e+]+)',t)[-1]; o=re.findall(r'\n +origin +in ([\d.e+]+) out ([\d.e+]+)',t); r=re.findall(r'\n +(count|lattice [^\n]*?|exact) +in ([\d.e+]+) out',t); k=sys.argv[2].split('.')[-2]; L=[l.split()[0]+' '+l.split()[1] for l in open(sys.argv[2]) if l.split() and l.split()[0] in ('phasecost','disc')]
n=float(m[0]); print(f"{sys.argv[1].split('/')[-1]:44s} {k} {'up to '+L[-1] if L else '':28s} {float(m[1])*1e12/n:7.2f} ps an index, card busy {m[2]}%, gated {float(g[1])/float(g[0]):.3e}, at the origin's rule {float(o[-1][0])/n if o else 0:.2e} of the indices, past it {float(o[-1][1])/n if o else 0:.2e}; "+', '.join(f'{x} {float(y)/n:.2e}' for x,y in r),flush=True)
P
done; done | tee -a $O/prices.txt; rm -rf smp/pr_*; exit 0
