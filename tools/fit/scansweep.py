#!/usr/bin/env python3
"""scansweep.py NAME KNOWN HITS_OF_THE_KNOWN_WORLDS HITS_OF_FRESH_SEEDS LOG [options, printed]: one line of tools/fit/scansweep.sh"""
import sys,re,csv,os
n,K,h1,h2,log=sys.argv[1:6]; k=open(K).read().split('\n'); X,R=map(float,k[0].split()); P=[l.split() for l in k[1:] if l]
def rd(f):
    o=[]
    if os.path.exists(f):
        for r in csv.DictReader(open(f)):
            try: o.append((r['seed'],float(r['x']),float(r['z']),float(r['exact'] or 0)/1e6))
            except Exception: pass
    return o
H={}; [H.setdefault(s,[]).append((x,z)) for s,x,z,e in rd(h1)]
got=[(float(m),any((float(x)-a)**2+(float(z)-c)**2<(3*R)**2 for a,c in H.get(s,()))) for s,x,z,m in P]
rec=lambda q:(sum(g for m,g in got if m>=q*X),sum(m>=q*X for m,g in got)); t=open(log).read(); w=re.findall(r'done: (\S+) seeds in (\S+) s, (\d+) worlds',t); pl=re.findall(r'([\d.]+) places under cut2.*?; (\d+) lists',t); c=re.findall(r'card busy [\d.]+%: ([^\n;]*)',t)
ws=float(w[-1][2])/float(w[-1][1]) if w else 0; sh={a:float(b) for a,b in re.findall(r'([a-z][a-z ]*) ([\d.]+)%',c[-1])} if c else {}; f=[e for *_,e in rd(h2)]
a,b=rec(0),rec(.8); r=(a[0]/max(a[1],1)); g=sh.get('gate',0)+sh.get('cuts and origin',0)+sh.get('screen',0); ms=1000/ws if ws else 0
print(f"{n:8s} known {a[0]:3d}/{a[1]} .8X {b[0]:3d}/{b[1]} | {ws:7.1f} worlds/s, choice {g:.0f}% scan {sh.get('scan',0):.0f} share {sh.get('share',0):.0f} floods {sh.get('floods',0):.0f} fine {sh.get('finer floods and exact',0):.0f} | places {pl[-1][0] if pl else '?'} full {pl[-1][1] if pl else '?'} | recall x worlds/s {r*ws:7.1f} | fresh finds .6X {sum(e>=.6*X for e in f)} .7X {sum(e>=.7*X for e in f)} | {' '.join(sys.argv[6:])}")
