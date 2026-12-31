#!/usr/bin/env python3
"""tools/fit/ladder_fit.py SYNTH.gz RANDOM.gz IN.prof OUT.prof radius=R menu="STEP:LOWPASS:NEAR .." x=X [other=NS] [gstep=.2] [lowpass=-5] [room=1] [full=STEP]: what comes between the discs and the first full lattice
flood of a (0, 0) profile: a count, a cheap flood (or several, floods=N: on six sampler runs a second one fits better and holds up worse), any or none of them, and with which limits, for the most worlds of X found a second. From tools/fit/countfeat.cpp's rows of worlds with a patch of X at the origin and of
real seeds at the profile's floods. other: ns of the card a seed at the floods has cost before them (the gate, the phases, the discs, the origin's rule), from a real run: the more, the less a lost world pays.
Prices (GTX 1080 Ti, tools/bench/floodbench.cpp): an octave made, a point of the count, a cell of a lowpass flood and of a full one, each a value octave: PERM, CNT, LOW, FULL."""
import sys,itertools,numpy as np
sys.path.insert(0,__file__.rsplit('/',1)[0]); from count_fit import load,order
opt0=dict(x.split('=',1) for x in sys.argv[1:] if '=' in x); PERM,CNT,LOW,FULL=[float(v) for v in opt0.get('prices','1.6,.12,.12,.085').split(',')]
PLAN={'temperature':(-10,-8),'humidity':(-8,-7),'continentalness':tuple(range(-9,0)),'erosion':(-9,-8,-7,-6),'weirdness':(-7,-6,-5)}
def octaves(used,lp): return sum(2*max(1,sum(o<=lp for o in PLAN[c])) for c in used)
def quant(v,lose):   # the largest limit that at most `lose` of v miss
    q=np.sort(v); return q[min(int(np.floor(lose*len(q))),len(q)-1)] if len(q) else 0.
def main():
    A=[x for x in sys.argv[1:] if '=' not in x]; o=opt0; S,N=load(A[0]),load(A[1]); R=float(o['radius']); x=float(o['x']); menu=[tuple(float(v) if i==3 else int(v) for i,v in enumerate(q.split(':'))) for q in o['menu'].split()]; other=float(o.get('other',1500)); gs=float(o.get('gstep',.2)); clp=int(o.get('lowpass',-5))
    m=(S[:,0]<=float(o.get('room',1)))&(S[:,1]>0); per=int(o.get('per',200))
    if 'exact' in o:   # the sampler's worlds have X by their lattice flood; hits.csv of bin/origin_synth on them says which have it by the exact count
        import csv; big=np.zeros(len(S),bool); big[[int(q['index']) for q in csv.DictReader(open(o['exact'])) if q.get('exact') and float(q['exact'])>=x*1e6]]=True; print(f'  {big.sum()} of {len(S)} worlds have X by the exact count, {(m&big).sum()} of them pass the lines (limits + {o.get("room",1)})'); m&=big
    run=(np.arange(len(S))//per)[m] if len(S)>=2*per else np.arange(m.sum())%6; S=S[m]; used=o.get('channels','temperature humidity continentalness erosion weirdness').split(); fs=int(o['full']); ix=[4+(j+8)*17+i+8 for i,j in order(8)]
    cs,cn=np.cumsum(S[:,ix]==1,1),np.cumsum(N[:,ix]==1,1); full=PERM*(octaves(used,0)+12)+N[:,3]*FULL*(octaves(used,0)+24); nc=octaves(used,clp)
    starts=N[:,1]>0; assert starts.all()
    def counts(cs_,_):   # bounds for several losses: every 32 points
        out=[(None,np.ones(len(cs),bool),np.ones(len(cn),bool),np.zeros(len(cn)))]
        for total in (96,160,224,289):
            ks=[k for k in range(32,total,32) if total-k>=16]+[total]; ks=ks[-10:]
            for lose in (.01,.02,.03,.05,.08):
                for early in (.05,.15,.35,.7):
                    a=np.ones(len(cs),bool); b=np.ones(len(cn),bool); B=[]; pts=np.zeros(len(cn)); last=0; n0=len(cs)
                    for q,k in enumerate(ks):
                        left=lose*(early*(q+1)/max(1,len(ks)-1) if q<len(ks)-1 else 1); gone=n0-a.sum(); v=np.sort(cs[a,k-1]); t=v[max(0,min(int(np.floor(left*n0))-gone,len(v)-1))] if len(v) else 0
                        pts+=b*(k-last); last=k; a&=cs[:,k-1]>=t; b&=cn[:,k-1]>=t; B.append((k,int(t)))
                    out.append((B,a,b,PERM*nc+pts*nc*CNT))
        return out
    F=[(q,PERM*octaves(used,q[1])+N[:,5+289+2*i]*octaves(used,q[1])*LOW,S[:,4+289+2*i],N[:,4+289+2*i]) for i,q in enumerate(menu) if q[1]<99]; LOSE=(.003,.01,.02,.03,.05,.08); deep=int(o.get('floods',1)); C=counts(cs,None)
    def best_of(sel):   # (value, count, [(flood, its limit)..], worlds kept, real seeds left, ns in all): the best few ladders so far, each with one cheap flood more behind it, `floods` times
        n0=sel.sum(); start=[]
        for B,a,b,cc in C: c0=other+cc.mean(); start.append(((a&sel).sum()/n0/(c0+(full*b).sum()/len(b)),B,[],a,b,c0+(full*b).sum()/len(b),c0))
        best=max(start,key=lambda q:q[0]); live=start
        for level in range(deep):
            new=[]
            for v_,B,L,a,b,tot_,c0 in live:
                keep=(a&sel).sum()/n0
                for q,price,s,n in F:
                    c1=c0+(price*b).sum()/len(b)
                    if keep/c1<best[0]: continue
                    for lose in LOSE:
                        t=quant(s[a&sel],lose); a2=a&(s>=t); b2=b&(n>=t); tot=c1+(full*b2).sum()/len(b); new.append(((a2&sel).sum()/n0/tot,B,L+[(q,t)],a2,b2,tot,c1))
            new.sort(key=lambda q:-q[0]); live=new[:60]
            if live and live[0][0]>best[0]*1.005: best=live[0]
        return best
    every=np.ones(len(S),bool); v0=1/(other+full.mean()); r=best_of(every); held=[]
    for h in (0,1): q=best_of(run%2==h); held.append((q[3]&(run%2!=h)).sum()/max(1,(run%2!=h).sum())/q[5]/v0)
    print(f'  {len(S)} X worlds, {len(N)} real seeds; before the floods {other:.0f} ns, the full flood {full.mean():.0f} ns; best: {r[5]:.0f} ns in all, keeps {r[3].mean():.3f}, {r[4].mean():.4f} go to the full flood; value x{r[0]/v0:.2f}, fitted on half and judged on the other half x{np.mean(held):.2f}')
    L=[l for l in open(A[2]).read().split('\n') if not l.startswith('count ')]; first=[k for k,l in enumerate(L) if l.startswith('flood') and 'lowpass' not in l][0]; L=[l for k,l in enumerate(L) if not (l.startswith('flood') and k<first)]; first=[k for k,l in enumerate(L) if l.startswith('flood')][0]; new=[]
    # the full floods: the profile's own from step FULL on; a first full flood on another step is replaced
    if int(L[first].split()[1])!=fs:
        while first<len(L) and L[first].startswith('flood') and int(L[first].split()[1])>fs: L.pop(first)
        if not(L[first].startswith('flood') and int(L[first].split()[1])==fs): L.insert(first,f'flood {fs} conn8 {.85*x:.4g}')
    if r[1]: new.append(f'count {max(1,round(gs*R))} 8 {clp} '+','.join(f'{k}:{b}' for k,b in r[1] if b>0)+(f' w={o["countw"]}' if 'countw' in o else ''))
    for (st,lp,near,*w),t in r[2]: new.append(f'flood {st} conn8 lowpass={lp} near={near} {f"w={w[0]:g} " if w else ""}{(t-.5)*st*st*16/1e6:.4g}')
    L[first:first]=new; open(A[3],'w').write('\n'.join(L)); print('  '+'\n  '.join(new or ['nothing before the full flood']))
if __name__=='__main__': main()
