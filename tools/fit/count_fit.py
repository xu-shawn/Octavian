#!/usr/bin/env python3
"""tools/fit/count_fit.py SYNTH.gz RANDOM.gz IN.prof OUT.prof radius=R [lose=.03] [gstep=.2] [lowpass=-5] [point=.45] [flood=1] [room=1]: the `count` line of a (0, 0) profile, from tools/fit/countfeat.cpp's flags of
worlds with a patch of X at the origin and of real seeds at the profile's floods. After every 32 points of the lattice (core/profile.hpp's order) the seeds under a bound leave; the bounds lose LOSE of the
wanted worlds (those within ROOM nats of the profile's limits), and of the ways to share that loss out over the checks the cheapest is taken: POINT, what a point costs against a cell of the flood.
Prints what the bounds of one half of the worlds' runs keep of the other half, the points a seed takes and the share that is left."""
import sys,gzip,numpy as np
def load(p):
    b=gzip.open(p).read(); n,m=np.frombuffer(b[:8],np.int32); return np.frombuffer(b[8:],np.float32).reshape(n,m)
def order(K):
    o=[]; s=8
    while s:
        L=[(i,j) for j in range(-K,K+1) for i in range(-K,K+1) if i%s==0 and j%s==0 and (s==8 or i%(2*s) or j%(2*s))]; L.sort(key=lambda p:(p[0]*.7548776662466927+p[1]*.5698402909980532)%1); o+=L; s//=2
    return o
def plan(cs,cn,fl,ks,c_pt,lose):
    best=None
    for early in (.05,.1,.2,.35,.5,.75):
        a=np.ones(len(cs),bool); b=np.ones(len(cn),bool); B=[]; pts=0
        for q,k in enumerate(ks):
            left=lose*(early*(q+1)/max(1,len(ks)-1) if q<len(ks)-1 else 1); v=np.sort(cs[a,k-1]); allow=int(np.floor(left*len(cs)))-(len(cs)-a.sum()); t=v[max(0,min(allow,len(v)-1))]
            pts+=b.sum()*(k-(ks[q-1] if q else 0)); a&=cs[:,k-1]>=t; b&=cn[:,k-1]>=t; B.append(int(t))
        c=c_pt*pts/len(cn)+fl[b].sum()/len(cn)
        if best is None or c<best[0]: best=(c,B,pts/len(cn),b.mean(),a.mean())
    return best
if __name__=='__main__':
    A=[x for x in sys.argv[1:] if '=' not in x]; opt=dict(x.split('=') for x in sys.argv[1:] if '=' in x); S,N=load(A[0]),load(A[1]); R=float(opt['radius']); gs=float(opt.get('gstep',.2)); lose=float(opt.get('lose',.03)); pt=float(opt.get('point',.45))
    m=(S[:,0]<=float(opt.get('room',1)))&(S[:,1]>0); run=np.arange(len(S))[m]//200%2; S=S[m]; o=order(8); ix=[4+(j+8)*17+i+8 for i,j in o]; cs,cn=np.cumsum(S[:,ix]==1,1),np.cumsum(N[:,ix]==1,1); fl=N[:,3]; best=None
    for total in (64,96,128,192,289):
        ks=list(range(32,total,32)) if total<=289 else []; ks=[k for k in ks if total-k>=16]+[total]; ks=ks[:9]+[total] if len(ks)>10 else ks; r=plan(cs,cn,fl,ks,pt,lose); h=[]
        for i in (0,1):
            q=plan(cs[run==i],cn,fl,ks,pt,lose); a=np.ones((run!=i).sum(),bool)
            for t,k in zip(q[1],ks): a&=cs[run!=i][:,k-1]>=t
            h.append(a.mean())
        print(f'  {total:3d} points: cost {r[0]/fl.mean():.3f} of the flood, {r[2]:.0f} points a seed, {r[3]:.4f} left, keeps {r[4]:.3f}, on the other runs {np.mean(h):.3f}')
        if best is None or r[0]<best[0]: best=(*r,ks)
    line=f'count {max(1,round(gs*R))} 8 {opt.get("lowpass","-5")} '+','.join(f'{k}:{b}' for k,b in zip(best[5],best[1]) if b>0); print(line)
    L=[l for l in open(A[2]).read().split('\n') if not l.startswith('count ')]; i=[k for k,l in enumerate(L) if l.startswith('flood')][0]; L.insert(i,line); open(A[3],'w').write('\n'.join(L))
