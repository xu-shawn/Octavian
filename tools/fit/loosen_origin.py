#!/usr/bin/env python3
"""tools/fit/loosen_origin.py IN.prof OUT.prof X [wide=1.5] [room=2] [floods=.5] [coarse=.5]: a (0, 0) profile opened up, for an even sample of real patches: gate windows wide times as wide, the phase cost's and the discs' limits up by room nats, the count's
bounds and every flood's limit times floods (all but the last flood's times coarse again: ragged patches fall apart on wide lattices), candidates from floods x X (M blocks^2). What it finds is biased only where even these limits turn a patch down."""
import sys
a=[x for x in sys.argv[1:] if '=' not in x]; o=dict(x.split('=') for x in sys.argv[1:] if '=' in x); w,r,f=float(o.get('wide',1.5)),float(o.get('room',2)),float(o.get('floods',.5)); c=float(o.get('coarse',.5)); X=float(a[2]); out=[]; L=open(a[0]).read().split('\n'); last=max(i for i,l in enumerate(L) if l.startswith('flood'))
for i_,l in enumerate(L):
    t=l.split('#')[0].split()
    if not t: continue
    if t[0]=='gate': h=float(t[4])*w; t[4]=f'{h:.4f}'; t=t if h<.5 else None
    elif t[0]=='phasecost': t[1]=f'{float(t[1])+r:.3f}'
    elif t[0]=='disc': i=t.index('<=')+1; t[i]=f'{float(t[i])+r:.3f}'
    elif t[0]=='cut': i=4; v=float(t[i]); t[i]=f'{v-.12*abs(v) if t[3]==">=" else v+.12*abs(v):.4f}'
    elif t[0]=='look': i=len(t)-1; v=float(t[i]); t[i]=f'{v-.15*abs(v)-.02 if ">=" in t else v+.15*abs(v)+.02:.4f}'
    elif t[0]=='count': t[4]=','.join(f'{q.split(":")[0]}:{max(1,int(float(q.split(":")[1])*f))}' for q in t[4].split(','))
    elif t[0]=='flood': t[-1]=f'{float(t[-1])*f*(1 if i_==last else c):.4g}'
    elif t[0]=='candidate': t[1]=f'{X*f:.4g}'
    if t: out.append(' '.join(t))
open(a[1],'w').write('\n'.join(out)+'\n')
