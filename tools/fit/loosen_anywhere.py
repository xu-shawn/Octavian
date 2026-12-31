#!/usr/bin/env python3
"""tools/fit/loosen_anywhere.py IN.prof OUT.prof X [wide=1.6] [floods=.7] [keep=]: a whole-world profile that chooses its worlds by wide phase windows only, for an even sample of real patches of X M blocks^2 and more: seq, worth and the phase
sum go, gates are wide times as wide (gone from .5 on; wide=0: every gate goes), the ladder is lowered by floods and so that a patch of X is a candidate. For fits of phases: patches from ordinary runs carry the choice that found them."""
import sys
a=[x for x in sys.argv[1:] if '=' not in x]; o=dict(x.split('=') for x in sys.argv[1:] if '=' in x); w,f,X=float(o.get('wide',1.6)),float(o.get('floods',.7)),float(a[2]); out=[]
L=[l.split('#')[0].split() for l in open(a[0])]; top=next(float(t[1]) for t in L if t and t[0]=='candidate'); s=min(1.,X/top)
for t in L:
    if not t or t[0] in ('seq','seqtrait','worth','worthterm','phasesum','phasecost','trait','joint','peaks'): continue
    if t[0]=='gate': h=float(t[4])*w; t[4]=f'{h:.4f}'; t=t if 0<h<.5 else None
    elif t[0]=='flood': t[-1]=f'{float(t[-1])*s*f:.4g}'
    elif t[0]=='candidate': t[1]=f'{X:.4g}'
    if t: out.append(' '.join(t))
open(a[1],'w').write('\n'.join(out)+'\n')
