# tools/fit/worthdata.py RUN_DIR X_MILLIONS OUT [MAX]: the worlds that a whole-world run scanned (worldlog=1) and the largest find of each over X, for bin/worthfit: records of uint64 index, float32 size/X, float32 the worlds it stands for (of those without a find at most MAX, 130000, are kept)
import sys,gzip,csv,os,struct
G=0x9e3779b97f4a7c15; S=0x6a09e667f3bcc909; M=2**64-1; I=pow(G,-1,2**64)   # `seeds ap`: seed = (index * G) ^ S
def rd(p): return gzip.open(p+'.gz','rt') if os.path.exists(p+'.gz') else open(p)
d,X,out=sys.argv[1],float(sys.argv[2])*1e6,sys.argv[3]; best={}
for r in csv.DictReader(rd(d+'/hits.csv')):
    v=max(float(r[k] or 0) for k in('exact',) ) or next((float(r[k]) for k in('s4','s8','s16','s32','s64') if float(r[k] or 0)>0),0); k=int(r['seed'])&M; best[k]=max(best.get(k,0),v/X)
import random; random.seed(1); W=[]
for l in rd(d+'/worlds.csv'):
    try: W.append(int(l.split(',',1)[0])&M)
    except ValueError: pass
f=[k for k in W if best.get(k,0)>0]; o=[k for k in W if best.get(k,0)<=0]; q=min(1,(int(sys.argv[4]) if len(sys.argv)>4 else 130000)/max(1,len(o)))
with open(out,'wb') as h:
    for k in f: h.write(struct.pack('<Qff',(k^S)*I&M,best[k],1))
    for k in o:
        if random.random()<q: h.write(struct.pack('<Qff',(k^S)*I&M,0,1/q))
print(len(W),'worlds,',len(f),'with a logged find')
