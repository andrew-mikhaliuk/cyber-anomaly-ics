from core import *
import itertools,ctypes,warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
lib=ctypes.CDLL('./rank.so')
lib.rankboot.argtypes=[ctypes.c_int]*3+[np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]*4+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
lib.rankboot.restype=None
df=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip')
y=df.label.to_numpy(bool);ep=np.array(episodes(y));on=ep[:,0];n=len(y)
models='B P C P+C PCA IF matched old_P old_P+C old_C old_baseline'.split()
main=models[:7]
pairs=[(a,b) for a,b in itertools.combinations(main,2) if b!='P' and a!='P']+[(k,'P') for k in main if k!='P']+[('old_P+C','old_P')]+[(k+'_held',k) for k in main]
pairs+=[('P+C','old_P+C'),('P','old_P')]
def info(a,p,g,w):
 def count(v):return w@np.bincount(g,weights=v,minlength=w.shape[1])
 tp=count(p&y);fp=count(p&~y);pos=count(y);neg=count(~y)
 d=delay(y,p);ev=w[:,g[on]]
 f=count(start(p)&~y)/neg*3600
 return dict(f1=2*tp/(pos+tp+fp),precision=tp/np.maximum(1,tp+fp),recall=tp/pos,fnr=1-tp/pos,fpr=fp/neg,normal_pct=100*fp/neg,
  fa_h=f,hit_rate=(ev@np.isfinite(d))/ev.sum(1),hits=ev@np.isfinite(d),delay=d)
def bounds(v,**kw):
 lo,hi=np.nanquantile(v[1:],[.025,.975]) if np.isfinite(v[1:]).any() else (np.nan,np.nan)
 return dict(**kw,estimate=v[0],lo=lo,hi=hi,zero=lo<=0<=hi if np.isfinite(lo) else None,n_valid=np.isfinite(v[1:]).sum())
def med(d,g,ix):
 v=np.full((ix.shape[1],len(d)),np.nan)
 for j in range(len(d)):v[g[on[j]],j]=d[j]
 return np.nanmedian(v[ix].reshape(len(ix),-1),axis=1)
def blocks():
 rng=np.random.default_rng(cfg['seed'])
 for kind,g in [('episode',np.searchsorted((ep[:-1,1]+on[1:])//2,np.arange(n),side='left')),('hour',np.arange(n)//3600)]:
  b=g.max()+1
  ix=np.vstack([np.arange(b),rng.integers(0,b,(cfg['bootstrap'],b))])
  w=np.array([np.bincount(i,minlength=b) for i in ix],np.int32)
  yield kind,g,ix,w
def primary():
 res=[];individual=[];discord=[]
 for kind,g,ix,w in blocks():
  D={};sc={}
  for k in models+[a+'_held' for a in main]:
   p=df['pred_'+k].to_numpy(bool);d=info(k,p,g,w)
   s=df['score_'+k].to_numpy();key=k.replace('_held','').replace('old_C','C') if k!='old_P+C' else k
   if key not in sc:
    i=np.argsort(-s);i=i[np.isfinite(s[i])];end=np.r_[np.diff(s[i])!=0,True]
    vals=np.empty((len(w),2))
    lib.rankboot(len(i),w.shape[1],len(w),g[i].astype('i'),y[i].astype('i'),end.astype('i'),w,vals)
    assert abs(vals[0,0]-average_precision_score(y[i],s[i]))<1e-9
    sc[key]=vals
   d.update(AP=sc[key][:,0],PR_trap=sc[key][:,1]);D[k]=d
   for m,v in d.items():individual.append(bounds(med(v,g,ix) if m=='delay' else v,model=k,metric=m,block=kind))
  for a,b in pairs:
   ad=D[a]['delay'];bd=D[b]['delay'];ha=np.isfinite(ad);hb=np.isfinite(bd)
   if kind=='episode':discord.append(dict(a=a,b=b,a_only=sum(ha&~hb),b_only=sum(hb&~ha),both=sum(ha&hb),neither=sum(~ha&~hb)))
   for m in D[a]:
    v=D[a][m]-D[b][m]
    if m=='delay':v=med(v,g,ix)
    res.append(bounds(v,a=a,b=b,metric=m,block=kind))
  print(kind,flush=True)
 save('paired',res);save('intervals',individual);save('discordant',discord)
def stresses():
 rows=pd.read_csv(out/'stress.csv');single=pd.read_csv(out/'single.csv')
 bits=np.unpackbits(np.load(out/'stress_bits.npz')['bits'],axis=1).astype(bool)
 res=[]
 for kind,g,ix,w in blocks():
  D={}
  for k in ['P','P+C','C']:D[k]=info(k,df['pred_'+k].to_numpy(bool),g,w)
  for i,p in enumerate(bits):D[i]=info(i,p,g,w)
  def compare(a,b,**kw):
   for m in ['f1','fa_h','recall','hit_rate','normal_pct','delay']:
    if 'tag' in kw and m!='f1':continue
    dif=[]
    for j,h in zip(a,b):
     v=D[j][m]-D[h][m]
     if m=='delay':v=med(v,g,ix)
     dif.append(v)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');u=np.nanmean(dif,axis=0)
    res.append(bounds(u,metric=m,block=kind,**kw))
  for (k,c,l),r in rows.groupby(['model','case','level']):
   ids={v:list(h.sort_values('rep').index) for v,h in r.groupby('rule')}
   for rule,a in ids.items():
    for ref in (['clean'] if rule=='instant' else ['clean','instant']):
     compare(a,[k]*len(a) if ref=='clean' else ids[ref],model=k,case=c,level=l,rule=rule,ref=ref)
  for tag,r in single.groupby('tag'):compare(list(r.index+len(rows)),['P']*len(r),tag=tag,model='P',case='single',level=.05,rule='instant',ref='clean')
 save('stress_paired',res)
if __name__=='__main__':
 if len(sys.argv)>1:stresses()
 else:primary()
