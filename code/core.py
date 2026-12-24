from experiment_hai2305 import episodes,smooth,medmad,model_fit
from pathlib import Path
import pandas as pd,numpy as np,json,sys
from sklearn.metrics import average_precision_score,precision_recall_curve,auc
from sklearn.linear_model import Ridge
cfg=json.load(open('config.json'))
out=Path('results')
def save(name,data):pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
def read(split):
 root=Path(sys.argv[1])/'hai-23.05'
 f=root/('hai-'+split+'.csv')
 names=[x for x in pd.read_csv(f,nrows=0) if x!='timestamp' and not x.startswith('x')]
 df=pd.read_csv(f,dtype={x:'float32' for x in names})
 assert not df.isna().any().any()
 t=pd.to_datetime(df.timestamp)
 assert (t.diff().dt.total_seconds().iloc[1:]==1).all()
 y=None
 if split.startswith('test'):
  label=pd.read_csv(root/('label-'+split+'.csv'))
  assert set(label.label)=={0,1}
  lt=pd.to_datetime(label.timestamp)
  assert (lt.dt.floor('min')==t.dt.floor('min')).all()
  y=label.label.to_numpy(bool)
 return t,df[names].to_numpy(),y,names
def start(p):return p&~np.r_[False,p[:-1]]
def delay(y,p):
 st=start(p)
 return np.array([np.argmax(st[a:b+1]) if st[a:b+1].any() else np.nan for a,b in episodes(y)])
def confirm(p,k):
 if k==1:return p
 v=np.cumsum(np.r_[0,p],dtype=int)
 return np.r_[np.zeros(k-1,bool),v[k:]-v[:-k]==k]
def metric(y,p,s=None):
 tp=(p&y).sum();fp=(p&~y).sum();pos=y.sum();neg=len(y)-pos;fa=(start(p)&~y).sum()
 d=delay(y,p);hit=np.isfinite(d).sum()
 m=dict(tp=tp,fp=fp,fn=pos-tp,tn=neg-fp,precision=tp/max(1,tp+fp),recall=tp/pos,f1=2*tp/(tp+fp+pos),fpr=fp/neg,fnr=1-tp/pos,
  hits=hit,misses=len(d)-hit,hit_rate=hit/len(d),delay=np.nanmedian(d) if hit else np.nan,false_starts=fa,fa_h=3600*fa/neg,normal_pct=100*fp/neg)
 if s is not None:
  v=np.isfinite(s);a,b,_=precision_recall_curve(y[v],s[v])
  m.update(AP=average_precision_score(y[v],s[v]),PR_trap=auc(b,a),valid=v.sum())
 return m
class Train:
 def __init__(self):
  t,self.x,_,self.names=read('train1')
  self.base,self.details=model_fit(self.x,self.names)
  self.idx=np.array([self.names.index(k) for k in self.details['active_feature_names']])
  q=int(.8*len(t));f=self.x[:q,self.idx].astype(float);self.mu=f.mean(0);self.sd=f.std(0)
  self.f=self.z(self.x[:q]);self.cal=self.z(self.x[q:]);self.cache={}
 def z(self,x):return np.clip((x[:,self.idx].astype(float)-self.mu)/self.sd,-20,20)
 def fit(self,l,a):
  if (l,a) not in self.cache:
   r=Ridge(alpha=a,solver='cholesky').fit(self.f[:-l],self.f[l:])
   m,d=medmad(self.cal[l:]-r.predict(self.cal[:-l]))
   self.cache[l,a]=r,m,np.maximum(d,.01)
  return self.cache[l,a]
 def residual(self,z,l,a):
  r,m,d=self.fit(l,a)
  return (z[l:]-r.predict(z[:-l])-m)/d
def bound(e,l):
 top=np.partition(np.abs(e),-3,axis=1)[:,-3:].mean(1)
 return np.r_[np.full(l,np.nan),top/(top+6)]
def check():
 y=np.array([0,0,1,1,1,0],bool)
 for ix,ans in [([1,2,3,4],None),([2],0),([4],2),([5],None),([0,1,3],1),([],None)]:
  p=np.isin(np.arange(6),ix);d=delay(y,p)[0]
  assert np.isnan(d) if ans is None else d==ans
 assert delay(y,confirm(y,3))[0]==2 and not confirm(y,4).any()
 assert start(np.ones(8,bool)).sum()==1
 print('PASS onset, early overlap, reactivation, inclusive ends, misses, confirmation, continuity')
if __name__=='__main__':check()
