from core import *
T=Train();t,x,y,_=read('test2')
sel=pd.read_csv(out/'selection.csv',float_precision='round_trip').set_index('name')
tags=np.std(T.x.astype(float),axis=0)
ix=[i for i,j in enumerate(T.names) if tags[i]>.2 and 'Lamp' not in j]
base=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip')
rng=np.random.default_rng(cfg['seed'])
rows=[];binary=[]
def record(k,case,level,rep,rule,p):
 rows.append(dict(model=k,case=case,level=level,rep=rep,rule=rule,**metric(y,p)))
 binary.append(np.packbits(p))
def evaluate(xx,case,level,rep,mask=None):
 if mask is None:
  z=T.z(xx);c=T.base(xx)['C']
 for k in ['P','C','P+C']:
  r=sel.loc[k]
  if mask is None:
   s=c if k=='C' else r.beta*bound(T.residual(z,r.lag,r.alpha),r.lag)+(1-r.beta)*c
   p=smooth(s,r.W)>=r.threshold
  else:
   p=base['pred_'+k].to_numpy(bool).copy()
   p[mask]=False
  record(k,case,level,rep,'instant',p)
  record(k,case,level,rep,'confirm',confirm(p,r.k))
  if mask is not None:
   f=pd.Series(p.astype(float));f[mask]=np.nan
   held=f.ffill(limit=5).fillna(0).to_numpy(bool)
   record(k,case,level,rep,'carry',held)
   record(k,case,level,rep,'carry_confirm',confirm(held,r.k))
for level in [.01,.05]:
 for rep in range(cfg['repeat']):
  m=rng.random(len(y))<level
  evaluate(None,'score_gap',level,rep,m)
  xg=x.copy();xg[m]=np.nan
  filled=pd.DataFrame(xg).ffill().to_numpy()
  if m[0]:filled[:np.argmax(~m)]=T.x[-1]
  evaluate(filled,'raw_ffill',level,rep)
  noisy=x.copy()
  noisy[:,ix]+=rng.normal(0,level,(len(y),len(ix))).astype('f')*tags[ix].astype('f')
  evaluate(noisy,'noise',level,rep)
  print(level,rep,flush=True)
save('stress',rows)
s=pd.DataFrame(rows).groupby(['model','case','level','rule'])[['f1','recall','fa_h','normal_pct','hits','delay']].agg(['mean','std','min','max'])
s.columns=['_'.join(c) for c in s.columns];save('stress_mean',s.reset_index())
z=T.z(x);r=sel.loc['P'];l=r.lag;rr,med,scale=T.fit(l,r.alpha);e=T.residual(z,l,r.alpha)
single=[]
for i in ix:
 j=list(T.idx).index(i) if i in T.idx else None
 for rep in range(3):
  noise=rng.normal(0,.05,len(y))*tags[i]
  if j is not None:
   delta=np.clip((x[:,i]+noise-T.mu[j])/T.sd[j],-20,20)-z[:,j]
   v=e-delta[:-l,None]*(rr.coef_[:,j]/scale)[None,:]
   v[:,j]+=delta[l:]/scale[j]
  else:v=e
  p=smooth(bound(v,l),r.W)>=r.threshold
  single.append(dict(tag=T.names[i],rep=rep,sigma_train=tags[i],scale_P=scale[j] if j is not None else None,**metric(y,p)))
  binary.append(np.packbits(p))
 print(T.names[i],single[-1]['f1'],flush=True)
save('single',single)
np.savez_compressed(out/'stress_bits.npz',bits=binary)
