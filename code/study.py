from core import *
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import itertools
check()
T=Train()
_,x,y,names=read('test1')
z=T.z(x);b=T.base(x)
pca=PCA(.95,svd_solver='full').fit(T.f)
forest=IsolationForest(n_estimators=200,max_samples=256,random_state=cfg['seed'],n_jobs=1).fit(T.f)
def extras(z,b):
 return dict(B=b['baseline'],C=b['C'],PCA=((z-pca.inverse_transform(pca.transform(z)))**2).mean(1),IF=-forest.score_samples(z))
def mix(p,c,w):return p if w==1 else w*p+(1-w)*c
print('PCA',pca.n_components_,pca.explained_variance_ratio_.sum(),flush=True)
grid=[];cache={}
def search(model,s,l=0,a=0,w=0):
 for W in cfg['window']:
  v=smooth(s,W);h=v[np.isfinite(v)]
  cache[model,l,a,w,W]=v
  for th in np.unique(np.r_[np.quantile(h,np.linspace(0,.9999,170)),h.max()+1e-9]):
   p=v>=th;tp=(p&y).sum();fp=p.sum()-tp;fa=(start(p)&~y).sum()
   grid.append((model,l,a,w,W,th,tp,fp,y.sum()-tp,(~y).sum()-fp,2*tp/(y.sum()+tp+fp),fa,3600*fa/(~y).sum()))
for k,s in extras(z,b).items():search(k,s)
for l,a in itertools.product(cfg['lag'],cfg['alpha']):
 p=bound(T.residual(z,l,a),l)
 if (l,a)==(5,100):assert np.allclose(p,b['P'],equal_nan=True)
 for w in cfg['beta'][1:]:search('P' if w==1 else 'P+C',mix(p,b['C'],w),l,a,w)
 print(l,a,flush=True)
g=pd.DataFrame(grid,columns='model lag alpha beta W threshold tp fp fn tn f1 fa fa_h'.split())
save('grid',g)
g=g[g.fa_h<=cfg['validation_cap']].sort_values('f1 fa fp W lag alpha beta threshold'.split(),ascending=[False,True,True,True,True,True,False,False])
best=g.drop_duplicates('model').copy()
r=best[best.model=='P'].iloc[0]
match=g[(g.model=='P+C')&(g.lag==r.lag)&(g.alpha==r.alpha)&(g.W==r.W)].iloc[0].copy()
sel={r.model:r for _,r in best.iterrows()};sel['matched']=match
conf=[];ks={}
for k,r in sel.items():
 s=cache[r.model,r.lag,r.alpha,r.beta,r.W]
 for n in [1,2,3,5,10]:
  conf.append(dict(model=k,k=n,**metric(y,confirm(s>=r.threshold,n))))
 t=[e for e in conf if e['model']==k and e['k']>1 and e['fa_h']<=2]
 ks[k]=min(t,key=lambda e:(-e['f1'],e['false_starts'],e['k']))['k'] if t else 1
save('confirm_validation',conf);save('selection',[dict(**r.to_dict(),name=k,k=ks[k]) for k,r in sel.items()])
print(pd.read_csv(out/'selection.csv').to_string(),flush=True)
legacy=json.load(open('archive/manifest.json'))['chosen_validation_config']
ls=[]
for k,r in legacy.items():
 v=smooth(b[k] if k!='P+C' else mix(b['P'],b['C'],r['weight_P']),r['window_sec'])
 p=v>=r['threshold'];ls.append(dict(model=k,**metric(y,p,v)))
save('old_validation',ls)
json.dump(dict(active=T.details['active_feature_names'],pairs=T.details['engineering_pair_models'],n_pc=int(pca.n_components_),variance=pca.explained_variance_ratio_.sum()),open(out/'fit.json','w'),indent=2)
t,x,y,_=read('test2');z=T.z(x);b=T.base(x);scores=extras(z,b)
pred=dict(timestamp=t,label=y.astype(int));report=[];eps=[];shifts=[]
def record(k,s,p):
 pred['score_'+k]=s;pred['pred_'+k]=p.astype(int)
 report.append(dict(model=k,**metric(y,p,s)))
 d=delay(y,p)
 for i,(a,e) in enumerate(episodes(y)):
  eps.append(dict(model=k,id=i+1,start=t[a],end=t[e],duration=e-a+1,active_before=int(p[a-1]),overlap=int(p[a:e+1].any()),hit=int(np.isfinite(d[i])),delay=d[i],issued=t[a+int(d[i])] if np.isfinite(d[i]) else None))
for k,r in sel.items():
 s=scores.get(k)
 if s is None:s=mix(bound(T.residual(z,r.lag,r.alpha),r.lag),b['C'],r.beta)
 s=smooth(s,r.W);p=s>=r.threshold
 record(k,s,p);record(k+'_held',s,confirm(p,ks[k]))
 for h in cfg['offsets']:shifts.append(dict(model=k,offset=h,**metric(np.roll(y,h),p,s)))
for k,r in legacy.items():
 s=smooth(b[k] if k!='P+C' else mix(b['P'],b['C'],r['weight_P']),r['window_sec'])
 record('old_'+k,s,s>=r['threshold'])
save('metrics',report);save('episodes',eps);save('offsets',shifts)
pd.DataFrame(pred).to_csv(out/'predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})
print(pd.DataFrame(report).to_string())
