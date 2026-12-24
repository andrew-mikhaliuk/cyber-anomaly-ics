from core import *
import re,hashlib
root=Path(sys.argv[1])/'hai-23.05'
checks=[];boundaries=[]
for i in [1,2]:
 t,x,y,_=read('test'+str(i))
 labels=pd.read_csv(root/f'label-test{i}.csv')
 lt=pd.to_datetime(labels.timestamp);assert not labels.isna().any().any()
 tm=t.dt.floor('min');lm=lt.dt.floor('min')
 assert tm.equals(lm) and tm.value_counts().equals(lm.value_counts())
 f=(root/f'summary_label{i}.txt').read_text()
 se=re.findall(r'^\[ *\d+\]\s+(\d+-\d+-\d+ \d+:\d+:\d+)\s+(\d+-\d+-\d+ \d+:\d+:\d+)',f,re.M)
 assert len(se)==len(episodes(y))
 yy=np.zeros(len(y),bool)
 for j,((a,b),(u,v)) in enumerate(zip(episodes(y),se)):
  assert str(t[a])==u and str(t[b])==v
  yy[(t>=u)&(t<=v)]=True
  boundaries.append(dict(split=i,id=j+1,row0=a,last0=b,first=u,last=v,inclusive=b-a+1,elapsed=b-a))
 assert np.array_equal(yy,y)
 counts=tm.value_counts()
 checks.append(dict(split=i,raw=len(t),label=len(lt),raw_missing=0,labels_missing=0,raw_timestamp_duplicates=t.duplicated().sum(),label_timestamp_repeats=lt.duplicated().sum(),repeated_label_rows=labels.duplicated().sum(),order_ok=lt.is_monotonic_increasing,minute_groups=len(counts),full_minutes=(counts==60).sum(),first=counts[tm.iloc[0]],last=counts[tm.iloc[-1]],minute_mismatch=(tm!=lm).sum(),summary_mismatch=(yy!=y).sum(),positives=y.sum(),runs=len(se),reported=int(re.search(r'Attacks\s+: (\d+)',f)[1])))
save('alignment',checks);save('boundaries',boundaries)
print(checks)
delta=[]
for f in list(Path('legacy').glob('*.csv'))+[Path('tank/results/metrics.csv')]:
 if 'source_file' in f.name:continue
 old=Path('archive')/('tank.csv' if 'tank' in str(f) else f.name)
 if not old.exists():continue
 print(old, 'identical bytes',f.read_bytes()==old.read_bytes())
 A,B=[pd.read_csv(p,float_precision='round_trip') for p in [old,f]]
 assert A.shape==B.shape
 for c in A:
  for j in np.flatnonzero(~(A[c].eq(B[c])|(A[c].isna()&B[c].isna()))):
   a,b=A[c][j],B[c][j]
   assert np.isclose(a,b,atol=1e-10,rtol=0)
   delta.append(dict(file=old.name,row0=j,column=c,original=a,reproduced=b,delta=b-a,reason='floating-point implementation / environment; exact operation not isolated',impact='no changed binary decisions'))
for file in ('paired_comparison.json','paired_episode_block_bootstrap.json'):
 assert json.load(open('archive/'+file))==json.load(open('legacy/'+file))
save('roundoff',delta)
d=pd.read_csv('archive/predictions_test2.csv')
assert (d.label==y).all() and (pd.to_datetime(d.timestamp)==t).all()
save('rescored',[dict(model=k,**metric(y,d['prediction_'+k].to_numpy(bool),d['score_'+k].to_numpy())) for k in ['baseline','P','C','P+C']])
print('roundoff',len(delta),max(abs(e['delta']) for e in delta) if delta else 0)
