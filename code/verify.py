from core import *
import hashlib,re,docx,glob
from pathlib import Path
def csv(k):return pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
m=csv('metrics').set_index('model')
p=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip')
y=p.label.to_numpy(bool);eps=csv('episodes')
assert len(y)==230400 and y.sum()==8403 and len(episodes(y))==38
for k,r in m.iterrows():
 s=p['score_'+k].to_numpy();a=p['pred_'+k].to_numpy(bool)
 for h,v in metric(y,a,s).items():assert np.isclose(v,r[h],equal_nan=True), (k,h)
 assert eps[eps.model==k].hit.sum()==r.hits
print('PASS all 18 prediction series, confusion counts, ranking scores, hit counts and delays')
pr=csv('paired')
for _,r in pr.iterrows():
 if r.metric=='delay':
  def d(k):return eps[eps.model==k].delay.to_numpy()
  v=d(r.a)-d(r.b);v=np.nanmedian(v) if np.isfinite(v).any() else np.nan
 else:v=m.loc[r.a,r.metric]-m.loc[r.b,r.metric]
 assert np.isclose(r.estimate,v,equal_nan=True)
 if np.isfinite(r.lo):assert bool(r.zero)==(r.lo<=0<=r.hi)
print('PASS',len(pr),'paired estimates and CI zero flags')
a=csv('alignment');assert a.summary_mismatch.sum()==a.minute_mismatch.sum()==0
g=csv('grid');assert len(g)==34124
sel=csv('selection').set_index('name')
for k in 'P C P+C B PCA IF'.split():
 assert sel.loc[k].f1==g[(g.model==k)&(g.fa_h<=2)].f1.max()
print('PASS labels and selection under cap')
e=csv('stress');single=csv('single')
bits=np.unpackbits(np.load(out/'stress_bits.npz')['bits'],axis=1).astype(bool)
for i,r in pd.concat([e,single],ignore_index=True).iterrows():
 for h,v in metric(y,bits[i]).items():assert np.isclose(v,r[h],equal_nan=True)
print('PASS',len(e),'stress cases and',len(single),'single-tag perturbations')
doc=docx.Document('manuscript/HAI2305.docx')
assert len(doc.tables)==5 and len(doc.inline_shapes)==3
text='\n'.join(s.text for s in doc.paragraphs).replace(chr(160),' ')
def f(v,n=3):return f'{v:.{n}f}'.replace('.',',').replace('-','−')
for n,tag in enumerate(['Анотація.','Abstract.']):
 s=next(p for p in text.splitlines() if p.startswith(tag))[len(tag):]
 print('abstract',n+1,len(''.join(s.split())))
 assert len(''.join(s.split()))>=1500
 s=s.replace('.',',') if n else s
 for k in ['P','P+C']:
  for val in [f(m.loc[k].f1),str(int(m.loc[k].hits)),f(m.loc[k].normal_pct,2)]:assert val in s
 for val in [f(m.loc['matched'].f1),f(e.query("case=='noise' & model=='P' & level==.05 & rule=='instant'").normal_pct.mean(),2)]:assert val in s
for j,tab in enumerate(doc.tables[:3]):
 for row in tab.rows[1:]:
  k=row.cells[0].text.replace('P+C*','matched')
  r=sel.loc[k];d=m.loc[k]
  expected=[[str(r.lag or '–'),str(r.alpha or '–'),f(r.beta,2) if k not in ['B','PCA','IF'] else '–',str(r.W),f(r.threshold,6),f(r.f1),f(r.fa_h)],
   [f(d[h],4) for h in ['precision','recall','f1','fpr','fnr','AP','PR_trap']],
   [str(int(d.hits)),str(int(d.misses)),f(d.hit_rate),f(d.delay,1),str(int(d.false_starts)),f(d.fa_h),f(d.normal_pct,2)]][j]
  assert expected==[c.text for c in row.cells[1:]]
for row,k in zip(doc.tables[3].rows[1:],['f1','precision','recall','AP','hit_rate','delay','fa_h','normal_pct']):
 n=0 if k=='delay' else 4
 for col,kind in enumerate(['episode','hour'],2):
  r=pr.query("a=='P+C' & b=='P' & metric==@k & block==@kind").iloc[0]
  assert row.cells[1].text==f(r.estimate,n) and row.cells[col].text=='['+f(r.lo,n)+' … '+f(r.hi,n)+']'
for row,(case,rule) in zip(doc.tables[4].rows[1:],[('score_gap','instant'),('score_gap','confirm'),('score_gap','carry'),('score_gap','carry_confirm'),('raw_ffill','instant')]):
 r=e.query("model=='C' & case==@case & rule==@rule & level==.05")
 assert [c.text for c in row.cells[1:]]==[f(r.fa_h.mean(),2),f(r.recall.mean()),f(r.hits.mean(),1),f(r.delay.mean(),1)]
assert f(m.loc['P+C'].f1-m.loc['P'].f1,4) in text and f(m.loc['matched'].f1-m.loc['P'].f1,4) in text
assert len(doc._element.body.xpath('.//m:oMath'))==4
assert '[14]' not in text
print('PASS abstract figures, all 5 tables, conclusion differences, 4 equations, 3 figures')
