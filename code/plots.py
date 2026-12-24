from core import *
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'hai2305'})
def finish(f,n):
 f.tight_layout(pad=.55)
 for ext in ['svg','pdf','png']:
  f.savefig('figures/'+n+'.'+ext,dpi=360,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else None)
 plt.close(f)
fmt=FuncFormatter(lambda x,_:('%g'%x).replace('.',',').replace('-','−'))
d=pd.read_csv(out/'grid.csv');d=d[(d.fa_h<=2)&d.model.isin(['P','P+C','C'])]
g=d.groupby(['W','beta']).f1.max().unstack()
f,ax=plt.subplots(figsize=(6.65,2.42))
ax.pcolormesh(np.arange(6)-.5,np.arange(6)-.5,g.to_numpy(),cmap='Greys',vmin=.04,vmax=.55);ax.invert_yaxis()
for i,row in enumerate(g.values):
 for j,v in enumerate(row):
  ax.text(j,i,format(v,'.3f').replace('.',','),ha='center',va='center',color='white' if v>.32 else 'black')
ax.set(xticks=range(5),xticklabels=['0 (C)','0,25','0,50','0,75','1 (P)'],yticks=range(5),yticklabels=g.index,xlabel='Вага прогнозу / Prediction weight β',ylabel='Вікно, с / Window, s')
finish(f,'grid')
p=pd.read_csv(out/'paired.csv')
f,ax=plt.subplots(figsize=(6.65,2.48))
for o,block,marker,lab in [(.10,'episode','o','Епізоди / Episodes'),(-.10,'hour','s','Години / Hours')]:
 q=p[(p.metric=='f1')&(p.block==block)]
 for i,(a,b) in enumerate([('P+C','P'),('matched','P'),('old_P+C','old_P')]):
  r=q[(q.a==a)&(q.b==b)].iloc[0]
  ax.errorbar(r.estimate,2-i+o,xerr=[[r.estimate-r.lo],[r.hi-r.estimate]],fmt=marker,color='k',mfc='white' if o<0 else 'k',lw=1.2,capsize=3,label=lab if i==0 else None)
ax.axvline(0,ls=':',color='.4')
ax.set(yticks=[0,1,2],yticklabels=['Початкові / Original','Спільні / Matched','Окремі / Separate'],xlabel='Різниця / Difference   F1(P+C) − F1(P)',ylim=(-.45,2.45),xlim=(-.085,.115))
ax.xaxis.set_major_formatter(fmt);ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.45,1.0))
finish(f,'differences')
df=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip');y=df.label.to_numpy(bool)
f,ax=plt.subplots(figsize=(6.65,2.85))
for i,k in enumerate(['P','P+C','PCA','IF']):
 s=df['score_'+k].to_numpy();v=np.isfinite(s);a,b,_=precision_recall_curve(y[v],s[v])
 ax.plot(b,a,lw=1.1,color=['black','.35','black','.48'][i],ls=['-','--',':','-.'][i],label=k)
ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Повнота / Recall',ylabel='Точність / Precision')
ax.xaxis.set_major_formatter(fmt);ax.yaxis.set_major_formatter(fmt);ax.legend(frameon=False)
finish(f,'pr')
a,b=episodes(y)[0];h=np.arange(a-100,b+101)
f,ax=plt.subplots(figsize=(6.65,2.38))
for i,k in enumerate(['C','P','P+C']):
 z=df['pred_'+k].to_numpy()
 ax.fill_between(h-a,2-i,2.55-i,where=z[h]>0,step='post',color='.15')
ax.axvspan(0,b-a+1,color='.86',zorder=-1)
ax.set(yticks=[.28,1.28,2.28],yticklabels=['P+C','P','C'],xlabel='Час від початку атаки, с / Time from attack onset, s',xlim=(-100,b-a+100))
finish(f,'starts')
s=pd.read_csv(out/'single.csv').groupby('tag').f1.mean().sort_values().head(8)
f,ax=plt.subplots(figsize=(6.65,3))
ax.barh(s.index,s.values,color='.35');ax.invert_yaxis();ax.xaxis.set_major_formatter(fmt);ax.axvline(pd.read_csv(out/'metrics.csv').set_index('model').loc['P','f1'],ls='--',color='black')
ax.set(xlim=(0,.41),xlabel='Середнє F1 / Mean F1')
finish(f,'tags')
