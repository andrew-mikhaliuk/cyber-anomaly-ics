#!/usr/bin/env python3
"""Reproducible ICS anomaly detection benchmark.
Synthetic experiment runs offline. HAI mode needs the original CSV files.
No values from the synthetic scenario should be described as HAI results.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, precision_recall_curve
import sklearn, scipy, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 20261119
EPS = 1e-8


def sha256(path):
    dig=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):dig.update(b)
    return dig.hexdigest()


def intervals(n, start, count=15):
    rng=np.random.default_rng(SEED+1)
    slots=np.linspace(start+100, n-220, count+1, dtype=int)[:-1]
    attack_types=['level_spoof','flow_spoof','actuator_tamper','coordinated_spoof']
    return [(int(s),int(min(s+int(rng.integers(45,100)),n-2)),attack_types[i%4]) for i,s in enumerate(slots)]


def generate_synthetic(days=36):
    """Stylized tank model; parameters are an assumed scenario, NOT HAI physics.
    Units: h [m], flow [L/s], cross-section 20 m^2, sample 60 s.
    """
    rng=np.random.default_rng(SEED)
    n=days*1440
    split1=20*1440; split2=27*1440
    attacks=intervals(n,split2,18)
    active=np.full(n,-1,dtype=int)
    for i,(a,b,_) in enumerate(attacks):active[a:b]=i
    h=np.zeros(n);h[0]=2.0
    fi=np.zeros(n);fo=np.zeros(n)
    mode=np.zeros(n,dtype=int)
    for t in range(n):
        tod=t%1440
        mode[t]=1 if 390<=tod<=1200 else 0
        fo[t]=15.8 + 1.6*np.sin(2*np.pi*t/1440)+0.45*mode[t]+rng.normal(0,0.20)
        desired=fo[t]+10*(2.0-h[t])
        fi[t]=np.clip(desired + rng.normal(0,0.20),11,22)
        idx=active[t]
        if idx>=0 and attacks[idx][2]=='actuator_tamper':fi[t]=max(8.5,fi[t]-3.2)
        if t<n-1:
            h[t+1]=h[t]+0.06/20*(fi[t]-fo[t])+rng.normal(0,0.00035)
    hm=h+rng.normal(0,0.0009,n)
    fm=fi+rng.normal(0,0.09,n)
    om=fo+rng.normal(0,0.09,n)
    label=(active>=0).astype(int)
    names=np.full(n,'normal',dtype=object)
    for i,(a,b,kind) in enumerate(attacks):
        names[a:b]=kind
        u=np.arange(b-a)
        if kind=='level_spoof':hm[a:b] += 0.018*u
        elif kind=='flow_spoof':fm[a:b] += 3.0
        elif kind=='coordinated_spoof':
            hm[a:b] += 0.012*u
            fm[a:b] += (0.012*20/0.06)
        # actuator_tamper changes real inflow in the plant equation
    dt=pd.date_range('2026-01-01', periods=n,freq='min')
    df=pd.DataFrame({'time':dt,'level_m':hm,'inflow_Lps':fm,'outflow_Lps':om,'mode':mode,'attack':label,'attack_type':names,'source_file':'synthetic_tank'})
    df['split']=np.where(np.arange(n)<split1,'train',np.where(np.arange(n)<split2,'val','test'))
    return df,attacks


def locate_hai_csv(root, version='21.03'):
    root=Path(root)
    if root.is_file() and root.suffix.lower()=='.zip':
        import zipfile
        target=root.parent/'hai_unpacked'
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(root) as z:
            members=[x for x in z.infolist() if (x.filename.lower().endswith(('.csv','.csv.gz')) and not x.is_dir())]
            if not members:raise RuntimeError('ZIP contains no CSV/CSV.GZ files. If nested archives, extract first.')
            for m in members:
                rel=Path(m.filename)
                if rel.is_absolute() or '..' in rel.parts:
                    raise RuntimeError('Unsafe ZIP archive path')
                out=target/rel
                out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists() or out.stat().st_size!=m.file_size:
                    with z.open(m) as src,open(out,'wb') as dst:
                        import shutil;shutil.copyfileobj(src,dst)
        root=target
    if not root.is_dir():raise FileNotFoundError(root)
    files=list(root.rglob('*.csv'))+list(root.rglob('*.csv.gz'))
    versioned=[p for p in files if version in str(p)]
    files=versioned if versioned else [p for p in files if not any(v in str(p) for v in ['20.07','21.03','22.04','23.05'])]
    trains=[x for x in files if 'train' in x.name.lower()]
    tests=[x for x in files if 'test' in x.name.lower()]
    if not trains or not tests:raise RuntimeError(f'HAI {version}: missing train/test CSV under {root}. Found {len(files)} CSV.')
    return sorted(trains),sorted(tests)


def load_hai(root,version='21.03',step=5,features=12,max_rows=None):
    trains,tests=locate_hai_csv(root,version)
    print(f'HAI source: train files {len(trains)}, test files {len(tests)}',flush=True)
    files=trains+tests
    hdr=pd.read_csv(files[0],nrows=2).columns.tolist()
    label_cols={c for c in hdr if c.lower().startswith('attack')}
    timecol=next((c for c in hdr if c.lower() in ('time','timestamp','datetime','date')),hdr[0])
    selected=[c for c in hdr if c!=timecol and c not in label_cols][:features]
    if not selected:raise RuntimeError('No candidate telemetry feature columns')
    frames=[];hashes={}
    for p in files:
        hdrp=pd.read_csv(p,nrows=0).columns.tolist()
        if timecol not in hdrp or not set(selected).issubset(hdrp):
            raise RuntimeError(f'Schema mismatch {p}')
        label=next((c for c in hdrp if c.lower()=='attack'),None)
        if p in tests and label is None:raise RuntimeError(f'Missing binary attack label in test file {p}')
        cols=[timecol,*selected]+([label] if label else [])
        parts=[];counter=0
        for chunk in pd.read_csv(p,usecols=cols,chunksize=200000):
            keep=(np.arange(len(chunk))+counter)%step==0
            counter+=len(chunk)
            parts.append(chunk.iloc[np.flatnonzero(keep)])
            if max_rows and counter>=max_rows:break
        d=pd.concat(parts,ignore_index=True)
        d=d.rename(columns={timecol:'time',**({label:'attack'} if label else {})})
        if 'attack' not in d:d['attack']=0
        d['attack']=pd.to_numeric(d['attack'],errors='coerce').fillna(0).gt(0).astype(int)
        d['time']=pd.to_datetime(d['time'],errors='coerce')
        for c in selected:d[c]=pd.to_numeric(d[c],errors='coerce')
        d['source_file']=p.name
        if p in trains:
            cutoff=int(len(d)*0.75)
            # strict temporal 75:25 train/validation and a lag embargo
            emb=min(10, max(2, int(len(d)*0.001)))
            spl=np.where(np.arange(len(d))<cutoff-emb,'train',np.where(np.arange(len(d))>=cutoff+emb,'val','embargo'))
            d['split']=spl
            if d.loc[d['split']=='train','attack'].any():raise RuntimeError(f'Non-normal training file {p}')
        else:d['split']='test'
        d['mode']=0
        d['attack_type']='unavailable'
        frames.append(d)
        hashes[str(p)]=sha256(p)
    full=pd.concat(frames,ignore_index=True)
    full=full[full['split']!='embargo'].copy()
    for src,g in full.groupby('source_file',sort=False):
        if g['time'].isna().any():raise RuntimeError(f'Invalid timestamps in {src}')
        if (g.time.diff().dropna()<pd.Timedelta(0)).any():raise RuntimeError(f'Non-monotone timestamps in {src}')
    full.attrs['hashes']=hashes
    return full,selected


def arr_features(df,cols):return df[cols].to_numpy(dtype=float)


def prep_matrix(df,features):
    d=df.copy()
    for c in features:
        d[c]=d.groupby('source_file',sort=False)[c].ffill()
    # fill beginning with TRAIN median only later, in the fit function
    return d


def score_signal(r):
    r=np.maximum(r,0)
    return r/(r+4.0)


def robust_scale(x,train_mask):
    # no test/validation stats in calibration; finite safeguards
    center=np.nanmedian(x[train_mask],axis=0)
    mad=np.nanmedian(np.abs(x[train_mask]-center),axis=0)
    return center, np.maximum(1.4826*mad,1e-6)


def group_lag(x,groups,lag):
    return np.array([pd.Series(x[:,i]).groupby(groups,sort=False).shift(lag).to_numpy() for i in range(x.shape[1])]).T


def build_scores(df,features,kind='synthetic'):
    X0=arr_features(df,features)
    train=(df.split.to_numpy()=='train')
    quality=np.isfinite(X0).mean(axis=1)
    med=np.nanmedian(X0[train],axis=0)
    X=np.where(np.isfinite(X0),X0,med)
    # e.g. failures in test should be handled causally: first forward-fill per file, then train median
    groups=df.source_file.to_numpy()
    Xdf=pd.DataFrame(X0,columns=features)
    for c in features:Xdf[c]=Xdf[c].groupby(groups,sort=False).ffill()
    X=Xdf.fillna(dict(zip(features,med))).to_numpy()
    lag1=group_lag(X,groups,1);lag2=group_lag(X,groups,2)
    good=np.isfinite(lag1).all(axis=1)&np.isfinite(lag2).all(axis=1)
    l=np.hstack([lag1,lag2]); mu=np.nanmedian(l[train&good],axis=0)
    sig=np.nanmedian(np.abs(l[train&good]-mu),axis=0)*1.4826
    sig=np.maximum(sig,1e-3)
    l=np.where(np.isfinite(l),l,mu); z=(l-mu)/sig
    # Ridge one-step forecast across all available channels; fit on normal TRAIN only
    model=Ridge(alpha=100.0,fit_intercept=True)
    model.fit(z[train&good],X[train&good]);pred=model.predict(z)
    resid=np.abs(X-pred)
    off,sc=robust_scale((X-pred),train&good)
    zr=np.abs((X-pred)-off)/sc
    raw_p=score_signal(np.quantile(zr,0.85,axis=1));raw_p[~good]=0.
    # empirical cross-sensor coherence for real HAI; not a certified physical invariant
    if kind=='hai':
        xm=np.nanmedian(X[train],axis=0)
        xs=np.nanmedian(np.abs(X[train]-xm),axis=0)*1.4826
        xs=np.maximum(xs,1e-3)
        xx=np.clip((X-xm)/xs,-200,200)
        cross=Ridge(alpha=200.0)
        # fixed diagonal removed in a single loop, each channel predicted by other simultaneous channels
        cross_err=np.zeros_like(X)
        for i in range(X.shape[1]):
            oth=np.delete(xx,i,axis=1)
            fitidx=np.flatnonzero(train)
            if len(fitidx)>160000:fitidx=fitidx[np.linspace(0,len(fitidx)-1,160000,dtype=int)]
            cross.fit(oth[fitidx],X[fitidx,i]);cross_err[:,i]=X[:,i]-cross.predict(oth)
        coff,csc=robust_scale(cross_err,train)
        cz=np.abs(cross_err-coff)/csc
        raw_c=score_signal(np.quantile(cz,0.85,axis=1))
        c_name='C_empirical_not_physical'
    else:
        # mass-balance residual: h(t)-h(t-1) -(60/1000)/20*[qin(t-1)-qout(t-1)]
        balance=X[:,0]-lag1[:,0]-0.003*(lag1[:,1]-lag1[:,2])
        cent=np.nanmedian(balance[train&good]);sc=max(1.4826*np.nanmedian(np.abs(balance[train&good]-cent)),1e-6)
        cz=np.abs(balance-cent)/sc
        raw_c=score_signal(cz);raw_c[~good]=0
        c_name='C_mass_balance_physical'
    # static threshold baseline; only normal training values used
    cen,dev=robust_scale(X,train)
    zstatic=np.abs(X-cen)/dev
    raw_baseline=score_signal(np.quantile(zstatic,0.85,axis=1))
    return {'P':raw_p,'C':raw_c,'baseline':raw_baseline,'quality':quality,'pred':pred,'C_label':c_name}


def smooth(x,group,w):
    return pd.Series(x).groupby(group,sort=False).transform(lambda z:z.rolling(w,min_periods=1).mean()).to_numpy()


def episodes_from_y(y,group):
    seg=[]
    for file in pd.unique(group):
        idx=np.flatnonzero(group==file)
        b=y[idx].astype(int)
        on=np.flatnonzero((b==1)&(np.r_[0,b[:-1]]==0))
        off=np.flatnonzero((b==1)&(np.r_[b[1:],0]==0))+1
        seg.extend((int(idx[i]),int(idx[j-1])+1,str(file)) for i,j in zip(on,off))
    return seg


def evaluate(y,raw,threshold,group,dt_seconds):
    y=np.asarray(y,dtype=int);a=np.asarray(raw>=threshold,dtype=int)
    pr,re,f1,_=precision_recall_fscore_support(y,a,average='binary',zero_division=0)
    tn=((y==0)&(a==0)).sum();fp=((y==0)&(a==1)).sum();fn=((y==1)&(a==0)).sum()
    ep=episodes_from_y(y,group)
    delays=[];hit=0
    for i,j,_ in ep:
        where=np.flatnonzero(a[i:j]);
        if len(where):hit+=1;delays.append(float(where[0]*dt_seconds))
    # count rising edges of false alarms, not individual FP points
    false_alarm_edges=0
    for file in pd.unique(group):
        inds=np.flatnonzero(group==file)
        bad=((a[inds]==1)&(y[inds]==0)).astype(int)
        false_alarm_edges += int(((bad==1)&(np.r_[0,bad[:-1]]==0)).sum())
    hours=float((y==0).sum())*dt_seconds/3600
    ap=float(average_precision_score(y,raw)) if 0<y.sum()<len(y) else None
    return {'precision':float(pr),'recall':float(re),'f1':float(f1),
            'fpr':float(fp/max(1,fp+tn)),'fnr':float(fn/max(1,fn+int(((y==1)&(a==1)).sum()))),
            'pr_auc':ap,'fp_points':int(fp),'false_alarm_events':int(false_alarm_edges),
            'false_alarms_per_hour':float(false_alarm_edges/hours) if hours else None,
            'attack_episodes':len(ep),'detected_episodes':hit,
            'episode_recall':float(hit/len(ep)) if ep else None,
            'median_detection_delay_sec':float(np.median(delays)) if delays else None,
            'threshold':float(threshold),'n':len(y),'positives':int(y.sum())}


def bootstrap_f1(y,score,threshold,block_len=360,reps=300):
    rng=np.random.default_rng(SEED+42)
    n=len(y);blocks=[np.arange(i,min(i+block_len,n)) for i in range(0,n,block_len)]
    vals=[]
    for _ in range(reps):
        ids=rng.integers(0,len(blocks),len(blocks))
        ii=np.concatenate([blocks[k] for k in ids]);yy=y[ii];aa=(score[ii]>=threshold)
        tp=np.sum(yy&aa);fp=np.sum((1-yy)&aa);fn=np.sum(yy&(~aa))
        vals.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn>0 else 0.)
    return [float(v) for v in np.quantile(vals,[.025,.975])]


def bootstrap_ep_recall(y,score,threshold,group,reps=300):
    ep=episodes_from_y(y,group);arr=np.array([int(np.any(score[i:j]>=threshold)) for i,j,_ in ep],dtype=int)
    if not len(arr):return None
    rng=np.random.default_rng(SEED+41)
    vals=[rng.choice(arr,size=len(arr),replace=True).mean() for _ in range(reps)]
    return [float(x) for x in np.quantile(vals,[.025,.975])]


def make_plot_dirs(out):
    (out/'figures').mkdir(parents=True,exist_ok=True)
    (out/'results').mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'figure.dpi':140,'savefig.dpi':220,
                         'axes.spines.top':False,'axes.spines.right':False})


def savefig(out,name):
    plt.tight_layout();plt.savefig(out/'figures'/(name+'.png'),bbox_inches='tight');plt.savefig(out/'figures'/(name+'.pdf'),bbox_inches='tight');plt.close()


def plots(out,df,features,scores,details,ablation,window=3):
    test=df[df.split=='test'].copy();idx=np.flatnonzero(df.split.to_numpy()=='test')
    y=test.attack.to_numpy(dtype=int);grp=test.source_file.to_numpy()
    pos=np.flatnonzero(y)
    mid=int(pos[len(pos)//3]) if len(pos) else len(test)//2
    left=max(0,mid-140);right=min(len(test),mid+140)
    t=np.arange(left,right)
    name=features[0]
    fig,ax=plt.subplots(figsize=(8,3))
    ax.plot(t,test[name].to_numpy()[t],color='black',lw=.8,label=f'{name} (measured)')
    ax.fill_between(t,ax.get_ylim()[0],ax.get_ylim()[1],where=y[t]>0, color='0.75',alpha=.4,label='Attack interval')
    ax.set(xlabel='Test sample index',ylabel=('Tank level [m]' if name=='level_m' else f'{name} [unverified unit]'),title='Time series and attack interval');ax.legend(fontsize=7);savefig(out,'fig01_process')
    fig,ax=plt.subplots(figsize=(8,3))
    vals=test[name].to_numpy()[t];pred=scores['pred'][idx][t,0]
    ax.plot(t,vals,'k-',label='Observed',lw=.9)
    ax.plot(t,pred,color='0.5',ls='--',label='One-step forecast',lw=.9)
    ax.set(xlabel='Test sample index',ylabel=('Tank level [m]' if name=='level_m' else f'{name} [unverified unit]'),title='Forecast residual');ax.legend(fontsize=7);savefig(out,'fig02_forecast')
    fig,axs=plt.subplots(3,1,figsize=(8,6),sharex=True)
    for ax,k in zip(axs,['P','C','hybrid']):
        v=scores[k][idx];ax.plot(t,v[t],'k-',lw=.85,label=k)
        ax.axhline(details[k]['threshold'],ls='--',color='0.5',label='Validation threshold')
        ax.fill_between(t,0,1,where=y[t]>0,color='0.8',alpha=.5)
        ax.set(ylabel=k+' [0,1]',ylim=(0,1));ax.legend(fontsize=6,loc='upper left')
    axs[-1].set_xlabel('Test sample index');savefig(out,'fig03_scores')
    models=[k for k in ['baseline','P','C','hybrid'] if k in details]
    fig,ax=plt.subplots(figsize=(7,3.3));xx=np.arange(len(models));width=.27
    for i,(k,pat) in enumerate([('precision','//'),('recall','..'),('f1','xx')]):
        ax.bar(xx+(i-1)*width,[details[m][k] for m in models],width,label=k,facecolor=['0.3','0.65','0.9'][i],edgecolor='k',hatch=pat)
    ax.set(xticks=xx,xticklabels=models,ylim=(0,1),ylabel='Fraction',title='Model comparison (test)');ax.legend(ncol=3);savefig(out,'fig04_comparison')
    fig,ax=plt.subplots(figsize=(5,4))
    for k,sty in [('baseline',':'),('P','--'),('C','-.'),('hybrid','-')]:
        score=scores[k][idx]
        if y.sum()>0 and y.sum()<len(y):
            pp,rr,_=precision_recall_curve(y,score)
            ax.plot(rr,pp,ls=sty,lw=1,label=k)
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1),title='Point-level precision-recall (test)');ax.legend();savefig(out,'fig05_pr_curves')
    aa=pd.DataFrame(ablation)
    fig,ax=plt.subplots(figsize=(7,3.1))
    ww=aa[aa.study=='window'].sort_values('parameter')
    ax.plot(ww.parameter,ww.f1,'ks-',label='Window length (samples)')
    ax.set(xlabel='Trailing window [samples]',ylabel='Test F1',ylim=(0,1),title='Window sensitivity (pre-specified settings)');savefig(out,'fig06_sensitivity')


def run(df,features,out,kind,step_seconds=60):
    make_plot_dirs(out)
    start=time.perf_counter()
    s=build_scores(df,features,kind)
    grp=df.source_file.to_numpy();tr=df.split.to_numpy();is_val=(tr=='val');is_test=(tr=='test')
    y=df.attack.to_numpy(dtype=int);win=3
    ss={k:smooth(s[k],grp,win) for k in ('baseline','P','C')}
    ss['hybrid']=(ss['P']+ss['C'])/2
    selected={};thresholds={};details={}
    for k,v in ss.items():
        threshold=float(np.quantile(v[is_val],[.995],method='higher')[0])
        thresholds[k]=threshold
        details[k]=evaluate(y[is_test],v[is_test],threshold,grp[is_test],step_seconds)
        details[k]['bootstrap_95pct_f1_block']=bootstrap_f1(y[is_test],v[is_test],threshold,block_len=max(1,int(360*60/step_seconds)))
        details[k]['bootstrap_95pct_episode_recall']=bootstrap_ep_recall(y[is_test],v[is_test],threshold,grp[is_test])
        selected[k]=v
    abl=[]
    for w in [1,3,6,12]:
        v=smooth((s['P']+s['C'])/2,grp,w);t=float(np.quantile(v[is_val],.995,method='higher'))
        e=evaluate(y[is_test],v[is_test],t,grp[is_test],step_seconds)
        abl.append({'study':'window','parameter':w,'f1':e['f1'],'recall':e['recall'],'fpr':e['fpr']})
    for q in [0.99,0.995,0.999]:
        v=ss['hybrid'];t=float(np.quantile(v[is_val],q,method='higher'))
        e=evaluate(y[is_test],v[is_test],t,grp[is_test],step_seconds)
        abl.append({'study':'threshold_quantile','parameter':q,'f1':e['f1'],'recall':e['recall'],'fpr':e['fpr']})
    # Mode-aware thresholds are only meaningful if explicit operating-mode labels exist.
    modes=df['mode'].to_numpy()
    unique_modes=np.unique(modes[is_val])
    if len(unique_modes)>1 and all(np.sum(is_val & (modes==m))>=100 for m in unique_modes):
        local_th={str(m):float(np.quantile(ss['hybrid'][is_val&(modes==m)],.995,method='higher')) for m in unique_modes}
        if set(np.unique(modes[is_test])).issubset(set(unique_modes)):
            pred=(ss['hybrid'][is_test]>=np.array([local_th[str(m)] for m in modes[is_test]])).astype(int)
            # Scores relative to mode thresholds reproduce the alert decisions under a single threshold.
            diff=ss['hybrid'][is_test]-np.array([local_th[str(m)] for m in modes[is_test]])
            e=evaluate(y[is_test],diff,0,grp[is_test],step_seconds)
            abl.append({'study':'mode_specific_threshold','parameter':1,'f1':e['f1'],'recall':e['recall'],'fpr':e['fpr']})
    for beta in [0.,.25,.5,.75,1.]:
        v=smooth(beta*s['P']+(1-beta)*s['C'],grp,3);t=float(np.quantile(v[is_val],.995,method='higher'))
        e=evaluate(y[is_test],v[is_test],t,grp[is_test],step_seconds)
        abl.append({'study':'P_weight','parameter':beta,'f1':e['f1'],'recall':e['recall'],'fpr':e['fpr']})
    ab=pd.DataFrame(abl);ab.to_csv(out/'results'/'ablation.csv',index=False)
    summary=pd.DataFrame([{**{'model':k},**v} for k,v in details.items()])
    summary.to_csv(out/'results'/'metrics.csv',index=False)
    ds={'kind':kind,'n':len(df),'n_train':int((tr=='train').sum()),'n_val':int(is_val.sum()),'n_test':int(is_test.sum()),
       'n_test_positives':int(y[is_test].sum()),'features':features,'num_attack_episodes':len(episodes_from_y(y[is_test],grp[is_test])),
       'file_hashes':df.attrs.get('hashes',{}),'C_semantics':s['C_label'],'units':{'sample_period_seconds':step_seconds}}
    runtime={'wall_seconds':round(time.perf_counter()-start,3),'peak_rss_MiB':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)}
    meta={'seed':SEED,'alpha_N':None,'beta_P':0.5,'gamma_C':0.5,'N_available':False,
          'normal_val_quantile':0.995,'train_only_parameters':True,'trailing_window_samples':3,
          'dataset':ds,'runtime':runtime,'python':sys.version,'platform':platform.platform(),
          'packages':{'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,
                      'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},
          'thresholds':thresholds,'metrics':details}
    (out/'results'/'provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    if len(df)<150000:
        preds=df[['time','source_file','split','attack']].copy()
        for k,v in selected.items():preds[k+'_score']=v;preds[k+'_alert']=(v>=thresholds[k]).astype(int)
        preds.to_csv(out/'results'/'point_predictions.csv',index=False)
    plots(out,df,features,{**selected,'pred':s['pred']},details,abl)
    print(summary[['model','precision','recall','f1','pr_auc','false_alarms_per_hour','episode_recall']].to_string(index=False))
    print('RESULT FILES',out.resolve())
    return meta


def stress(df,features,out,kind,step_seconds=60):
    """Paired fixed-threshold perturbation test; not used for model selection."""
    base=build_scores(df,features,kind);grp=df.source_file.to_numpy();split=df.split.to_numpy();val=split=='val';te=split=='test';y=df.attack.to_numpy()[te]
    score=smooth((base['P']+base['C'])/2,grp,3);th=float(np.quantile(score[val],.995,method='higher'))
    rng=np.random.default_rng(SEED+2)
    rows=[]
    train=df[df.split=='train'];std=np.maximum(np.nanstd(train[features].to_numpy(float),axis=0),1e-6)
    for kindnoise,level in [('none',0.0),('gaussian_noise_std',0.1),('missing_fraction',.10),('missing_fraction',.25)]:
        d=df.copy()
        idx=np.flatnonzero(te)
        vals=d.iloc[idx][features].to_numpy(dtype=float)
        if kindnoise=='gaussian_noise_std':vals+=rng.normal(0,level*std,size=vals.shape)
        elif kindnoise=='missing_fraction':vals[rng.random(vals.shape)<level]=np.nan
        d.loc[d.index[idx],features]=vals
        alt=build_scores(d,features,kind)
        p=smooth((alt['P']+alt['C'])/2,grp,3)
        e=evaluate(y,p[te],th,grp[te],step_seconds)
        rows.append({'perturbation':kindnoise,'level':level,'f1':e['f1'],'recall':e['recall'],'fpr':e['fpr'],
                     'pr_auc':e['pr_auc'],'quality_mean':float(alt['quality'][te].mean())})
    pd.DataFrame(rows).to_csv(out/'results'/'stress.csv',index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['synthetic','hai'],default='synthetic')
    p.add_argument('--input',help='HAI directory or ZIP archive')
    p.add_argument('--version',default='21.03')
    p.add_argument('--sample-step',type=int,default=5,help='HAI subsampling in seconds')
    p.add_argument('--max-features',type=int,default=12)
    p.add_argument('--output',default='.')
    p.add_argument('--stress',action='store_true')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'results').mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(parents=True,exist_ok=True)
    if args.dataset=='synthetic':
        df,ep=generate_synthetic();features=['level_m','inflow_Lps','outflow_Lps'];kind='synthetic';interval=60
        df.to_csv(out/'results'/'synthetic_tank.csv',index=False)
        pd.DataFrame(ep,columns=['start_index','end_index_exclusive','type']).to_csv(out/'results'/'synthetic_episodes.csv',index=False)
    else:
        if not args.input:p.error('--input required for HAI')
        df,features=load_hai(args.input,args.version,args.sample_step,args.max_features)
        kind='hai';interval=args.sample_step
    meta=run(df,features,out,kind,interval)
    if args.stress:stress(df,features,out,kind,interval)

if __name__=='__main__':main()
