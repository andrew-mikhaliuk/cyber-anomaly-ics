#!/usr/bin/env python3
"""Leakage-controlled observed-data experiment on HAI 23.05.

FIXED chronological protocol (do not modify after looking at test results):
 model fit = first 80% of hai-train1, residual calibration = last 20% of hai-train1;
 validation = hai-test1 (thresholds/weights/window), test = hai-test2 (once).
 hai-train2/3/4 not used because they would violate train->validation chronology.
 Label files are read for evaluation only, never included in the model features.
 Test2 label timestamps have minute precision: aligned by row, with strict checks.
 N channel unavailable, C is engineering command/feedback consistency (not a
 verified hydraulic balance equation); HAIEnd is not an independent plant.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, resource, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import (precision_recall_curve, average_precision_score, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=20261119
rng=np.random.default_rng(SEED)
VALVE_PAIRS=[('P1_FCV01D','P1_FCV01Z'),('P1_FCV02D','P1_FCV02Z'),('P1_FCV03D','P1_FCV03Z'),
 ('P1_LCV01D','P1_LCV01Z'),('P1_PCV01D','P1_PCV01Z'),('P1_PCV02D','P1_PCV02Z')]
FLOW_PAIRS=[('P1_FT01','P1_FT01Z'),('P1_FT02','P1_FT02Z'),('P1_FT03','P1_FT03Z')]
WINDOWS=(1,10,30)
WEIGHTS=(0.25,0.5,0.75)
EPS=1e-6

def arr_hash(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def source(z,name,features=None):
 if name not in z.namelist(): raise FileNotFoundError(name)
 with z.open(name) as f:
  dtypes={x:'float32' for x in features} if features else None
  d=pd.read_csv(f,usecols=['timestamp']+features if features else None, dtype=dtypes,low_memory=False)
 ts=pd.to_datetime(d['timestamp'],errors='raise')
 if not ts.is_monotonic_increasing or ts.duplicated().any():
  raise AssertionError('raw HAI timestamps not strictly ordered / unique for '+name)
 if (ts.diff().iloc[1:].dt.total_seconds()!=1).any():
  raise AssertionError('HAI observations not 1 Hz for '+name)
 x=d[features].to_numpy(dtype=np.float32) if features else None
 if x is not None and not np.isfinite(x).all():
  raise ValueError('missing/invalid HAI values: '+name)
 print(name,'rows',len(ts),'period',ts.iloc[0],ts.iloc[-1],flush=True)
 return ts, x

def labels(z,key,ts):
 path=f'hai-23.05/label-{key}.csv'
 with z.open(path) as f: d=pd.read_csv(f)
 if len(d)!=len(ts): raise ValueError('label length does not match observations')
 y=pd.to_numeric(d['label'],errors='raise').to_numpy(dtype=np.int8)
 if not set(np.unique(y)).issubset({0,1}): raise ValueError('nonbinary labels')
 lt=pd.to_datetime(d.timestamp,errors='raise')
 # HAI23 label-test2 has only minute precision despite 1-Hz sample order.
 # Row-order alignment is defensible because lengths and minute-bucket sequence match.
 if not np.array_equal(lt.dt.floor('min').to_numpy(),ts.dt.floor('min').to_numpy()):
  raise ValueError('label timestamp-minute sequence mismatch; no safe alignment')
 return y, {'label_time_resolution':'minute' if lt.duplicated().any() else 'second',
           'labels_aligned_by':'row_order_plus_matching_minute_buckets',
           'label_positives':int(y.sum()),'attack_episodes':len(episodes(y))}

def medmad(a,axis=0):
 m=np.nanmedian(a,axis=axis);s=1.4826*np.nanmedian(np.abs(a-m),axis=axis)
 return m,s

def clipbounded(x,scale=6.0):
 x=np.maximum(np.asarray(x),0)
 return x/(x+scale)

def episodes(pred):
 x=np.asarray(pred,bool)
 starts=np.flatnonzero(x&np.r_[True,~x[:-1]])
 ends=np.flatnonzero(x&np.r_[~x[1:],True])
 return list(zip(starts.tolist(),ends.tolist()))

def smooth(s,w):
 x=pd.Series(s).rolling(w,min_periods=w).mean().to_numpy()
 return x

def safepr(y,s):
 valid=np.isfinite(s)
 return float(average_precision_score(y[valid],s[valid])) if valid.sum() and np.unique(y[valid]).size>1 else np.nan

def eval_scores(y,s,thr):
 valid=np.isfinite(s)
 pred=valid&(s>=thr)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 pr=tp/max(tp+fp,1);rec=tp/max(tp+fn,1);f1=2*pr*rec/max(pr+rec,1e-15)
 alert=episodes(pred)
 false_alerts=sum(not np.any(y[a:b+1]) for a,b in alert)
 events=episodes(y)
 delays=[next((j-a for j in range(a,b+1) if pred[j]),None) for a,b in events]
 delays_hit=[v for v in delays if v is not None]
 normal_hours=float((y==0).sum()/3600)
 return dict(n=int(len(y)), positives=int(y.sum()),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),
     precision=float(pr),recall=float(rec),f1=float(f1),fpr=float(fp/max(fp+tn,1)),
     fnr=float(fn/max(fn+tp,1)),pr_auc=safepr(y,s),
     false_alert_events=int(false_alerts),false_alarms_per_normal_hour=float(false_alerts/max(normal_hours,1e-9)),
     attack_episodes=int(len(events)),detected_episodes=int(len(delays_hit)),
     episode_recall=float(len(delays_hit)/max(len(events),1)),
     median_delay_seconds=float(np.median(delays_hit)) if delays_hit else None,
     covered_fraction=float(valid.mean()),threshold=float(thr))

def model_fit(tr,c_names):
 n=len(tr);q=int(n*0.8)
 fit=tr[:q]; cal=tr[q:]
 active=np.std(fit.astype('float64'),axis=0)>1e-5
 actnames=[k for k,m in zip(c_names,active) if m]
 print('active predictor features',len(actnames),'/',len(c_names),flush=True)
 fit=fit[:,active].astype('float64',copy=False)
 cal_a=cal[:,active].astype('float64',copy=False)
 # Five-second-lag forecasting: no contemporaneous target input or attack label.
 lag=5
 xm=fit.mean(0); xs=np.maximum(fit.std(0),1e-5)
 def standard(x):return np.clip((x-xm)/xs,-20,20)
 xf=standard(fit)
 rr=Ridge(alpha=100,solver='cholesky',random_state=SEED)
 t0=time.perf_counter()
 rr.fit(xf[:-lag],xf[lag:])
 print('ridge fit seconds',round(time.perf_counter()-t0,1),flush=True)
 def raw_p(s):
  xx=standard(s[:,active].astype('float64',copy=False))
  pred=np.full_like(xx,np.nan)
  pred[lag:]=rr.predict(xx[:-lag])
  return xx-pred, pred*xs+xm
 cal_res,_=raw_p(cal)
 residual_med,residual_mad=medmad(cal_res[lag:],axis=0)
 residual_scale=np.maximum(residual_mad,.01) # avoid zero-noise unbounded ratios
 # Normal-only marginal baselines. Robust scale floor accounts for quantization.
 marginal_m, marginal_s=medmad(fit,axis=0)
 marginal_s=np.maximum(marginal_s,0.02*xs)
 # Empirical command-to-feedback + flow conversion constraints.
 models=[]
 for a,b in VALVE_PAIRS+FLOW_PAIRS:
  if a not in c_names or b not in c_names:continue
  i,j=c_names.index(a),c_names.index(b)
  in_x=tr[:q,i].astype(float)
  out_y=tr[:q,j].astype(float)
  mu=in_x.mean();sc=max(in_x.std(),1e-4)
  v=(in_x-mu)/sc
  degree=2 if (a,b) in FLOW_PAIRS else 1
  cols=np.column_stack([np.ones(len(v)),v,v*v] if degree==2 else [np.ones(len(v)),v])
  coef=np.linalg.lstsq(cols,out_y,rcond=None)[0]
  def residual(z):
   w=(z[:,i].astype(float)-mu)/sc
   cc=np.column_stack([np.ones(len(w)),w,w*w] if degree==2 else [np.ones(len(w)),w])
   return z[:,j].astype(float)-cc@coef
  # Calibrate engineering consistency around train-calibration normal distribution.
  rcal=residual(cal)
  centre,scale=medmad(rcal,axis=0)
  scale=max(float(scale),max(float(np.std(out_y)*.002),.05))
  models.append(dict(a=a,b=b,i=i,j=j,mu=float(mu),sc=float(sc),degree=degree,coef=coef,
                     residual_centre=float(centre),residual_scale=scale))
 print('consistency rules',len(models),flush=True)
 def get_scores(raw,return_forecast=False):
  sx=raw.astype('float64',copy=False)
  r,forecast=raw_p(sx)
  z=np.abs((r-residual_med)/residual_scale)
  z=np.where(np.isfinite(z),z,np.nan)
  zz=np.where(np.isfinite(z),z,-np.inf)
  top=np.partition(zz,-3,axis=1)[:,-3:]
  p=clipbounded(np.maximum(0,top).mean(1),6.)
  p[:lag]=np.nan
  # robust univariate rules: includes static process variables only when observed variability enough
  xact=sx[:,active]
  iz=np.abs((xact-marginal_m)/marginal_s)
  baseline=clipbounded(np.partition(iz,-3,axis=1)[:,-3:].mean(1),8.)
  inv=[]
  for model in models:
   i,j=model['i'],model['j']; w=(sx[:,i]-model['mu'])/model['sc'];cf=model['coef']
   expected=cf[0]+cf[1]*w+(cf[2]*w*w if model['degree']==2 else 0.)
   zc=np.abs((sx[:,j]-expected-model['residual_centre'])/model['residual_scale'])
   inv.append(zc)
  inv=np.column_stack(inv)
  c=clipbounded(np.partition(inv,-2,axis=1)[:,-2:].mean(1),6.)
  if return_forecast:return {'baseline':baseline,'P':p,'C':c},forecast,inv
  return {'baseline':baseline,'P':p,'C':c}
 return get_scores,dict(active_feature_names=actnames,excluded_constant_count=int((~active).sum()),
     residual_feature_names=actnames,lag_seconds=lag,regression_regularization=100,
     engineering_pair_models=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in item.items() if k not in ('i','j')}
      for item in models], fit_rows=q,normal_calibration_rows=n-q)

def tuned_threshold(y,s,max_false_hour=2.0):
 """F1-optimized VALIDATION threshold under a fixed event-level false-alert budget.
 Optimized inner loop deliberately omits PR-AUC/bootstrap/episode-delay calculations.
 """
 finite=s[np.isfinite(s)]
 candidates=np.unique(np.r_[np.quantile(finite,np.linspace(0,.9999,170)),np.max(finite)+1e-9])
 yy=np.asarray(y,bool); valid=np.isfinite(s)
 normal_hours=max(float((~yy).sum())/3600,1e-9)
 cy=np.r_[0,np.cumsum(yy.astype(np.int32))]
 best_key=(-1.0,-np.inf,-1.0)
 best_threshold=float(candidates[-1])
 for threshold in candidates:
  pred=valid&(s>=threshold)
  tp=np.count_nonzero(pred&yy)
  fp=np.count_nonzero(pred&~yy)
  fn=np.count_nonzero(~pred&yy)
  f1=(2*tp)/max(2*tp+fp+fn,1)
  starts=np.flatnonzero(pred&np.r_[True,~pred[:-1]])
  ends=np.flatnonzero(pred&np.r_[~pred[1:],True])
  fa=int(np.sum(cy[ends+1]-cy[starts]==0))
  fph=fa/normal_hours
  if fph <= max_false_hour:
   key=(f1,-fph,tp/max(tp+fp,1))
   if key>best_key:best_key=key;best_threshold=float(threshold)
 return best_threshold

def best_config(y,s0,label,max_false_hour):
 choices=[]
 for win in WINDOWS:
  s=smooth(s0,win)
  th=tuned_threshold(y,s,max_false_hour)
  m=eval_scores(y,s,th)
  choices.append(dict(model=label,window_sec=win,threshold=th,validation_f1=m['f1'],
                 validation_fa_per_hour=m['false_alarms_per_normal_hour'],
                 validation_episode_recall=m['episode_recall']))
 return sorted(choices,key=lambda k:(k['validation_f1'],-k['validation_fa_per_hour']),reverse=True)[0],choices

def bootstrap_hourly(y,pred,n=300):
 blocks=np.arange(len(y))//3600
 gids=np.unique(blocks)
 counts=[]
 for b in gids:
  yy=y[blocks==b];pp=pred[blocks==b]
  counts.append([np.sum(yy&pp),np.sum((~yy)&pp),np.sum(yy&(~pp))])
 cnt=np.asarray(counts,float)
 ix=rng.integers(0,len(cnt),size=(n,len(cnt)))
 obs=cnt[ix].sum(1)
 bs=(2*obs[:,0])/np.maximum(2*obs[:,0]+obs[:,1]+obs[:,2],1)
 return [float(v) for v in np.quantile(bs,[.025,.975])]

def bootstrap_episode(y,pred,n=1500):
 ep=episodes(y)
 hits=np.array([int(pred[a:b+1].any()) for a,b in ep])
 if len(hits)==0:return [np.nan,np.nan]
 scores=hits[rng.integers(0,len(hits),size=(n,len(hits)))].mean(1)
 return [float(v) for v in np.quantile(scores,[.025,.975])]

def savefig(fig,files,name):
 fig.savefig(files/f'{name}.png',dpi=230,bbox_inches='tight')
 fig.savefig(files/f'{name}.pdf',bbox_inches='tight')
 plt.close(fig)

def plot_all(out,ytest,tstest,x_test,features,ftest,base,choice,metrics,ablation):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'savefig.facecolor':'white'})
 F=out/'figures';F.mkdir(exist_ok=True)
 # Choose a fixed first attack in test2 (not selected for best-looking results).
 attack=episodes(ytest)
 a,b=attack[0];start=max(a-180,0);stop=min(b+301,len(ytest));idx=np.arange(start,stop)
 tt=(idx-a).astype(float)
 fc1=features.index('P1_FCV01Z');fd=features.index('P1_FCV01D')
 fig,ax=plt.subplots(figsize=(8.0,2.85));ax.plot(tt,x_test[idx,fd],color='black',ls='--',lw=1,label='Valve command, %')
 ax.plot(tt,x_test[idx,fc1],color='0.4',lw=1,label='Valve position, %')
 ax.axvspan(0,b-a,color='0.85',alpha=.8,label='Labeled attack')
 ax.set(xlabel='Seconds relative to first test attack start',ylabel='Valve position, %',title='HAI 23.05: real process measurements')
 ax.legend(fontsize=8,loc='best',frameon=False);fig.tight_layout();savefig(fig,F,'fig01_valve_dynamics')
 fig,ax=plt.subplots(figsize=(8,2.75));ax.plot(tt,x_test[idx,fc1],color='black',lw=1.1,label='Observed P1_FCV01Z, %')
 if 'P1_FCV01Z' in ftest['active_feature_names']:
  ix=ftest['active_feature_names'].index('P1_FCV01Z')
  ax.plot(tt,ftest['forecast'][idx,ix],color='0.5',ls='--',lw=1,label='Ridge 5 s forecast, %')
 ax.axvspan(0,b-a,color='0.88');ax.set(xlabel='Seconds relative to attack start',ylabel='Valve position, %',title='Observed vs one-step predictive model')
 ax.legend(frameon=False,fontsize=8);fig.tight_layout();savefig(fig,F,'fig02_forecast')
 conf=choice['P+C'];sP=smooth(base['P'],conf['window_sec']);sC=smooth(base['C'],conf['window_sec']);sA=smooth(base['P+C'],conf['window_sec'])
 fig,ax=plt.subplots(figsize=(8,2.7));ax.plot(tt,sP[idx],color='0.55',ls='--',lw=1,label='P: predictive residual')
 ax.plot(tt,sC[idx],color='0.15',ls=':',lw=1,label='C: command/feedback consistency')
 ax.plot(tt,sA[idx],color='black',lw=1.25,label='A: P+C')
 ax.axhline(conf['threshold'],color='black',ls='-.',lw=.8,label='Validation-selected threshold')
 ax.axvspan(0,b-a,color='0.92');ax.set(xlabel='Seconds relative to attack start',ylabel='Engineering anomaly index [0,1]',ylim=(0,1.05),title='Available channels (N not observed)')
 ax.legend(frameon=False,fontsize=7,ncol=2);fig.tight_layout();savefig(fig,F,'fig03_channel_scores')
 names=['Baseline','P','C','P+C'];dat=[metrics[k] for k in ['baseline','P','C','P+C']]
 fig,ax=plt.subplots(figsize=(6.2,3));x=np.arange(4)
 ax.bar(x-.16,[m['f1'] for m in dat],.32,color='0.2',label='F1')
 ax.bar(x+.16,[m['recall'] for m in dat],.32,color='white',edgecolor='black',hatch='///',label='Recall')
 ax.set(xticks=x,xticklabels=names,ylim=(0,1.0),ylabel='Fraction',title='Frozen test metrics (HAI test2)')
 ax.legend(frameon=False);fig.tight_layout();savefig(fig,F,'fig04_model_comparison')
 fig,ax=plt.subplots(figsize=(6,3.6));patterns=['-','--','-.',':'];names=['baseline','P','C','P+C']
 for j,name in enumerate(names):
  s=smooth(base[name],choice[name]['window_sec']);valid=np.isfinite(s)
  pr,re,ths=precision_recall_curve(ytest[valid],s[valid]);ax.plot(re,pr,color=str(.15+j*.2),ls=patterns[j],lw=1.5,label=f'{name}, AP={metrics[name]["pr_auc"]:.3f}')
 ax.set(xlabel='Recall',ylabel='Precision',title='Precision–recall, no point adjustment',xlim=(0,1),ylim=(0,1.02));ax.legend(frameon=False)
 fig.tight_layout();savefig(fig,F,'fig05_precision_recall')
 ab=pd.DataFrame(ablation);mat=ab.pivot(index='window_sec',columns='weight_P',values='validation_f1').sort_index()
 fig,ax=plt.subplots(figsize=(5.7,2.8));im=ax.imshow(mat.to_numpy(),cmap='Greys',vmin=0,vmax=1,aspect='auto')
 ax.set(xticks=np.arange(len(mat.columns)),xticklabels=[str(x) for x in mat.columns],yticks=np.arange(len(mat.index)),yticklabels=[str(x) for x in mat.index],xlabel='Weight of P',ylabel='Window, seconds',title='Validation sensitivity (not test-optimized)')
 for ii in range(len(mat.index)):
  for jj in range(len(mat.columns)):
   v=mat.iloc[ii,jj];ax.text(jj,ii,f'{v:.2f}',ha='center',va='center',color=('white' if v>.5 else 'black'),fontsize=8)
 fig.colorbar(im,ax=ax,label='Validation F1');fig.tight_layout();savefig(fig,F,'fig06_weight_window_sensitivity')

def run(args):
 t0=time.perf_counter()
 out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
 dataset=Path(args.zip).resolve()
 if not dataset.exists():raise FileNotFoundError(dataset)
 with zipfile.ZipFile(dataset) as z:
  features=[x for x in pd.read_csv(z.open('hai-23.05/hai-train1.csv'),nrows=0).columns if x!='timestamp' and not x.startswith('x')]
  assert len(features)==79, 'Unexpected HAI feature count; investigate version!'
  dates,x_train=source(z,'hai-23.05/hai-train1.csv',features)
  t_val,x_val=source(z,'hai-23.05/hai-test1.csv',features)
  t_test,x_test=source(z,'hai-23.05/hai-test2.csv',features)
  y_val,vinfo=labels(z,'test1',t_val)
  y_test,tinfo=labels(z,'test2',t_test)
  if not (dates.iloc[-1]<t_val.iloc[0] and t_val.iloc[-1]<t_test.iloc[0]):
   raise ValueError('time order violated')
  assert (y_val.sum()>0 and y_test.sum()>0)
 get,details=model_fit(x_train,features)
 base_val=get(x_val)
 base_test, forecast, inv_test=get(x_test,return_forecast=True)
 print('Scored test points. Tuning only on validation.',flush=True)
 candidates=[];weight_reports=[]
 for w in WEIGHTS:
  val_combo=w*base_val['P']+(1-w)*base_val['C']
  for window in WINDOWS:
   s=smooth(val_combo,window)
   threshold=tuned_threshold(y_val,s,args.max_false_alerts_per_hour)
   m=eval_scores(y_val,s,threshold)
   rec={'weight_P':w,'window_sec':window,'threshold':threshold,'validation_f1':m['f1'],
        'validation_fa_per_hour':m['false_alarms_per_normal_hour'],
        'validation_episode_recall':m['episode_recall']}
   weight_reports.append(rec)
 candidates=sorted(weight_reports,key=lambda z:(z['validation_f1'],-z['validation_fa_per_hour']),reverse=True)
 chosen_weight=candidates[0]['weight_P']
 base_val['P+C']=chosen_weight*base_val['P']+(1-chosen_weight)*base_val['C']
 base_test['P+C']=chosen_weight*base_test['P']+(1-chosen_weight)*base_test['C']
 chosen={}; val_configs=[]
 for name in ['baseline','P','C']:
  best,grid=best_config(y_val,base_val[name],name,args.max_false_alerts_per_hour)
  chosen[name]=best;val_configs.extend(grid)
 # Chosen jointly from weight-window grid (exact selected candidate)
 chosen['P+C']={**candidates[0],'model':'P+C'}
 val_configs.extend([{**z,'model':'P+C'} for z in weight_reports])
 res=[];test_metrics={};predictions={'timestamp':t_test.astype(str),'label':y_test}
 for name in ['baseline','P','C','P+C']:
  c=chosen[name];s=smooth(base_test[name],c['window_sec'])
  m=eval_scores(y_test,s,c['threshold'])
  pred=np.isfinite(s)&(s>=c['threshold'])
  m['model']=name;m['validation_f1']=c['validation_f1'];m['window_sec']=c['window_sec']
  m['weight_P']=chosen_weight if name=='P+C' else (1 if name=='P' else (0 if name=='C' else np.nan))
  m['f1_bootstrap_95ci_hourly']=bootstrap_hourly(y_test,pred)
  m['episode_recall_bootstrap_95ci']=bootstrap_episode(y_test,pred)
  test_metrics[name]=m;res.append(m)
  predictions[f'score_{name}']=s.astype(np.float32)
  predictions[f'prediction_{name}']=pred.astype(np.int8)
  print(name, 'F1',round(m['f1'],4),'Recall',round(m['recall'],4),'AP',round(m['pr_auc'],4),
        'episodes',m['detected_episodes'],'/',m['attack_episodes'],'FA/h',round(m['false_alarms_per_normal_hour'],3),flush=True)
 pd.DataFrame(res).to_csv(out/'metrics_test2.csv',index=False)
 pd.DataFrame(val_configs).to_csv(out/'validation_grid.csv',index=False)
 pd.DataFrame(weight_reports).to_csv(out/'sensitivity_validation.csv',index=False)
 pd.DataFrame(predictions).to_csv(out/'predictions_test2.csv',index=False)
 eps=[{'episode_no':k+1,'first_timestamp':str(t_test.iloc[a]),'last_timestamp':str(t_test.iloc[b]),
        'duration_seconds':b-a+1,**{f'detected_{name}':bool(np.any(np.asarray(predictions[f'prediction_{name}'])[a:b+1]))
         for name in ['baseline','P','C','P+C']}} for k,(a,b) in enumerate(episodes(y_test))]
 pd.DataFrame(eps).to_csv(out/'episode_detection_test2.csv',index=False)
 # Stress: controlled simulated 1-5% random full-row telemetry losses, no threshold refit.
 stress=[]
 for miss in [0,.01,.05]:
  mask=rng.random(len(y_test))<miss
  for name in ['P','C','P+C']:
   score=np.asarray(predictions[f'score_{name}']).copy()
   score[mask]=np.nan
   m=eval_scores(y_test,score,chosen[name]['threshold'])
   stress.append({'missing_row_rate_assigned':miss,'model':name,'f1':m['f1'],'recall':m['recall'],
                  'coverage':m['covered_fraction'],'false_alarms_per_normal_hour':m['false_alarms_per_normal_hour']})
 pd.DataFrame(stress).to_csv(out/'robustness_missing.csv',index=False)
 # Controlled simulated analog measurement noise, thresholds and trained models frozen.
 analog=np.array([i for i,k in enumerate(features) if np.std(x_train[:,i].astype(float))>0.2 and 'Lamp' not in k],dtype=int)
 noises=[]
 for sigma in [0.01,0.05]:
  print('NOISE STEP',sigma,flush=True)
  noisy=x_test.copy()
  scales=np.maximum(np.std(x_train[:,analog].astype(float),axis=0),0.01)
  noisy[:,analog]+=rng.normal(0,sigma,size=(len(noisy),len(analog))).astype('float32')*scales.astype('float32')
  print('NOISE CREATED',sigma,flush=True)
  score=get(noisy)
  print('NOISE SCORED',sigma,flush=True)
  score['P+C']=chosen_weight*score['P']+(1-chosen_weight)*score['C']
  for name in ['P','C','P+C']:
   zz=smooth(score[name],chosen[name]['window_sec'])
   m=eval_scores(y_test,zz,chosen[name]['threshold'])
   noises.append({'noise_sigma_times_train_std':sigma,'n_analog_features':len(analog),'model':name,
                  'f1':m['f1'],'recall':m['recall'],'precision':m['precision'],
                  'false_alarms_per_normal_hour':m['false_alarms_per_normal_hour']})
 print('NOISE COMPLETE',flush=True)
 pd.DataFrame(noises).to_csv(out/'robustness_noise.csv',index=False)
 # Paired block bootstrap for difference in point-wise F1 (same hourly blocks, not independent points).
 yd=np.asarray(y_test,bool)
 pp=np.asarray(predictions['prediction_P'],bool)
 hh=np.asarray(predictions['prediction_P+C'],bool)
 block=np.arange(len(yd))//3600
 triples=[]
 for idx in np.unique(block):
  mask=block==idx
  yb=yd[mask];pb=pp[mask];hb=hh[mask]
  triples.append([np.sum(yb&pb),np.sum(~yb&pb),np.sum(yb&~pb),
                  np.sum(yb&hb),np.sum(~yb&hb),np.sum(yb&~hb)])
 triples=np.asarray(triples,float)
 boot_idx=rng.integers(0,len(triples),size=(600,len(triples)))
 totals=triples[boot_idx].sum(axis=1)
 F1p=2*totals[:,0]/np.maximum(2*totals[:,0]+totals[:,1]+totals[:,2],1)
 F1h=2*totals[:,3]/np.maximum(2*totals[:,3]+totals[:,4]+totals[:,5],1)
 paired={'observed_F1_difference_hybrid_minus_P':test_metrics['P+C']['f1']-test_metrics['P']['f1'],
         'paired_hourly_block_bootstrap_95ci':np.quantile(F1h-F1p,[.025,.975]).tolist(),
         'bootstrap_n':600,'independent_hourly_blocks':int(len(triples)),
         'limitations':'Hourly blocks can divide episodes; interval is descriptive, not proof of significance.'}
 (out/'paired_comparison.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
 # Observed on/off flag is a proxy, NOT validated operating regime ground truth.
 mode=[]
 if 'P2_OnOff' in features:
  raw=x_test[:,features.index('P2_OnOff')]
  for value in np.unique(raw):
   ii=np.flatnonzero(raw==value)
   if len(ii)>0:
    for name in ['P','P+C']:
     m=eval_scores(y_test[ii],np.asarray(predictions[f'score_{name}'])[ii],chosen[name]['threshold'])
     mode.append({'observed_P2_OnOff':float(value),'model':name,'n_points':len(ii),
                  'f1':m['f1'],'recall':m['recall'],'false_positive_rate':m['fpr']})
 pd.DataFrame(mode).to_csv(out/'observed_onoff_subgroups.csv',index=False)
 plot_all(out,y_test,t_test,x_test,features,{'active_feature_names':details['active_feature_names'],
           'forecast':forecast},base_test,chosen,test_metrics,weight_reports)
 from sklearn import __version__ as sklearn_version
 import scipy,matplotlib
 manifest={'study':'HAI 23.05: observed-data experiment, chronologically split, no label leakage',
  'source_zip':str(dataset),'source_sha256':arr_hash(dataset), 'version':'23.05',
  'dataset_provider':'icsdataset/hai; public Kaggle archive (contents are HAI 23.05 and HAIEnd 23.05)',
  'protocol':{'train':'hai-train1.csv (2022-08-04...2022-08-08)',
     'normal_model_fit':'first 80% of hai-train1','normal_residual_calibration':'last 20% of hai-train1',
     'validation':'hai-test1.csv + label-test1.csv (14 distinct attack episodes)',
     'test':'hai-test2.csv + label-test2.csv (38 distinct attack episodes)',
     'other_files':'train2-4 unused (later than validation/test1); HAIEnd ignored (same apparatus)',
     'evaluation':'raw unadjusted point-wise scores, per-episode hit if any alert inside attack episode',
     'label_validation':{'test1':vinfo,'test2':tinfo},
     'N':'not observed, full tri-channel score NOT evaluated',
     'C':'data-fitted consistency of documented valve commands and positions and flow-sensor conversions, NOT verified first-principles physical invariants',
     'excluded_features':'seven x... internal logic outputs excluded; 79 process variables considered',
     'max_validation_false_alarms_per_hour':args.max_false_alerts_per_hour,'windows_sec':WINDOWS,'hybrid_weights_tested':WEIGHTS,
     'point_adjustment':False,'test_threshold_tuning':False,'independent_cross_dataset_validation':False},
  'model':details,'chosen_validation_config':chosen,
  'runtime_seconds':time.perf_counter()-t0,
  'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
  'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
              'scipy':scipy.__version__,'sklearn':sklearn_version,'matplotlib':matplotlib.__version__},
  'seed':SEED,'metrics_test2':test_metrics}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
 print('ALL COMPLETE',out,round(time.perf_counter()-t0,1),'s',flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--zip',default='./hai23.zip')
 ap.add_argument('--output',default='./results')
 ap.add_argument('--max-false-alerts-per-hour',type=float,default=2.)
 run(ap.parse_args())
