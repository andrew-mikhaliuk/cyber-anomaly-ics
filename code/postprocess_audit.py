#!/usr/bin/env python3
"""Post-hoc audit only. No thresholds or model parameters are refitted."""
import argparse,hashlib,io,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def intervals(y):
    y=np.asarray(y,dtype=bool)
    starts=np.flatnonzero(y & np.r_[True,~y[:-1]])
    ends=np.flatnonzero(y & np.r_[~y[1:],True])
    return list(zip(starts,ends))

def metric_counts(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool)
    return np.array([(y&p).sum(),((~y)&p).sum(),(y&(~p)).sum()],dtype=np.float64)

def f1(c):
    return 2*c[...,0]/np.maximum(2*c[...,0]+c[...,1]+c[...,2],1)

def main(datazip,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    with zipfile.ZipFile(datazip) as z:
        bad=z.testzip()
        if bad:raise ValueError(f'ZIP CRC check failed: {bad}')
        rows=[]
        for info in z.infolist():
            if info.is_dir():continue
            h=hashlib.sha256()
            with z.open(info) as f:
                for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
            rows.append(dict(name=info.filename,uncompressed_bytes=info.file_size,
                             crc32=format(info.CRC,'08x'),sha256=h.hexdigest()))
    pd.DataFrame(rows).to_csv(out/'source_file_checksums.csv',index=False)
    p=pd.read_csv(out/'predictions_test2.csv')
    y=p['label'].to_numpy(dtype=np.int8)
    attack=intervals(y)
    starts=[0]+[int(a) for a,b in attack[1:]]
    ends=[int(a)-1 for a,b in attack[1:]]+[len(y)-1]
    # Each resampling block includes a complete attack (first also includes normal prefix).
    assert len(attack)==len(starts)==len(ends)==38
    assert all(0<=s<=e<len(y) for s,e in zip(starts,ends))
    assert sum(e-s+1 for s,e in zip(starts,ends))==len(y)
    names=['baseline','P','C','P+C']
    blockcnt={}
    diagnostic=[]
    for name in names:
        pred=p['prediction_'+name].to_numpy(dtype=bool)
        score=p['score_'+name].to_numpy(dtype=float)
        m=metric_counts(y,pred)
        fa=sum(not y[a:b+1].any() for a,b in intervals(pred))
        ah=len(intervals(pred))
        blockcnt[name]=np.vstack([metric_counts(y[s:e+1],pred[s:e+1]) for s,e in zip(starts,ends)])
        diagnostic.append(dict(model=name,n=len(y),positive_points=int(y.sum()),
              f1=float(f1(m)),precision=float(m[0]/max(m[0]+m[1],1)),
              recall=float(m[0]/max(m[0]+m[2],1)),pr_auc=float(average_precision_score(y[np.isfinite(score)],score[np.isfinite(score)])),
              flagged_normal_fraction=float(((y==0)&pred).sum()/max((y==0).sum(),1)),
              total_alert_runs=ah,completely_normal_alert_runs=fa,
              false_alerts_per_normal_hour=fa/((y==0).sum()/3600),
              attacks_detected=sum(pred[a:b+1].any() for a,b in attack)))
    d=pd.DataFrame(diagnostic)
    d.to_csv(out/'operational_diagnostics.csv',index=False)
    old=pd.read_csv(out/'metrics_test2.csv').set_index('model')
    for v in diagnostic:
        k=v['model']
        for col in ('f1','precision','recall','pr_auc'):
            if not np.isclose(v[col],old.loc[k,col],rtol=1e-3,atol=1e-3 if col=='pr_auc' else 1e-5):
                raise AssertionError(f'inconsistent saved metric {k}:{col} {v[col]} {old.loc[k,col]}')
    rng=np.random.default_rng(20261119)
    bootidx=rng.integers(0,len(starts),size=(4000,len(starts)))
    bs={name:f1(blockcnt[name][bootidx].sum(1)) for name in names}
    citable=[]
    for k in names:
        lo,hi=np.quantile(bs[k],[.025,.975])
        citable.append(dict(model=k,point_f1=float(d.set_index('model').loc[k,'f1']),
              episode_block_bootstrap_95ci_low=float(lo),episode_block_bootstrap_95ci_high=float(hi),
              n_boot=4000,n_blocks=len(starts)))
    pd.DataFrame(citable).to_csv(out/'episode_block_bootstrap.csv',index=False)
    diff=bs['P+C']-bs['P']
    paired=dict(n_boot=4000,attack_anchored_blocks=38,
                comparison='P+C minus P, fixed test2 predictions',
                observed_f1_delta=float(old.loc['P+C','f1']-old.loc['P','f1']),
                percentile_95ci=np.quantile(diff,[.025,.975]).tolist(),
                fraction_positive=float((diff>0).mean()),
                caveat='Blocks formed from labeled episodes: bootstrap is a descriptive uncertainty analysis; not significance proof. Thresholds were frozen before test2.')
    (out/'paired_episode_block_bootstrap.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
    audit=dict(zip_crc_verified=True,archive_sha256=sha256_file(Path(datazip)),
         member_count=len(rows),members_hashes=rows, test2_attack_episodes=len(attack),
         n_rows=len(y),audit_elapsed_s=round(time.perf_counter()-start,3),
         protocol_caveats=['Time-stamp in label-test2.csv has minute precision, align by row order and check matching minute sequence.',
         'Missingness/noise stress tests are simulated on real-data samples, not recorded faults.',
         'C is empirical command-feedback consistency, not proven plant conservation law.',
         'Operational false alarm count ignores any alert run that overlaps an attack; reported fraction of normal time flagged is equally necessary.'])
    (out/'source_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PASS',len(rows),'members;',len(y),'test rows;',len(attack),'attacks; paired',paired)
    print(d.to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',required=True)
    ap.add_argument('--output',required=True)
    a=ap.parse_args();main(a.zip,a.output)
