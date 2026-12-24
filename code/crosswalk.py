import pandas as pd
o=pd.read_csv('legacy/metrics_test2.csv').set_index('model')
r=pd.read_csv('results/rescored.csv').set_index('model')
m=pd.read_csv('results/metrics.csv').set_index('model')
pd.DataFrame({'original_AP':o.pr_auc,'stored_AP':r.AP,'diff':r.AP-o.pr_auc,'trapezoid_stored':r.PR_trap,'reason':'float32 score ties vs full precision; trapezoidal area uses different interpolation'}).to_csv('results/ap_audit.csv')
rows=[]
for k in o.index:
 for a,b in zip('f1 precision recall detected_episodes median_delay_seconds false_alert_events false_alarms_per_normal_hour'.split(),'f1 precision recall hits delay false_starts fa_h'.split()):
  rows.append([k,b,o.loc[k,a],r.loc[k,b],m.loc['B' if k=='baseline' else k,b]])
pd.DataFrame(rows,columns=['model','metric','original_reproduced','same_predictions_new_onset_rule','reselected_new_protocol']).to_csv('results/changes.csv',index=False)
