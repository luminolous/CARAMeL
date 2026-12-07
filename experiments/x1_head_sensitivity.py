"""X1 check: d - b for H1-H4 from X2 predictions (p_stack stacked on H2); writes diag_head_sensitivity.csv."""
import pandas as pd
from pathlib import Path
from caramel.curves import diagnostics
from caramel.rules import get_rule
X=Path('results/x2_cost_head/2026-11-23_x2/preds'); out=[]
heads=['H1','H2','H3','H4']
for s in ('P1','P2'):
    ps=[]
    for f in sorted(X.glob(f'{s}__*.parquet')):
        p=pd.read_parquet(f,columns=['fold_id','run_id','step','role','agent_id','instance_id','p','p_stack','C_tok','c_tok','T','label','usable_for_success_head']+[f'c_hat_{h}' for h in heads])
        ps.append(p[(p.role=='test')&p.usable_for_success_head.astype(bool)])
    t=pd.concat(ps).sort_values(['run_id','step'],kind='stable').reset_index(drop=True)
    r,g,_=diagnostics(t,['b']+[f'd:c_hat_{h}' for h in heads]+[f'co:c_hat_{h}' for h in heads],[.9,.95],[(f'd:c_hat_{h}','b') for h in heads]+[(f'd:c_hat_{h}',f'co:c_hat_{h}') for h in heads]+[(f'co:c_hat_{h}','b') for h in heads],3,1000,get_rule)
    out.append(g.assign(scheme=s))
d=pd.concat(out); d.to_csv('results/x1_main/2026-11-24_x1/diag_head_sensitivity.csv',index=False)
for c in ('value','ci_low','ci_high'): d[c]=(100*d[c]).round(1)
print(d.to_string())
