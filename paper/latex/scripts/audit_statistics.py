"""Verify exact event-level arithmetic and sign-flip p-values; no model training."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]/"data"
st=pd.read_csv(D/"step152_paired_statistical_results.csv")
ev=pd.read_csv(D/"step152_event_level_results.csv")
checks=[]
for _,r in st.iterrows():
    a=ev[(ev.experiment==r.experiment)&(ev.subset==r.subset)&(ev.model==r.model_a)]
    b=ev[(ev.experiment==r.experiment)&(ev.subset==r.subset)&(ev.model==r.model_b)]
    m=a.merge(b,on="event",suffixes=("_a","_b"))
    if len(m)!=7: continue
    metric={"first_exact":"FirstExact","set_exact":"OriginSetExact"}[r.metric]
    d=(m[metric+"_a"]-m[metric+"_b"]).to_numpy(); w=m.cases_a.to_numpy()
    assert np.array_equal(w,m.cases_b.to_numpy())
    c=np.average(d,weights=w); e=d.mean()
    p=np.mean(np.abs(np.array(list(product([-1,1],repeat=7)))@d/7)>=abs(e)-1e-12)
    assert np.isclose(c,r.case_weighted_delta,atol=1e-12)
    assert np.isclose(e,r.event_macro_delta,atol=1e-12)
    assert np.isclose(p,r.event_signflip_p_raw,atol=1e-12)
    checks.append(dict(experiment=r.experiment,subset=r.subset,model_a=r.model_a,model_b=r.model_b,metric=r.metric,case_delta_recomputed=c,event_delta_recomputed=e,p_recomputed=p))
pd.DataFrame(checks).to_csv(D/"step152_event_recomputation.csv",index=False)
p=st.event_signflip_p_raw.to_numpy(); order=np.argsort(p); q=np.empty(len(p))
q[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
st["holm_p_all28"]=q; st.to_csv(D/"step152_paired_with_holm.csv",index=False)
print(f"Verified {len(checks)} comparisons; minimum Holm-adjusted p = {q.min():.6f}")
