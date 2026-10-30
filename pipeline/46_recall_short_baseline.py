import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Recalls on the common-window sample (recalls from 2015Q1, as in step 45) with the short baseline t-4..t-1, which nets out
# the pre-recall drift. Leave-one-state-out and full-depth instruments, and their gap with a joint event bootstrap.
import pandas as pd, numpy as np
rng=np.random.default_rng(studylib.SEED)
c=pd.read_parquet(studylib.DERIVED+"/recall_cells_common_window.parquet")
GROUPS=["own","samelab","inc","ent_state","ent_new"]
d=pd.DataFrame({"g":c.g,"State":c.State,"event_id":c.event_id})
for k in range(-4,5): d[f"rx_{k}"]=sum(c[f"{g}_{k}"] for g in GROUPS); d[f"own_{k}"]=c[f"own_{k}"]
d["rx0"]=d[[f"rx_{k}" for k in [-4,-3,-2,-1]]].mean(axis=1); d["own0"]=d[[f"own_{k}" for k in [-4,-3,-2,-1]]].mean(axis=1)
d["rx1"]=d[["rx_1","rx_2"]].mean(axis=1); d["own1"]=d[["own_1","own_2"]].mean(axis=1)
d=d[d.rx0>=50].copy(); d=studylib.loo_depth(d)
d["z"]=d.own0/d.rx0*d.dep_loo; d["z_full"]=d.own0/d.rx0*d.dep
d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0; d=d.replace([np.inf,-np.inf],np.nan)
R={"sample_event_molecules":int(d.g.nunique())}
R["short_baseline_loo"]=studylib.iv(d,"dmol","down","z",cl="event_id")
R["short_baseline_full_depth"]=studylib.iv(d,"dmol","down","z_full",cl="event_id")
b=studylib.prep(d.dropna(subset=["z","z_full"]),["dmol","down","z","z_full"],"rx0"); G=b.groupby("event_id").indices; ks=list(G)
def est(z,ix): W=b.rx0.values[ix]; Z=b[z+"_d"].values[ix]; return (W*Z*b.dmol_d.values[ix]).sum()/(W*Z*b.down_d.values[ix]).sum()
gap=lambda ix: est("z_full",ix)-est("z",ix)
bs=[gap(np.concatenate([G[k] for k in rng.choice(ks,len(ks))])) for _ in range(500)]
R["short_baseline_gap_full_minus_loo"]={"est":round(float(gap(np.arange(len(b)))),3),"ci":np.round(np.percentile(bs,[2.5,97.5]),3).tolist()}
for k,v in R.items(): print(k,v,flush=True)
studylib.save("recall_short_baseline",R); print("DONE")
