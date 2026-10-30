import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Exit vs recall difference in the unreplaced fraction, and a test of state-specific absorption (both designs).
import pandas as pd, numpy as np
rng=np.random.default_rng(studylib.SEED)
E=pd.read_parquet(studylib.DERIVED+"/discontinuation/exit_cells_final.parquet")
C=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
def prepped(d,cl):
    d=studylib.prep(d,["dmol","down","z"],"rx0"); return d,d.groupby(cl).indices
def est(d,ix):
    W=d.rx0.values[ix]; Z=d.z_d.values[ix]; return (W*Z*d.dmol_d.values[ix]).sum()/(W*Z*d.down_d.values[ix]).sum()
E,GE=prepped(E,"g"); C,GC=prepped(C,"event_id")
kE=list(GE); kC=list(GC)
bE=est(E,np.arange(len(E))); bC=est(C,np.arange(len(C)))
diffs=[]
for _ in range(500):
    iE=np.concatenate([GE[k] for k in rng.choice(kE,len(kE))]); iC=np.concatenate([GC[k] for k in rng.choice(kC,len(kC))])
    diffs.append(est(E,iE)-est(C,iC))
R={"exit_minus_recall":dict(est=round(float(bE-bC),3),ci=np.round(np.percentile(diffs,[2.5,97.5]),3).tolist(),exit=round(float(bE),3),recall=round(float(bC),3))}
print(R,flush=True)
# State heterogeneity: per-state reduced-form slope of molecule change on exposure (within event);
# compare the information-weighted variance of state slopes with within-event shuffles of state labels.
def state_slopes(d):
    W=d.rx0.values; Z=d.z_d.values; Y=d.dmol_d.values
    num=pd.Series(W*Z*Y).groupby(d.State.values).sum(); den=pd.Series(W*Z*Z).groupby(d.State.values).sum()
    return num/den,den
def wvar(b,w):
    m=np.average(b,weights=w); return float(np.average((b-m)**2,weights=w))
for nm,d in [("exits",E),("recalls",C)]:
    d=d.reset_index(drop=True); b,w=state_slopes(d); obs=wvar(b,w); pv=[]
    for _ in range(200):
        p=d.copy(); p["State"]=p.groupby("g").State.transform(lambda s: rng.permutation(s.values))
        bp,wp=state_slopes(p); pv.append(wvar(bp,wp))
    R["state_heterogeneity_"+nm]=dict(states=int(len(b)),observed_variance=round(obs,5),perm_mean=round(float(np.mean(pv)),5),p=round(float(np.mean(np.array(pv)>=obs)),3))
    print(nm,R["state_heterogeneity_"+nm],flush=True)
studylib.save("compare",R); print("DONE")
