import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Robustness checks (post hoc):
#  A. Recalls with the same long window as exits (baseline t-8..t-5), so that quarters t-4..t-1 are a real pre-period;
#     main estimate, first stage, event study, market-size split.
#  B. CMS suppression: suppressed rows (<11 Rx) are zero in the main analysis. Re-estimate with each suppressed row imputed
#     at 1 and at 10 prescriptions, for exits and recalls, overall and in small markets.
#  C. Formal contrasts with joint event bootstraps: recall full-depth minus leave-one-state-out instrument; small minus large
#     markets (exits, recalls); exits minus recalls within small markets.
#  D. Inference clustered by molecule and by labeler (events that share molecules or labelers are not independent).
#  E. Early warning weighted by product volume (AUC, AP) and calibration by decile.
#  F. How concentrated each loss is across states: share of the national loss in the three states that lose most.
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
rng=np.random.default_rng(studylib.SEED); D=studylib.DERIVED+"/discontinuation"; MED=1562; R={}
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
def long_panel(E,rels):
    """(g, State, rel) totals: rx, own, suppressed rows (all products, shocked products)."""
    mols=set(E.mkey); P=[]
    for y in range(2013,2026):
        d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx","nsupp"])
        d["product_ndc"]=d.product_ndc.astype(str); d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
        d["State"]=d.State.astype(str); d=d.groupby(["State","product_ndc","mkey","tq"],as_index=False)[["rx","nsupp"]].sum()
        d[["rx","nsupp"]]=d[["rx","nsupp"]].astype("float32"); P.append(d); print("year",y,len(d),flush=True)
    P=pd.concat(P,ignore_index=True); out=[]
    for i in range(0,len(E),100):
        ch=E.iloc[i:i+100][["g","mkey","t","prods"]]
        m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.t; m=m[m.rel.isin(rels)].copy()
        own=np.array([p in s.split("|") for p,s in zip(m.product_ndc,m.prods)])
        m["own"]=np.where(own,m.rx,0.0); m["ns"]=m.nsupp; m["nso"]=np.where(own,m.nsupp,0.0)
        out.append(m.groupby(["g","State","rel"],as_index=False)[["rx","own","ns","nso"]].sum())
        if i%500==0: print("chunk",i,flush=True)
    return pd.concat(out,ignore_index=True)
def cells_from(L,T,base,imp=0.0):
    L=L.copy(); L["rx"]=L.rx+imp*L.ns; L["own"]=L.own+imp*L.nso
    d=studylib.wide_cells(L,T,["rx","own"],range(-8,5),base,[1,2],[1,2,3,4]); d=studylib.loo_depth(d)
    d["share"]=d.own0/d.rx0; d["z"]=d.share*d.dep_loo; d["z_full"]=d.share*d.dep
    d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0
    return d.replace([np.inf,-np.inf],np.nan)
def short(r): return {k:r[k] for k in ("unreplaced","ci","F","cells","events") if k in r}
# ---------------- events
E=pd.read_csv(f"{D}/exit_events.csv"); te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]].rename(columns={"A":"t"}); TE=dict(zip(E.g,E.t))
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); EV=dict(zip(em.g,em.event_id))
emL=em[em.t-8>=8053].copy(); TR=dict(zip(emL.g,emL.t))   # long window needs t-8 inside the data (from 2013Q1)
R["recalls_longwindow_event_molecules_available"]=int(len(emL))
BASE=[-8,-7,-6,-5]
# ---------------- A + B: recalls with the long window, and suppression for both
LR=long_panel(emL,list(range(-8,5)))
for imp in [0.0,1.0,10.0]:
    c=cells_from(LR,TR,BASE,imp); c["event_id"]=c.g.map(EV); tag=f"recalls_longwindow_impute{int(imp)}"
    R[tag]=studylib.iv(c,"dmol","down","z",cl="event_id")
    R[tag+"_small"]=studylib.iv(c[c.rx0<MED],"dmol","down","z",cl="event_id"); R[tag+"_large"]=studylib.iv(c[c.rx0>=MED],"dmol","down","z",cl="event_id")
    print(tag,short(R[tag]),"small",short(R[tag+"_small"]),"large",short(R[tag+"_large"]),flush=True)
    if imp==0.0:
        CR=c.copy(); es={}
        for k in range(-4,5):
            c[f"em{k}"]=c[f"rx_{k}"]/c.rx0-1; c[f"eo{k}"]=(c[f"own_{k}"]-c.own0)/c.rx0
            es[k]={"own":studylib.rf(c,f"eo{k}","z",cl="event_id",nb=300),"molecule":studylib.rf(c,f"em{k}","z",cl="event_id",nb=300)}
            for sub,m in [("small",c.rx0<MED)]:
                es[k]["molecule_small"]=studylib.rf(c[m],f"em{k}","z",cl="event_id",nb=300)
        R["recalls_longwindow_event_study"]=es
        print("recall ES (long window):",{k:(v["own"]["est"],v["molecule"]["est"],v["molecule_small"]["est"]) for k,v in es.items()},flush=True)
del LR
LE=long_panel(E,list(range(-8,5)))
for imp in [0.0,1.0,10.0]:
    c=cells_from(LE,TE,BASE,imp); tag=f"exits_impute{int(imp)}"
    R[tag]=studylib.iv(c,"dmol","down","z"); R[tag+"_small"]=studylib.iv(c[c.rx0<MED],"dmol","down","z"); R[tag+"_large"]=studylib.iv(c[c.rx0>=MED],"dmol","down","z")
    print(tag,short(R[tag]),"small",short(R[tag+"_small"]),"large",short(R[tag+"_large"]),flush=True)
del LE
# ---------------- C: contrasts with joint bootstraps
X=pd.read_parquet(f"{D}/exit_cells_final.parquet")
def prepped(d,z,cl):
    d=studylib.prep(d,["dmol","down",z],"rx0"); return d,d.groupby(cl).indices
def est(d,z,ix):
    W=d.rx0.values[ix]; Z=d[z+"_d"].values[ix]; return (W*Z*d.dmol_d.values[ix]).sum()/(W*Z*d.down_d.values[ix]).sum()
def boot_diff(a,b,za,zb,cla,clb,same=False,nb=500):
    A,GA=prepped(a,za,cla); B,GB=(A,GA) if same else prepped(b,zb,clb); kA=list(GA); kB=list(GB); out=[]
    for _ in range(nb):
        if same:
            ix=np.concatenate([GA[k] for k in rng.choice(kA,len(kA))]); out.append(est(A,za,ix)-est(A,zb,ix))
        else:
            out.append(est(A,za,np.concatenate([GA[k] for k in rng.choice(kA,len(kA))]))-est(B,zb,np.concatenate([GB[k] for k in rng.choice(kB,len(kB))])))
    full=est(A,za,np.arange(len(A)))-(est(A,zb,np.arange(len(A))) if same else est(B,zb,np.arange(len(B))))
    return {"est":round(float(full),3),"ci":np.round(np.percentile(out,[2.5,97.5]),3).tolist()}
cr=CR.copy()
both=cr.dropna(subset=["z","z_full"]); both=studylib.prep(both,["dmol","down","z","z_full"],"rx0")
G=both.groupby("event_id").indices; kk=list(G); dd=[]
e1=lambda ix: est(both,"z_full",ix)-est(both,"z",ix)
for _ in range(500): dd.append(e1(np.concatenate([G[k] for k in rng.choice(kk,len(kk))])))
R["recall_fulldepth_minus_loo"]={"est":round(float(e1(np.arange(len(both)))),3),"ci":np.round(np.percentile(dd,[2.5,97.5]),3).tolist()}
C0=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet"); C0["event_id"]=C0.g.str.split("|").str[0]
R["recall_small_minus_large"]=boot_diff(C0[C0.rx0<MED],C0[C0.rx0>=MED],"z","z","event_id","event_id")
R["recall_longwindow_small_minus_large"]=boot_diff(cr[cr.rx0<MED],cr[cr.rx0>=MED],"z","z","event_id","event_id")
R["exit_small_minus_large"]=boot_diff(X[X.rx0<MED],X[X.rx0>=MED],"z","z","g","g")
R["small_markets_recall_minus_exit"]=boot_diff(C0[C0.rx0<MED],X[X.rx0<MED],"z","z","event_id","g")
for k in ["recall_fulldepth_minus_loo","recall_small_minus_large","recall_longwindow_small_minus_large","exit_small_minus_large","small_markets_recall_minus_exit"]: print(k,R[k],flush=True)
# ---------------- D: clustering by molecule and by labeler
X["mol"]=X.g.str.split("@").str[0]; Elab={g:p.split("|")[0][:5] for g,p in zip(E.g,E.prods)}; X["lab"]=X.g.map(Elab)
C0["mol"]=C0.g.map(dict(zip(em.g,em.mkey))); C0["lab"]=C0.g.map({g:p.split("|")[0][:5] for g,p in zip(em.g,em.prods)})
for nm,d in [("exits",X),("recalls",C0)]:
    for cl in ["mol","lab"]:
        R[f"{nm}_cluster_{cl}"]=studylib.iv(d.dropna(subset=[cl]),"dmol","down","z",cl=cl); print(nm,"cluster",cl,short(R[f"{nm}_cluster_{cl}"]),flush=True)
    R[f"{nm}_small_cluster_mol"]=studylib.iv(d[d.rx0<MED].dropna(subset=["mol"]),"dmol","down","z",cl="mol")
print("small, molecule clusters:",short(R["exits_small_cluster_mol"]),short(R["recalls_small_cluster_mol"]),flush=True)
# ---------------- E: early warning weighted by volume, calibration
YA=pd.read_parquet(f"{D}/yearahead_preds.parquet").merge(pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","log_rx"]),on=["p","q"],how="left")
w=np.exp(YA.log_rx.values); y=YA.y_exit4.values; p=YA.p_full.values
R["early_warning_volume_weighted"]={"AUC":round(float(roc_auc_score(y,p,sample_weight=w)),3),"AP":round(float(average_precision_score(y,p,sample_weight=w)),3),
    "AUC_unweighted":round(float(roc_auc_score(y,p)),3),"exiting_volume_share":round(float((w*y).sum()/w.sum()),4)}
YA["dec"]=pd.qcut(YA.p_full,10,labels=False,duplicates="drop")
R["calibration_deciles"]=YA.groupby("dec").agg(pred=("p_full","mean"),obs=("y_exit4","mean")).round(4).to_dict(orient="index")
print("early warning, volume weighted",R["early_warning_volume_weighted"],flush=True)
# ---------------- F: concentration of the loss across states
def top3(d):
    d=d.copy(); d["loss"]=np.clip(d.own0-d.own1,0,None); s=d.groupby("g").loss.apply(lambda v: v.nlargest(3).sum()/v.sum() if v.sum()>0 else np.nan)
    return round(float(s.median()),3)
R["top3_state_share_of_loss"]={"exits":top3(X),"recalls":top3(C0)}; print("top-3 state share of the national loss (median)",R["top3_state_share_of_loss"],flush=True)
studylib.save("robustness_checks",R); print("DONE")
