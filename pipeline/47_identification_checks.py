import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Identification and measurement checks (post hoc):
#  (a) announcement-to-effective lead distribution, including zero and negative leads (true exits and all terminations)
#  (b) early warning restricted to products that are not already declining at the forecast origin
#  (c) attrition flow from terminated products to the estimation sample
#  (d) share exogeneity: balance of the exposure against pre-period state covariates (managed-care share of Medicaid Rx,
#      growth of the state's total Medicaid Rx), and the main estimate with those covariates and the state's total-Rx change
#      over the outcome window partialled out
#  (e) division bias and baseline contamination: an independent denominator (molecule volume at -12..-9) and a baseline
#      moved to -12..-9
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
rng=np.random.default_rng(studylib.SEED); D=studylib.DERIVED+"/discontinuation"; R={}
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
# ---------- (a) lead distribution
pq=pd.read_csv(studylib.CACHE+"/rebate_pq.csv",dtype=str); pq["yq"]=pq.yq.astype(int)
t=pq[pq.td.fillna("")!=""].sort_values("yq").drop_duplicates("p")
td=pd.to_datetime(t.td,errors="coerce"); t=t.assign(eff=(td.dt.year*4+td.dt.quarter).values).dropna(subset=["eff"])
t["lead"]=t.eff-t.yq
def dist(x):
    return {"n":int(len(x)),"median":float(x.median()),"share_negative":round(float((x<0).mean()),3),"share_zero":round(float((x==0).mean()),3),
            "share_1_2":round(float(x.between(1,2).mean()),3),"share_3_4":round(float(x.between(3,4).mean()),3),"share_over_4":round(float((x>4).mean()),3),
            "p10":float(x.quantile(.1)),"p90":float(x.quantile(.9))}
R["lead_all_terminations"]=dist(t.lead); R["lead_true_exits"]=dist(t[t.p.map(te)==1].lead)
print("lead (announcement to effective date, quarters):",R["lead_all_terminations"],R["lead_true_exits"],flush=True)
# ---------- (b) early warning on products not already declining
YA=pd.read_parquet(f"{D}/yearahead_preds.parquet").merge(pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","yoy","last_drop","trend"]),on=["p","q"],how="left")
for nm,m in [("all",np.ones(len(YA),bool)),("not_declining_yoy_above_-10pct",YA.yoy>-0.10),("stable_or_growing_yoy_and_last_quarter",(YA.yoy>-0.10)&(YA.last_drop>-0.10))]:
    x=YA[m]; R["early_warning_"+nm]={"rows":int(len(x)),"base_rate":round(float(x.y_exit4.mean()),4),"AUC":round(float(roc_auc_score(x.y_exit4,x.p_full)),3),
        "AP":round(float(average_precision_score(x.y_exit4,x.p_full)),3)}
    print("early warning",nm,R["early_warning_"+nm],flush=True)
# ---------- (c) attrition
E=pd.read_csv(f"{D}/exit_events.csv"); X=pd.read_parquet(f"{D}/exit_cells_final.parquet")
Et=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]]
est=studylib.prep(X,["dmol","down","z"],"rx0")
R["attrition"]={"terminated_products_in_mdrp":int(len(t)),"eligible_terminations_with_molecule_key_and_window":int(te.notna().sum()),
    "true_exits":int((te==1).sum()),"exit_event_molecules_with_baseline_100rx":int(len(E)),"true_exit_event_molecules":int(len(Et)),
    "with_absorption_cells":int(X.g.nunique()),"in_estimation":int(est.g.nunique())}
print("attrition",R["attrition"],flush=True)
# ---------- state covariates by quarter: total Medicaid Rx and managed-care share
S=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","tq","ut","rx"]); d["State"]=d.State.astype(str)
    S.append(d.groupby(["State","tq","ut"],as_index=False).rx.sum())
S=pd.concat(S).pivot_table(index=["State","tq"],columns="ut",values="rx",aggfunc="sum",fill_value=0.0)
S["tot"]=S.sum(axis=1); S["mco"]=S.get("MCOU",0)/S.tot; S=S[["tot","mco"]]
S.index=pd.MultiIndex.from_arrays([S.index.get_level_values(0).astype(str),S.index.get_level_values(1).astype(int)])
TE=dict(zip(E.g,E.A))
def cov(d):
    tq=np.array([TE[g] for g in d.g]); st=d.State.values
    def m(col,ks): return np.nanmean(np.column_stack([S[col].reindex(list(zip(st,tq+k))).values for k in ks]),axis=1)
    d=d.copy(); d["mco0"]=m("mco",[-8,-7,-6,-5]); t0=m("tot",[-8,-7,-6,-5]); te_=m("tot",[-12,-11,-10,-9]); t1=m("tot",[1,2])
    d["state_growth_pre"]=t0/te_-1; d["state_change_post"]=t1/t0-1
    return d.replace([np.inf,-np.inf],np.nan)
Xc=cov(X); Xc["share"]=Xc.own0/Xc.rx0
# (d) balance: within-event association of the exposure and of the share with each covariate (standardized), event bootstrap
def wslope(d,y,x):
    d=studylib.prep(d.dropna(subset=[y,x]),[y,x],"rx0"); W=d.rx0.values; G=d.groupby("g").indices; ks=list(G)
    f=lambda ix:(W[ix]*d[x+"_d"].values[ix]*d[y+"_d"].values[ix]).sum()/(W[ix]*d[x+"_d"].values[ix]**2).sum()
    sx=np.sqrt(np.average(d[x+"_d"]**2,weights=W)); sy=np.sqrt(np.average(d[y+"_d"]**2,weights=W)); b=f(np.arange(len(d)))*sx/sy
    bs=[f(np.concatenate([G[k] for k in rng.choice(ks,len(ks))]))*sx/sy for _ in range(300)]
    return {"standardized":round(float(b),4),"ci":np.round(np.percentile(bs,[2.5,97.5]),4).tolist()}
R["balance"]={}
for y in ["z","share"]:
    for x in ["mco0","state_growth_pre"]:
        R["balance"][f"{y}_on_{x}"]=wslope(Xc,y,x)
print("balance (SD change in exposure or share per SD of covariate, within event)",R["balance"],flush=True)
# main estimate with state covariates partialled out (within event)
def partial(d,cols,ctrl,w="rx0"):
    d=d.dropna(subset=cols+ctrl).copy(); ws=d.groupby("g")[w].transform("sum")
    dm=lambda c: d[c]-(d[c]*d[w]).groupby(d.g).transform("sum")/ws
    C=np.column_stack([dm(c) for c in ctrl]); W=d[w].values
    for c in cols:
        y=dm(c).values; beta=np.linalg.lstsq(C*np.sqrt(W)[:,None],y*np.sqrt(W),rcond=None)[0]; d[c]=y-C@beta
    return d
Xp=partial(Xc[(Xc.dmol.abs()<5)&(Xc.down.abs()<5)],["dmol","down","z"],["mco0","state_growth_pre","state_change_post"])
R["exit_main_with_state_controls"]=studylib.iv(Xp,"dmol","down","z"); print("exit main with state controls",R["exit_main_with_state_controls"],flush=True)
# ---------- (e) independent denominator and earlier baseline
def long_panel(E,rels):
    mols=set(E.mkey); P=[]
    for y in range(2013,2026):
        d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx"])
        d["product_ndc"]=d.product_ndc.astype(str); d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
        d["State"]=d.State.astype(str); P.append(d.groupby(["State","product_ndc","mkey","tq"],as_index=False).rx.sum())
    P=pd.concat(P,ignore_index=True); out=[]
    for i in range(0,len(E),100):
        ch=E.iloc[i:i+100][["g","mkey","A","prods"]]
        m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.A; m=m[m.rel.isin(rels)].copy()
        own=np.array([p in s.split("|") for p,s in zip(m.product_ndc,m.prods)]); m["own"]=np.where(own,m.rx,0.0)
        out.append(m.groupby(["g","State","rel"],as_index=False)[["rx","own"]].sum())
    return pd.concat(out,ignore_index=True)
E12=Et[Et.A-12>=8053]; L=long_panel(E12,list(range(-12,5))); T12=dict(zip(E12.g,E12.A))
w=L.pivot_table(index=["g","State"],columns="rel",values=["rx","own"],aggfunc="sum",fill_value=0.0)
tg=np.array([T12[g] for g in w.index.get_level_values(0)])
def M(v,ks): return np.column_stack([np.where(tg+k<=studylib.LAST,w[(v,k)].values if (v,k) in w.columns else 0.0,np.nan) for k in ks]).mean(axis=1)
d=pd.DataFrame(index=w.index).reset_index()
d["rx0"]=M("rx",[-8,-7,-6,-5]); d["own0"]=M("own",[-8,-7,-6,-5]); d["rxE"]=M("rx",[-12,-11,-10,-9]); d["ownE"]=M("own",[-12,-11,-10,-9])
d["rx1"]=M("rx",[1,2]); d["own1"]=M("own",[1,2]); d["own_1"]=M("own",[1]); d["own_2"]=M("own",[2])
d=d[(d.rx0>=50)&(d.rxE>=50)].copy(); d=studylib.loo_depth(d)
# same sample, standard definitions (reference)
d["z"]=d.own0/d.rx0*d.dep_loo; d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0
R["exit_reference_same_sample"]=studylib.iv(d.replace([np.inf,-np.inf],np.nan),"dmol","down","z")
# independent denominator: changes and share scaled by molecule volume at -12..-9
d2=d.copy(); d2["dmol"]=(d2.rx1-d2.rx0)/d2.rxE; d2["down"]=(d2.own1-d2.own0)/d2.rxE; d2["z"]=d2.ownE/d2.rxE*d2.dep_loo; d2["rx0"]=d2.rxE
R["exit_independent_denominator"]=studylib.iv(d2.replace([np.inf,-np.inf],np.nan),"dmol","down","z")
# earlier baseline: everything measured from -12..-9
d3=d.copy(); n0=d3.groupby("g").ownE.transform("sum"); n1=d3.groupby("g").own_1.transform("sum"); n2=d3.groupby("g").own_2.transform("sum")
d3["dep_loo"]=np.clip(1-np.minimum(n1-d3.own_1,n2-d3.own_2)/(n0-d3.ownE),0,1)
d3["z"]=d3.ownE/d3.rxE*d3.dep_loo; d3["dmol"]=d3.rx1/d3.rxE-1; d3["down"]=(d3.own1-d3.ownE)/d3.rxE; d3["rx0"]=d3.rxE
R["exit_baseline_minus12_to_minus9"]=studylib.iv(d3.replace([np.inf,-np.inf],np.nan),"dmol","down","z")
for k in ["exit_reference_same_sample","exit_independent_denominator","exit_baseline_minus12_to_minus9"]:
    print(k,{x:R[k][x] for x in ("unreplaced","ci","F","cells","events")},flush=True)
studylib.save("identification_checks",R); print("DONE")
