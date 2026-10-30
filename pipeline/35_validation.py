import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Validation of the claims added late (all post hoc):
# (a) long-horizon placebo and pre-trends for brand vs generic exits and for small vs large exit markets
# (b) brand minus generic difference with a bootstrap CI
# (c) pre-trend and event study for recalls in small markets
# (d) recall absorption at the pharmacologic-class level (substitution to other molecules)
# (e) data facts quoted in the paper (rows, products, median announcement lead)
import pandas as pd, numpy as np, glob
rng=np.random.default_rng(studylib.SEED); D=studylib.DERIVED+"/discontinuation"; R={}
F=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","rel_price_unit","cat"])
def attach_cat(d,E):
    pr={}
    for g,A,ps in zip(E.g,E.A,E.prods):
        x=F[(F.p.isin(ps.split("|")))&(F.q.between(A-8,A-4))]
        if len(x): pr[g]=x.cat.mode().iloc[0]
    return pr
# ---- real exit cells with category
d=pd.read_parquet(f"{D}/exit_cells_final.parquet"); E=pd.read_csv(f"{D}/exit_events.csv")
cat=attach_cat(d,E); d["cat"]=d.g.map(cat); MED=1562
groups={"generic":lambda x:x.cat=="N","brand":lambda x:x.cat.isin(["S","I"]),"small_market":lambda x:x.rx0<MED,"large_market":lambda x:x.rx0>=MED}
# pre-trends (event study k=-4..-1, molecule) by group
for nm,f in groups.items():
    x=d[f(d)].copy(); out={}
    for k in [-4,-3,-2,-1,1,2]:
        x[f"em{k}"]=x[f"rx_{k}"]/x.rx0-1; out[k]=studylib.rf(x,f"em{k}","z",nb=300)
    R["exit_event_study_"+nm]=out; print(nm,{k:(v["est"],v["ci"]) for k,v in out.items()},flush=True)
# ---- placebo cells (event moved 8 quarters earlier), exposure = placebo share x REAL depth
Ep=pd.read_csv(f"{D}/exit_events_placebo.csv"); Tp=dict(zip(Ep.g,Ep.A)); Lp=pd.read_parquet(f"{D}/exit_long_placebo.parquet")
p=studylib.wide_cells(Lp,Tp,["rx","own"],range(-8,5),[-8,-7,-6,-5],[1,2]); p=studylib.loo_depth(p)
p["share"]=p.own0/p.rx0; p["dmol"]=p.rx1/p.rx0-1
real=d[["g","dep","cat"]].drop_duplicates("g"); real["m"]=real.g.str.split("@").str[0]; real["A"]=real.g.str.split("@").str[1].astype(int)
rd={(m,a-8):(v,c) for m,a,v,c in zip(real.m,real.A,real.dep,real.cat)}
key=[(g.split("@")[0],int(g.split("@")[1])) for g in p.g]
p["dep_real"]=[rd.get(k,(np.nan,None))[0] for k in key]; p["cat"]=[rd.get(k,(np.nan,None))[1] for k in key]; p["zr"]=p.share*p.dep_real
p=p.replace([np.inf,-np.inf],np.nan)
R["placebo_all"]=studylib.rf(p,"dmol","zr")
for nm,f in groups.items():
    R["placebo_"+nm]=studylib.rf(p[f(p)],"dmol","zr"); print("placebo",nm,R["placebo_"+nm],flush=True)
# ---- (b) brand minus generic
def prepped(x): x=studylib.prep(x,["dmol","down","z"],"rx0"); return x,x.groupby("g").indices
def est(x,ix): W=x.rx0.values[ix]; Z=x.z_d.values[ix]; return (W*Z*x.dmol_d.values[ix]).sum()/(W*Z*x.down_d.values[ix]).sum()
B,GB=prepped(d[d.cat.isin(["S","I"])]); G,GG=prepped(d[d.cat=="N"]); kB=list(GB); kG=list(GG); diffs=[]
for _ in range(500):
    diffs.append(est(B,np.concatenate([GB[k] for k in rng.choice(kB,len(kB))]))-est(G,np.concatenate([GG[k] for k in rng.choice(kG,len(kG))])))
R["brand_minus_generic"]={"est":round(float(est(B,np.arange(len(B)))-est(G,np.arange(len(G)))),3),"ci":np.round(np.percentile(diffs,[2.5,97.5]),3).tolist()}
print("brand minus generic",R["brand_minus_generic"],flush=True)
# ---- (c) recalls in small markets: pre-trend and event study
C=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
for nm,m in [("recall_small",C.rx0<MED),("recall_large",C.rx0>=MED)]:
    x=C[m].copy(); out={}
    for k in [-2,-1,0,1,2]:
        x[f"em{k}"]=x[f"rx_{k}"]/x.rx0-1; out[k]=studylib.rf(x,f"em{k}","z",cl="event_id",nb=300)
    x["rxE"]=(x["rx_-4"]+x["rx_-3"])/2; x["ownE"]=(x["own_-4"]+x["own_-3"])/2; x["rxL"]=(x["rx_-2"]+x["rx_-1"])/2
    x["zE"]=np.where(x.rxE>0,x.ownE/x.rxE,np.nan)*x.dep_loo; x["pmol"]=np.where(x.rxE>0,x.rxL/x.rxE-1,np.nan)
    R[nm+"_event_study"]=out; R[nm+"_pretrend_late_vs_early"]=studylib.rf(x,"pmol","zE",wc="rxE",cl="event_id")
    print(nm,{k:(v["est"],v["ci"]) for k,v in out.items()},"pretrend",R[nm+"_pretrend_late_vs_early"],flush=True)
# ---- (d) recalls: does the loss show up in the pharmacologic class?
L=pd.read_parquet(studylib.DERIVED+"/cells_long2.parquet",columns=["g","State","rel","cls_rx","rx"])
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); T=dict(zip(em.g,em.t))
w=L[L.rel.isin([-4,-3,-2,-1,1,2])].groupby(["g","State","rel"],observed=True).cls_rx.sum().unstack("rel")
w=w.reindex(columns=[-4,-3,-2,-1,1,2]); tg=np.array([T[g] for g in w.index.get_level_values(0)])
for k in w.columns: w[k]=np.where((tg+k<=studylib.LAST)&w[k].isna(),0.0,w[k])
cls=pd.DataFrame({"cls0":w[[-4,-3,-2,-1]].mean(axis=1),"cls1":w[[1,2]].mean(axis=1)}).reset_index()
c=C.merge(cls,on=["g","State"],how="inner"); c=c[c.cls0>0].copy()
c["dcls"]=(c.cls1-c.cls0)/c.cls0; c["down_c"]=(c.own1-c.own0)/c.cls0; c["z_c"]=c.own0/c.cls0*c.dep_loo
R["recall_class_level"]=studylib.iv(c,"dcls","down_c","z_c",wc="cls0",cl="event_id")
R["recall_class_level_small"]=studylib.iv(c[c.rx0<MED],"dcls","down_c","z_c",wc="cls0",cl="event_id")
print("recall class level",R["recall_class_level"],"small",R["recall_class_level_small"],flush=True)
# ---- (e) data facts
n=0; prods=set()
for f in sorted(glob.glob(studylib.DERIVED+"/sdud_state_parquet/st*.parquet")):
    x=pd.read_parquet(f,columns=["product_ndc"]); n+=len(x); prods|=set(x.product_ndc.unique())
pq=pd.read_csv(studylib.CACHE+"/rebate_pq.csv",dtype=str); pq["yq"]=pq.yq.astype(int); t=pq[pq.td.fillna("")!=""].sort_values("yq").drop_duplicates("p")
td=pd.to_datetime(t.td,errors="coerce"); eff=td.dt.year*4+td.dt.quarter
lead=(eff-t.yq).dropna()
R["data_facts"]={"state_rows":int(n),"state_products":len(prods),"terminated_products":int(len(t)),
                 "median_lead_quarters_announcement_to_effective":float(lead.median()),"share_lead_0_to_4":round(float(lead.between(0,4).mean()),3)}
print("data facts",R["data_facts"],flush=True)
studylib.save("validation",R); print("DONE")
