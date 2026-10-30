import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Exits and recalls on one common design (post hoc):
#   baseline quarters -8..-5, event quarters -4..4, outcome quarters 1-2, leave-one-state-out instrument, event bootstrap.
#   For recalls this replaces the short baseline (t-4..t-1), whose "pre-period" quarters lay inside the baseline.
# Outputs for each kind of loss: unreplaced fraction (all, small, large markets), first stage, timing of each supplier group
# by quarter, share of the loss replaced by each group, and joint-bootstrap differences between exits and recalls.
import pandas as pd, numpy as np
rng=np.random.default_rng(studylib.SEED); D=studylib.DERIVED+"/discontinuation"; MED=1562; R={}
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
GROUPS=["own","samelab","inc","ent_state","ent_new"]; BASE=[-8,-7,-6,-5]; KS=list(range(-4,5)); POST=[1,2]
def panel(E):
    mols=set(E.mkey); P=[]
    prods=sorted(p for p,m in km.items() if m in mols)
    CT={"product_ndc":pd.CategoricalDtype(prods),"lab":pd.CategoricalDtype(sorted({p[:5] for p in prods})),"mkey":pd.CategoricalDtype(sorted(mols))}
    for y in range(2013,2026):
        d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx"])
        d["product_ndc"]=d.product_ndc.astype(str); d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
        d["lab"]=d.product_ndc.str[:5]; d["State"]=d.State.astype(str)
        d=d.groupby(["State","product_ndc","lab","mkey","tq"],as_index=False,observed=True).rx.sum()
        for c,t in CT.items(): d[c]=d[c].astype(t)
        d["rx"]=d.rx.astype("float32"); P.append(d); print("year",y,len(d),flush=True)
    P=pd.concat(P,ignore_index=True); out=[]
    for i in range(0,len(E),40):
        ch=E.iloc[i:i+40][["g","mkey","t","prods"]].copy(); ch["mkey"]=ch.mkey.astype(CT["mkey"])
        m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.t; m=m[m.rel.between(-8,4)].copy()
        own=np.array([p in s.split("|") for p,s in zip(m.product_ndc.astype(str),m.prods)])
        olab=np.array([l in {x[:5] for x in s.split("|")} for l,s in zip(m.lab.astype(str),m.prods)])
        b=m[m.rel.isin(BASE)&(m.rx>0)]
        st_inc=set(zip(b.g,b.State.astype(str),b.lab.astype(str))); nat_inc=set(zip(b.g,b.lab.astype(str)))
        k3=list(zip(m.g,m.State.astype(str),m.lab.astype(str))); k2=list(zip(m.g,m.lab.astype(str)))
        m["cls"]=np.where(own,"own",np.where(olab,"samelab",np.where([k in st_inc for k in k3],"inc",np.where([k in nat_inc for k in k2],"ent_state","ent_new"))))
        m["State"]=m.State.astype(str)
        out.append(m.groupby(["g","State","rel","cls"],as_index=False).rx.sum())
        if i%400==0: print("chunk",i,flush=True)
    L=pd.concat(out,ignore_index=True)
    return L.pivot_table(index=["g","State"],columns=["cls","rel"],values="rx",aggfunc="sum",fill_value=0.0)
def cells(w,T):
    tg=np.array([T[g] for g in w.index.get_level_values(0)])
    def col(c,k): return w[(c,k)].values if (c,k) in w.columns else np.zeros(len(w))
    d=pd.DataFrame(index=w.index).reset_index(); d["t"]=tg
    for c in GROUPS:
        for k in range(-8,5): d[f"{c}_{k}"]=np.where(tg+k<=studylib.LAST,col(c,k),np.nan)
        d[c+"0"]=d[[f"{c}_{k}" for k in BASE]].mean(axis=1); d[c+"1"]=d[[f"{c}_{k}" for k in POST]].mean(axis=1)
    d["rx0"]=sum(d[c+"0"] for c in GROUPS); d["rx1"]=sum(d[c+"1"] for c in GROUPS)
    for k in KS: d[f"rx_{k}"]=sum(d[f"{c}_{k}"] for c in GROUPS)
    d=d[d.rx0>=50].copy(); d=studylib.loo_depth(d)
    d["z"]=d.own0/d.rx0*d.dep_loo; d["z_full"]=d.own0/d.rx0*d.dep
    d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0
    for c in GROUPS: d["d_"+c]=(d[c+"1"]-d[c+"0"])/d.rx0
    return d.replace([np.inf,-np.inf],np.nan)
def analyse(nm,d,cl):
    R[nm+"_cells"]=int(len(d)); R[nm+"_event_molecules"]=int(d.g.nunique())
    R[nm+"_main"]=studylib.iv(d,"dmol","down","z",cl=cl); R[nm+"_full_depth"]=studylib.iv(d,"dmol","down","z_full",cl=cl)
    R[nm+"_small"]=studylib.iv(d[d.rx0<MED],"dmol","down","z",cl=cl); R[nm+"_large"]=studylib.iv(d[d.rx0>=MED],"dmol","down","z",cl=cl)
    for c in ["samelab","inc","ent_state","ent_new"]:
        r=studylib.iv(d,"d_"+c,"d_own","z",cl=cl); R[f"{nm}_replaced_by_{c}"]={"share":round(-r["unreplaced"],3),"ci":[round(-r["ci"][1],3),round(-r["ci"][0],3)]}
    for sub,m in [("small",d.rx0<MED),("large",d.rx0>=MED)]:
        r=studylib.iv(d[m],"d_inc","d_own","z",cl=cl); R[f"{nm}_replaced_by_inc_{sub}"]={"share":round(-r["unreplaced"],3),"ci":[round(-r["ci"][1],3),round(-r["ci"][0],3)]}
    T1={}
    for c in ["own","inc","ent_new","ent_state"]:
        T1[c]={}
        for k in KS:
            d["y"]=(d[f"{c}_{k}"]-d[c+"0"])/d.rx0; T1[c][k]=studylib.rf(d,"y","z",cl=cl,nb=300)
    T1["molecule"]={}
    for k in KS:
        d["y"]=d[f"rx_{k}"]/d.rx0-1; T1["molecule"][k]=studylib.rf(d,"y","z",cl=cl,nb=300)
    R[nm+"_timing"]=T1
    print(nm,{k:R[nm+"_"+k] for k in ["main","small","large"]},flush=True)
    print(nm,"replaced by",{c:R[f"{nm}_replaced_by_{c}"] for c in ["inc","ent_new","ent_state","samelab"]},flush=True)
    print(nm,"timing own/inc/ent_new/molecule",{k:(T1["own"][k]["est"],T1["inc"][k]["est"],T1["ent_new"][k]["est"],T1["molecule"][k]["est"]) for k in KS},flush=True)
    return d
# exits
E=pd.read_csv(f"{D}/exit_events.csv"); te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]].rename(columns={"A":"t"}); TE=dict(zip(E.g,E.t))
DX=analyse("exits",cells(panel(E),TE),"g")
# recalls (event quarter t; long window needs t-8 inside the data)
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); em=em[em.t-8>=8053]; TR=dict(zip(em.g,em.t))
dr=cells(panel(em),TR); dr["event_id"]=dr.g.str.split("|").str[0]
DR=analyse("recalls",dr,"event_id")
DX.drop(columns=["y"],errors="ignore").to_parquet(studylib.DERIVED+"/exit_cells_common_window.parquet")
DR.drop(columns=["y"],errors="ignore").to_parquet(studylib.DERIVED+"/recall_cells_common_window.parquet")
# descriptives of the common-window samples (Table 1)
info=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","cat","n_sup"]).sort_values("q").drop_duplicates("p",keep="last").set_index("p")
def top3(d):
    d=d.copy(); d["loss"]=np.clip(d.own0-d.own1,0,None)
    return float(d.groupby("g").loss.apply(lambda v: v.nlargest(3).sum()/v.sum() if v.sum()>0 else np.nan).median())
def describe(d,ev,catcol,supcol):
    ev=ev[ev.g.isin(set(d.g))].copy(); ev["form"]=ev.mkey.str.split("#").str[-1]; ev["year"]=(ev.t-1)//4
    est=studylib.prep(d,["dmol","down","z"],"rx0")
    return {"event_molecules_with_cells":int(ev.g.nunique()),"event_molecules_in_estimation":int(est.g.nunique()),
            "years":[int(ev.year.min()),int(ev.year.max())],"category_share":ev[catcol].value_counts(normalize=True).round(3).to_dict(),
            "form_share":ev.form.value_counts(normalize=True).round(3).head(6).to_dict(),"national_depth_median":round(float(d.drop_duplicates("g").dep.median()),3),
            "top3_state_share_median":round(top3(d),3),"suppliers_median":float(ev[supcol].median()),
            "baseline_molecule_rx_per_state_median":round(float(d.rx0.median()),1),"states_per_event_median":float(d.groupby("g").State.nunique().median())}
first=E.prods.str.split("|").str[0]; E["cat"]=first.map(info.cat); E["n_sup"]=first.map(info.n_sup)
R["describe_exits"]=describe(DX,E,"cat","n_sup"); R["describe_recalls"]=describe(DR,em,"cat","nat_supp")
print("describe",R["describe_exits"],R["describe_recalls"],flush=True)
# why do recalled products decline before the recall? split by prior recall of the same product (within 8 quarters) and by CGMP reason
ev=studylib.events(); ev["tq"]=ev.tq.astype(int)
prior={}
for p,grp in ev.groupby("product_ndc"):
    ts=sorted(set(grp.tq))
    for t in ts: prior[(p,t)]=any(t-8<=u<t for u in ts)
cg=ev.groupby("event_id").f_cgmp.max().to_dict()
em2=em.set_index("g")
DR["prior_recall"]=[any(prior.get((p,TR[g]),False) for p in em2.loc[g,"prods"].split("|")) for g in DR.g]
DR["cgmp"]=[bool(cg.get(em2.loc[g,"event_id"],0)) for g in DR.g]
pre={}
for nm,m in [("prior_recall",DR.prior_recall),("no_prior_recall",~DR.prior_recall),("cgmp",DR.cgmp),("not_cgmp",~DR.cgmp)]:
    x=DR[m].copy(); pre[nm]={"event_molecules":int(x.g.nunique())}
    for k in [-3,-1]:
        x["y"]=(x[f"own_{k}"]-x.own0)/x.rx0; pre[nm][k]=studylib.rf(x,"y","z",cl="event_id",nb=300)
R["recall_predecline_by_group"]=pre; print("pre-decline by group",{k:(v["event_molecules"],v[-1]["est"],v[-1]["ci"]) for k,v in pre.items()},flush=True)
# joint-bootstrap differences, exits minus recalls
def prepped(d,y,x,cl): d=studylib.prep(d,[y,x,"z"],"rx0"); return d,d.groupby(cl).indices
def est(d,y,x,ix): W=d.rx0.values[ix]; Z=d.z_d.values[ix]; return (W*Z*d[y+"_d"].values[ix]).sum()/(W*Z*d[x+"_d"].values[ix]).sum()
def diff(y,x,sub=None,sign=1):
    a=DX if sub is None else DX[sub(DX)]; b=DR if sub is None else DR[sub(DR)]
    A,GA=prepped(a,y,x,"g"); B,GB=prepped(b,y,x,"event_id"); kA=list(GA); kB=list(GB); out=[]
    for _ in range(500):
        out.append(sign*(est(A,y,x,np.concatenate([GA[k] for k in rng.choice(kA,len(kA))]))-est(B,y,x,np.concatenate([GB[k] for k in rng.choice(kB,len(kB))]))))
    return {"est":round(float(sign*(est(A,y,x,np.arange(len(A)))-est(B,y,x,np.arange(len(B))))),3),"ci":np.round(np.percentile(out,[2.5,97.5]),3).tolist()}
R["exit_minus_recall_unreplaced"]=diff("dmol","down")
R["exit_minus_recall_new_entrant_share"]=diff("d_ent_new","d_own",sign=-1)
R["exit_minus_recall_incumbent_share"]=diff("d_inc","d_own",sign=-1)
R["exit_minus_recall_unreplaced_small"]=diff("dmol","down",sub=lambda d:d.rx0<MED)
for k in [x for x in R if x.startswith("exit_minus")]: print(k,R[k],flush=True)
studylib.save("common_window",R); print("DONE")
