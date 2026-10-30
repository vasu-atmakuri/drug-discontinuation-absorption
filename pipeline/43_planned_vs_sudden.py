import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Planned (exit) versus sudden (recall) supply loss, same cells, instrument and estimators as steps 21, 32 and 36:
#  (1) timing of replacement: reduced-form effect of exposure on each supplier group's dispensing at each quarter k
#  (2) the main unreplaced estimates in units dispensed instead of prescriptions (units are comparable within a molecule,
#      because the molecule key includes the unit form)
#  (3) descriptive statistics of the exit and recall events
#  (4) practical reach of the early warning: share of the exiting volume flagged by the top k% of scores (year-ahead test)
import pandas as pd, numpy as np, json
D=studylib.DERIVED+"/discontinuation"; rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
all_states=sorted(pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st2025.parquet",columns=["State"]).State.astype(str).unique())
GROUPS=["own","samelab","inc","ent_state","ent_new"]; R={}
def panel(E,base,rels):
    mols=set(E.mkey); P=[]
    prods=sorted(p for p,m in km.items() if m in mols)
    CT={"product_ndc":pd.CategoricalDtype(prods),"lab":pd.CategoricalDtype(sorted({p[:5] for p in prods})),"mkey":pd.CategoricalDtype(sorted(mols))}
    for y in range(2013,2026):
        d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx","units"])
        d["product_ndc"]=d.product_ndc.astype(str); d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
        d["lab"]=d.product_ndc.str[:5]; d["State"]=d.State.astype(str)
        d=d.groupby(["State","product_ndc","lab","mkey","tq"],as_index=False,observed=True)[["rx","units"]].sum()
        for c,t in CT.items(): d[c]=d[c].astype(t)
        d["State"]=d.State.astype(pd.CategoricalDtype(all_states)); d[["rx","units"]]=d[["rx","units"]].astype("float32")
        P.append(d); print("year",y,len(d),flush=True)
    P=pd.concat(P,ignore_index=True); out=[]
    for i in range(0,len(E),40):
        ch=E.iloc[i:i+40][["g","mkey","t","prods"]].copy(); ch["mkey"]=ch.mkey.astype(CT["mkey"])
        m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.t; m=m[m.rel.isin(rels)].copy()
        own=np.array([p in s.split("|") for p,s in zip(m.product_ndc.astype(str),m.prods)])
        olab=np.array([l in {x[:5] for x in s.split("|")} for l,s in zip(m.lab.astype(str),m.prods)])
        b=m[m.rel.isin(base)&(m.rx>0)]
        st_inc=set(zip(b.g,b.State.astype(str),b.lab.astype(str))); nat_inc=set(zip(b.g,b.lab.astype(str)))
        k3=list(zip(m.g,m.State.astype(str),m.lab.astype(str))); k2=list(zip(m.g,m.lab.astype(str)))
        m["cls"]=np.where(own,"own",np.where(olab,"samelab",np.where([k in st_inc for k in k3],"inc",np.where([k in nat_inc for k in k2],"ent_state","ent_new"))))
        m["State"]=m.State.astype(str)
        out.append(m.groupby(["g","State","rel","cls"],as_index=False)[["rx","units"]].sum())
        if i%400==0: print("chunk",i,flush=True)
    L=pd.concat(out,ignore_index=True)
    return L.pivot_table(index=["g","State"],columns=["cls","rel"],values=["rx","units"],aggfunc="sum",fill_value=0.0)
def col(w,v,c,ks):
    return np.column_stack([w[(v,c,k)].values if (v,c,k) in w.columns else np.zeros(len(w)) for k in ks]).mean(axis=1)
def analyse(nm,E,T,cells,base,post,ks,cl):
    w=panel(E,base,sorted(set(base)|set(ks)|set(post)))
    tg=np.array([T[g] for g in w.index.get_level_values(0)])
    d=pd.DataFrame(index=w.index).reset_index(); d["t"]=tg
    for v in ["rx","units"]:
        d[v+"_mol0"]=sum(col(w,v,c,base) for c in GROUPS); d[v+"_own0"]=col(w,v,"own",base)
        for k in ks:
            ok=tg+k<=studylib.LAST
            for c in GROUPS: d[f"{v}_{c}_{k}"]=np.where(ok,col(w,v,c,[k]),np.nan)
        okp=tg+max(post)<=studylib.LAST
        d[v+"_mol1"]=np.where(okp,sum(col(w,v,c,post) for c in GROUPS),np.nan); d[v+"_own1"]=np.where(okp,col(w,v,"own",post),np.nan)
    d=d.merge(cells[["g","State","z","rx0","dep_loo"]],on=["g","State"],how="inner")
    if cl=="event_id": d["event_id"]=d.g.str.split("|").str[0]
    d=d.replace([np.inf,-np.inf],np.nan)
    # (1) timing: reduced form of each group's change (share of baseline molecule Rx) at each k
    T1={c:{} for c in ["own","inc","ent_new","ent_state"]}
    base_lvl={c:pd.Series(col(w,"rx",c,base),index=w.index) for c in ["own","inc","ent_new","ent_state"]}
    idx=pd.MultiIndex.from_arrays([d.g,d.State])
    for c in ["own","inc","ent_new","ent_state"]:
        b0=base_lvl[c].reindex(idx).values
        for k in ks:
            d["y"]=(d[f"rx_{c}_{k}"]-b0)/d.rx0
            T1[c][k]=studylib.rf(d,"y","z",cl=cl,nb=300)
        print(nm,"timing",c,{k:T1[c][k]["est"] for k in ks},flush=True)
    R[nm+"_timing"]=T1
    # (2) units: unreplaced fraction in units, instrument = units share x the same leave-one-state-out depth
    d["dmol_u"]=d.units_mol1/d.units_mol0-1; d["down_u"]=(d.units_own1-d.units_own0)/d.units_mol0
    d["z_u"]=d.units_own0/d.units_mol0*d.dep_loo; d["u0"]=d.units_mol0
    x=d[(d.units_mol0>0)].copy()
    R[nm+"_units_main"]=studylib.iv(x,"dmol_u","down_u","z_u",wc="u0",cl=cl)
    R[nm+"_units_small"]=studylib.iv(x[x.rx0<1562],"dmol_u","down_u","z_u",wc="u0",cl=cl)
    R[nm+"_units_large"]=studylib.iv(x[x.rx0>=1562],"dmol_u","down_u","z_u",wc="u0",cl=cl)
    for k in ["main","small","large"]: print(nm,"units",k,R[nm+"_units_"+k],flush=True)
# exits
E=pd.read_csv(f"{D}/exit_events.csv"); te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]].rename(columns={"A":"t"}); T=dict(zip(E.g,E.t))
X=pd.read_parquet(f"{D}/exit_cells_final.parquet")
analyse("exits",E,T,X,[-8,-7,-6,-5],[1,2],list(range(-4,5)),"g")
# recalls
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); Tr=dict(zip(em.g,em.t))
C=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
analyse("recalls",em,Tr,C,[-4,-3,-2,-1],[1,2],list(range(-2,5)),"event_id")
# (3) descriptives
F=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","cat","n_sup","unit"])
def desc_exit():
    ev=E.copy(); ev["year"]=(ev.t-1)//4; ev["form"]=ev.mkey.str.split("#").str[-1]
    first=ev.prods.str.split("|").str[0]; info=F.sort_values("q").drop_duplicates("p",keep="last").set_index("p")
    ev["cat"]=first.map(info.cat); ev["n_sup"]=first.map(info.n_sup)
    used=set(X.g); ev=ev[ev.g.isin(used)]
    base=X.groupby("g").rx0.sum()
    return {"events":int(len(ev)),"by_year":ev.year.value_counts().sort_index().astype(int).to_dict(),
            "category_share":ev.cat.value_counts(normalize=True).round(3).to_dict(),"form_share":ev.form.value_counts(normalize=True).round(3).head(6).to_dict(),
            "national_depth_median":round(float(ev.dsum.median()),3),"suppliers_median":float(ev.n_sup.median()),
            "baseline_molecule_rx_per_state_median":round(float(X.rx0.median()),1),"states_per_event_median":float(X.groupby("g").State.nunique().median())}
def desc_recall():
    ev=em[em.g.isin(set(C.g))].copy(); ev["year"]=(ev.t-1)//4; ev["form"]=ev.mkey.str.split("#").str[-1]
    dep=C.drop_duplicates("g").set_index("g").dep
    return {"event_molecules":int(len(ev)),"recall_events":int(ev.event_id.nunique()),"by_year":ev.year.value_counts().sort_index().astype(int).to_dict(),
            "category_share":ev.cat.value_counts(normalize=True).round(3).to_dict(),"form_share":ev.form.value_counts(normalize=True).round(3).head(6).to_dict(),
            "national_depth_median":round(float(dep.reindex(ev.g).median()),3),"suppliers_median":float(ev.nat_supp.median()),
            "baseline_molecule_rx_per_state_median":round(float(C.rx0.median()),1),"states_per_event_median":float(C.groupby("g").State.nunique().median())}
R["describe_exits"]=desc_exit(); R["describe_recalls"]=desc_recall(); print(R["describe_exits"],R["describe_recalls"],flush=True)
# (4) reach of the early warning: share of exiting volume flagged
YA=pd.read_parquet(f"{D}/yearahead_preds.parquet"); vol=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","log_rx"])
YA=YA.merge(vol,on=["p","q"],how="left"); YA["rx"]=np.exp(YA.log_rx)
out={}
for k in [1,5,10,20]:
    flag=YA.groupby("q").p_full.transform(lambda s: s>=s.quantile(1-k/100))
    pos=YA.y_exit4==1
    out[k]={"share_of_exiting_products":round(float(flag[pos].mean()),3),"share_of_exiting_volume":round(float(YA.rx[pos&flag].sum()/YA.rx[pos].sum()),3),
            "share_of_all_products_flagged":round(float(flag.mean()),3)}
R["early_warning_reach"]=out; print("reach",out,flush=True)
studylib.save("planned_vs_sudden",R); print("DONE")
