import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Baseline, control and attrition checks (post hoc):
#  (a) state covariates entered one at a time, on one common sample, with and without the post-period control
#  (b) why the -12..-9 baseline gives a lower estimate: the unreplaced share of the loss that occurs between -12..-9 and
#      -8..-5 (inside the early wind-down), and the share of the eventual loss that has already happened by -8..-5
#  (c) attrition flow with units: products and event-molecules at each step
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"; R={}
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E=pd.read_csv(f"{D}/exit_events.csv"); X=pd.read_parquet(f"{D}/exit_cells_final.parquet")
Et=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]]
# ---------- (c) attrition with units
prods=lambda ev: set(p for s in ev.prods for p in s.split("|"))
est=studylib.prep(X,["dmol","down","z"],"rx0"); Eest=E[E.g.isin(set(est.g))]; Ecell=E[E.g.isin(set(X.g))]
R["attrition_with_units"]=[
 {"step":"Terminated products in MDRP","products":18451,"event_molecules":None},
 {"step":"With molecule key and full outcome window","products":int(te.notna().sum()),"event_molecules":None},
 {"step":"Classified as true exits","products":int((te==1).sum()),"event_molecules":None},
 {"step":"Event-molecules with >=100 Rx per quarter at baseline (all terminations)","products":len(prods(E)),"event_molecules":int(len(E))},
 {"step":"Event-molecules in which every terminated product is a true exit","products":len(prods(Et)),"event_molecules":int(len(Et))},
 {"step":"With absorption cells","products":len(prods(Ecell)),"event_molecules":int(len(Ecell))},
 {"step":"In estimation (>=3 states, trimmed)","products":len(prods(Eest)),"event_molecules":int(Eest.g.nunique())}]
for r in R["attrition_with_units"]: print(r,flush=True)
# ---------- state covariates (as in step 47)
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
def partial(d,cols,ctrl,w="rx0"):
    d=d.copy(); ws=d.groupby("g")[w].transform("sum")
    dm=lambda c: d[c]-(d[c]*d[w]).groupby(d.g).transform("sum")/ws
    C=np.column_stack([dm(c) for c in ctrl]); W=d[w].values
    for c in cols:
        y=dm(c).values; beta=np.linalg.lstsq(C*np.sqrt(W)[:,None],y*np.sqrt(W),rcond=None)[0]; d[c]=y-C@beta
    return d
# ---------- (a) controls one at a time on one common sample (cells with all three covariates)
CTRL=["mco0","state_growth_pre","state_change_post"]
Xc=cov(X); Xc=Xc[(Xc.dmol.abs()<5)&(Xc.down.abs()<5)].dropna(subset=["dmol","down","z","rx0"]+CTRL)
R["controls"]={"none_same_sample":studylib.iv(Xc,"dmol","down","z")}
for nm,c in [("managed_care_share",["mco0"]),("prior_state_growth",["state_growth_pre"]),("post_period_state_change",["state_change_post"]),
             ("pre_period_only",["mco0","state_growth_pre"]),("all_three",CTRL)]:
    R["controls"][nm]=studylib.iv(partial(Xc,["dmol","down","z"],c),"dmol","down","z")
# association of the post-period control with the outcome and the exposure (within event, standardized)
b=studylib.prep(Xc,["dmol","down","z","state_change_post"],"rx0"); W=b.rx0.values
sd=lambda v: np.sqrt(np.average(v**2,weights=W)); cor=lambda a,c: float(np.average(b[a+"_d"]*b[c+"_d"],weights=W)/(sd(b[a+"_d"])*sd(b[c+"_d"])))
R["post_control_within_event_correlation"]={k:round(cor(k,"state_change_post"),3) for k in ["dmol","down","z"]}
for k,v in R["controls"].items(): print("controls",k,{x:v[x] for x in ("unreplaced","ci","F","events","cells")},flush=True)
print("post-period control correlations",R["post_control_within_event_correlation"],flush=True)
# ---------- (b) early-window absorption on events with 12 quarters of history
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
d=d[(d.rx0>=50)&(d.rxE>=50)].copy()
# share of the eventual own-product loss (from -12..-9 to quarters 1-2) that has already occurred by -8..-5, pooled over cells
R["share_of_loss_before_main_baseline"]=round(float((d.ownE-d.own0).sum()/(d.ownE-d.own1).sum()),3)
R["own_product_national_change_minus12_to_minus8"]=round(float(d.own0.sum()/d.ownE.sum()-1),3)
# unreplaced share of the early loss: baseline -12..-9, outcome -8..-5, leave-one-state-out depth of that early loss
nE=d.groupby("g").ownE.transform("sum"); n0=d.groupby("g").own0.transform("sum")
e=d.copy(); e["dep_early_loo"]=np.clip(1-(n0-e.own0)/(nE-e.ownE),0,1)
e["z"]=e.ownE/e.rxE*e.dep_early_loo; e["dmol"]=e.rx0/e.rxE-1; e["down"]=(e.own0-e.ownE)/e.rxE; e["rx0"]=e.rxE
R["early_window_unreplaced"]=studylib.iv(e.replace([np.inf,-np.inf],np.nan),"dmol","down","z")
print("share of eventual loss before -8..-5",R["share_of_loss_before_main_baseline"],"| own national change -12 to -8",R["own_product_national_change_minus12_to_minus8"],flush=True)
print("early window unreplaced",{x:R["early_window_unreplaced"][x] for x in ("unreplaced","ci","F","events","cells")},flush=True)
# ---------- (d) the two baselines on identical cells: joint event bootstrap of the difference, and a long pre-trend
rng=np.random.default_rng(studylib.SEED)
d=studylib.loo_depth(d); n0E=d.groupby("g").ownE.transform("sum"); n1=d.groupby("g").own_1.transform("sum"); n2=d.groupby("g").own_2.transform("sum")
d["dep_loo_E"]=np.clip(1-np.minimum(n1-d.own_1,n2-d.own_2)/(n0E-d.ownE),0,1)
c=pd.DataFrame({"g":d.g,"wA":d.rx0,"wB":d.rxE,
   "zA":d.own0/d.rx0*d.dep_loo,"yA":d.rx1/d.rx0-1,"xA":(d.own1-d.own0)/d.rx0,
   "zB":d.ownE/d.rxE*d.dep_loo_E,"yB":d.rx1/d.rxE-1,"xB":(d.own1-d.ownE)/d.rxE,
   "pre":d.rx0/d.rxE-1}).replace([np.inf,-np.inf],np.nan).dropna()
c=c[(c[["yA","xA","yB","xB","pre"]].abs()<5).all(axis=1)]; c=c[c.groupby("g").g.transform("size")>=3]
for v,wc in [("zA","wA"),("yA","wA"),("xA","wA"),("zB","wB"),("yB","wB"),("xB","wB"),("pre","wA")]:
    c[v+"_d"]=c[v]-(c[v]*c[wc]).groupby(c.g).transform("sum")/c.groupby("g")[wc].transform("sum")
G=c.groupby("g").indices; ks=list(G)
def ests(ix):
    a=c.iloc[ix]; bA=(a.wA*a.zA_d*a.yA_d).sum()/(a.wA*a.zA_d*a.xA_d).sum(); bB=(a.wB*a.zB_d*a.yB_d).sum()/(a.wB*a.zB_d*a.xB_d).sum()
    pt=(a.wA*a.zA_d*a.pre_d).sum()/(a.wA*a.zA_d**2).sum()
    return bA,bB,bA-bB,pt
pt0=ests(np.arange(len(c))); bs=np.array([ests(np.concatenate([G[k] for k in rng.choice(ks,len(ks))])) for _ in range(500)])
ci=lambda j: np.round(np.percentile(bs[:,j],[2.5,97.5]),3).tolist()
R["baselines_identical_cells"]={"cells":int(len(c)),"events":int(c.g.nunique()),
   "baseline_minus8_to_minus5":{"est":round(pt0[0],3),"ci":ci(0)},"baseline_minus12_to_minus9":{"est":round(pt0[1],3),"ci":ci(1)},
   "difference":{"est":round(pt0[2],3),"ci":ci(2)},
   "pretrend_molecule_change_minus12_to_minus8_on_main_exposure":{"est":round(pt0[3],3),"ci":ci(3)}}
print("baselines on identical cells",R["baselines_identical_cells"],flush=True)
studylib.save("baseline_and_control_checks",R); print("DONE")
