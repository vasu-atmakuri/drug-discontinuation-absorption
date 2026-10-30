import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# How is lost dispensing replaced? Same cells, instrument and estimator as steps 21 and 32 (post hoc).
#  Components of the molecule change, each as a share of baseline molecule Rx (quarters 1-2 vs baseline):
#    own (shocked products), samelab (other NDCs of the shocked labeler), inc (labelers already selling the molecule in the state at baseline),
#    ent_state (labelers new to the state but selling the molecule elsewhere at baseline), ent_new (labelers new to the molecule nationally).
#  2SLS slope of each component on the own change: minus the slope is the share of the loss that component replaces.
#  Prices: change in log Medicaid amount per Rx for the molecule and for incumbents only (reduced form per unit of exposure), with pre-trend.
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"; rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
all_states=sorted(pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st2025.parquet",columns=["State"]).State.astype(str).unique())
def panel(E,base,post,rels):
    mols=set(E.mkey); P=[]
    prods=sorted(p for p,m in km.items() if m in mols); CT={"product_ndc":pd.CategoricalDtype(prods),"lab":pd.CategoricalDtype(sorted({p[:5] for p in prods})),
        "mkey":pd.CategoricalDtype(sorted(mols))}
    for y in range(2013,2026):
        d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx","amt"])
        d["product_ndc"]=d.product_ndc.astype(str); d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
        d["lab"]=d.product_ndc.str[:5]; d["State"]=d.State.astype(str)
        d=d.groupby(["State","product_ndc","lab","mkey","tq"],as_index=False,observed=True)[["rx","amt"]].sum()
        for c,t in CT.items(): d[c]=d[c].astype(t)
        d["State"]=d.State.astype(pd.CategoricalDtype(sorted(all_states))); d[["rx","amt"]]=d[["rx","amt"]].astype("float32")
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
        cls=np.where(own,"own",np.where(olab,"samelab",np.where([k in st_inc for k in k3],"inc",np.where([k in nat_inc for k in k2],"ent_state","ent_new"))))
        m["cls"]=cls; m["State"]=m.State.astype(str)
        out.append(m.groupby(["g","State","rel","cls"],as_index=False)[["rx","amt"]].sum())
        if i%400==0: print("chunk",i,flush=True)
    L=pd.concat(out,ignore_index=True)
    w=L.pivot_table(index=["g","State"],columns=["cls","rel"],values=["rx","amt"],aggfunc="sum",fill_value=0.0)
    return w
def comp(w,cells,base,post,T):
    tg=np.array([T[g] for g in w.index.get_level_values(0)])
    def M(v,c,ks):
        cols=[(v,c,k) for k in ks]; X=np.column_stack([w[x].values if x in w.columns else np.zeros(len(w)) for x in cols])
        return X.mean(axis=1)
    d=pd.DataFrame(index=w.index).reset_index()
    for c in ["own","samelab","inc","ent_state","ent_new"]:
        d[c+"0"]=M("rx",c,base); d[c+"1"]=M("rx",c,post)
    for v in ["rx","amt"]:
        d[v+"_mol0"]=sum(M(v,c,base) for c in ["own","samelab","inc","ent_state","ent_new"]); d[v+"_mol1"]=sum(M(v,c,post) for c in ["own","samelab","inc","ent_state","ent_new"])
        d[v+"_inc0"]=M(v,"inc",base); d[v+"_inc1"]=M(v,"inc",post)
        for k in [-2,-1]: d[f"{v}_inc_{k}"]=M(v,"inc",[k])
    d["post_ok"]=tg+max(post)<=studylib.LAST
    d=d.merge(cells[["g","State","z","rx0"]],on=["g","State"],how="inner"); d=d[d.post_ok]
    for c in ["own","samelab","inc","ent_state","ent_new"]: d["d_"+c]=(d[c+"1"]-d[c+"0"])/d.rx0
    lp=lambda a,r: np.log(np.where((a>0)&(r>0),a/np.maximum(r,1e-9),np.nan))
    d["dlp_mol"]=lp(d.amt_mol1,d.rx_mol1)-lp(d.amt_mol0,d.rx_mol0)
    d["dlp_inc"]=lp(d.amt_inc1,d.rx_inc1)-lp(d.amt_inc0,d.rx_inc0)
    for k in [-2,-1]: d[f"dlp_inc_pre{k}"]=lp(d[f"amt_inc_{k}"],d[f"rx_inc_{k}"])-lp(d.amt_inc0,d.rx_inc0)
    return d.replace([np.inf,-np.inf],np.nan)
def report(d,nm,cl):
    R={}
    for c in ["samelab","inc","ent_state","ent_new"]:
        R["replaced_by_"+c]=studylib.iv(d,"d_"+c,"d_own","z",cl=cl); R["replaced_by_"+c]["share_replaced"]=round(-R["replaced_by_"+c]["unreplaced"],3); R["replaced_by_"+c]["share_ci"]=[round(-R["replaced_by_"+c]["ci"][1],3),round(-R["replaced_by_"+c]["ci"][0],3)]
        print(nm,c,"share of loss replaced",R["replaced_by_"+c]["share_replaced"],R["replaced_by_"+c]["share_ci"],flush=True)
    for v in ["dlp_mol","dlp_inc","dlp_inc_pre-2","dlp_inc_pre-1"]:
        x=d.dropna(subset=[v]); x=x[x[v].abs()<2]
        R["price_"+v]=studylib.rf(x,v,"z",cl=cl); print(nm,v,R["price_"+v],flush=True)
    MED=1562
    for sub,m in [("small",d.rx0<MED),("large",d.rx0>=MED)]:
        R["replaced_by_inc_"+sub]=studylib.iv(d[m],"d_inc","d_own","z",cl=cl); x=d[m].dropna(subset=["dlp_inc"]); x=x[x.dlp_inc.abs()<2]
        R["price_dlp_inc_"+sub]=studylib.rf(x,"dlp_inc","z",cl=cl)
    return R
OUT={}
# exits
E=pd.read_csv(f"{D}/exit_events.csv"); te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E=E[[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]].rename(columns={"A":"t"}); T=dict(zip(E.g,E.t))
cells=pd.read_parquet(f"{D}/exit_cells_final.parquet")
base=[-8,-7,-6,-5]; post=[1,2]
w=panel(E,base,post,base+[-2,-1]+post); d=comp(w,cells,base,post,T)
OUT["exits"]=report(d,"exits","g"); OUT["exits"]["cells"]=int(len(d))
# recalls
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); T=dict(zip(em.g,em.t))
cells=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
base=[-4,-3,-2,-1]; post=[1,2]
w=panel(em,base,post,base+post); d=comp(w,cells,base,post,T); d["event_id"]=d.g.str.split("|").str[0]
OUT["recalls"]=report(d,"recalls","event_id"); OUT["recalls"]["cells"]=int(len(d))
studylib.save("mechanism",OUT); print("DONE")
