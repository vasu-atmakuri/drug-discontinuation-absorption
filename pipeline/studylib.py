"""Shared paths and estimators for the drug discontinuation and recall absorption study."""
import os, json, numpy as np, pandas as pd
PIPE=os.path.dirname(os.path.abspath(__file__))
STUDY=os.path.abspath(os.path.join(PIPE,".."))
INPUTS=os.path.join(STUDY,"data","inputs")              # small public inputs: molecule keys, repackagers, national grid, openFDA files
CACHE=os.path.join(INPUTS,"mdrp")                         # MDRP product records: rebate_pq.csv, rebate_static.csv
EVENTS=os.path.join(INPUTS,"fda_recall_events.csv")      # FDA recall cohort (from the recall study)
RAW_SDUD=os.path.join(STUDY,"data","raw","sdud_state")    # reduced SDUD state files st2013.csv.gz ... st2025.csv.gz
RAW_PARTD=os.path.join(STUDY,"data","raw","medicare_partd")
DERIVED=os.path.join(STUDY,"data","derived")              # everything the pipeline writes
RES=os.path.join(STUDY,"results")
LAST=8104          # 2025Q4 as year*4+quarter
SEED=20261027
def save(name,obj):
    os.makedirs(RES,exist_ok=True)
    json.dump(obj,open(os.path.join(RES,name+".json"),"w"),indent=1,default=lambda x: float(x) if isinstance(x,(np.floating,np.integer)) else str(x))

def prep(df,cols,wc):
    """Drop missing, trim |change|>=5, keep event groups with >=3 states, demean within event (weights wc)."""
    df=df.dropna(subset=cols+[wc]).copy(); df=df[df[wc]>0]
    for c in cols[:2]: df=df[df[c].abs()<5]
    df=df[df.groupby("g")[cols[0]].transform("size")>=3]
    ws=df.groupby("g")[wc].transform("sum")
    for c in cols: df[c+"_d"]=df[c]-(df[c]*df[wc]).groupby(df.g).transform("sum")/ws
    return df

def iv(df,y,x,z,wc="rx0",cl="g",nb=500,seed=SEED):
    """Within-event 2SLS: beta = cov(z,y)/cov(z,x) = unreplaced fraction; event (or state) cluster bootstrap."""
    rng=np.random.default_rng(seed)
    df=prep(df,[y,x,z],wc); W=df[wc].values; Z=df[z+"_d"].values; Y=df[y+"_d"].values; X=df[x+"_d"].values
    est=lambda ix:((W[ix]*Z[ix]*Y[ix]).sum()/(W[ix]*Z[ix]*X[ix]).sum(),(W[ix]*Z[ix]*X[ix]).sum()/(W[ix]*Z[ix]**2).sum(),(W[ix]*Z[ix]*Y[ix]).sum()/(W[ix]*Z[ix]**2).sum())
    b,fs,rf=est(np.arange(len(df))); G=df.groupby(cl).indices; ks=list(G)
    bs=np.array([est(np.concatenate([G[k] for k in rng.choice(ks,len(ks))])) for _ in range(nb)])
    return dict(unreplaced=round(float(b),3),ci=[round(float(v),3) for v in np.percentile(bs[:,0],[2.5,97.5])],
                first_stage=round(float(fs),3),F=round(float((fs/bs[:,1].std())**2),1),
                reduced_form=round(float(rf),3),rf_ci=[round(float(v),3) for v in np.percentile(bs[:,2],[2.5,97.5])],
                cells=int(len(df)),events=int(df.g.nunique()),clusters=int(len(ks)))

def rf(df,y,z,wc="rx0",cl="g",nb=500,seed=SEED):
    rng=np.random.default_rng(seed)
    df=prep(df,[y,z],wc); W=df[wc].values; Z=df[z+"_d"].values; Y=df[y+"_d"].values
    est=lambda ix:(W[ix]*Z[ix]*Y[ix]).sum()/(W[ix]*Z[ix]**2).sum()
    b=est(np.arange(len(df))); G=df.groupby(cl).indices; ks=list(G)
    bs=[est(np.concatenate([G[k] for k in rng.choice(ks,len(ks))])) for _ in range(nb)]
    return dict(est=round(float(b),3),ci=[round(float(v),3) for v in np.percentile(bs,[2.5,97.5])],cells=int(len(df)),events=int(len(ks)))

def wide_cells(L,T,cols,rels,base,post,post4=None,min_base=50):
    """Long (g,State,rel) panel to one row per event x state. Missing quarters inside the data = 0; after LAST = missing."""
    w=L.groupby(["g","State","rel"],observed=True)[cols].sum().unstack("rel")
    w=w.reindex(columns=pd.MultiIndex.from_product([cols,list(rels)]))
    tg=np.array([T[g] for g in w.index.get_level_values(0)])
    for c in cols:
        for k in rels:
            v=w[(c,k)].values; w[(c,k)]=np.where((tg+k<=LAST)&np.isnan(v),0.0,v)
    M=lambda c,ks: np.nanmean(np.column_stack([w[(c,k)].values for k in ks]),axis=1)
    d=pd.DataFrame(index=w.index).reset_index()
    for c in cols:
        d[c+"0"]=M(c,base); d[c+"1"]=M(c,post)
        if post4: d[c+"4"]=np.where(tg+max(post4)<=LAST,M(c,post4),np.nan)
        for k in rels: d[f"{c}_{k}"]=w[(c,k)].values
    d["t"]=[T[g] for g in d.g]
    return d[d.rx0>=min_base].copy()

def loo_depth(d):
    """National (sum over states) and leave-one-state-out depth of the shocked products: 1 - min(post q1,q2)/baseline."""
    n0=d.groupby("g").own0.transform("sum"); n1=d.groupby("g").own_1.transform("sum"); n2=d.groupby("g").own_2.transform("sum")
    d["dep"]=np.clip(1-np.minimum(n1,n2)/n0,0,1)
    d["dep_loo"]=np.clip(1-np.minimum(n1-d.own_1,n2-d.own_2)/(n0-d.own0),0,1)
    return d

def events():
    """Paper 1 recall cohort: products with >=100 Rx per quarter before the recall, labeler still active."""
    e=pd.read_csv(EVENTS,dtype={"product_ndc":str,"event_id":str,"labeler_code":str,"drug_cat":str},low_memory=False)
    return e[(e.pre_mean>=100)&(e.firm_exit==0)].reset_index(drop=True)
