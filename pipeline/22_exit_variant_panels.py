import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Variants of the exit panel: MODE=ing (adds ingredient totals), placebo (event moved 8 quarters earlier), eff (effective termination quarter).
import pandas as pd, numpy as np, sys
MODE=sys.argv[1]; DER=studylib.DERIVED; C=studylib.CACHE; LAST=8104
r=pd.read_csv(f"{C}/rebate_pq.csv",dtype=str); r["yq"]=r.yq.astype(int)
t=r[r.td.fillna("")!=""].copy(); t["tdq"]=pd.to_datetime(t.td,errors="coerce"); t=t.dropna(subset=["tdq"]); t["eff"]=t.tdq.dt.year*4+t.tdq.dt.quarter
ann=t.groupby("p").agg(A=("yq","min"),eff=("eff","min"))
keys=pd.read_csv(f"{studylib.INPUTS}/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
rep=set(pd.read_csv(f"{studylib.INPUTS}/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
te=pd.read_csv(f"{DER}/discontinuation/true_exit.csv",index_col=0).iloc[:,0]
nat=pd.read_csv(f"{studylib.INPUTS}/nat_grid.csv.gz",dtype={"product_ndc":str}).set_index(["product_ndc","tq"]).rx
ev=ann.reset_index().rename(columns={"index":"p"}); ev=ev[~ev.p.str[:5].isin(rep)]; ev["mkey"]=ev.p.map(km); ev=ev.dropna(subset=["mkey"])
ev=ev[ev.p.map(lambda p: te.get(p,np.nan)==1)]
if MODE=="eff": ev["A"]=ev["eff"]
if MODE=="placebo": ev["A"]=ev.A-8
ev=ev[(ev.A>=8061)&(ev.A<=LAST-2)]
ev["base"]=[np.mean([nat.get((p,a-k),0) for k in range(5,9)]) for p,a in zip(ev.p,ev.A)]
ev=ev[ev.base>=100]
E=ev.groupby(["mkey","A"],as_index=False).agg(prods=("p",lambda x:"|".join(sorted(x))))
E["g"]=E.mkey+"@"+E.A.astype(str); E["ing"]=E.mkey.str.split("#").str[0]
E.to_csv(f"{DER}/discontinuation/exit_events_{MODE}.csv",index=False); print(MODE,"events",len(E),flush=True)
mols=set(E.mkey); ings=set(E.ing); P=[]; I=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{DER}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx"])
    d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d.dropna(subset=["mkey"]); d["ing"]=d.mkey.str.split("#").str[0]
    if MODE=="ing": I.append(d[d.ing.isin(ings)].groupby(["State","ing","tq"],as_index=False,observed=True).rx.sum())
    p=d[d.mkey.isin(mols)].groupby(["State","product_ndc","mkey","tq"],as_index=False,observed=True).rx.sum()
    for c in ["State","product_ndc","mkey"]: p[c]=p[c].astype("category")
    P.append(p); del d
P=pd.concat(P,ignore_index=True)
for c in ["State","product_ndc","mkey"]: P[c]=P[c].astype(str).astype("category")
if MODE=="ing": I=pd.concat(I,ignore_index=True).rename(columns={"rx":"ing_rx"})
out=[]
for i in range(0,len(E),150):
    ch=E.iloc[i:i+150][["g","mkey","ing","A","prods"]]
    m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.A; m=m[(m.rel>=-8)&(m.rel<=4)]
    own=np.array([p in s.split("|") for p,s in zip(m.product_ndc.astype(str),m.prods)]); m["own"]=np.where(own,m.rx,0.0)
    c=m.groupby(["g","State","rel"],as_index=False,observed=True)[["rx","own"]].sum()
    if MODE=="ing":
        a=ch[["g","ing","A"]].merge(I,on="ing"); a["rel"]=a.tq-a.A; a=a[(a.rel>=-8)&(a.rel<=4)][["g","State","rel","ing_rx"]]
        c=c.merge(a,on=["g","State","rel"],how="left")
    out.append(c)
pd.concat(out,ignore_index=True).to_parquet(f"{DER}/discontinuation/exit_long_{MODE}.parquet"); print("done",MODE)
