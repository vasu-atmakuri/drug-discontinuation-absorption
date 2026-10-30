import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Discontinuation events: molecule x announcement quarter; state panel of exiting ("own") and all products, k = -8..+4.
import pandas as pd, numpy as np
DER=studylib.DERIVED; C=studylib.CACHE; LAST=8104
r=pd.read_csv(f"{C}/rebate_pq.csv",dtype=str); r["yq"]=r.yq.astype(int)
t=r[r.td.fillna("")!=""]; ann=t.groupby("p").yq.min()
keys=pd.read_csv(f"{studylib.INPUTS}/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
rep=set(pd.read_csv(f"{studylib.INPUTS}/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
nat=pd.read_csv(f"{studylib.INPUTS}/nat_grid.csv.gz",dtype={"product_ndc":str}).set_index(["product_ndc","tq"]).rx
ev=pd.DataFrame({"p":ann.index,"A":ann.values}); ev=ev[~ev.p.str[:5].isin(rep)]; ev["mkey"]=ev.p.map(km); ev=ev.dropna(subset=["mkey"])
ev=ev[(ev.A>=8061)&(ev.A<=LAST-2)]
ev["base"]=[np.mean([nat.get((p,a-k),0) for k in range(5,9)]) for p,a in zip(ev.p,ev.A)]   # A-8..A-5
ev=ev[ev.base>=100]
E=ev.groupby(["mkey","A"],as_index=False).agg(prods=("p",lambda x:"|".join(sorted(x))),n=("p","size"))
E["g"]=E.mkey+"@"+E.A.astype(str)
# national depth of exiting products: post (A+1,A+2) min vs baseline A-8..A-5
def depth(ps,a):
    B=sum(np.mean([nat.get((p,a-k),0) for k in range(5,9)]) for p in ps); x=min(sum(nat.get((p,a+1),0) for p in ps),sum(nat.get((p,a+2),0) for p in ps))
    return float(np.clip(1-x/B,0,1)) if B>0 else np.nan
E["dsum"]=[depth(s.split("|"),a) for s,a in zip(E.prods,E.A)]
E.to_csv(f"{DER}/discontinuation/exit_events.csv",index=False)
print("exit event-molecules",len(E),"products",int(E.n.sum()),"median national depth",round(E.dsum.median(),3))
mols=set(E.mkey); P=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{DER}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx"])
    d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
    d=d.groupby(["State","product_ndc","mkey","tq"],as_index=False,observed=True).rx.sum()
    for c in ["State","product_ndc","mkey"]: d[c]=d[c].astype("category")
    P.append(d); print(y,flush=True)
P=pd.concat(P,ignore_index=True)
for c in ["State","product_ndc","mkey"]: P[c]=P[c].astype(str).astype("category")
out=[]
for i in range(0,len(E),150):
    ch=E.iloc[i:i+150][["g","mkey","A","prods"]]
    m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.A; m=m[(m.rel>=-8)&(m.rel<=4)]
    own=np.array([p in s.split("|") for p,s in zip(m.product_ndc.astype(str),m.prods)])
    m["own"]=np.where(own,m.rx,0.0)
    out.append(m.groupby(["g","State","rel"],as_index=False,observed=True)[["rx","own"]].sum()); print("chunk",i,flush=True)
pd.concat(out,ignore_index=True).to_parquet(f"{DER}/discontinuation/exit_long.parquet"); print("done")
