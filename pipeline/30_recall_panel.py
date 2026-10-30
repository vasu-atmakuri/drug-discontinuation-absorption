import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Event-molecule x state x relative quarter x utilization type panel, with recalled ("own") and other products.
import pandas as pd, numpy as np
e=studylib.events(); e["tq"]=e.tq.astype(int)
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
e["mkey"]=e.product_ndc.map(km); e=e.dropna(subset=["mkey"])
em=e.groupby(["event_id","mkey"],as_index=False).agg(t=("tq","min"),prods=("product_ndc",lambda x:"|".join(sorted(set(x)))),
    nat_supp=("n_suppliers","first"),cat=("drug_cat","first"),dist=("distribution","first"))
em["g"]=em.event_id+"|"+em.mkey
em.drop(columns=["dist"]).to_csv(studylib.DERIVED+"/em.csv",index=False)
mols=set(em.mkey)
parts=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","ut","rx","amt"])
    d=d[~d.product_ndc.str[:5].isin(rep)]
    d["mkey"]=d.product_ndc.map(km); d=d[d.mkey.isin(mols)]
    parts.append(d)
P=pd.concat(parts,ignore_index=True); print("product-state rows in cohort molecules",len(P),flush=True)
out=[]
for i in range(0,len(em),100):
    ch=em.iloc[i:i+100][["g","mkey","t","prods"]]
    m=ch.merge(P,on="mkey"); m["rel"]=m.tq-m.t; m=m[(m.rel>=-4)&(m.rel<=4)]
    own=np.array([p in s.split("|") for p,s in zip(m.product_ndc,m.prods)])
    reclab=np.array([p[:5] in {x[:5] for x in s.split("|")} for p,s in zip(m.product_ndc,m.prods)])
    m["own"]=np.where(own,m.rx,0.0); m["own_amt"]=np.where(own,m.amt,0.0)
    m["lab"]=np.where(reclab,"REC",m.product_ndc.str[:5])
    c=m.groupby(["g","State","rel","ut"],as_index=False,observed=True)[["rx","amt","own","own_amt"]].sum()
    b=m[(m.rel<0)&(m.lab!="REC")&(m.rx>0)].groupby(["g","State"]).lab.nunique().rename("n_oth_sup").reset_index()
    out.append((c,b)); print(i,len(c),flush=True)
pd.concat([x[0] for x in out]).to_parquet(studylib.DERIVED+"/cells_long.parquet")
pd.concat([x[1] for x in out]).to_parquet(studylib.DERIVED+"/cells_supp.parquet")
print("done")
