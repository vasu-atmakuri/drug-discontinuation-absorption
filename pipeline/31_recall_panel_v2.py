import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Panel v2: units, ingredient-level (all forms) and pharmacologic-class-level totals, by utilization type.
import pandas as pd, numpy as np
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str})
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
epc=pd.read_csv(studylib.INPUTS+"/ndc_epc.csv",dtype=str).fillna("")
def norm(p):
    a,b=(p.split("-")+[""])[:2]; return a.zfill(5)+"-"+b.zfill(4)
epc["product_ndc"]=epc.product_ndc.map(norm); epc=epc[epc.epc!=""]
epc["mkey"]=epc.product_ndc.map(km); epc=epc.dropna(subset=["mkey"]); epc["ing"]=epc.mkey.str.split("#").str[0]
cls=epc.groupby("ing").epc.agg(lambda s: s.value_counts().index[0])
pd.Series(cls).to_csv(studylib.DERIVED+"/ing_class.csv")
print("ingredients with EPC class:",len(cls),"distinct classes:",cls.nunique())
em["ing"]=em.mkey.str.split("#").str[0]; em["cls"]=em.ing.map(cls)
print("event-molecules with class:",em.cls.notna().mean().round(3))
mols=set(em.mkey); ings=set(em.ing); clss=set(em.cls.dropna())
P=[]; I=[]; C=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","ut","rx","units"])
    d=d[~d.product_ndc.str[:5].isin(rep)]; d["mkey"]=d.product_ndc.map(km); d=d.dropna(subset=["mkey"])
    d["ing"]=d.mkey.str.split("#").str[0]; d["cls"]=d.ing.map(cls)
    p=d[d.mkey.isin(mols)][["State","product_ndc","mkey","tq","ut","rx","units"]].copy()
    for c in ["State","product_ndc","mkey","ut"]: p[c]=p[c].astype("category")
    P.append(p)
    I.append(d[d.ing.isin(ings)].groupby(["State","ing","tq","ut"],as_index=False,observed=True).rx.sum())
    C.append(d[d.cls.isin(clss)].groupby(["State","cls","tq","ut"],as_index=False,observed=True).rx.sum())
    del d; print(y,flush=True)
P=pd.concat(P,ignore_index=True); 
for c in ["State","product_ndc","mkey","ut"]: P[c]=P[c].astype(str).astype("category")
I=pd.concat(I,ignore_index=True).rename(columns={"rx":"ing_rx"}); C=pd.concat(C,ignore_index=True).rename(columns={"rx":"cls_rx"})
out=[]
for i in range(0,len(em),100):
    ch=em.iloc[i:i+100][["g","mkey","ing","cls","t","prods"]]
    m=ch.merge(P,on=["mkey"],suffixes=("","_p")); m["product_ndc"]=m.product_ndc.astype(str); m["rel"]=m.tq-m.t; m=m[(m.rel>=-4)&(m.rel<=4)]
    own=np.array([p in s.split("|") for p,s in zip(m.product_ndc,m.prods)])
    m["own"]=np.where(own,m.rx,0.0); m["own_u"]=np.where(own,m.units,0.0)
    c=m.groupby(["g","State","rel","ut"],as_index=False,observed=True)[["rx","units","own","own_u"]].sum()
    k=ch[["g","ing","cls","t"]]
    a=k.merge(I,on="ing"); a["rel"]=a.tq-a.t; a=a[(a.rel>=-4)&(a.rel<=4)][["g","State","rel","ut","ing_rx"]]
    b=k.dropna(subset=["cls"]).merge(C,on="cls"); b["rel"]=b.tq-b.t; b=b[(b.rel>=-4)&(b.rel<=4)][["g","State","rel","ut","cls_rx"]]
    c=c.merge(a,on=["g","State","rel","ut"],how="left").merge(b,on=["g","State","rel","ut"],how="left")
    out.append(c); print("chunk",i,flush=True)
pd.concat(out,ignore_index=True).to_parquet(studylib.DERIVED+"/cells_long2.parquet"); print("done")
