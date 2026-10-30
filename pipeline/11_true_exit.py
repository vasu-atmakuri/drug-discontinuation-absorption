import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Separate true supplier exits from NDC replacements (labeler keeps selling the same molecule+form under another NDC).
import pandas as pd, numpy as np
DER=studylib.DERIVED; q0=8053
RX=np.load(f"{DER}/discontinuation/RX.npy"); prods=pd.read_csv(f"{DER}/discontinuation/prods.csv").iloc[:,0].tolist()
keys=pd.read_csv(f"{studylib.INPUTS}/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
F=pd.read_parquet(f"{DER}/discontinuation/panel.parquet")
r=pd.read_csv(studylib.CACHE+"/rebate_pq.csv",dtype=str); r["yq"]=r.yq.astype(int)
ann=r[r.td.fillna("")!=""].groupby("p").yq.min()
df=pd.DataFrame({"p":prods,"mkey":[km.get(p,"") for p in prods],"lab":[p[:5] for p in prods]}); df["i"]=range(len(df))
grp=df[df.mkey!=""].groupby(["lab","mkey"]).i.apply(list).to_dict()
out={}
for p,A in ann.items():
    if p not in km: continue
    i=prods.index(p) if False else None
for row in df[df.p.isin(ann.index)&(df.mkey!="")].itertuples():
    A=ann[row.p]; k=A-q0
    base=np.nanmean(RX[row.i,max(k-8,0):max(k-4,1)])
    sib=[j for j in grp.get((row.lab,row.mkey),[]) if j!=row.i]
    if k+4>=RX.shape[1] or not base or np.isnan(base): out[row.p]=np.nan; continue
    sib_post=np.nansum(RX[sib,k+1:k+5])/4 if sib else 0.0
    sib_pre=np.nansum(RX[sib,max(k-8,0):max(k-4,1)])/4 if sib else 0.0
    out[row.p]=float((sib_post-sib_pre)<0.25*base)     # true exit: siblings do not pick up at least a quarter of the product's baseline
te=pd.Series(out,name="true_exit")
print("announced products with molecule key and full window:",te.notna().sum(),"true exits share:",round(te.mean(),3))
F["true_exit"]=F.p.map(te)
F["y_exit4"]=((F.y_ann4==1)&(F.true_exit==1)).astype(int)
F["y_repl4"]=((F.y_ann4==1)&(F.true_exit==0)).astype(int)
print("panel: y_exit4 rate",round(F.y_exit4.mean(),4)," y_repl4 rate",round(F.y_repl4.mean(),4)," unknown",round(((F.y_ann4==1)&F.true_exit.isna()).mean(),4))
F.to_parquet(f"{DER}/discontinuation/panel.parquet"); te.to_csv(f"{DER}/discontinuation/true_exit.csv")
