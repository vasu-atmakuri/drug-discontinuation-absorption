import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Discontinuation early-warning panel: product x forecast origin.
import pandas as pd, numpy as np
C=studylib.CACHE; DER=studylib.DERIVED
r=pd.read_csv(f"{C}/rebate_pq.csv",dtype=str); r["yq"]=r.yq.astype(int)
s=pd.read_csv(f"{C}/rebate_static.csv",dtype=str)
keys=pd.read_csv(f"{studylib.INPUTS}/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
rep=set(pd.read_csv(f"{studylib.INPUTS}/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
# termination announcement = first MDRP quarter whose record carries a termination date; effective quarter from the date
t=r[r.td.fillna("")!=""].copy(); t["tdq"]=pd.to_datetime(t.td,errors="coerce"); t=t.dropna(subset=["tdq"])
t["eff"]=t.tdq.dt.year*4+t.tdq.dt.quarter
ann=t.groupby("p").agg(ann=("yq","min"),eff=("eff","min"))
cat=r.sort_values("yq").groupby("p").cat.last(); unit=s.drop_duplicates("p").set_index("p").unit; lname=s.drop_duplicates("p").set_index("p").labeler_name
# national Rx, amount, units by product-quarter (sum of state rows)
parts=[]
for y in range(2013,2026):
    d=pd.read_parquet(f"{DER}/sdud_state_parquet/st{y}.parquet",columns=["product_ndc","tq","rx","amt","units"])
    parts.append(d.groupby(["product_ndc","tq"],as_index=False)[["rx","amt","units"]].sum())
N=pd.concat(parts); N=N[~N.product_ndc.str[:5].isin(rep)]
nat=pd.read_csv(f"{studylib.INPUTS}/nat_grid.csv.gz",dtype={"product_ndc":str}); nat=nat[~nat.product_ndc.str[:5].isin(rep)]
q0,q1=8053,8104; Q=np.arange(q0,q1+1)
prods=sorted(set(nat.product_ndc)); ix={p:i for i,p in enumerate(prods)}
def mat(df,col):
    A=np.full((len(prods),len(Q)),np.nan); ii=df.product_ndc.map(ix); ok=ii.notna()&df.tq.between(q0,q1)
    A[ii[ok].astype(int).values,(df.tq[ok]-q0).astype(int).values]=df[col][ok].values; return A
RX=mat(nat,"rx"); AMT=mat(N,"amt"); UN=mat(N,"units")
first=np.array([np.argmax(~np.isnan(RX[i])) if (~np.isnan(RX[i])).any() else 10**6 for i in range(len(prods))])
cols=np.arange(len(Q))[None,:]
RX=np.where(np.isnan(RX)&(cols>=first[:,None]),0.0,RX)
np.save(f"{DER}/discontinuation/RX.npy",RX); pd.Series(prods).to_csv(f"{DER}/discontinuation/prods.csv",index=False)
mk=np.array([km.get(p,"") for p in prods]); lab=np.array([p[:5] for p in prods])
annq=np.array([ann.ann.get(p,10**6) for p in prods]); effq=np.array([ann.eff.get(p,10**6) for p in prods])
rec=pd.read_csv(studylib.EVENTS,usecols=["product_ndc","tq","labeler_code"],dtype=str); rec["tq"]=rec.tq.astype(int)
rows=[]
for q in range(8061,8101):          # origins 2015Q1..2024Q4 (labels need q+4 <= 2025Q4 for the SDUD label; MDRP runs to 2026Q2)
    k=q-q0
    base=np.nanmean(RX[:,k-4:k],axis=1)
    act=(base>=100)&(annq>=q)&(first<=k-8)          # active, not yet announced, >=2 years history
    i=np.where(act)[0]
    b=base[i]; x=RX[i,k-4:k]; x8=RX[i,k-8:k-4]
    f=pd.DataFrame({"p":np.array(prods)[i],"q":q,"lab":lab[i],"mkey":mk[i]})
    f["log_rx"]=np.log(b); f["trend"]=np.log((x[:,2:].mean(1)+1)/(x[:,:2].mean(1)+1)); f["yoy"]=np.log((b+1)/(np.nanmean(x8,1)+1))
    f["cv"]=x.std(1)/b; f["last_drop"]=np.log((x[:,3]+1)/(b+1)); f["age"]=k-first[i]
    a=AMT[i,k-4:k]; u=UN[i,k-4:k]
    f["log_price_rx"]=np.log(np.nansum(a,1)/np.maximum(np.nansum(x,1),1)+0.01); f["log_price_unit"]=np.log(np.nansum(a,1)/np.maximum(np.nansum(u,1),1)+1e-4)
    f["price_trend"]=np.log((np.nansum(a[:,2:],1)/np.maximum(np.nansum(x[:,2:],1),1)+0.01)/(np.nansum(a[:,:2],1)/np.maximum(np.nansum(x[:,:2],1),1)+0.01))
    # labels
    f["y_ann4"]=((annq[i]>q)&(annq[i]<=q+4)).astype(int)
    f["y_ann1"]=((annq[i]>q)&(annq[i]<=q+1)).astype(int)
    fut=np.nanmean(RX[i,k+2:k+4],axis=1) if k+4<=len(Q) else np.full(len(i),np.nan)
    f["y_collapse"]=(fut<0.1*b).astype(float); f.loc[np.isnan(fut),"y_collapse"]=np.nan
    rows.append(f)
F=pd.concat(rows,ignore_index=True)
F["cat"]=F.p.map(cat).fillna("U"); F["unit"]=F.p.map(unit).fillna("U")
# market features: molecule x quarter aggregates over q-4..q-1 (all non-repackager products with molecule key)
A=pd.DataFrame(RX,index=prods,columns=Q).assign(mkey=mk,lab=lab)
ml=[]
for q in range(8061,8101):
    k=q-q0; v=A.iloc[:,k-4:k].mean(1)
    df=pd.DataFrame({"mkey":mk,"lab":lab,"v":v.values,"ann":annq,"first":first})
    df=df[(df.mkey!="")]
    lv=df.groupby(["mkey","lab"]).v.sum().reset_index(); lv=lv[lv.v>0]
    tot=lv.groupby("mkey").v.sum(); n=lv.groupby("mkey").size(); hhi=lv.assign(s=lv.v/lv.mkey.map(tot)).groupby("mkey").s.apply(lambda s:((s*100)**2).sum())
    ex=df[(df.ann>=q-4)&(df.ann<q)].groupby("mkey").size(); en=df[(df["first"]>=k-4)&(df["first"]<k)].groupby("mkey").size()
    vprev=A.iloc[:,k-8:k-4].mean(1); tprev=pd.Series(vprev.values,index=mk).groupby(level=0).sum()
    m=pd.DataFrame({"mol_rx":tot,"n_sup":n,"hhi":hhi}); m["mol_exits4"]=ex.reindex(m.index).fillna(0); m["mol_entries4"]=en.reindex(m.index).fillna(0)
    m["mol_yoy"]=np.log((m.mol_rx+1)/(tprev.reindex(m.index).fillna(0)+1)); m["q"]=q; ml.append(m.reset_index().rename(columns={"index":"mkey"}))
Mk=pd.concat(ml); F=F.merge(Mk,on=["mkey","q"],how="left")
F["own_share"]=np.exp(F.log_rx)/F.mol_rx
# molecule price benchmark: volume-weighted price per unit in molecule
F["rel_price_unit"]=F.log_price_unit-F.groupby(["mkey","q"]).log_price_unit.transform("median")
# labeler features
ll=[]
for q in range(8061,8101):
    k=q-q0; v=np.nanmean(RX[:,k-4:k],axis=1); df=pd.DataFrame({"lab":lab,"v":v,"ann":annq})
    g=df[df.v>0].groupby("lab").agg(lab_n=("v","size"),lab_rx=("v","sum"))
    g["lab_exits4"]=df[(df.ann>=q-4)&(df.ann<q)].groupby("lab").size().reindex(g.index).fillna(0)
    g["lab_exits_rate"]=g.lab_exits4/g.lab_n
    rc=rec[(rec.tq>=q-8)&(rec.tq<q)]
    g["lab_recalls8"]=rc.groupby("labeler_code").size().reindex(g.index).fillna(0)
    g["q"]=q; ll.append(g.reset_index())
F=F.merge(pd.concat(ll),on=["lab","q"],how="left")
rp=rec.groupby("product_ndc").tq.apply(list).to_dict()
F["recalled8"]=[int(any(q-8<=x<q for x in rp.get(p,[]))) for p,q in zip(F.p,F.q)]
F["log_mol_rx"]=np.log(F.mol_rx+1); F["log_lab_rx"]=np.log(F.lab_rx+1); F["log_n_sup"]=np.log(F.n_sup.fillna(1))
F.to_parquet(f"{DER}/discontinuation/panel.parquet")
print("rows",len(F),"products",F.p.nunique(),"origins",F.q.nunique(),"label rate y_ann4",round(F.y_ann4.mean(),4),"y_collapse",round(F.y_collapse.mean(),4))
print("events (announcements within panel):",F[F.y_ann4==1].p.nunique())
