import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Heterogeneity (reported as correlations; the price gradient fails the long-horizon placebo): price terciles, generics, exact substitutes.
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"
d=pd.read_parquet(f"{D}/exit_cells_final.parquet"); E=pd.read_csv(f"{D}/exit_events.csv")
F=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","rel_price_unit","cat","n_sup"])
pr={}
for g,A,ps in zip(E.g,E.A,E.prods):
    x=F[(F.p.isin(ps.split("|")))&(F.q.between(A-8,A-4))]
    if len(x): pr[g]=(x.rel_price_unit.mean(),x.cat.mode().iloc[0])
d["rel_price"]=d.g.map(lambda g: pr.get(g,(np.nan,"U"))[0]); d["cat"]=d.g.map(lambda g: pr.get(g,(np.nan,"U"))[1])
A=pd.read_csv(f"{D}/attrs.csv",dtype=str).fillna(""); sku=dict(zip(A.p,A.sku)); strg=dict(zip(A.p,A.strength))
RX=np.load(f"{D}/RX.npy"); prods=pd.read_csv(f"{D}/prods.csv").iloc[:,0].tolist(); q0=8053; pi={p:i for i,p in enumerate(prods)}
bysku={}
for p in prods:
    k=sku.get(p,"")
    if k and strg.get(p,""): bysku.setdefault(k,[]).append(pi[p])
nex={}
for g,Aq,ps in zip(E.g,E.A,E.prods):
    ps=ps.split("|"); labs={p[:5] for p in ps}; k=Aq-q0; sk=[sku[p] for p in ps if strg.get(p,"")]
    if not sk: continue
    subs={prods[j][:5] for s in sk for j in bysku.get(s,[]) if prods[j][:5] not in labs and np.nansum(RX[j,max(k-8,0):max(k-4,1)])>0}
    nex[g]=len(subs)
d["n_exact"]=d.g.map(nex)
u=d.drop_duplicates("g"); t1,t2=u.rel_price.quantile([1/3,2/3]); med=u.rel_price.median()
R={}
for nm,m in [("price_low_tercile",d.rel_price<t1),("price_mid_tercile",(d.rel_price>=t1)&(d.rel_price<t2)),("price_high_tercile",d.rel_price>=t2),
             ("generic_below_median_price",(d.cat=="N")&(d.rel_price<med)),("generic_at_or_above_median_price",(d.cat=="N")&(d.rel_price>=med)),
             ("no_exact_substitute",d.n_exact==0),("one_two_exact_substitutes",d.n_exact.between(1,2)),("three_plus_exact_substitutes",d.n_exact>=3),
             ("generic_N",d.cat=="N"),("brand_S_or_I",d.cat.isin(["S","I"]))]:
    R[nm]=studylib.iv(d[m],"dmol","down","z",nb=300); print(nm,R[nm],flush=True)
R["share_no_exact_substitute"]={"all":round(float((u.n_exact==0).mean()),3),"events_with_strength":int(u.n_exact.notna().sum())}
studylib.save("exit_heterogeneity",R)
