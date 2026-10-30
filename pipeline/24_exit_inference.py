import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Permutation inference (shares shuffled across states within event) and true-exit threshold variants.
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"; rng=np.random.default_rng(studylib.SEED)
d=pd.read_parquet(f"{D}/exit_cells_final.parquet")
F=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","rel_price_unit"]); E=pd.read_csv(f"{D}/exit_events.csv")
pr={}
for g,A,ps in zip(E.g,E.A,E.prods):
    x=F[(F.p.isin(ps.split("|")))&(F.q.between(A-8,A-4))]; pr[g]=x.rel_price_unit.mean() if len(x) else np.nan
d["rel_price"]=d.g.map(pr); med=d.drop_duplicates("g").rel_price.median(); d["hi"]=(d.rel_price>=med).astype(float)
x=d.dropna(subset=["dmol","down","share","dep_loo","rel_price"]); x=x[(x.dmol.abs()<5)&(x.down.abs()<5)]; x=x[x.groupby("g").dmol.transform("size")>=3].copy()
ws=x.groupby("g").rx0.transform("sum"); dm=lambda c: (x[c]-(x[c]*x.rx0).groupby(x.g).transform("sum")/ws).values
W=x.rx0.values; Y=dm("dmol"); X=dm("down"); H=x.hi.values; gidx=x.groupby("g").indices; sh=x.share.values.copy(); dep=x.dep_loo.values
def stats(s):
    z=pd.Series(s*dep,index=x.index); zd=(z-(z*x.rx0).groupby(x.g).transform("sum")/ws).values
    return ((W*zd*Y).sum()/(W*zd*zd).sum(),(W*zd*X).sum()/(W*zd*zd).sum(),(W*zd*Y*H).sum()/(W*zd*zd*H).sum()-(W*zd*Y*(1-H)).sum()/(W*zd*zd*(1-H)).sum())
obs=stats(sh); P=[]
for _ in range(500):
    s2=sh.copy()
    for g,ix in gidx.items(): s2[ix]=rng.permutation(sh[ix])
    P.append(stats(s2))
P=np.array(P); R={"permutation_draws":500}
for i,nm in enumerate(["reduced_form_molecule","first_stage_product","rf_difference_high_minus_low_price"]):
    R[nm]={"observed":round(float(obs[i]),3),"p":round(float(np.mean(np.abs(P[:,i])>=abs(obs[i]))),3)}
print(R,flush=True)
# thresholds for "true exit": sibling NDCs replace less than 10% / 50% of baseline (main uses 25%)
RX=np.load(f"{D}/RX.npy"); prods=pd.read_csv(f"{D}/prods.csv").iloc[:,0].tolist(); q0=8053
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
r=pd.read_csv(studylib.CACHE+"/rebate_pq.csv",dtype=str); r["yq"]=r.yq.astype(int); ann=r[r.td.fillna("")!=""].groupby("p").yq.min()
df=pd.DataFrame({"p":prods,"mkey":[km.get(p,"") for p in prods],"lab":[p[:5] for p in prods]}); df["i"]=range(len(df))
grp=df[df.mkey!=""].groupby(["lab","mkey"]).i.apply(list).to_dict(); pi=dict(zip(df.p,df.i)); pick={}
for p,A in ann.items():
    if p not in pi or km.get(p,"")=="": continue
    i=pi[p]; k=A-q0
    if k+4>=RX.shape[1]: continue
    b=np.nanmean(RX[i,max(k-8,0):max(k-4,1)]); sib=[j for j in grp.get((p[:5],km[p]),[]) if j!=i]
    if not b or np.isnan(b): continue
    pick[p]=((np.nansum(RX[sib,k+1:k+5])/4 if sib else 0)-(np.nansum(RX[sib,max(k-8,0):max(k-4,1)])/4 if sib else 0))/b
L=pd.read_parquet(f"{D}/exit_long.parquet"); T=dict(zip(E.g,E.A))
for thr in [0.10,0.50]:
    keep=set(g for g,ps in zip(E.g,E.prods) if all(pick.get(p,9)<thr for p in ps.split("|")))
    c=studylib.wide_cells(L[L.g.isin(keep)],T,["rx","own"],range(-8,5),[-8,-7,-6,-5],[1,2]); c=studylib.loo_depth(c)
    c["share"]=c.own0/c.rx0; c["z"]=c.share*c.dep_loo; c["dmol"]=c.rx1/c.rx0-1; c["down"]=(c.own1-c.own0)/c.rx0; c["rel_price"]=c.g.map(pr)
    R[f"threshold_{thr}"]={"events":len(keep),"main":studylib.iv(c,"dmol","down","z"),"high_price":studylib.iv(c[c.rel_price>=med],"dmol","down","z"),"low_price":studylib.iv(c[c.rel_price<med],"dmol","down","z")}
    print(thr,R[f"threshold_{thr}"],flush=True)
studylib.save("exit_inference",R)
