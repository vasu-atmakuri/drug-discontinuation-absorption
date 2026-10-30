import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Does predicted exit risk translate into state-level dispensing loss? Expected exit share vs realized molecule change, within molecule-year.
import pandas as pd, numpy as np, io, contextlib
rng=np.random.default_rng(131)
P=pd.read_parquet(studylib.DERIVED+"/discontinuation/yearahead_preds.parquet")
P=P[(P.q%4==1)]            # one origin per year (first quarter)
P=P[P.q<=8093]             # outcome window q+2..q+5 must end by 2025Q4 (8104): q<=8099; keep margin
rep=set(pd.read_csv(studylib.INPUTS+"/rep_codes.csv").iloc[:,0].astype(str).str.zfill(5))
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
st=pd.concat([pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","tq","rx"]) for y in range(2016,2026)])
st=st[~st.product_ndc.str[:5].isin(rep)]; st["mkey"]=st.product_ndc.map(km); st=st.dropna(subset=["mkey"])
st=st[st.mkey.isin(set(P.mkey))]
rows=[]; R={}
for q,g in P.groupby("q"):
    b=st[st.tq.between(q-4,q-1)].groupby(["State","mkey","product_ndc"],observed=True).rx.sum()/4
    mol0=b.groupby(level=[0,1]).sum()
    post=st[st.tq.between(q+2,q+5)].groupby(["State","mkey"],observed=True).rx.sum()/4
    pp=g.set_index("p")
    bb=b.reset_index(); bb=bb[bb.product_ndc.isin(pp.index)]
    bb["P"]=bb.product_ndc.map(pp.p_full); bb["Y"]=bb.product_ndc.map(pp.y_exit4)
    bb["m0"]=bb.set_index(["State","mkey"]).index.map(mol0)
    bb["sh"]=bb.rx/bb.m0
    a=bb.groupby(["State","mkey"]).apply(lambda x: pd.Series({"EL":(x.P*x.sh).sum(),"AE":(x.Y*x.sh).sum()})).reset_index()
    a["m0"]=a.set_index(["State","mkey"]).index.map(mol0); a["m1"]=a.set_index(["State","mkey"]).index.map(post)
    a["m1"]=a.m1.fillna(0); a["q"]=q; rows.append(a); print(q,len(a),flush=True)
A=pd.concat(rows,ignore_index=True); A=A[A.m0>=50].copy()
A["dmol"]=A.m1/A.m0-1; A=A[A.dmol.abs()<5]; A["g"]=A.mkey+"@"+A.q.astype(str)
A=A[A.groupby("g").dmol.transform("size")>=3]
ws=A.groupby("g").m0.transform("sum")
for c in ["dmol","EL","AE"]: A[c+"_d"]=A[c]-(A[c]*A.m0).groupby(A.g).transform("sum")/ws
def slope(df,x):
    W=df.m0.values; X=df[x+"_d"].values; return (W*X*df.dmol_d.values).sum()/(W*X*X).sum()
G=A.groupby("mkey").indices; ks=list(G)
for x in ["AE","EL"]:
    b=slope(A,x); bs=[slope(A.iloc[np.concatenate([G[k] for k in rng.choice(ks,len(ks))])],x) for _ in range(300)]
    R["slope_on_"+{"AE":"actual_exit_share","EL":"predicted_exit_share"}[x]]=dict(est=round(float(b),3),ci=np.round(np.percentile(bs,[2.5,97.5]),3).tolist(),cells=int(len(A)),molecules=len(ks))
    print(f"within molecule-year, slope of state molecule change on {x}: {b:.3f} {np.round(np.percentile(bs,[2.5,97.5]),3)}  (cells {len(A)}, molecules {len(ks)})")
# top decile of predicted exposure vs rest, within molecule-year
A["top"]=(A.EL_d>A.EL_d.quantile(0.9)).astype(float)
ws=A.groupby("g").m0.transform("sum"); A["top_d"]=A.top-(A.top*A.m0).groupby(A.g).transform("sum")/ws
b=slope(A,"top"); bs=[slope(A.iloc[np.concatenate([G[k] for k in rng.choice(ks,len(ks))])],"top") for _ in range(300)]
R["top_decile_predicted_exposure"]=dict(est=round(float(b),4),ci=np.round(np.percentile(bs,[2.5,97.5]),4).tolist())
print(f"top-decile predicted exposure vs rest (within molecule-year): {b:.4f} {np.round(np.percentile(bs,[2.5,97.5]),4)}")
studylib.save("market_index",R)
A.to_parquet(studylib.DERIVED+"/discontinuation/access_cells.parquet")
