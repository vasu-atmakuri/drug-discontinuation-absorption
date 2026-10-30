import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Absorption of true discontinuations: within-event, cross-state, leave-one-state-out (LOO) instrument.
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"
E=pd.read_csv(f"{D}/exit_events.csv"); te=pd.read_csv(f"{D}/true_exit.csv",index_col=0).iloc[:,0]
E["true"]=[all(te.get(p,0)==1 for p in s.split("|")) for s in E.prods]
T=dict(zip(E.g,E.A)); keep=set(E.g[E.true])
L=pd.read_parquet(f"{D}/exit_long.parquet"); L=L[L.g.isin(keep)]
d=studylib.wide_cells(L,T,["rx","own"],range(-8,5),[-8,-7,-6,-5],[1,2],[1,2,3,4])
d=studylib.loo_depth(d)
d["share"]=d.own0/d.rx0; d["z"]=d.share*d.dep_loo; d["z_full"]=d.share*d.dep
d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0; d["dmol4"]=d.rx4/d.rx0-1; d["down4"]=(d.own4-d.own0)/d.rx0
d=d.replace([np.inf,-np.inf],np.nan); d.to_parquet(f"{D}/exit_cells_final.parquet")
R={"events_true_exit":int(len(keep)),"cells":int(len(d)),"event_molecules":int(d.g.nunique()),"median_national_depth":round(float(d.drop_duplicates("g").dep.median()),3)}
R["main"]=studylib.iv(d,"dmol","down","z"); print("main",R["main"],flush=True)
R["four_quarters"]=studylib.iv(d,"dmol4","down4","z")
R["state_clusters"]=studylib.iv(d,"dmol","down","z",cl="State")
R["full_depth_instrument"]=studylib.iv(d,"dmol","down","z_full")
d["one"]=1.0; R["unweighted"]=studylib.iv(d,"dmol","down","z",wc="one")
R["markets_below_1562"]=studylib.iv(d[d.rx0<1562],"dmol","down","z"); R["markets_at_or_above_1562"]=studylib.iv(d[d.rx0>=1562],"dmol","down","z")
es={}
for k in range(-4,5):
    d[f"em{k}"]=d[f"rx_{k}"]/d.rx0-1; d[f"eo{k}"]=(d[f"own_{k}"]-d.own0)/d.rx0
    es[k]={"own":studylib.rf(d,f"eo{k}","z",nb=300),"molecule":studylib.rf(d,f"em{k}","z",nb=300)}
R["event_study"]=es
for k,v in R.items():
    if k!="event_study": print(k,v,flush=True)
studylib.save("exit_absorb",R)
