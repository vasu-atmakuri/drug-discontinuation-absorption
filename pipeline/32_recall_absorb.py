import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Recall absorption with the same estimator as exits (state-sum depth, LOO instrument), on the Paper 1 cohort.
import pandas as pd, numpy as np
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); T=dict(zip(em.g,em.t))
L=pd.read_parquet(studylib.DERIVED+"/cells_long2.parquet")
d=studylib.wide_cells(L,T,["rx","own","ing_rx"],range(-4,5),[-4,-3,-2,-1],[1,2],[1,2,3,4]); d=studylib.loo_depth(d)
d["share"]=d.own0/d.rx0; d["z"]=d.share*d.dep_loo; d["z_full"]=d.share*d.dep
d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0; d["dmol4"]=d.rx4/d.rx0-1; d["down4"]=(d.own4-d.own0)/d.rx0
d["ding"]=d.ing_rx1/d.ing_rx0-1; d["down_ing"]=(d.own1-d.own0)/d.ing_rx0; d["z_ing"]=d.own0/d.ing_rx0*d.dep_loo
d["event_id"]=d.g.str.split("|").str[0]; d=d.replace([np.inf,-np.inf],np.nan)
d.to_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
R={"cells":int(len(d)),"event_molecules":int(d.g.nunique())}
R["main"]=studylib.iv(d,"dmol","down","z",cl="event_id"); print("main",R["main"],flush=True)
R["full_depth_instrument"]=studylib.iv(d,"dmol","down","z_full",cl="event_id")
R["four_quarters"]=studylib.iv(d,"dmol4","down4","z",cl="event_id")
R["state_clusters"]=studylib.iv(d,"dmol","down","z",cl="State")
R["ingredient_all_forms"]=studylib.iv(d,"ding","down_ing","z_ing",wc="ing_rx0",cl="event_id")
d["one"]=1.0; R["unweighted"]=studylib.iv(d,"dmol","down","z",wc="one",cl="event_id")
d["rxE"]=(d["rx_-4"]+d["rx_-3"])/2; d["ownE"]=(d["own_-4"]+d["own_-3"])/2; d["rxL"]=(d["rx_-2"]+d["rx_-1"])/2; d["ownL"]=(d["own_-2"]+d["own_-1"])/2
d["zE"]=np.where(d.rxE>0,d.ownE/d.rxE,np.nan)*d.dep_loo; d["pmol"]=np.where(d.rxE>0,d.rxL/d.rxE-1,np.nan); d["pown"]=np.where(d.rxE>0,(d.ownL-d.ownE)/d.rxE,np.nan)
R["pretrend_late_vs_early_baseline"]={"own":studylib.rf(d,"pown","zE",wc="rxE",cl="event_id"),"molecule":studylib.rf(d,"pmol","zE",wc="rxE",cl="event_id")}
es={}
for k in range(-2,5):
    d[f"em{k}"]=d[f"rx_{k}"]/d.rx0-1; d[f"eo{k}"]=(d[f"own_{k}"]-d.own0)/d.rx0
    es[k]={"own":studylib.rf(d,f"eo{k}","z",cl="event_id",nb=300),"molecule":studylib.rf(d,f"em{k}","z",cl="event_id",nb=300)}
R["event_study_vs_full_baseline"]=es
for k,v in R.items(): print(k,v,flush=True)
studylib.save("recall_absorb",R)
