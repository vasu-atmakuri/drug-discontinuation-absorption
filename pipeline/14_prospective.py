import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Prospective test: model trained on 2015-2024 origins (same features as 12_predict) scores products active at 2026Q1.
import pandas as pd, numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
rng=np.random.default_rng(studylib.SEED)
src=open(studylib.PIPE+"/12_predict.py").read(); exec(src[:src.index("def X(")])
S=pd.read_parquet(studylib.DERIVED+"/discontinuation/panel_score.parquet"); S=S[S.mkey!=""].copy()
for c in ["S","I","N"]: S["cat_"+c]=(S.cat==c).astype(float)
for u in ["TAB","CAP","ML","EA","GM"]: S["unit_"+u]=(S.unit==u).astype(float)
S[ALL]=S[ALL].replace([np.inf,-np.inf],np.nan); med=F[ALL].median()
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.0,random_state=0)
m.fit(F[ALL].fillna(med).values,F.y_exit4.values); S["prob"]=m.predict_proba(S[ALL].fillna(med).values)[:,1]
r=json.load(open(studylib.INPUTS+"/drug-shortages.json"))["results"]; fda={}
for x in r:
    if x.get("status")!="To Be Discontinued": continue
    a,b=(x.get("package_ndc","").split("-")+["",""])[:2]; p=a.zfill(5)+"-"+b.zfill(4)
    d=pd.to_datetime(x.get("initial_posting_date",""),format="%m/%d/%Y",errors="coerce")
    if pd.notna(d): fda[p]=min(fda.get(p,d),d)
S["y_fda"]=S.p.map(lambda p: int(p in fda and fda[p]>=pd.Timestamp("2026-01-01")))
pq=pd.read_csv(studylib.CACHE+"/rebate_pq.csv",dtype=str); pq["yq"]=pq.yq.astype(int); ann=pq[pq.td.fillna("")!=""].groupby("p").yq.min()
S["y_mdrp"]=S.p.map(lambda p: int(ann.get(p,0) in (8105,8106)))
R={"products_scored":int(len(S))}
for y in ["y_fda","y_mdrp"]:
    yy=S[y].values; pp=S.prob.values; n=max(1,int(0.01*len(S))); top=np.argsort(-pp)[:n]; n5=max(1,int(0.05*len(S))); top5=np.argsort(-pp)[:n5]
    labs=S.lab.values; U=np.unique(labs); G={u:np.where(labs==u)[0] for u in U}; bs=[]
    for _ in range(500):
        ix=np.concatenate([G[u] for u in rng.choice(U,len(U))])
        if yy[ix].min()<yy[ix].max(): bs.append(roc_auc_score(yy[ix],pp[ix]))
    R[y]=dict(positives=int(yy.sum()),base=round(float(yy.mean()),4),AUC=round(roc_auc_score(yy,pp),3),AUC_ci=[round(v,3) for v in np.percentile(bs,[2.5,97.5])],
              AP=round(average_precision_score(yy,pp),4),prec_top1=round(float(yy[top].mean()),3),prec_top5=round(float(yy[top5].mean()),3))
    print(y,R[y],flush=True)
studylib.save("prospective",R); S[["p","lab","prob","y_fda","y_mdrp"]].to_parquet(studylib.RES+"/prospective_scores.parquet")
