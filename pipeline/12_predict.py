import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
import pandas as pd, numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance
rng=np.random.default_rng(101)
F=pd.read_parquet(studylib.DERIVED+"/discontinuation/panel.parquet"); F=F[(F.mkey!="")&F.true_exit.notna()|(F.mkey!="")&(F.y_ann4==0)].reset_index(drop=True)
F["year"]=(F.q-1)//4
for c in ["S","I","N"]: F["cat_"+c]=(F.cat==c).astype(float)
for u in ["TAB","CAP","ML","EA","GM"]: F["unit_"+u]=(F.unit==u).astype(float)
F["has_mol"]=(F.mkey!="").astype(float)
TREND=["trend","yoy","last_drop","cv"]
PROD=TREND+["log_rx","age","log_price_rx","log_price_unit","price_trend","rel_price_unit","recalled8"]+[c for c in F if c.startswith(("cat_","unit_"))]
MKT=["log_n_sup","own_share","hhi","log_mol_rx","mol_yoy","mol_exits4","mol_entries4"]
LAB=["lab_n","log_lab_rx","lab_exits4","lab_exits_rate","lab_recalls8"]
ALL=PROD+MKT+LAB
F[ALL]=F[ALL].replace([np.inf,-np.inf],np.nan)
def X(df,cols): return df[cols].fillna(df[cols].median()).values
def lr(): return make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000))
def gb(): return HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.0,random_state=0)
def topk_prec(y,p,frac):
    n=max(1,int(len(y)*frac)); o=np.argsort(-p)[:n]; return y[o].mean()
R={}
print("rows",len(F),"positives",int(F.y_exit4.sum()),"rate",round(F.y_exit4.mean(),4))
print("== Rolling year-ahead (train on origins whose 4-quarter label window ends before the test year) ==")
models={"trend only (LR)":(lr,TREND),"product (LR)":(lr,PROD),"product+market+labeler (LR)":(lr,ALL),"product+market+labeler (GB)":(gb,ALL),"market+labeler only (GB)":(gb,MKT+LAB),"full without price (GB)":(gb,[c for c in ALL if "price" not in c])}
preds={m:[] for m in models}; ys=[]; labs=[]; yrs=[]
for Y in range(2018,2025):
    q_start=Y*4+1; tr=F[F.q<=q_start-5]; te=F[F.year==Y]
    ys.append(te.y_exit4.values); labs.append(te.lab.values); yrs.append(np.full(len(te),Y))
    for m,(mk,cols) in models.items():
        mdl=mk(); med=tr[cols].median()
        mdl.fit(tr[cols].fillna(med).values,tr.y_exit4.values); preds[m].append(mdl.predict_proba(te[cols].fillna(med).values)[:,1])
y=np.concatenate(ys); lab=np.concatenate(labs); yr=np.concatenate(yrs)
TE=pd.concat([F[F.year==Y] for Y in range(2018,2025)])[["p","q","mkey","lab","y_exit4"]].copy(); TE["p_full"]=np.concatenate(preds["product+market+labeler (GB)"]); TE.to_parquet(studylib.DERIVED+"/discontinuation/yearahead_preds.parquet")
print("test rows",len(y),"positives",int(y.sum()),"base rate",round(y.mean(),4))
U=np.unique(lab); G={u:np.where(lab==u)[0] for u in U}
for m in models:
    p=np.concatenate(preds[m]); auc=roc_auc_score(y,p); ap=average_precision_score(y,p)
    bs=[]
    for _ in range(300):
        ix=np.concatenate([G[u] for u in rng.choice(U,len(U))])
        if y[ix].min()<y[ix].max(): bs.append((roc_auc_score(y[ix],p[ix]),average_precision_score(y[ix],p[ix])))
    bs=np.array(bs)
    per=[round(roc_auc_score(y[yr==Y],p[yr==Y]),3) for Y in range(2018,2025)]
    R[m]=dict(AUC=round(auc,3),AUC_ci=np.round(np.percentile(bs[:,0],[2.5,97.5]),3).tolist(),AP=round(ap,3),AP_ci=np.round(np.percentile(bs[:,1],[2.5,97.5]),3).tolist(),
              prec_top1=round(topk_prec(y,p,0.01),3),prec_top5=round(topk_prec(y,p,0.05),3),AUC_by_year=per)
    print(f"{m:32s}",R[m],flush=True)
# paired difference: full GB vs trend-only
pf=np.concatenate(preds["product+market+labeler (GB)"]); pt=np.concatenate(preds["trend only (LR)"])
bs=[]
for _ in range(300):
    ix=np.concatenate([G[u] for u in rng.choice(U,len(U))])
    if y[ix].min()<y[ix].max(): bs.append(roc_auc_score(y[ix],pf[ix])-roc_auc_score(y[ix],pt[ix]))
R["AUC gain full GB minus trend-only"]=(round(roc_auc_score(y,pf)-roc_auc_score(y,pt),3),*np.round(np.percentile(bs,[2.5,97.5]),3).tolist()); print("AUC gain full GB - trend:",R["AUC gain full GB minus trend-only"])
# calibration (full GB)
bins=pd.qcut(pf,10,duplicates="drop"); cal=pd.DataFrame({"p":pf,"y":y,"b":bins}).groupby("b",observed=True).agg(p=("p","mean"),y=("y","mean"))
R["ECE full GB"]=round(float((np.abs(cal.p-cal.y)).mean()),4); print("calibration deciles:\n",cal.round(4).to_string())
# lead time: positives announced in the next quarter vs 2-4 quarters ahead (each vs all negatives)
te_all=pd.concat([F[F.year==Y] for Y in range(2018,2025)]).reset_index(drop=True); te_all["p"]=pf
neg=te_all[te_all.y_exit4==0]
for nm,pos in [("announced next quarter",te_all[(te_all.y_ann1==1)&(te_all.y_exit4==1)]),("announced 2-4 quarters ahead",te_all[(te_all.y_exit4==1)&(te_all.y_ann1==0)])]:
    yy=np.r_[np.ones(len(pos)),np.zeros(len(neg))]; pp=np.r_[pos.p,neg.p]; R["lead "+nm]=round(roc_auc_score(yy,pp),3); print("lead",nm,len(pos),R["lead "+nm])
# labeler-grouped CV (new labelers), full GB
labs_u=F.lab.unique(); rng.shuffle(labs_u); fold={l:i%5 for i,l in enumerate(labs_u)}; F["fold"]=F.lab.map(fold)
pp=np.zeros(len(F))
for k in range(5):
    tr=F[F.fold!=k]; te=F[F.fold==k]; med=tr[ALL].median(); m=gb(); m.fit(tr[ALL].fillna(med).values,tr.y_exit4.values); pp[te.index]=m.predict_proba(te[ALL].fillna(med).values)[:,1]
R["labeler-grouped CV AUC (GB)"]=round(roc_auc_score(F.y_exit4,pp),3); print("labeler-grouped CV AUC:",R["labeler-grouped CV AUC (GB)"])
# SDUD collapse label, year-ahead with full GB
cl=F.dropna(subset=["y_collapse"]); ys2=[]; ps2=[]
for Y in range(2018,2025):
    tr=cl[cl.q<=Y*4+1-5]; te=cl[cl.year==Y]; med=tr[ALL].median(); m=gb(); m.fit(tr[ALL].fillna(med).values,tr.y_collapse.values); ps2.append(m.predict_proba(te[ALL].fillna(med).values)[:,1]); ys2.append(te.y_collapse.values)
y2=np.concatenate(ys2); p2=np.concatenate(ps2); R["collapse label year-ahead AUC (GB)"]=round(roc_auc_score(y2,p2),3); R["collapse base rate"]=round(y2.mean(),4); print("collapse:",R["collapse label year-ahead AUC (GB)"],R["collapse base rate"])
# interpretability: standardized logistic on all data; permutation importance of GB on last test year
m=lr(); med=F[ALL].median(); m.fit(F[ALL].fillna(med).values,F.y_exit4.values)
co=pd.Series(m[-1].coef_[0],index=ALL).sort_values(); R["LR coefficients"]=co.round(3).to_dict(); print("standardized LR coefficients (odds ratio per SD):\n",np.exp(co).round(3).to_string())
studylib.save("predict",R); print("DONE")
