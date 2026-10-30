import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Is the FDA "To Be Discontinued" prospective result stable? Five boosting seeds, logistic regression, single features.
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
src=open(studylib.PIPE+"/12_predict.py").read(); exec(src[:src.index("def X(")])
S=pd.read_parquet(studylib.RES+"/prospective_scores.parquet")[["p","y_fda","y_mdrp"]]
Z=pd.read_parquet(studylib.DERIVED+"/discontinuation/panel_score.parquet"); Z=Z[Z.mkey!=""].copy()
for c in ["S","I","N"]: Z["cat_"+c]=(Z.cat==c).astype(float)
for u in ["TAB","CAP","ML","EA","GM"]: Z["unit_"+u]=(Z.unit==u).astype(float)
Z[ALL]=Z[ALL].replace([np.inf,-np.inf],np.nan); Z=Z.merge(S,on="p"); med=F[ALL].median()
Xf=F[ALL].fillna(med).values; Xs=Z[ALL].fillna(med).values; yf=Z.y_fda.values; ym=Z.y_mdrp.values
R={"fda_positives":int(yf.sum()),"fda_labelers":int(Z.lab[yf==1].nunique()),"gb_seeds":{}}
for seed in range(5):
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.0,random_state=seed).fit(Xf,F.y_exit4.values)
    p=m.predict_proba(Xs)[:,1]; R["gb_seeds"][seed]={"fda":round(roc_auc_score(yf,p),3),"mdrp":round(roc_auc_score(ym,p),3)}; print(seed,R["gb_seeds"][seed],flush=True)
sc=StandardScaler().fit(Xf); lr=LogisticRegression(max_iter=2000).fit(sc.transform(Xf),F.y_exit4.values); p=lr.predict_proba(sc.transform(Xs))[:,1]
R["logistic"]={"fda":round(roc_auc_score(yf,p),3),"mdrp":round(roc_auc_score(ym,p),3)}
R["single_feature_fda_auc_low_is_risk"]={c:round(roc_auc_score(yf,-Z[c].fillna(med[c])),3) for c in ["log_price_rx","trend","yoy","log_rx","age","hhi"]}
R["fda_positives_by_unit"]=Z[yf==1].unit.value_counts().to_dict(); R["all_by_unit_share"]=Z.unit.value_counts(normalize=True).round(3).to_dict()
print(R); studylib.save("fda_sensitivity",R); print("DONE")
