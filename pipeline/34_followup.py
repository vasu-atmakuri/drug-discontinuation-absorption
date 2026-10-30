import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Follow-up checks on two results from steps 32-33 (both post hoc):
# (a) exits: is the state heterogeneity reproducible? Split events into two random halves and correlate state slopes across halves.
# (b) recalls: the unweighted estimate (0.163) differs from the weighted one (0.035). Is the unreplaced loss in small markets?
import pandas as pd, numpy as np
rng=np.random.default_rng(studylib.SEED)
E=pd.read_parquet(studylib.DERIVED+"/discontinuation/exit_cells_final.parquet")
C=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
R={}
def slopes(d):
    W=d.rx0.values; Z=d.z_d.values
    num=pd.Series(W*Z*d.dmol_d.values).groupby(d.State.values).sum(); den=pd.Series(W*Z*Z).groupby(d.State.values).sum()
    return (num/den), den
for nm,d0,cl in [("exits",E,"g"),("recalls",C,"event_id")]:
    d=studylib.prep(d0,["dmol","down","z"],"rx0").reset_index(drop=True)
    b,w=slopes(d)
    R[nm+"_state_slopes"]={s:{"slope":round(float(b[s]),3),"info":round(float(w[s]),2),"cells":int((d.State==s).sum())} for s in b.index}
    ev=d[cl].unique(); cors=[]; cors_w=[]
    for _ in range(200):
        h=set(rng.choice(ev,len(ev)//2,replace=False)); m=d[cl].isin(h)
        b1,w1=slopes(d[m]); b2,w2=slopes(d[~m]); ix=b1.index.intersection(b2.index)
        cors.append(np.corrcoef(b1[ix],b2[ix])[0,1])
        ww=np.minimum(w1[ix],w2[ix]); x=b1[ix]-np.average(b1[ix],weights=ww); y=b2[ix]-np.average(b2[ix],weights=ww)
        cors_w.append(float((ww*x*y).sum()/np.sqrt((ww*x*x).sum()*(ww*y*y).sum())))
    R[nm+"_split_half"]={"corr_mean":round(float(np.mean(cors)),3),"corr_ci":np.round(np.percentile(cors,[2.5,97.5]),3).tolist(),
                        "weighted_corr_mean":round(float(np.mean(cors_w)),3),"weighted_corr_ci":np.round(np.percentile(cors_w,[2.5,97.5]),3).tolist()}
    print(nm,"split-half",R[nm+"_split_half"],flush=True)
    top=b[w>=w.median()].sort_values(); print(nm,"lowest slopes (states with above-median information):",top.head(5).round(3).to_dict(),"highest:",top.tail(5).round(3).to_dict(),flush=True)
    # does the heterogeneity survive dropping the three most influential states?
    m_=np.average(b,weights=w); infl=((b-m_)**2*w).sort_values(); keep=infl.index[:-3]
    R[nm+"_top3_influential_states"]=list(infl.index[-3:])
    R[nm+"_variance_all"]=round(float(np.average((b-m_)**2,weights=w)),5)
    m2=np.average(b[keep],weights=w[keep]); R[nm+"_variance_without_top3"]=round(float(np.average((b[keep]-m2)**2,weights=w[keep])),5)
# (b) recall estimates by market size (median baseline molecule Rx among recall cells)
med=float(C.rx0.median()); R["recall_market_median_rx"]=round(med,1)
R["recall_markets_below_median"]=studylib.iv(C[C.rx0<med],"dmol","down","z",cl="event_id")
R["recall_markets_at_or_above_median"]=studylib.iv(C[C.rx0>=med],"dmol","down","z",cl="event_id")
C2=C.copy(); C2["one"]=1.0
R["recall_unweighted_state_clusters"]=studylib.iv(C2,"dmol","down","z",wc="one",cl="State")
for k in ["recall_markets_below_median","recall_markets_at_or_above_median","recall_unweighted_state_clusters"]: print(k,R[k],flush=True)
studylib.save("followup",R); print("DONE")
