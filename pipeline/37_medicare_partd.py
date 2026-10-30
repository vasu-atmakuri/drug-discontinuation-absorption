import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Second payer (post hoc): do exits and recalls that hit a state's Medicaid market also lower Medicare Part D dispensing of the same
# active ingredient in that state? Part D (by Geography and Drug) is annual, by state and drug name, with no NDC or manufacturer, so
# the shocked product's own Medicare volume is not observed. We therefore estimate the reduced form only: within each event,
# the change in the state's Part D claims for the ingredient regressed on the Medicaid exposure (state share x leave-one-state-out
# depth), the same instrument as steps 21 and 32. A placebo uses two years that both precede the event.
# Ingredients are matched by the first two non-salt words of each component (6 letters each); the match rate is reported.
# Assumption: each annual file covers the calendar year in its title.
import pandas as pd, numpy as np, glob, re
FIPS={"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL",
"18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV",
"33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX",
"49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY","72":"PR"}
SALT={"HCL","HYDROCHLORIDE","SODIUM","POTASSIUM","CALCIUM","SULFATE","MESYLATE","MALEATE","TARTRATE","CITRATE","ACETATE","FUMARATE","SUCCINATE",
"PHOSPHATE","BROMIDE","CHLORIDE","BESYLATE","MAGNESIUM","HBR","DISODIUM","MONOHYDRATE","DIHYDRATE","ER","XR","DR","ODT"}
def key_from_parts(parts,nw):
    k=[]
    for p in parts:
        w=[x for x in re.split(r"[^A-Z0-9]+",p.upper()) if x and x not in SALT]
        if w: k.append(" ".join(x[:6] for x in w[:nw]))
    return "+".join(sorted(set(k))) if k else None
def split_mkey(m): return m.split("#")[0].split("|")
def split_gnrc(g): return re.split(r"/| AND ",str(g).upper())
# Matching: first word of each ingredient (6 letters), unless that key is ambiguous in Part D (several distinct two-word
# variants, e.g. INSULIN), in which case the first two words are used.
# ---- Part D state x ingredient-key x year claims
P=[]
for f in sorted(glob.glob(studylib.RAW_PARTD+"/medicare_partd_geo_drug_*.csv")):
    y=int(re.search(r"(\d{4})\.csv$",f).group(1))
    d=pd.read_csv(f,dtype=str,usecols=["Prscrbr_Geo_Lvl","Prscrbr_Geo_Cd","Gnrc_Name","Tot_Clms"])
    d=d[d.Prscrbr_Geo_Lvl=="State"].copy(); d["State"]=d.Prscrbr_Geo_Cd.str.zfill(2).map(FIPS); d=d.dropna(subset=["State"])
    d["clm"]=pd.to_numeric(d.Tot_Clms,errors="coerce"); d["year"]=y
    P.append(d.groupby(["State","Gnrc_Name","year"],as_index=False).clm.sum()); print("Part D",y,len(d),flush=True)
P=pd.concat(P,ignore_index=True)
G=pd.DataFrame({"Gnrc_Name":P.Gnrc_Name.unique()}); G["k1"]=G.Gnrc_Name.map(lambda g:key_from_parts(split_gnrc(g),1)); G["k2"]=G.Gnrc_Name.map(lambda g:key_from_parts(split_gnrc(g),2))
AMB=set(G.groupby("k1").k2.nunique().loc[lambda x:x>1].index)
G["k"]=np.where(G.k1.isin(AMB),G.k2,G.k1); P=P.merge(G[["Gnrc_Name","k"]],on="Gnrc_Name").dropna(subset=["k"])
P=P.groupby(["State","k","year"],as_index=False).clm.sum(); PD=P.set_index(["State","k","year"]).clm; KSET=set(P.k)
def key_mkey(m):
    k1=key_from_parts(split_mkey(m),1); return key_from_parts(split_mkey(m),2) if k1 in AMB else k1
# Medicaid at the same annual, state x ingredient aggregation as Part D (like-for-like comparison)
_kk=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); MK=dict(zip(_kk.product_ndc,_kk.mkey)); _mk=[]
for y in range(2013,2025):
    d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","product_ndc","rx"])
    d["mkey"]=d.product_ndc.astype(str).map(MK); d=d.dropna(subset=["mkey"]); d["State"]=d.State.astype(str)
    _mk.append(d.groupby(["State","mkey"],as_index=False).rx.sum().assign(year=y))
_mk=pd.concat(_mk,ignore_index=True); _mk["k"]=_mk.mkey.map({m:key_mkey(m) for m in _mk.mkey.unique()})
MDI=_mk.dropna(subset=["k"]).groupby(["State","k","year"]).rx.sum()
years=set(P.year); R={"partd_years":sorted(int(y) for y in years),"partd_ingredient_keys":len(KSET),"ambiguous_first_words":len(AMB)}
def build(cells,T,base_q,post_q,keys):
    c=cells[["g","State","z","rx0"]].copy(); c["k"]=c.g.map(keys); t=c.g.map(T)
    c["yb"]=((t+base_q-1)//4).astype(int); c["yp"]=((t+post_q-1)//4).astype(int)
    c=c[c.yb.isin(years)&c.yp.isin(years)&c.k.notna()]
    c["b"]=[PD.get((s,k,y),np.nan) for s,k,y in zip(c.State,c.k,c.yb)]; c["p"]=[PD.get((s,k,y),np.nan) for s,k,y in zip(c.State,c.k,c.yp)]
    c=c[(c.b>=50)].copy(); c["p"]=c.p.fillna(0.0); c["dpd"]=c.p/c.b-1
    return c
def build_md(cells,T,base_q,post_q,keys):
    c=cells[["g","State","z","rx0"]].copy(); c["k"]=c.g.map(keys); t=c.g.map(T)
    c["yb"]=((t+base_q-1)//4).astype(int); c["yp"]=((t+post_q-1)//4).astype(int)
    c=c[c.yb.isin(years)&c.yp.isin(years)&c.k.notna()]
    c["b"]=[MDI.get((s,k,y),np.nan) for s,k,y in zip(c.State,c.k,c.yb)]; c["p"]=[MDI.get((s,k,y),np.nan) for s,k,y in zip(c.State,c.k,c.yp)]
    c=c[(c.b>=50)].copy(); c["p"]=c.p.fillna(0.0); c["dpd"]=c.p/c.b-1
    return c
def run(nm,cells,T,keys,post_q,base_q,pl_base,pl_post,cl):
    c=build(cells,T,base_q,post_q,keys); R[nm+"_match"]={"cells_with_partd":int(len(c)),"events":int(c.g.nunique()),"cells_in_medicaid":int(len(cells)),"events_in_medicaid":int(cells.g.nunique())}
    if cl=="event_id": c["event_id"]=c.g.str.split("|").str[0]
    R[nm+"_reduced_form"]=studylib.rf(c,"dpd","z",wc="b",cl=cl)
    for sub,m in [("small_market",c.rx0<1562),("large_market",c.rx0>=1562)]: R[nm+"_reduced_form_"+sub]=studylib.rf(c[m],"dpd","z",wc="b",cl=cl)
    p=build(cells,T,pl_base,pl_post,keys)
    if cl=="event_id": p["event_id"]=p.g.str.split("|").str[0]
    R[nm+"_placebo"]=studylib.rf(p,"dpd","z",wc="b",cl=cl)
    # Medicaid, annual ingredient level, restricted to the cells that also have Part D data
    m=build_md(cells,T,base_q,post_q,keys); m=m.merge(c[["g","State"]],on=["g","State"])
    if cl=="event_id": m["event_id"]=m.g.str.split("|").str[0]
    R[nm+"_medicaid_annual_ingredient_same_cells"]=studylib.rf(m,"dpd","z",wc="b",cl=cl)
    R[nm+"_medicaid_annual_ingredient_same_cells_small_market"]=studylib.rf(m[m.rx0<1562],"dpd","z",wc="b",cl=cl)
    for k in [x for x in R if x.startswith(nm)]: print(k,R[k],flush=True)
# exits: Medicaid baseline A-8..A-5 -> Part D base year = year of quarter A-6; post = year of quarter A+2; placebo: A-14 vs A-10
E=pd.read_csv(studylib.DERIVED+"/discontinuation/exit_events.csv"); T=dict(zip(E.g,E.A))
X=pd.read_parquet(studylib.DERIVED+"/discontinuation/exit_cells_final.parquet")
keys={g:key_mkey(g.split("@")[0]) for g in X.g.unique()}
run("exits",X,T,keys,post_q=2,base_q=-6,pl_base=-14,pl_post=-10,cl="g")
# Medicaid comparison on the same events (molecule reduced form, quarters 1-2), for scale
R["exits_medicaid_reduced_form_same_events"]=studylib.rf(X[X.g.isin(set(build(X,T,-6,2,keys).g))],"dmol","z")
# recalls: base = year of quarter t-3; post = year of quarter t+2; placebo: t-11 vs t-7
em=pd.read_csv(studylib.DERIVED+"/em.csv",dtype={"event_id":str}); T=dict(zip(em.g,em.t)); mk=dict(zip(em.g,em.mkey))
C=pd.read_parquet(studylib.DERIVED+"/recall_cells_final.parquet")
keys={g:key_mkey(mk[g]) for g in C.g.unique() if g in mk}
run("recalls",C,T,keys,post_q=2,base_q=-3,pl_base=-11,pl_post=-7,cl="event_id")
Cm=C[C.g.isin(set(build(C,T,-3,2,keys).g))].copy(); Cm["event_id"]=Cm.g.str.split("|").str[0]
R["recalls_medicaid_reduced_form_same_events"]=studylib.rf(Cm,"dmol","z",cl="event_id")
R["recalls_medicaid_reduced_form_same_events_small"]=studylib.rf(Cm[Cm.rx0<1562],"dmol","z",cl="event_id")
print({k:v for k,v in R.items() if "medicaid" in k}); studylib.save("medicare_partd",R); print("DONE")
