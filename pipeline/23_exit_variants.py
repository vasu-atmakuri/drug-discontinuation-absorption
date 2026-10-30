import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Exit robustness: effective termination date, ingredient level (all dosage forms), long-horizon placebo with exposure to the real exit, price split.
import pandas as pd, numpy as np
D=studylib.DERIVED+"/discontinuation"
F=pd.read_parquet(f"{D}/panel.parquet",columns=["p","q","rel_price_unit"])
def cells(mode):
    E=pd.read_csv(f"{D}/exit_events_{mode}.csv"); T=dict(zip(E.g,E.A)); L=pd.read_parquet(f"{D}/exit_long_{mode}.parquet")
    cols=["rx","own"]+(["ing_rx"] if mode=="ing" else [])
    d=studylib.wide_cells(L,T,cols,range(-8,5),[-8,-7,-6,-5],[1,2]); d=studylib.loo_depth(d)
    d["share"]=d.own0/d.rx0; d["z"]=d.share*d.dep_loo; d["dmol"]=d.rx1/d.rx0-1; d["down"]=(d.own1-d.own0)/d.rx0
    if mode=="ing": d["ding"]=d.ing_rx1/d.ing_rx0-1; d["down_ing"]=(d.own1-d.own0)/d.ing_rx0; d["z_ing"]=d.own0/d.ing_rx0*d.dep_loo
    pr={}
    for g,A,ps in zip(E.g,E.A,E.prods):
        x=F[(F.p.isin(ps.split("|")))&(F.q.between(A-8,A-4))]; pr[g]=x.rel_price_unit.mean() if len(x) else np.nan
    d["rel_price"]=d.g.map(pr)
    return d.replace([np.inf,-np.inf],np.nan),E
R={}
for mode in ["eff","ing"]:
    d,_=cells(mode); med=d.drop_duplicates("g").rel_price.median()
    R[mode]={"main":studylib.iv(d,"dmol","down","z"),"high_price":studylib.iv(d[d.rel_price>=med],"dmol","down","z"),"low_price":studylib.iv(d[d.rel_price<med],"dmol","down","z")}
    if mode=="ing":
        R["ingredient_all_forms"]={"main":studylib.iv(d,"ding","down_ing","z_ing",wc="ing_rx0"),
           "high_price":studylib.iv(d[d.rel_price>=med],"ding","down_ing","z_ing",wc="ing_rx0"),"low_price":studylib.iv(d[d.rel_price<med],"ding","down_ing","z_ing",wc="ing_rx0")}
    print(mode,R[mode],flush=True)
# placebo: event moved 8 quarters earlier; exposure = placebo-baseline share x REAL national depth; outcome window ends before the real exit
p,_=cells("placebo"); real=pd.read_parquet(f"{D}/exit_cells_final.parquet")[["g","dep"]].drop_duplicates("g")
real["m"]=real.g.str.split("@").str[0]; real["A"]=real.g.str.split("@").str[1].astype(int); rd={(m,a-8):v for m,a,v in zip(real.m,real.A,real.dep)}
p["dep_real"]=[rd.get((g.split("@")[0],int(g.split("@")[1])),np.nan) for g in p.g]; p["zr"]=p.share*p.dep_real
med=p.drop_duplicates("g").rel_price.median()
R["placebo_real_exposure"]={"all":studylib.rf(p,"dmol","zr"),"high_price":studylib.rf(p[p.rel_price>=med],"dmol","zr"),"low_price":studylib.rf(p[p.rel_price<med],"dmol","zr")}
print("placebo",R["placebo_real_exposure"],flush=True)
studylib.save("exit_variants",R)
