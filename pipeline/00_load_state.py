import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
import pandas as pd, glob
fs=sorted(glob.glob(studylib.RAW_SDUD+"/st*.csv.gz"))
out=[]
for f in fs:
    d=pd.read_csv(f,dtype={"State":"category","ndc9":str,"Utilization Type":"category"})
    d["State"]=d.State.astype(str); d["ut"]=d["Utilization Type"].astype(str); d=d.drop(columns=["Utilization Type"])
    d["tq"]=(d.Year*4+d.Quarter).astype("int16")
    d["product_ndc"]=d.ndc9.str[:5]+"-"+d.ndc9.str[5:]
    d=d.drop(columns=["Year","Quarter","ndc9"])
    for c in ["rx","units","amt","med"]: d[c]=d[c].astype("float32")
    for c in ["rows","nsupp"]: d[c]=d[c].astype("int32")
    os.makedirs(studylib.DERIVED+"/sdud_state_parquet",exist_ok=True); d.to_parquet(studylib.DERIVED+"/sdud_state_parquet/"+f[-14:-7]+".parquet"); print(f[-14:],len(d),flush=True)
