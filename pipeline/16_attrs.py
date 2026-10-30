import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Product attributes from the MDRP FDA product name: strength and release type (used for exact-substitute counts in step 25).
import pandas as pd, numpy as np, re
s=pd.read_csv(studylib.CACHE+"/rebate_static.csv",dtype=str).drop_duplicates("p")
keys=pd.read_csv(studylib.INPUTS+"/mkeys.csv"); km=dict(zip(keys.product_ndc,keys.mkey))
REL=r"\b(ER|XR|XL|SR|CR|DR|EC|LA|CD|ODT|EXTENDED|DELAYED|SUSTAINED|CONTROLLED|MODIFIED|24 ?HR|12 ?HR|CHEW|CHEWABLE|DISINTEGRATING|ENTERIC)\b"
def strength(n):
    n=str(n).upper().replace(",","")
    m=re.findall(r"(\d+(?:\.\d+)?)\s*(MG|MCG|G|GM|ML|%|UNITS?|MEQ|IU)\b",n)
    return "+".join(f"{float(a):g}{u.replace('GM','G').replace('UNITS','UNIT')}" for a,u in m) if m else ""
s["strength"]=s.fda_name.map(strength)
s["release"]=s.fda_name.fillna("").str.upper().str.contains(REL,regex=True).astype(int)
s["mkey"]=s.p.map(km)
s["sku"]=s.mkey.fillna("")+"|"+s.strength+"|"+s.release.astype(str)
s[["p","fda_name","strength","release","mkey","sku"]].to_csv(studylib.DERIVED+"/discontinuation/attrs.csv",index=False)
print("products",len(s),"with strength parsed",round((s.strength!="").mean(),3),"release-modified",round(s.release.mean(),3))
