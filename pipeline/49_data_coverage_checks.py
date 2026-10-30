import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Data coverage checks (post hoc): is the last SDUD quarter (2025Q4) complete, and which quarters do the recall and exit
# event samples cover? Reports, for each quarter from 2023Q1 to 2025Q4, the number of states reporting, rows and total
# prescriptions, and the ratio of total prescriptions to the same quarter one year earlier.
import pandas as pd, numpy as np, csv
R={}
rows=[]
for y in [2022,2023,2024,2025]:
    d=pd.read_parquet(f"{studylib.DERIVED}/sdud_state_parquet/st{y}.parquet",columns=["State","tq","rx"])
    g=d.groupby("tq").agg(states=("State","nunique"),rows=("rx","size"),rx=("rx","sum")).reset_index(); rows.append(g)
Q=pd.concat(rows).sort_values("tq").reset_index(drop=True)
Q["label"]=[f"{(t-1)//4}Q{(t-1)%4+1}" for t in Q.tq]
Q["rx_vs_year_before"]=(Q.rx/Q.rx.shift(4)).round(3)
Q=Q[Q.tq>=2023*4+1]
for _,r in Q.iterrows():
    R[r.label]={"states":int(r.states),"rows":int(r.rows),"rx":float(r.rx),"rx_vs_year_before":None if pd.isna(r.rx_vs_year_before) else float(r.rx_vs_year_before)}
    print(r.label,R[r.label],flush=True)
E=pd.read_csv(f"{studylib.DERIVED}/discontinuation/exit_events.csv"); em=pd.read_csv(studylib.DERIVED+"/em.csv"); em=em[em.t-8>=8053]
lab=lambda t: f"{(int(t)-1)//4}Q{(int(t)-1)%4+1}"
R["exit_recording_quarters"]=[lab(E.A.min()),lab(E.A.max())]; R["recall_quarters"]=[lab(em.t.min()),lab(em.t.max())]
print("exit recording quarters",R["exit_recording_quarters"],"| recall quarters",R["recall_quarters"],flush=True)
studylib.save("data_coverage_checks",R); print("DONE")
