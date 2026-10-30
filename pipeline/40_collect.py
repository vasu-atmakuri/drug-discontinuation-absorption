import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Collect results/*.json into results/results_tables.md
import json, glob, os
R={os.path.basename(f)[:-5]:json.load(open(f)) for f in sorted(glob.glob(os.path.join(studylib.RES,"*.json")))}
out=["# Drug discontinuation and absorption study: result tables (written by 40_collect.py)\n"]
def ivrow(nm,v): return f"| {nm} | {v['unreplaced']} [{v['ci'][0]}, {v['ci'][1]}] | {v['first_stage']} | {v['F']} | {v['reduced_form']} [{v['rf_ci'][0]}, {v['rf_ci'][1]}] | {v['cells']} | {v['events']} |"
H="| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |\n|---|---|---|---|---|---|---|"
for key,title in [("exit_absorb","Discontinuations"),("recall_absorb","Recalls")]:
    if key in R:
        out.append(f"\n## {title}\n"+H)
        for k,v in R[key].items():
            if isinstance(v,dict) and "unreplaced" in v: out.append(ivrow(k,v))
for key in ["exit_variants","exit_inference","exit_heterogeneity"]:
    if key in R:
        out.append(f"\n## {key}\n"+H)
        def walk(pref,o):
            for k,v in o.items():
                if isinstance(v,dict) and "unreplaced" in v: out.append(ivrow(pref+k,v))
                elif isinstance(v,dict): walk(pref+k+" / ",v)
        walk("",R[key])
        for k,v in R[key].items():
            if isinstance(v,dict) and "unreplaced" not in v and not any(isinstance(x,dict) and "unreplaced" in x for x in v.values()): out.append(f"\n{k}: {json.dumps(v)}")
for key in ["predict","prospective"]:
    if key in R: out.append(f"\n## {key}\n```\n"+json.dumps(R[key],indent=1)+"\n```")
for key in ["exit_absorb","recall_absorb"]:
    for ek in ["event_study","event_study_vs_full_baseline","pretrend_late_vs_early_baseline"]:
        if key in R and ek in R[key]: out.append(f"\n## {key}: {ek}\n```\n"+json.dumps(R[key][ek])+"\n```")
open(os.path.join(studylib.RES,"results_tables.md"),"w").write("\n".join(out)); print("written")
