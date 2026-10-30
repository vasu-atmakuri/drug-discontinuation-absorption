import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Figures 2 and 4 for the paper, from results/*.json and saved predictions only.
import sys, json; sys.path.insert(0,studylib.PIPE); import studylib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT=sys.argv[1] if len(sys.argv)>1 else studylib.RES+"/figures"; os.makedirs(OUT,exist_ok=True)
J=lambda n: json.load(open(f"{studylib.RES}/{n}.json"))
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.titlesize":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
                     "legend.fontsize":7,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"pdf.fonttype":42})
C1,C2,GR="#1f4e79","#c55a11","#7f7f7f"
W=4.8  # LNCS text width in inches (122 mm)

# ---- Fig 2: precision at top k% ----
ks=np.array([0.5,1,2,5,10,20])
def prec(y,p):
    o=np.argsort(-p); return np.array([y[o[:max(1,int(len(y)*k/100))]].mean() for k in ks])
YA=pd.read_parquet(studylib.DERIVED+"/discontinuation/yearahead_preds.parquet"); PS=pd.read_parquet(f"{studylib.RES}/prospective_scores.parquet")
fig,ax=plt.subplots(1,2,figsize=(W,2.0))
ax[0].plot(ks,prec(YA.y_exit4.values,YA.p_full.values),"o-",color=C1,ms=3,lw=1.2,label="Full model")
ax[0].axhline(YA.y_exit4.mean(),ls="--",color=GR,lw=0.8); ax[0].text(20,YA.y_exit4.mean()*1.08,"base rate",ha="right",va="bottom",fontsize=6.5,color=GR)
ax[0].set_title("Year-ahead test, 2018-2024"); ax[0].set_ylabel("Precision (share that exit)")
for y,c,nm in [("y_mdrp",C1,"MDRP terminations\n2026Q1-Q2"),("y_fda",C2,"FDA 'To Be\nDiscontinued' 2026")]:
    ax[1].plot(ks,prec(PS[y].values,PS.prob.values),"o-",color=c,ms=3,lw=1.2,label=nm); ax[1].axhline(PS[y].mean(),ls="--",color=c,lw=0.7)
ax[1].set_title("Prospective, scored at 2026Q1"); ax[1].legend(frameon=False,loc="upper right",fontsize=6.2,handlelength=1.5)
for a in ax: a.set_xscale("log"); a.set_xticks(ks); a.set_xticklabels([f"{k:g}" for k in ks]); a.set_xlabel("Top k% of scores"); a.set_ylim(0,None)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_lift.pdf"); plt.close(fig)

# Fig 3 (timing of loss and replacement) is made by 42_paper_figures.py.

# ---- Fig 4: unreplaced fraction across specifications ----
X=J("exit_absorb"); V=J("exit_variants"); I=J("exit_inference"); Rc=J("recall_absorb")
CW=J("common_window"); RV=J("robustness_checks"); R1=J("identification_checks"); R2=J("baseline_and_control_checks")
rows=[("Main (quarters 1-2)",X["main"]),("Quarters 1-4",X["four_quarters"]),("State-cluster bootstrap",X["state_clusters"]),
      ("Molecule-cluster bootstrap",RV["exits_cluster_mol"]),("Labeler-cluster bootstrap",RV["exits_cluster_lab"]),
      ("Full-depth instrument",X["full_depth_instrument"]),("Unweighted",X["unweighted"]),("Effective date as event",V["eff"]["main"]),
      ("Ingredient level",V["ingredient_all_forms"]["main"]),("True-exit threshold 10%",I["threshold_0.1"]["main"]),("True-exit threshold 50%",I["threshold_0.5"]["main"]),
      ("Suppressed cells at 1 Rx",RV["exits_impute1"]),("Suppressed cells at 10 Rx",RV["exits_impute10"]),
      ("Pre-period state covariates",R2["controls"]["pre_period_only"]),("Independent denominator",R1["exit_independent_denominator"]),
      ("12-quarter sample, baseline -8 to -5",R1["exit_reference_same_sample"]),("12-quarter sample, baseline -12 to -9",R1["exit_baseline_minus12_to_minus9"]),
      ("Markets below median size",X["markets_below_1562"]),("Markets at or above median",X["markets_at_or_above_1562"])]
RSB=J("recall_short_baseline")
rrows=[("Main, common window",CW["recalls_main"]),("Full-depth instrument",CW["recalls_full_depth"]),
       ("Main, short baseline",RSB["short_baseline_loo"]),("Full-depth, short baseline",RSB["short_baseline_full_depth"]),
       ("Suppressed cells at 10 Rx",RV["recalls_longwindow_impute10"]),("Markets below median size",CW["recalls_small"]),("Markets at or above median",CW["recalls_large"])]
allr=rows+rrows; col=[C1]*len(rows)+[C2]*len(rrows)
n=len(allr)+1; y=np.array([n-1-i for i in range(len(rows))]+[n-1-len(rows)-1-i for i in range(len(rrows))],dtype=float)
fig,ax=plt.subplots(figsize=(W,4.5))
for yi,(lab_,r),c in zip(y,allr,col):
    e=r["unreplaced"]; l,h=r["ci"]; ax.errorbar(e,yi,xerr=[[e-l],[h-e]],fmt="o",ms=3,color=c,lw=1,capsize=1.5)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in allr]); ax.axvline(0,color="black",lw=0.5)
for t,c in zip(ax.get_yticklabels(),col): t.set_color(c)
ax.text(0.99,y[0],"True exits",color=C1,fontweight="bold",ha="right",va="center",transform=ax.get_yaxis_transform())
ax.text(0.99,y[len(rows)],"FDA recalls",color=C2,fontweight="bold",ha="right",va="center",transform=ax.get_yaxis_transform())
ax.set_xlabel("Unreplaced fraction of lost dispensing (2SLS, 95% CI)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_spec.pdf",bbox_inches="tight"); plt.close(fig)
print("figures written to",OUT)
