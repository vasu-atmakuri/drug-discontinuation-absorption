import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import studylib
# Figure 1 (study design, with counts read from the results) and Figure 5 (who replaces the lost dispensing).
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT=os.path.join(studylib.RES,"figures"); os.makedirs(OUT,exist_ok=True)
J=lambda n: json.load(open(os.path.join(studylib.RES,n+".json")))
plt.rcParams.update({"font.family":"serif","font.size":7.5,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"pdf.fonttype":42})
C1,C2,GR,LG="#1f4e79","#c55a11","#595959","#eef2f7"
W=4.8
X=J("exit_absorb"); Rc=J("recall_absorb"); CW=J("common_window"); P=J("prospective"); PR=J("predict"); M=J("mechanism"); PD=J("medicare_partd"); V=J("validation")

# ---------------- Figure 1: study design
fig,ax=plt.subplots(figsize=(W,3.3)); ax.set_xlim(0,100); ax.set_ylim(0,66); ax.axis("off")
def box(x,y,w,h,title,body,col=C1):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.0",fc=LG,ec=col,lw=0.8))
    ax.text(x+w/2,y+h-1.6,title,ha="center",va="top",fontsize=6.2,fontweight="bold",color=col)
    ax.text(x+w/2,y+h-5.4,body,ha="center",va="top",fontsize=5.3,linespacing=1.3)
def arrow(x0,y0,x1,y1): ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=0.6,color=GR,shrinkA=1,shrinkB=1))
for x,t in [(14,"Public data"),(50,"Analysis units"),(86,"Questions")]: ax.text(x,65,t,ha="center",fontsize=7,color=GR,fontweight="bold")
dfacts=V["data_facts"]
box(0,49,28,12,"Medicaid SDUD",f"state x product x quarter,\n2013-2025: {dfacts['state_rows']/1e6:.1f}M rows")
box(0,33,28,12,"MDRP records",f"termination dates, category\n{dfacts['terminated_products']:,} terminated products")
box(0,17,28,12,"openFDA","FDA recalls; 'To Be\nDiscontinued' notices (2026)")
box(0,1,28,12,"Medicare Part D","state x drug x year\n2013-2024",col=C2)
box(36,45,28,16,"Forecast panel",f"{432641:,} product-origins\n40 quarterly origins\nlabel: exit within a year")
box(36,21,28,20,"Absorption cells",f"event-molecule x state\nexits: {CW['exits_main']['cells']:,} cells,\n{CW['exits_main']['events']:,} event-molecules\nrecalls: {CW['recalls_main']['cells']:,} cells,\n{CW['recalls_main']['events']:,} event-molecules")
box(36,5,28,12,"Instrument","state share x depth\nin the other states")
box(72,45,28,16,"RQ1 Early warning","year ahead,\nheld-out labelers,\nout-of-time 2026")
box(72,21,28,20,"RQ2-3 Absorption","unreplaced share,\ntiming, who replaces,\nprices; exits vs recalls")
box(72,1,28,16,"Second payer","Medicare reduced form\nand placebo",col=C2)
arrow(28.5,55,35.5,53); arrow(28.5,39,35.5,50); arrow(28.5,39,35.5,33); arrow(28.5,23,35.5,29); arrow(28.5,23,35.5,48)
arrow(64.5,53,71.5,53); arrow(64.5,31,71.5,31); arrow(50,17.4,50,20.6); arrow(64.5,25,71.5,12); arrow(28.5,2.5,71.5,2.5)
fig.savefig(f"{OUT}/fig1_design.pdf",bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 5: who replaces the loss
grp=[("replaced_by_inc","Incumbents in the state",C1),("replaced_by_ent_new","New entrants to the molecule","#5b9bd5"),
     ("replaced_by_ent_state","Entrants to the state","#9dc3e6"),("replaced_by_samelab","Shocked labeler's other NDCs","#a6a6a6")]
fig,ax=plt.subplots(1,2,figsize=(W,2.4),gridspec_kw=dict(width_ratios=[1.45,1]))
for i,(s,lab) in enumerate([("exits","True exits"),("recalls","FDA recalls")]):
    y=1-i; left_pos=0.0; left_neg=0.0
    for k,nm,c in grp:
        v=CW[s+"_"+k]["share"]
        if v>=0: ax[0].barh(y,v,left=left_pos,color=c,height=0.55,edgecolor="white",lw=0.5,label=nm if i==0 else None); left_pos+=v
        else: ax[0].barh(y,v,left=left_neg,color=c,height=0.55,edgecolor="white",lw=0.5,label=nm if i==0 else None); left_neg+=v
    un=1-left_pos-left_neg
    if un>0:
        ax[0].barh(y,un,left=left_pos,color="white",edgecolor=C2,hatch="////",height=0.55,lw=0.6,label="Not replaced" if i==0 else None)
        ax[0].text(left_pos+un+0.02,y,f"{un:.0%} not replaced",va="center",fontsize=6.3,color=C2)
    else:
        ax[0].text(left_pos+0.02,y,f"no detectable\nunreplaced share\n(estimate {un:+.0%})",va="center",fontsize=6.0,color=C2)
ax[0].set_yticks([1,0]); ax[0].set_yticklabels(["True exits","FDA recalls"]); ax[0].axvline(0,color="black",lw=0.5)
ax[0].set_xlim(-0.1,1.32); ax[0].set_xticks([0,0.5,1.0]); ax[0].set_xticklabels(["0","50%","100%"])
ax[0].set_xlabel("Share of the lost dispensing"); ax[0].set_title("Who replaces the loss",fontsize=7.5)
ax[0].legend(frameon=False,fontsize=5.8,loc="upper center",bbox_to_anchor=(0.62,-0.42),ncol=3,handlelength=1.2,columnspacing=0.8)
for j,(s,c) in enumerate([("exits",C1),("recalls",C2)]):
    for k,(sub,lab) in enumerate([("small","Below median"),("large","At or above median")]):
        r=CW[s+"_replaced_by_inc_"+sub]; e=r["share"]; lo,hi=r["ci"]; x=k+(j-0.5)*0.28
        ax[1].errorbar(x,e,yerr=[[e-lo],[hi-e]],fmt="o",ms=3.2,color=c,lw=1,capsize=1.5,label=("True exits" if j==0 else "FDA recalls") if k==0 else None)
ax[1].set_xticks([0,1]); ax[1].set_xticklabels(["Small","Large"]); ax[1].set_xlabel("Market size (median split)"); ax[1].set_xlim(-0.7,1.7); ax[1].set_ylim(0.3,1.3)
ax[1].set_yticks([0.4,0.6,0.8,1.0]); ax[1].set_yticklabels(["40%","60%","80%","100%"])
ax[1].set_title("Replaced by incumbents",fontsize=7.5); ax[1].legend(frameon=False,fontsize=6,loc="upper center",bbox_to_anchor=(0.5,-0.35),ncol=2,handlelength=1)
fig.tight_layout(w_pad=2.0); fig.savefig(f"{OUT}/fig5_mechanism.pdf",bbox_inches="tight"); plt.close(fig)
# ---------------- Figure 3: timing of loss and replacement, planned exits vs sudden recalls
fig,ax=plt.subplots(1,2,figsize=(W,2.5),sharey=True)
series=[("own","Exiting / recalled product",C2,"o"),("inc","Incumbent suppliers",C1,"s"),("ent_new","New entrants to the molecule","#5b9bd5","^")]
for a,(nm,ttl,xl) in zip(ax,[("exits","True exits","Quarter from MDRP recording"),("recalls","FDA recalls","Quarter from recall")]):
    T1=CW[nm+"_timing"]; ks=sorted(int(k) for k in T1["own"])
    for key,lab,c,mk in series:
        e=np.array([T1[key][str(k)]["est"] for k in ks]); lo=np.array([T1[key][str(k)]["ci"][0] for k in ks]); hi=np.array([T1[key][str(k)]["ci"][1] for k in ks])
        a.fill_between(ks,lo,hi,color=c,alpha=0.15,lw=0); a.plot(ks,e,marker=mk,ms=2.8,color=c,lw=1.1,label=lab)
    e=np.array([T1["molecule"][str(k)]["est"] for k in ks]); lo=np.array([T1["molecule"][str(k)]["ci"][0] for k in ks]); hi=np.array([T1["molecule"][str(k)]["ci"][1] for k in ks])
    a.errorbar(ks,e,yerr=[e-lo,hi-e],fmt="D",ms=2.6,color="black",lw=0.8,capsize=1.2,label="Molecule, all suppliers (net)")
    a.axhline(0,color="black",lw=0.5); a.axvline(-0.5,color=GR,lw=0.5,ls=":"); a.set_title(ttl,fontsize=7.5); a.set_xlabel(xl); a.set_xticks(ks)
ax[0].set_ylabel("Change per unit of exposure\n(share of baseline molecule)")
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,loc="lower center",ncol=2,fontsize=6.3)
fig.tight_layout(rect=(0,0.12,1,1)); fig.savefig(f"{OUT}/fig3_timing.pdf",bbox_inches="tight"); plt.close(fig)
print("written fig1_design.pdf, fig3_timing.pdf and fig5_mechanism.pdf to",OUT)
