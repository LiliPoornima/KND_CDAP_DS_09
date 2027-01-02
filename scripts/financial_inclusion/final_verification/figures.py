"""Render audit tables as 320 dpi figures and a vector PDF."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from .audit import O,A,H,K,read,js,DIMS,SHORT_NAMES

ink,teal,orange,blue="#173451","#00796E","#BD5019","#3569AB"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink,
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B2C3CE","xtick.color":ink,
    "ytick.color":ink,"axes.titleweight":"bold","axes.titlepad":10,"pdf.fonttype":42,"axes.axisbelow":True})
def sheet(rows=1,cols=1,h=5):
    return plt.subplots(rows,cols,figsize=(10,h),layout="constrained")
def finish(fig,key,title,subtitle):
    fig.suptitle(title,fontsize=16,weight="bold")
    fig.supxlabel(subtitle,fontsize=9,color="#496479")
    fig.savefig(O/(key+".png"),dpi=320,bbox_inches="tight")
    pdf.savefig(fig,bbox_inches="tight")
    plt.close(fig)
def heat(ax,values,rows,cols,limit,digits=1,cmap="BuGn"):
    ax.imshow(values,vmin=0,vmax=limit,aspect="auto",cmap=cmap)
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,f"{v:.{digits}f}",ha="center",va="center",color="white" if v>limit*.61 else ink,weight="bold")
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(rows)),rows)
    ax.tick_params(length=0,pad=7)
    for edge in ax.spines.values():edge.set_visible(False)
def bar(ax,labels,vals):
    bars=ax.barh(labels,vals,color=[teal if x>=0 else orange for x in vals])
    ax.axvline(0,color=ink,lw=.8)
    ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    ax.margins(x=.24)
    ax.grid(axis="x",alpha=.18)
def run():
    fig,ax=sheet(h=7)
    ax.set(xlim=(0,10),ylim=(0,10))
    ax.axis("off")
    def box(x,y,title,body,color):
        ax.add_patch(FancyBboxPatch((x-2.25,y-.67),4.5,1.34,boxstyle="round,pad=.04,rounding_size=.12",
                                    facecolor=color+"0B",edgecolor=color,lw=1.3))
        ax.text(x,y+.27,title,weight="bold",ha="center",color=color,fontsize=11)
        ax.text(x,y-.23,body,ha="center",va="center",fontsize=9.5)
    def arrow(x,y,u,v):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="->",color=ink,lw=1.3))
    box(5,9.15,"Global Findex 2025","2024 interviews  ·  144,090 aged 15+\n199 variables  ·  140 economies",ink)
    for x,color,title,rows in [(2.5,teal,"Inclusion profile",[
        ("17 routed questions","58,525 eligible  ·  75 economies\n50,000 development  /  8,525 test"),
        ("Five scores on a common scale","Unweighted K-Means  ·  four profiles\nDevelopment means define gaps"),
        ("Nearest vs next-nearest center","Exact SHAP for squared distance difference\nPartial answers retain available scores")]),
        (7.5,blue,"Reported assistance",[
        ("21,017 valid survey labels","21,009 eligible  ·  58 economies\n17,982 development  /  3,027 test"),
        ("11 categorical predictors","Five-fold selection  ·  logistic regression\nSHAP in log odds"),
        ("Research estimate only","1,581 issued if direct answer absent\n1,446 withheld on test data")])]:
        arrow(5,8.43,x,7.6)
        for i,(head,body) in enumerate(rows):
            y=6.85-2.05*i
            box(x,y,head,body,color)
            if i<2:arrow(x,y-.72,x,y-1.33)
        arrow(x,2.03,5,1.54)
    box(5,.81,"Voluntary support discussion","Prioritize direct reports and preferences\nNo lending decision or case write",ink)
    finish(fig,"01_flow","Two pathways from the same survey","Cohorts overlap. Respondents retain their original split where applicable.")
    scores=read(A/"scores.csv")
    fig,axes=sheet(2,3,6)
    for ax,d,name in zip(axes.flat,DIMS,SHORT_NAMES):
        ax.hist(scores[d],bins=np.linspace(0,1,21),weights=np.full(len(scores),100/len(scores)),color=teal)
        ax.axvline(scores[d].mean(),ls="--",color=orange,lw=2)
        ax.set(title=name,xlim=(-.025,1.025),ylim=(0,65),xticks=[0,.5,1],yticks=[0,20,40,60])
        ax.grid(axis="y",alpha=.18)
    ax=axes.flat[-1]
    ax.axis("off")
    ax.text(.05,.84,"Development means",weight="bold")
    for i,(label,v) in enumerate(zip(SHORT_NAMES,scores.mean())):
        ax.text(.05,.68-i*.13,label)
        ax.text(.86,.68-i*.13,f"{v:.3f}",ha="right",weight="bold",color=teal)
    finish(fig,"02_distributions","Score distributions in the development cohort","Horizontal axis: score (0–1)    /    Vertical axis: respondents (%)    /    Dashed line: mean    /    n = 50,000")
    profiles=read(O/"profiles.csv")
    for key,table,title,foot,limit,precision,color in [
        ("03_correlation",read(O/"correlations.csv"),"Rank correlations among dimensions","Spearman correlation  ·  50,000 development respondents",1,3,"BuGn"),
        ("04_profiles",profiles[DIMS],"Mean inclusion scores by profile","Points out of 100  ·  Higher values indicate greater measured inclusion",100,1,"BuGn"),
        ("05_gaps",read(O/"gaps.csv"),"Profile gaps relative to the development mean","Positive shortfalls in points  ·  A zero does not rule out individual gaps",55,1,"Oranges"),
        ("06_direct",read(O/"direct_importance.csv"),"Direct SHAP contributions by assigned profile","Mean absolute contribution to the squared distance margin  ·  Alternatives vary by respondent",.42,3,"BuGn")]:
        fig,ax=sheet(h=4.6)
        heat(ax,table.to_numpy(),SHORT_NAMES if key.startswith("03") else table.index,SHORT_NAMES,limit,precision,color)
        finish(fig,key,title,foot)
    fig,ax=sheet(h=3.8)
    bars=ax.barh(profiles.index,profiles.percent,color=teal)
    ax.bar_label(bars,labels=[f"{n:,}   ({v:.2f}%)" for n,v in zip(profiles.n,profiles.percent)],padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0,46),xlabel="Development respondents (%)")
    finish(fig,"07_shares","Profile frequency","Unweighted development cohort  ·  n = 50,000  ·  IDs are nominal")
    fig,axes=sheet(2,2,7)
    for ax,(_,r) in zip(axes.flat,pd.read_csv(O/"direct_local.csv").iterrows()):
        bar(ax,SHORT_NAMES,r[DIMS])
        ax.set_title(f"P0{int(r.assigned)} vs P0{int(r.alternative)}   |   {r.base:.3f} → {r.margin:.3f}",fontsize=10)
    finish(fig,"08_local","Individual explanations of the nearest-center margin","Closest observed case to each center  ·  Titles show base → total  ·  Positive favors the assigned profile")
    fig,axes=sheet(1,2,4.6)
    curves=pd.read_csv(O/"roc.csv")
    pr=pd.read_csv(O/"pr.csv")
    axes[0].plot(curves.fpr,curves.tpr,color=teal,lw=2)
    axes[0].plot([0,1],[0,1],"--",color=ink)
    axes[0].set(title="ROC  ·  AUC 0.661",xlabel="False positive rate",ylabel="True positive rate")
    axes[1].step(pr.recall,pr.precision,where="post",color=blue,lw=1.8)
    axes[1].axhline(1417/3027,color=ink,ls="--")
    axes[1].set(title="Precision–recall  ·  AP 0.625",xlabel="Recall",ylabel="Precision")
    for ax in axes:ax.set(xlim=(0,1),ylim=(0,1.02))
    finish(fig,"09_curves","Discrimination for reported assistance","All 3,027 test respondents before abstention  ·  Dashed lines show chance and prevalence respectively")
    fig,axes=sheet(1,3,4.1)
    for ax,name,table in zip(axes,["All  ·  n = 3,027","Issued  ·  n = 1,581"],["all","issued"]):
        r=pd.read_csv(O/"policy.csv").query("part=='test' and policy==@table").iloc[0]
        matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]])
        heat(ax,matrix,["Use alone","Help"],["Use alone","Help"],matrix.max(),0)
        ax.set(title=name,xlabel="Predicted",ylabel="Reported")
    ax=axes[2]
    ax.plot([0,1],[0,1],"--",color=ink,lw=1)
    for label,col in [("all",blue),("issued",orange)]:
        tab=read(O/f"calibration_{label}.csv")
        ax.scatter(tab.estimated,tab.observed,s=12+tab.n*.07,color=col,alpha=.8,label=label)
    ax.set(title="Calibration",xlim=(0,1),ylim=(0,1.04),xlabel="Mean prediction",ylabel="Observed fraction")
    ax.legend(frameon=False)
    finish(fig,"10_calibration","Assistance classification and calibration","Class 1 denotes help opening an account  ·  Ten fixed probability bins  ·  Larger dots represent more observations")
    fig,axes=sheet(1,2,5.8)
    imp=read(O/"assistance_importance.csv").iloc[:,0]
    local=read(O/"help_local.csv").iloc[:,0].loc[imp.index]
    bar(axes[0],imp.index,imp)
    bar(axes[1],imp.index,local)
    axes[0].set_title("Mean absolute effect  ·  all test rows")
    axes[1].set_title("Signed effects  ·  one issued estimate")
    finish(fig,"11_help","SHAP contributions to reported assistance","Log odds  ·  First issued case in manifest order  ·  Predicted probability 0.650  ·  Negative values lower estimated odds")
    fig,axes=sheet(1,2,4.6)
    t=read(O/"target_counts.csv")
    left=np.zeros(2)
    for name,col,color in [("Independent use","0",teal),("Opening help","1",blue)]:
        bars=axes[0].barh(t.index,t[col],left=left,label=name,color=color,height=.48)
        axes[0].bar_label(bars,label_type="center",color="white",fontsize=9)
        left+=t[col].values
    axes[0].set(xlabel="Respondents",title="Eligibility after predictor checks")
    axes[0].legend(loc="center",frameon=False,fontsize=9)
    ab=pd.read_csv(O/"abstentions.csv").query("part=='test'")
    bars=axes[1].barh(["Phone only","Both rules","Band only","Issued"],100*ab.fraction,color=[orange,orange,orange,teal])
    axes[1].bar_label(bars,labels=[f"{n:,}" for n in ab.n],padding=4)
    axes[1].set(xlim=(0,65),xlabel="Share of test respondents (%)",title="Mutually exclusive policy outcomes")
    finish(fig,"12_coverage","Label distribution and prediction coverage","Policy simulated with direct responses withheld  ·  The uncertainty band is 0.40 < p < 0.60")
    fig,ax=sheet(h=5)
    sub=pd.read_csv(O/"subgroups.csv")
    v=sub[(sub.task=="assistance") & sub.attribute.isin(["female","urbanicity","inc_q","con1"]) & (sub.test>=30)]
    labels=["Female","Male",*[f"Income Q{i}" for i in range(1,6)],"Rural","Urban","Own phone","No phone"]
    ax.errorbar(v.coverage*100,range(len(v)),xerr=[(v.coverage-v.coverage_lo)*100,(v.coverage_hi-v.coverage)*100],
                fmt="o",color=teal,capsize=3)
    ax.set_yticks(range(len(v)),labels)
    ax.axvline(1581/3027*100,color=ink,ls="--")
    ax.set(xlim=(-2,76),xlabel="Share issued an estimate (%)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.15)
    finish(fig,"13_groups","Prediction coverage varies by subgroup","95% Wilson intervals  ·  Dashed line: all respondents  ·  Zero for nonowners is imposed by policy")
    fig,axes=sheet(1,2,4.4)
    table=pd.read_csv(O/"clustering.csv")
    for name,color in [("KMeans",teal),("KMeans8k",ink),("Ward",orange),("GMM",blue)]:
        rows=table[table.method==name]
        axes[0].plot(rows.k,rows.silhouette,"o-",label=name,color=color)
    axes[0].set(xticks=[2,3,4,5,6],xlabel="Clusters",ylabel="Silhouette",title="Shared evaluation sample")
    axes[0].legend(fontsize=8,frameon=False,ncol=2)
    table=pd.read_csv(O/"sensitivity.csv")
    subset=table[table.k==4]
    bars=axes[1].barh(subset.variant,subset.changed*100,color=teal)
    axes[1].bar_label(bars,fmt="%.1f",padding=4)
    axes[1].set(xlim=(0,22),title="Four-cluster sensitivity",xlabel="Reassigned after alignment (%)")
    finish(fig,"14_selection","Cluster separation and scoring sensitivity","Silhouette on 3,000 development rows  ·  Ward and KMeans8k fit on 8,000  ·  Other fits on 50,000")


if __name__=="__main__":
    with PdfPages(O/"FIGURES.pdf") as pdf:
        run()
