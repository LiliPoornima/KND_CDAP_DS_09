"""Summarize the completed adult runs without fitting or using test data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .adults import OUT, DATA, ID, DIMS, cdist, np, pd, frozen, json


def main():
    info=json.loads((OUT/"agreement.json").read_text())
    assert len(pd.read_csv(OUT/"trials.csv"))==400
    df=pd.read_csv(DATA/"development.csv",index_col=ID)
    x=pd.read_csv(DATA/"scores.csv",index_col=0).loc[df.index[df.age>=18]].values
    old=np.array([p["center"] for p in frozen()[0]["profiles"]])
    cand=pd.read_csv(OUT/"candidates.csv").query("k==4")
    new=cand[DIMS].values[info["aligned_order"]]/100
    matrices=[cdist(x,c,"sqeuclidean") for c in (old,new)]
    y,z=[d.argmin(1) for d in matrices]
    cross=pd.read_csv(OUT/"transition.csv",index_col=0)
    np.testing.assert_array_equal(pd.crosstab(y,z),cross)
    ref=pd.read_csv(OUT/"references.csv")
    def ranks(r):
        g=np.maximum(0,r/100-x)
        order=np.argsort(-g,axis=1,kind="stable")[:,:2]
        return np.where(np.take_along_axis(g,order,axis=1)>0,order,-1)
    changed=ranks(ref.original.values)!=ranks(ref.adult.values)
    movement=(y==3)&(z==2)
    diagnostics=dict(top_gap_changed=int(changed[:,0].sum()),ordered_pair_changed=int(changed.any(1).sum()),
                     frozen_sse=matrices[0].min(1).sum(),adult_sse=matrices[1].min(1).sum(),
                     p03_to_p02_means=dict(zip(DIMS,100*x[movement].mean(0))))
    (OUT/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(diagnostics)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","pdf.fonttype":42})
    colors=["#52627a","#00776d","#bd5420"]
    names=["P00","P01","P02","P03"]
    short=["Connectivity","Access","Usage","Safety","Resilience"]
    profiles=pd.read_csv(OUT/"profiles.csv")
    dim=pd.read_csv(OUT/"dimensions.csv")
    quality=pd.read_csv(OUT/"quality.csv")
    st=pd.read_csv(OUT/"stability.csv")
    with PdfPages(OUT/"adult_comparisons.pdf") as pdf:
        def save(fig,key):
            pdf.savefig(fig,bbox_inches="tight")
            fig.savefig(OUT/(key+".png"),dpi=320,bbox_inches="tight")
            plt.close(fig)
        fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
        fig.suptitle("Development sample  |  Effect of restricting age to 18+",weight="bold",fontsize=15)
        a.set_title("Adult minus original reference (points)")
        a.barh(short,ref.delta,color=[colors[1] if d>0 else colors[2] for d in ref.delta])
        a.axvline(0,color="black",lw=.7)
        a.set_xlim(-1.15,1.75)
        a.invert_yaxis()
        for i,d in enumerate(ref.delta):
            a.text(d+np.sign(d)*.04,i,f"{d:+.2f}",va="center",ha="left" if d>0 else "right")
        b.set_title("Profile share (%)")
        for j,(s,label) in enumerate(zip(["original","adult_frozen","adult_refit"],
                ["Original (50,000)","Adults, frozen (47,897)","Adults, refit (47,897)"])):
            b.bar(np.arange(4)+(j-1)*.26,profiles[profiles.stage==s].pct,.25,color=colors[j],label=label)
        b.set_xticks(range(4),names)
        b.legend(frameon=False,fontsize=9)
        b.set_ylim(0,48)
        save(fig,"composition")
        fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
        fig.suptitle("Adult development respondents  |  Frozen to aligned refit",weight="bold",fontsize=15)
        gaps=[dim[dim.stage==s].gap.values.reshape(4,5) for s in ["adult_referenced","adult_refit"]]
        for i,(ax,v,title) in enumerate(zip(axes,[cross.values,(new-old)*100,gaps[1]-gaps[0]],
                ["Assignments (row → column)","Center change (points)","Gap change (adult reference, points)"])):
            ax.set_title(title,fontsize=11)
            ax.imshow(v,cmap="Blues" if i==0 else "BrBG",vmin=0 if i==0 else -14,vmax=v.max() if i==0 else 14)
            ax.set_yticks(range(4),names)
            ax.set_xticks(range(v.shape[1]),names if i==0 else short,rotation=0 if i==0 else 32)
            for (r,c),val in np.ndenumerate(v):
                ax.text(c,r,f"{val:,}" if i==0 else f"{val:+.2f}" if val else "0",ha="center",va="center",
                        color="white" if abs(val)>(8500 if i==0 else 8) else "black",fontsize=9)
        save(fig,"movement")
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        fig.suptitle("Adult K-Means  |  Internal quality and stability",weight="bold",fontsize=15)
        for ax,col,title in zip(axes,["silhouette","DB","ARI"],["Silhouette (higher)","Davies–Bouldin (lower)","Mean adjusted Rand index"]):
            ax.set_title(title,fontsize=11)
            ax.set_xticks(range(2,7))
            ax.set_xlabel("Clusters")
            ax.grid(axis="y",alpha=.2)
            if col!="ARI":
                ax.plot(quality.k,quality[col],"o-",color=colors[1])
            else:
                for starts in [1,30]:
                    for j,mode in enumerate(["seed","subsample"]):
                        s=st[(st.starts==starts)&(st["mode"]==mode)]
                        ax.plot(s.k,s["mean"],"o-" if starts==30 else "x--",color=colors[j+1],label=f"{mode}, n_init={starts}")
                ax.legend(fontsize=8,frameon=False,loc="lower left")
                ax.set_ylim(.48,1.025)
        save(fig,"quality")


if __name__=="__main__":
    main()
