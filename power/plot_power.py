"""Make the supplemental figure directly from the validated comparisons."""
import json, sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
mpl.rcParams.update({"font.size":8.6, "pdf.fonttype":42, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.linewidth":.65})
r=json.loads(Path(__file__).with_name("results.json").read_text())
rows=[r["bins"][k] for k in ("b12_0","b12_2","b48_0")]+[r["variants"][k] for k in ("s40","shell","ring")]
fig,(a,b)=plt.subplots(1,2,figsize=(7,2.45),gridspec_kw=dict(width_ratios=[1.4,1]))
fig.subplots_adjust(left=.125,right=.98,wspace=.38,bottom=.22,top=.78)
blue,red="#115683","#b74c15"
y=np.arange(6)
lo=[t["opt_excess"] for t in rows]
hi=[t["excess"] for t in rows]
a.hlines(y,lo,hi,color="#89989f",lw=1.6)
a.scatter(hi,y,s=37,facecolors="white",edgecolors=red,marker="s",label="Fixed pair",zorder=4)
a.scatter(lo,y,s=15,color=blue,label="Reoptimized",zorder=5)
a.set(yticks=y,yticklabels=["12 sectors","12, +15°","48 sectors","S40RTS","Free shell","Free rings"],xlim=(0,16),xticks=range(0,17,4),ylim=(5.55,-.55),xlabel="Excess over network minimum (%)")
for j,k in enumerate(("matched","mismatch")):
    c=[blue,red][j]
    vals=[100*r[t][k]["power"] for t in ("nominal","p90")]
    bars=b.bar(np.arange(2)+.32*(j-.5),vals,.31,color=c,label=["Matched","Mismatch"][j])
    b.bar_label(bars,fmt="%.1f",padding=1,fontsize=8)
b.set(xticks=[0,1],xticklabels=["9.72","23.11"],ylim=(0,105),yticks=[0,25,50,75,100],
      xlabel="Pair mass (Gt)",ylabel="Joint success probability (%)")
for ax,l,axis in [(a,"(a)","x"),(b,"(b)","y")]:
    ax.text(-.01,1.11,l,transform=ax.transAxes,weight="bold",va="center")
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#dee4e8",lw=.6)
    ax.legend(ncol=2,frameon=False,loc="center",bbox_to_anchor=(.58,1.11),fontsize=8,
              columnspacing=.9,handlelength=1.1,handletextpad=.4)
fig.savefig(sys.argv[1],metadata={"CreationDate":None})
