"""Generate paper figures from the Q2 result tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from 问题一 import PORTS, ROOT, read_csv
from 问题一图表 import VEHICLE, WALK
from 问题二 import MAIN, MAIN_CLOSURE, MAIN_PEAKS, OUTAGE, OUTPUT

DESTINATION = ROOT/"figures"/"问题二计算结果"


def save(fig, name):
    fig.savefig(DESTINATION/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(DESTINATION/f"{name}.png",dpi=210,bbox_inches="tight")
    plt.close(fig)


def queue_trajectories():
    rows = [r for r in read_csv(OUTPUT/"队列与旅程时序.csv") if r["scenario"]==MAIN]
    fig, axes = plt.subplots(5,1,figsize=(8.8,7.6),sharex=True,layout="constrained")
    for port,ax in zip(PORTS,axes):
        ax.axvspan(OUTAGE[0]/60,OUTAGE[1]/60,color="#D2EDF2",alpha=.85,zorder=0)
        ax.axvspan(MAIN_CLOSURE[2]/60,MAIN_CLOSURE[3]/60,color="#FCB777",alpha=.45,zorder=0)
        for peak_port,a,b in MAIN_PEAKS:
            if port==peak_port:
                ax.axvspan(a/60,b/60,color="#E35235",alpha=.26,zorder=0)
        for mode,color in (("walk",WALK),("car",VEHICLE)):
            seq = [r for r in rows if (r["port"],r["mode"])==(port,mode)]
            t = [int(r["minute"])/60 for r in seq]
            ax.plot(t,[int(r["waiting_people"]) for r in seq],color=color,lw=1.15,
                    label="Walk-on" if mode=="walk" else "Vehicle party")
            ax.plot(t,[int(r["baseline_waiting_people"]) for r in seq],color=color,lw=.8,ls="--",alpha=.58)
        ax.set_ylabel(PORTS[port],rotation=0,ha="right",va="center",labelpad=12)
        ax.grid(axis="y",alpha=.22)
    handles,_ = axes[0].get_legend_handles_labels()
    handles.extend((Patch(facecolor="#D2EDF2",label="Two vessels offline"),
                    Patch(facecolor="#FCB777",alpha=.45,label="Berth closed"),
                    Patch(facecolor="#E35235",alpha=.26,label="Peak arrivals +30%")))
    axes[0].legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,1),
                   ncols=5,fontsize=8,frameon=False)
    axes[-1].set(xlim=(0,96),xticks=[0,12,24,36,48,60,69,84,96],
                 xlabel="Hour in evaluation window")
    fig.supylabel("People waiting · dashed lines show the Q1 baseline",fontsize=9)
    save(fig,"01_冲击与队列轨迹")


def spatial_attribution():
    rows = [r for r in read_csv(OUTPUT/"分码头分群归因.csv") if r["metric"]=="common_wait_person_min"]
    by = {(r["port"],r["mode"]):r for r in rows}
    matrices = [np.array([[float(by[p,m][f"phi_{f}"])/60 for f in ("T","Y","B","C")] for p in PORTS])
                for m in ("walk","car")]
    cm = LinearSegmentedColormap.from_list("q2",["#4573B4","#D2EDF2","#FFFDFC","#FCB777","#D73221"])
    vmax = max(np.max(abs(matrix)) for matrix in matrices)
    norm = TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    fig,axes = plt.subplots(1,2,figsize=(9.9,3.6),layout="constrained")
    for ax,matrix,name in zip(axes,matrices,("Walk-on","Vehicle party")):
        im = ax.imshow(matrix,cmap=cm,norm=norm,aspect="auto")
        ax.set(xticks=range(4),xticklabels=["Tillikum","Yakima","Berth","Arrivals"],
               yticks=range(5),yticklabels=PORTS.values(),xlabel=name)
        for (y,x),value in np.ndenumerate(matrix):
            ax.text(x,y,f"{value:,.0f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(value)>.56*vmax else "#19252C")
    fig.colorbar(im,ax=list(axes),shrink=.85,label="Shapley contribution · person-hours")
    save(fig,"02_冲击因子与码头归因")


def scenarios_and_abandonment():
    rows = {r["scenario"]:r for r in read_csv(OUTPUT/"情景总表.csv")}
    cases = ("zero","TY","early_berth",MAIN,"tidal_day_peaks","s_tier_day_peaks","Lopez")
    names = ("Q1 baseline","Two vessels offline","Early berth closure","Combined scenario",
             "Tidal + daytime peaks","Tier-weighted + daytime peaks","Lopez berth closure")
    fig,axes = plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    for ax,column,scale,label in ((axes[0],"all_wait_person_hours",1000,"Waiting (thousand person-hours)"),
                                  (axes[1],"new_p90",60,"New-arrival waiting P90 (hours)")):
        values = [float(rows[case][column])/scale for case in cases]
        ax.barh(names,values,color=[VEHICLE if case==MAIN else "#6491C1" for case in cases],height=.63)
        for y,value in enumerate(values):
            ax.text(value+max(values)*.025,y,f"{value:.1f}",va="center",fontsize=8)
        ax.set(xlabel=label,xlim=(0,max(values)*1.18))
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    axes[1].tick_params(axis="y",labelleft=False,length=0)
    save(fig,"03_异地异时与日间高峰对照")

    fig,axes = plt.subplots(1,2,figsize=(8,3.1),layout="constrained")
    policy = (MAIN,"patience_240","patience_120")
    labels = ("Keep waiting","240-min limit","120-min limit")
    for ax,column,scale,caption,shade in (
        (axes[0],"all_wait_person_hours",1000,"Waiting (thousand person-hours)",WALK),
        (axes[1],"new_abandoned",1,"New passengers who abandoned",VEHICLE),
    ):
        values = [float(rows[k][column])/scale for k in policy]
        ax.barh(labels,values,color=shade,height=.58)
        for y,value in enumerate(values):
            ax.text(value+max(values)*.025,y,f"{value:.1f}" if scale>1 else f"{value:,.0f}",va="center",fontsize=8)
        ax.set(xlabel=caption,xlim=(0,max(values)*1.18))
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    axes[1].tick_params(axis="y",labelleft=False,length=0)
    save(fig,"04_放弃与候渡对照")


if __name__ == "__main__":
    DESTINATION.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    queue_trajectories()
    spatial_attribution()
    scenarios_and_abandonment()
