"""Render the four publication figures directly from the Q5 output ledgers."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "问题五计算结果"
FIG = ROOT / "figures" / "问题五计算结果"
RED, BLUE, ORANGE, LIGHT = "#D73221", "#4573B4", "#FCB777", "#D2EDF2"
NOMINAL = "D30_R24"
COLORS = {"fixed": RED, "rolling": BLUE, "card": "#E48070"}


def load(name):
    return pd.read_csv(DATA / (name + ".csv"))


def tidy(ax, dim="y"):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis=dim,color="#e2e8f0",linewidth=.65)
    ax.set_axisbelow(True)


def save(fig, name):
    for kind in ("pdf","png"):
        fig.savefig(FIG / f"{name}.{kind}",dpi=220,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def timeline(history,actions,performance):
    data = history[(history.suite=="core") & (history.scenario==NOMINAL)]
    fig, axes = plt.subplots(3,1,figsize=(9.0,5.8),sharex=True,layout="constrained",
                             gridspec_kw={"height_ratios":[1,1,.6]})
    nominal = performance[performance.suite.eq("core") & performance.scenario.eq(NOMINAL)].set_index("method")
    for mode in ("fixed","rolling"):
        view = data[data.method==mode]
        for ax, port, label in zip(axes[:2],["1","10"],
                                      ["Anacortes · vehicles","Friday Harbor · vehicles"]):
            ax.step(view.minute/60,view[f"cars_{port}"],where="post",color=COLORS[mode],
                    lw=1.65,label=mode.capitalize())
            confirmed = nominal.loc[mode,f"confirmed_{port}"]
            if pd.notna(confirmed):
                ax.axvline(confirmed/60,color=COLORS[mode],lw=.9,linestyle="--",alpha=.72)
            ax.set_ylabel(label)
    select = actions[(actions.suite=="core") & (actions.scenario==NOMINAL) &
                     (actions.method=="rolling")]
    edits = select[select.action.str.startswith(("retime","reassign","normal"))]
    hires = select[select.action.str.startswith("hire")]
    axes[2].scatter(edits.minute/60,np.ones(len(edits)),c=BLUE,s=16,label="Schedule revision")
    axes[2].scatter(hires.minute/60,np.full(len(hires),2),c=RED,s=47,marker="D",label="Charter call")
    actual = data[data.method=="rolling"]
    announce = actual[actual.event.fillna("").ne("")]
    axes[2].scatter(announce.minute/60,np.zeros(len(announce)),c="#36435b",s=17,label="Resource notice")
    axes[2].set(yticks=[0,1,2],yticklabels=["Notice","Revision","Call"],
                ylim=(-.5,2.5),xlabel="Hours from study start · dashed lines mark local recovery confirmation",xlim=(24,96))
    for ax in axes:
        tidy(ax)
        ax.axvspan(61,69,color=ORANGE,alpha=.19,lw=0)
    axes[0].legend(loc="upper right",frameon=False,ncol=2)
    save(fig,"01_信息揭示与调度时间线")


def matrix(paired):
    core = paired[paired.suite=="core"].copy()
    cmap = LinearSegmentedColormap.from_list("warm_cool",[RED,"#fafafa",BLUE])
    fig,axes = plt.subplots(1,2,figsize=(9.3,3.85),layout="constrained")
    keys = ["wait_saved","net2"]
    for ax,key,label,scale in zip(axes,keys,["Waiting saved (person-hours)","2× net benefit gain ($1,000)"],[1,1000]):
        core["demand"] = core.scenario.str.split("_").str[0]
        core["repair"] = core.scenario.str.split("_").str[1]
        grid = core.pivot(index="demand",columns="repair",values=key).reindex(
            index=["D10","D30","D50"],columns=["R18","R24","Rdiff"])/scale
        upper = max(1,numeric_max(grid))
        mesh = ax.imshow(grid,aspect="auto",cmap=cmap,
                         norm=TwoSlopeNorm(vmin=-upper,vcenter=0,vmax=upper))
        for i,j in np.ndindex(grid.shape):
            z = grid.iat[i,j]
            if np.isfinite(z):
                ax.text(j,i,f"{z:,.0f}",ha="center",va="center",
                        color="white" if abs(z)/upper>.70 else "#17243c")
        ax.set(xticks=[0,1,2],xticklabels=["Early","Nominal","Staggered"],
               yticks=[0,1,2],yticklabels=["Low","Nominal","Tidal peak"],xlabel="Repair profile")
        ax.set_title(label,fontsize=10,loc="left",pad=8)
        fig.colorbar(mesh,ax=ax,shrink=.83,pad=.02)
    save(fig,"02_九格固定滚动配对收益")


def numeric_max(df):
    values = np.asarray(df,dtype=float)
    return np.nanmax(np.abs(values)) if np.isfinite(values).any() else 0


def reliability(groups):
    main = groups[groups.suite.eq("core")]
    core = main[main.origin.eq("all")]
    fig,axes = plt.subplots(1,2,figsize=(9.5,3.6),layout="constrained",
                           gridspec_kw={"width_ratios":[1.2,1]})
    for i,method in enumerate(("fixed","rolling")):
        for j,mode in enumerate(("walk","car")):
            values = core[(core.method==method) & (core["mode"]==mode)]
            for k,t in enumerate((60,120,240)):
                rates = 100*values[f"within_{t}"]/values[f"eligible_{t}"]
                y = (1-j)*4+(2-k)+(i-.5)*.19
                axes[0].plot([rates.min(),rates.max()],[y,y],color=COLORS[method],lw=2)
                axes[0].scatter(rates.min(),y,color=COLORS[method],s=24,
                                label=method.capitalize() if j==0 and k==0 else None)
    axes[0].set(yticks=[6,5,4,2,1,0],
                yticklabels=["Walk · 60 min","Walk · 120 min","Walk · 240 min",
                             "Car · 60 min","Car · 120 min","Car · 240 min"],
                xlabel="First boarding by threshold (%)",xlim=(0,102))
    tidy(axes[0],"x")
    axes[0].legend(frameon=False,loc="upper left",fontsize=8)
    ports = {"1":"Anacortes","10":"Friday Harbor","13":"Lopez","15":"Orcas","18":"Shaw"}
    sub = main[main.method.eq("rolling") & main.origin.isin(ports)].copy()
    sub["rate"] = 100 * sub.within_240 / sub.eligible_240
    lower = sub.groupby(["origin","mode"]).rate.min().unstack().reindex(ports)
    for i,(mode,label,color) in enumerate((("walk","Walk-on",BLUE),("car","With vehicle",RED))):
        bars = axes[1].barh(np.arange(len(ports))+(i-.5)*.32,lower[mode],height=.28,
                            color=color,label=label)
        axes[1].bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
    axes[1].set(yticks=range(len(ports)),yticklabels=list(ports.values()),
                xlabel="Lowest first-boarding rate within 240 min (%)",xlim=(0,110))
    axes[1].set_title("Rolling policy · nine main cases",loc="left",fontsize=9)
    axes[1].legend(frameon=False,loc="lower left",bbox_to_anchor=(0,1.08),ncol=2,fontsize=8)
    axes[1].invert_yaxis()
    tidy(axes[1],"x")
    save(fig,"03_分群可靠性与社区覆盖")


def calls(quotes,paired):
    view = quotes[quotes.suite.eq("wait_one_round") & quotes.scenario.eq(NOMINAL) &
                  quotes.action.eq("hire:F:10:2") & quotes.ceiling.notna() &
                  quotes.minute.isin([1680,1800,1890])].sort_values("minute")
    fig,axes = plt.subplots(1,2,figsize=(9.2,3.7),layout="constrained")
    if not view.empty:
        slots = np.arange(len(view))
        upper = np.minimum(view.ceiling,view.quote+view.nb1)/1000
        ask = view.quote/1000
        axes[0].scatter(slots-.10,upper,s=34,color=BLUE,label="Dual-gate ceiling")
        axes[0].scatter(slots+.10,ask,s=28,color=RED,label="Candidate quote")
        for i,(cap,price) in enumerate(zip(upper,ask)):
            axes[0].annotate(f"{cap:.1f}",(i-.10,cap),xytext=(-4,-9),textcoords="offset points",
                             ha="right",va="center",color=BLUE,fontsize=8)
            axes[0].annotate(f"{price:.1f}",(i+.10,price),xytext=(0,9),textcoords="offset points",
                             ha="left",va="center",color=RED,fontsize=8)
        axes[0].set(xticks=slots,xticklabels=["04:00\n1× fails","06:00\nPasses","07:30\nBoth fail"],
                    xlim=(-.60,2.74),ylim=(0,210))
        axes[0].legend(frameon=False,loc="center left",fontsize=8)
    axes[0].set(xlabel="Day 2 (PDT) · 07:30 is the deferred-call replay",ylabel="F contract amount ($1,000)")
    groups = paired[(paired.suite=="pressure") | (paired.suite=="core") & (paired.scenario==NOMINAL)].copy()
    groups = groups.sort_values("wait_saved")
    axes[1].barh(np.arange(len(groups)),groups.wait_saved,color=np.where(groups.wait_saved>=0,BLUE,RED))
    axes[1].set(yticks=np.arange(len(groups)),yticklabels=groups.scenario.str.replace("_"," "),
                xlabel="Rolling waiting savings (person-hours)")
    tidy(axes[0])
    tidy(axes[1],"x")
    save(fig,"04_调用报价与压力测试")


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.unicode_minus":False})
    paired = load("固定与滚动对照")
    timeline(load("状态时序"),load("逐决策日志"),load("分情景绩效"))
    matrix(paired)
    reliability(load("分群服务承诺"))
    calls(load("报价轨迹"),paired)


if __name__=="__main__":
    main()
