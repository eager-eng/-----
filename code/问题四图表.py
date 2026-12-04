"""Paper figures for Q4. Every panel reads a saved simulation table."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "问题四计算结果"
UPSTREAM = ROOT / "outputs" / "问题三计算结果"
FIG = ROOT / "figures" / "问题四计算结果"
BLUE, LIGHT, RED, GOLD, INK = "#4573B4", "#9DC7DD", "#D73221", "#FCB777", "#233249"
COLORS = {"0":"#8493A3","F":RED,"P1":"#6491C1","P2":"#367DB0",
          "P1+P2":"#D2EDF2","F+P1":"#E48070","F+P2":"#CB673D","F+P1+P2":GOLD}
PORT = {"1":"Anacortes","10":"Friday Harbor","13":"Lopez","15":"Orcas","18":"Shaw"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,"axes.labelcolor":INK,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B5BFC7",
                     "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,"figure.dpi":125})


def read(name, root=DATA):
    with (root/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def number(r,k):
    return float(r[k])


def finish(fig, name):
    FIG.mkdir(parents=True,exist_ok=True)
    for kind in ("pdf","png"):
        fig.savefig(FIG/(name+"."+kind),dpi=210,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def panel(ax,letter):
    ax.text(-.11,1.035,letter,transform=ax.transAxes,fontweight="bold",fontsize=11,va="bottom")


def frontier(meta):
    rows=read("采购候选全表")
    front=read("预算有效前沿")
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    for w,ax in enumerate(axes,1):
        for key, color in COLORS.items():
            candidates=[r for r in rows if r["combo"]==key and r["acceptable"]=="True"]
            if candidates:
                ax.scatter([number(r,"cost")/1000 for r in candidates],[number(r,f"g{w}")/1000 for r in candidates],
                           s=16,c=[color],alpha=.52,edgecolor="none")
        ff=[r for r in front if int(r["weight"])==w]
        ax.plot([number(r,"cost")/1000 for r in ff],[number(r,f"g{w}")/1000 for r in ff],
                lw=1.4,color=INK)
        r=meta["selected"][str(w)]
        ax.scatter(r["cost"]/1000,r[f"g{w}"]/1000,marker="*",s=135,c=RED,edgecolor="white",
                   linewidth=.65,zorder=5)
        ax.axline((0,0),slope=1/20,color="#718095",ls="--",lw=.9)
        ax.set(xlabel="Additional cost (thousand USD)",ylabel="Savings (thousand generalized person-hours)")
        ax.text(.03,.95,f"Waiting and access weight: {w}×",transform=ax.transAxes,va="top",fontsize=9)
        ax.grid(alpha=.17)
        panel(ax,"ab"[w-1])
    axes[1].legend(handles=[Patch(color=color,label=k) for k,color in COLORS.items()]+
                   [Line2D([0],[0],ls="--",color="#718095",label="Break-even")],
                   loc="lower right",fontsize=7,ncol=2,frameon=True)
    finish(fig,"01_成本效果前沿")


def queues(meta):
    best=meta["selected"]["2"]
    choices=read("采购组合对照")
    choices=[r for r in choices if r["weight"]=="2" and r["search_status"]=="feasible"]
    traces=read("队列15分钟时序")
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout="constrained")
    a=axes[0,0]
    y=np.arange(len(choices))
    wa=[number(r,"walk_wait_saved")/1000 for r in choices]
    ca=[number(r,"car_wait_saved")/1000 for r in choices]
    a.barh(y-.17,wa,.29,color=BLUE,label="Walk-on")
    a.barh(y+.17,ca,.29,color=RED,label="Vehicle-dependent")
    a.set(yticks=y,yticklabels=[r["combo"] for r in choices],xlabel="Waiting saved (thousand person-hours)")
    a.invert_yaxis()
    a.axvline(0,color=INK,lw=.8)
    a.legend(frameon=False,fontsize=8)
    panel(a,"a")
    for j,(ax,port,mode,unit) in enumerate(((axes[0,1],"10","car","cars"),
                                          (axes[1,0],"1","car","cars"),
                                          (axes[1,1],"1","walk","people")),1):
        for sid,color,style,label in (("B-000",BLUE,"--","B · no charter"),(best["id"],RED,"-","2× recommendation")):
            values=[r for r in traces if r["scenario"]==sid and r["port"]==port and r["mode"]==mode]
            ax.plot([number(r,"minute")/60 for r in values],[number(r,"queue") for r in values],
                    lw=1.15,ls=style,color=color,label=label)
        ax.axvspan(24,48,color=LIGHT,alpha=.18)
        ax.axvspan(61,69,color=GOLD,alpha=.26)
        ax.set(xlim=(24,96),xticks=[24,36,48,60,72,84,96],xlabel="Elapsed hours",
               ylabel=f"{PORT[port]} queue ({unit})")
        ax.grid(alpha=.14)
        panel(ax,"abcd"[j])
    axes[0,1].legend(frameon=False,fontsize=8)
    finish(fig,"02_分群与恢复")


def deployment(meta):
    best=meta["selected"]["2"]
    ident=best["id"]
    sails=[r for r in read("逐班备用船部署") if r["id"]==ident]
    contracts=[r for r in read("合同与计费") if r["id"]==ident]
    berth=[r for r in read("备用泊位与接驳") if r["id"]==ident]
    fig,axes=plt.subplots(2,1,figsize=(10,5.4),height_ratios=(3,2),layout="constrained")
    start=max(0,min((number(r,"call_min")/60 for r in contracts),default=24)-1)
    end=min(96,max((number(r,"release_min")/60 for r in contracts),default=72)+1)
    pos={k:i for i,k in enumerate(PORT)}
    for r in read("各策略船舶时空",UPSTREAM):
        if r["scenario"]=="B":
            axes[0].plot([number(r,"depart")/60,number(r,"arrive")/60],[pos[r["origin"]],pos[r["destination"]]],
                         c="#A5B1BE",lw=.65,alpha=.55,zorder=1)
    for r in sails:
        axes[0].plot([number(r,"depart")/60,number(r,"arrive")/60],[pos[r["origin"]],pos[r["destination"]]],
                     c=COLORS[r["vessel"]],lw=2,ls="--" if r["empty"]=="True" else "-",
                     marker=".",zorder=3)
    for r in contracts:
        axes[0].axvspan(number(r,"call_min")/60,number(r,"ready_min")/60,color=GOLD,alpha=.28)
    axes[0].set(xlim=(start,end), yticks=list(pos.values()), yticklabels=list(PORT.values()),
                xlabel="Elapsed hours",ylim=(-.4,4.4))
    axes[0].legend(handles=[Line2D([],[],c="#A5B1BE",label="B sailings"),Patch(facecolor=GOLD,alpha=.35,label="Mobilization")]+
                   [Line2D([],[],c=COLORS[r["vessel"]],lw=2,label=r["vessel"]) for r in contracts],
                   frameon=False,ncol=4,loc="upper right")
    keys=sorted({(r["port"],r["berth"]) for r in berth})
    seen=defaultdict(list)
    for r in read("船链与泊位日历",UPSTREAM):
        if r["scenario"]=="B":
            seen[r["port"],r["berth"]].append((number(r,"start_min")/60,max(1,number(r,"end_min")-
                                                                         number(r,"start_min"))/60))
    for i,key in enumerate(keys):
        axes[1].broken_barh(seen[key],(i-.25,.50),facecolors="#C4CFD9")
        for r in berth:
            if (r["port"],r["berth"])==key:
                lo,hi=number(r,"start")/60,number(r,"end")/60
                axes[1].broken_barh([(lo,hi-lo)],(i-.27,.54),facecolors=COLORS[r["vessel"]],alpha=.9)
    axes[1].set(xlim=(start,end),yticks=list(range(len(keys))),
                yticklabels=[f"{PORT[p]} · {b}" for p,b in keys],xlabel="Elapsed hours")
    axes[1].grid(axis="x",alpha=.17)
    panel(axes[0],"a")
    panel(axes[1],"b")
    finish(fig,"03_逐船逐泊位部署")


def robustness(meta):
    matrix=read("相对价格翻转矩阵")
    stress=read("敏感性")
    best=meta["selected"]["2"]["id"]
    factors=sorted({number(r,"f_factor") for r in matrix})
    categories=list(COLORS)
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),width_ratios=(1,1,1.25),layout="constrained")
    for w,ax in enumerate(axes[:2],1):
        data=np.zeros((len(factors),len(factors)))
        for r in matrix:
            if int(r["weight"])==w:
                x=factors.index(number(r,"f_factor"))
                y=factors.index(number(r,"pof_factor"))
                data[y,x]=categories.index(r["combo"])
                ax.text(x,y,r["combo"],ha="center",va="center",fontsize=7,
                        color="white" if r["combo"] in {"F","P2","F+P2"} else INK)
        ax.imshow(data,vmin=-.5,vmax=len(categories)-.5,cmap=ListedColormap(list(COLORS.values())),origin="lower")
        ax.set(xticks=list(range(len(factors))),yticks=list(range(len(factors))),xticklabels=factors,
               yticklabels=factors,xlabel="Vehicle ferry quote multiplier",ylabel="Passenger boat quote multiplier")
        ax.set_title(f"{w}× valuation",fontsize=9)
        panel(ax,"ab"[w-1])
    cases=("base","mobilize_slow","FH_road_interface","ANA_no_WSF","clear_6","crew_minus_one",
           "price_250","day_tidal","patience_120")
    names=("Base","Late mobilization","Friday Harbor denied","Anacortes WSF denied","Longer clearance",
           "One crew team fewer","2.5× quotes","Tidal day peak","120 min patience")
    indexed={r["scenario"]:r for r in stress if r["id"]==best and r["phase"]=="after"}
    data=[(n,number(indexed[k],"nb2")/1000) for k,n in zip(cases,names) if k in indexed]
    ax=axes[2]
    y=np.arange(len(data))
    ax.barh(y,[v for n,v in data],color=[BLUE if v>=0 else RED for n,v in data],height=.61)
    ax.set(yticks=y,yticklabels=[n for n,v in data],xlabel="Net benefit at 2× (thousand USD)")
    ax.axvline(0,color=INK,lw=.7)
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.17)
    panel(ax,"c")
    finish(fig,"04_报价翻转与压力")


if __name__=="__main__":
    info=json.loads((DATA/"运行摘要.json").read_text(encoding="utf-8"))
    for draw in (frontier,queues,deployment,robustness):
        draw(info)
