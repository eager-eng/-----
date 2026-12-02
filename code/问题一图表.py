"""Create the paper figures from Q1's saved result tables."""

from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from 问题一 import COMMON, PORTS, ROOT, OUTPUT, read_csv

DESTINATION = ROOT / "figures" / "问题一计算结果"
WALK = "#367DB0"
WALK_LIGHT = "#9DC7DD"
VEHICLE = "#D73221"
VEHICLE_LIGHT = "#FCB777"
GREEN = "#3D9F3C"
SHIP = {"Chelan":"#D73221","Tillikum":"#367DB0","Yakima":"#3D9F3C","Samish":"#E69545"}
PORT_ORDER = ("1","13","18","15","10")
DAY_TICKS = [0,24,48,72,96]
DAY_LABELS = ["Fri 00", "Sat 00", "Sun 00", "Mon 00", "Tue 00"]


def save(fig,name):
    fig.savefig(DESTINATION/(name+".pdf"),bbox_inches="tight")
    fig.savefig(DESTINATION/(name+".png"),dpi=210,bbox_inches="tight")
    plt.close(fig)


def timetable():
    rows=read_csv(OUTPUT/"四船时空图数据.csv")
    fig,ax=plt.subplots(figsize=(10,3.05),layout="constrained")
    y={port:i for i,port in enumerate(PORT_ORDER)}
    for ship,color in SHIP.items():
        parts=[[(int(r["departure"])/60,y[r["origin"]]),(int(r["arrival"])/60,y[r["destination"]])]
               for r in rows if r["ship"]==ship]
        ax.add_collection(LineCollection(parts,colors=color,linewidths=0.95,alpha=0.8))
    ax.set(xlim=(0,96),ylim=(-0.23,4.23),xticks=DAY_TICKS,xticklabels=DAY_LABELS,
           yticks=list(y.values()),yticklabels=[PORTS[i] for i in y],xlabel="Reference time (PDT)")
    ax.grid(alpha=0.28)
    ax.legend(handles=[Line2D([0],[0],color=color,label=ship) for ship,color in SHIP.items()],
              ncols=4,loc="lower center",bbox_to_anchor=(0.5,1),frameon=False)
    save(fig,"01_四船时空运行")


def queues():
    rows=read_csv(OUTPUT/"队列15分钟峰值.csv")
    fig,axes=plt.subplots(2,1,figsize=(9,4.55),sharex=True,layout="constrained")
    cmap_walk=LinearSegmentedColormap.from_list("walk",["#F5FAFF",WALK_LIGHT,WALK,"#184566"])
    cmap_veh=LinearSegmentedColormap.from_list("vehicle",["#FFF8F3",VEHICLE_LIGHT,"#E48070",VEHICLE,"#80180E"])
    for ax,field,scheme,name in ((axes[0],"walk_people",cmap_walk,"Walk-on passengers"),
                                  (axes[1],"vehicles",cmap_veh,"Vehicles")):
        matrix=np.zeros((len(PORTS),384))
        for row in rows:
            matrix[PORT_ORDER.index(row["port"]),int(row["minute"])//15]=int(row[field])
        image=ax.imshow(matrix,interpolation="nearest",aspect="auto",cmap=scheme,extent=(0,96,4.5,-0.5))
        ax.set(yticks=range(5),yticklabels=[PORTS[i] for i in PORT_ORDER],xticks=DAY_TICKS,xticklabels=DAY_LABELS)
        for day in DAY_TICKS[1:-1]:
            ax.axvline(day,color="#475569",alpha=0.45,linewidth=0.6)
        fig.colorbar(image,ax=ax,shrink=0.9,label=f"{name} / 15-min peak")
    axes[1].set_xlabel("Reference time (PDT)")
    save(fig,"02_码头队列热图")


def service():
    metrics={(row["scenario"],row["mode"]):row for row in read_csv(OUTPUT/"分群绩效.csv")
             if row["population"]=="new" and row["mode"]!="all"}
    matched={row["mode"]:row for row in read_csv(OUTPUT/"等待分解_分群对照.csv")
             if row["sample"]=="common_od_day_period"}
    names=["Walk-on","Vehicle party"]
    colors=[WALK,VEHICLE]
    fig,axes=plt.subplots(1,3,figsize=(11.5,2.8),layout="constrained")
    y=np.arange(2)
    for i,(mode,color) in enumerate(zip(("walk","car"),colors)):
        row=metrics["baseline",mode]
        rate=100*float(row["completion_rate"])
        axes[0].barh(i,rate,0.56,color=color)
        axes[0].text(rate-2,i,f"{rate:.2f}%",color="white",va="center",ha="right",weight="bold")
        reference=float(matched[mode]["reference_mean"])
        observed=float(matched[mode]["observed_mean"])
        axes[1].barh(i-0.16,reference,0.26,color=color,alpha=0.45)
        axes[1].barh(i+0.16,observed,0.26,color=color)
        for mean,offset in ((reference,-0.16),(observed,0.16)):
            axes[1].annotate(f"{mean:.1f}",(mean,i+offset),xytext=(4,0),textcoords="offset points",va="center")
        for scenario,offset,marker in (("baseline",-0.14,"D"),("efficient_walk_anchors",0.14,"o")):
            p90=float(metrics[scenario,mode]["p90_window_wait_minutes"])
            axes[2].plot(p90,i+offset,marker=marker,linestyle="",color=color,markersize=5)
            axes[2].annotate(f"{p90:.0f}",(p90,i+offset),xytext=(6,0),textcoords="offset points",va="center")
    axes[0].set(xlim=(0,100),xlabel="Journeys completed by 96 h (%)",yticks=y,yticklabels=names)
    axes[1].set(xlim=(0,75),xlabel="Matched mean wait (min)",yticks=y,yticklabels=[])
    axes[1].legend(handles=[Line2D([0],[0],color="#788493",alpha=0.45,linewidth=5,label="Reference"),
                            Line2D([0],[0],color="#788493",linewidth=5,label="Simulated")],
                   loc="lower center",bbox_to_anchor=(0.5,1),frameon=False,ncols=2)
    axes[2].set(xlim=(0,142),xlabel="Observed 90th percentile (min)",yticks=y,yticklabels=[])
    axes[2].legend(handles=[Line2D([0],[0],color="#3D4856",marker="D",linestyle="",label="Baseline"),
                            Line2D([0],[0],color="#3D4856",marker="o",linestyle="",label="Filtered walk-on anchors")],
                   loc="lower center",bbox_to_anchor=(0.5,1),frameon=False,ncols=2)
    for ax in axes:
        ax.set_ylim(-0.45,1.45)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=0.18)
        ax.set_axisbelow(True)
    save(fig,"03_步行携车服务差异")


def diagnostic():
    rows=read_csv(OUTPUT/"代表性微扰与机制对照.csv")
    select={"vessel_representative","tight_transfer","berth_reference","retain_entire_scheduled_turn_condition"}
    rows=[r for r in rows if r["case"] in select]
    fig,ax=plt.subplots(figsize=(7.7,4.0),layout="constrained")
    labels={"tight_transfer":"Tillikum · tight Shaw transfer","berth_reference":"Chelan · no downstream delay",
            "retain_entire_scheduled_turn_condition":"Tillikum · no turnaround recovery"}
    for r in rows:
        x=int(r["affected_departures"])
        y=float(r["change_wait_hours"])
        connection=int(r["change_missed"])
        color=SHIP[r["ship"]]
        ax.scatter(x,y,s=40+5*connection,color=color,alpha=0.7,edgecolor="white",linewidth=0.9)
        offset = {"retain_entire_scheduled_turn_condition":(-7,-15),"berth_reference":(7,-14)}.get(r["case"],(7,6))
        ax.annotate(labels.get(r["case"],r["ship"]),(x,y),xytext=offset,textcoords="offset points",
                    ha="right" if offset[0]<0 else "left",fontsize=8)
    ax.set(xlabel="Additional delayed departures (excluding the injected departure)",
           ylabel="Additional person-hours in queues",ylim=(0,310),xlim=(-0.6,22.2))
    ax.grid(alpha=0.22)
    ax.text(0.01,0.98,"Point area increases with missed transfers",transform=ax.transAxes,va="top",fontsize=8)
    save(fig,"04_晚点传播与旅客后果")


def transfer_witness():
    rows=read_csv(OUTPUT/"代表性失接时间线.csv")
    witness=next(r for r in rows if r["case"]=="tight_transfer")
    geometry={r["gtfs_stop_id"]:(float(r["longitude"]),float(r["latitude"]))
              for r in read_csv(COMMON/"码头与泊位.csv")}
    edges={tuple(sorted((r["origin"],r["destination"]))) for r in read_csv(OUTPUT/"四船时空图数据.csv")}
    fig,(ax,trace)=plt.subplots(1,2,figsize=(9.2,3.1),gridspec_kw={"width_ratios":[1,1.55]},layout="constrained")
    for u,v in sorted(edges):
        x,y=zip(geometry[u],geometry[v])
        on_route=frozenset((u,v)) in {frozenset(("10","18")),frozenset(("1","18"))}
        ax.plot(x,y,color=WALK if on_route else "#CBD5E1",lw=1.8 if on_route else 0.8,zorder=1)
    for p,(x,y) in geometry.items():
        ax.scatter(x,y,color=WALK if p in {"1","10","18"} else "#64748B",s=22,zorder=2)
        shift={"10":(-8,7),"13":(0,-12),"1":(6,0),"18":(-5,8),"15":(0,8)}[p]
        ax.annotate(PORTS[p],(x,y),xytext=shift,textcoords="offset points",ha="right" if p=="10" else "left",
                    va="center",fontsize=8)
    ax.margins(x=0.25,y=0.25)
    ax.set_axis_off()
    def as_datetime(key):
        return datetime.strptime(witness[key],"%Y-%m-%d %H:%M")
    base_arr=as_datetime("original_incoming_arrival")
    origin=base_arr.replace(minute=0)
    def minute(value):
        return (value-origin).total_seconds()/60
    cutoff=minute(as_datetime("actual_cutoff"))
    dep=minute(as_datetime("actual_outgoing_departure"))
    nominal_ready=minute(base_arr+timedelta(minutes=10))
    delayed_ready=minute(as_datetime("actual_transfer_ready"))
    trace.axvline(cutoff,color="#687386",ls="--",lw=1)
    trace.axvline(dep,color="#687386",lw=1)
    trace.text(cutoff,1.82,"Cutoff",ha="center",fontsize=8)
    trace.text(dep,1.6,"Ferry leaves",ha="left",fontsize=8)
    for pos,ready,color in ((1,nominal_ready,GREEN),(0,delayed_ready,VEHICLE)):
        trace.plot([ready-10,ready],[pos,pos],color=color,lw=3,solid_capstyle="round")
        trace.scatter([ready],[pos],color=color,s=28,zorder=3)
    trace.text(delayed_ready,-0.25,f"{witness['people']} miss the reference ferry",ha="right",color=VEHICLE,fontsize=8)
    trace.set(xlim=(10,47),ylim=(-0.48,2.15),yticks=(0,1),yticklabels=("15-min delay","Baseline"),
              xticks=(10,15,20,25,30,35,40,45),xticklabels=[f"12:{m:02d}" for m in (10,15,20,25,30,35,40,45)],
              xlabel="Shaw Island transfer minute (PDT)")
    trace.grid(axis="x",alpha=0.18)
    save(fig,"05_同一连通关系下的失接时间线")


def waiting_by_terminal():
    scenarios = ("baseline", "E2_relax_vehicle")
    rows = {(row["scenario"], row["port"]): row for row in read_csv(OUTPUT/"码头场景汇总.csv")
            if row["scenario"] in scenarios}
    ports = sorted(PORTS, key=lambda port: int(rows["baseline", port]["rank"]))
    walk = np.array([float(rows["baseline", port]["walk_wait_hours"]) for port in ports])
    car = np.array([float(rows["baseline", port]["car_party_wait_people_hours"]) for port in ports])
    walk_relaxed = np.array([float(rows["E2_relax_vehicle", port]["walk_wait_hours"]) for port in ports])
    car_relaxed = np.array([float(rows["E2_relax_vehicle", port]["car_party_wait_people_hours"]) for port in ports])
    car_effect = car - car_relaxed
    y = np.arange(len(ports))

    fig, ax = plt.subplots(figsize=(8.8, 4.0), layout="constrained")
    ax.barh(y-0.16, walk_relaxed, 0.25, color=WALK, label="Walk-on · wait after relaxation")
    ax.barh(y+0.16, car_relaxed, 0.25, color=VEHICLE_LIGHT, label="Vehicle party · wait after relaxation")
    ax.barh(y+0.16, car_effect, 0.25, left=car_relaxed, color=VEHICLE, label="Vehicle party · wait removed")
    assert np.allclose(walk, walk_relaxed) and np.all(car_effect >= 0)
    for position, total, saved in zip(y, car, car_effect):
        if saved > 0:
            ax.annotate(f"{saved:,.0f} h removed", (total, position+0.16),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)

    ax.set(xlim=(0, max(car)*1.12), yticks=y, yticklabels=[PORTS[port] for port in ports],
           xlabel="96-hour waiting (person-hours, including initial passengers)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False, fontsize=8)
    save(fig, "06_分码头分群候渡构成")


if __name__=="__main__":
    DESTINATION.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    timetable()
    queues()
    service()
    diagnostic()
    transfer_witness()
    waiting_by_terminal()
