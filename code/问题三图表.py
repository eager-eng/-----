"""Vector figures for Q3, built exclusively from the exported result tables."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict

import 问题三 as q3

OUT = q3.q1.ROOT / "figures" / "问题三计算结果"
WARM, COOL, BLUE, DARK = "#D73221", "#367DB0", "#26518B", "#252B33"
FLEET = dict(zip(q3.SHIPS, ("#4573B4", "#9DC7DD", "#D73221", "#E48070")))
TAGS = {"S0": "#707780", "S0+": "#9DC7DD", "A": "#D73221", "B": BLUE, "R": BLUE}
SHORT = {"1": "Anacortes", "10": "Friday Harbor", "13": "Lopez", "15": "Orcas", "18": "Shaw"}
FAMILIES = {"C1": "Deadhead", "C2": "Single berth", "C3": "Donor route", "C4": "Added stops"}

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": DARK,
                     "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK,
                     "legend.frameon": False})


def read(name):
    with (q3.OUT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def displayed_strategies():
    with (q3.OUT / "运行摘要.json").open(encoding="utf-8") as file:
        recommended = json.load(file)["recommended"]
    labels = {tag: tag for tag in TAGS}
    if recommended in labels and recommended != "R":
        labels[recommended] = f"{recommended} (Rec.)"
        del labels["R"]
        return labels, recommended
    return labels, "R"


def timetables():
    data = read("各策略船舶时空")
    berth_data = read("船链与泊位日历")
    order = ["1", "13", "18", "15", "10"]
    axis = {p: j for j, p in enumerate(order)}
    fig, panes = plt.subplots(3, 2, figsize=(13, 8.5), sharex="col", gridspec_kw={"width_ratios": [2.2, 1]})
    for (left, right), name in zip(panes, ("S0", "S0+", "R")):
        left.axvspan(24, 48, color="#D2EDF2", alpha=.6, lw=0)
        left.axvspan(61, 69, color="#E48070", alpha=.17, lw=0)
        left.set_xlim(24, 96)
        left.set_ylabel(name, fontweight="bold")
        left.set_xticks(range(24, 97, 12))
        left.set_yticks(list(axis.values()), [SHORT[k] for k in order])
        left.grid(axis="y", alpha=.18)
        for r in data:
            if r["scenario"] != name:
                continue
            a, b = float(r["depart"]) / 60, float(r["arrive"]) / 60
            if b <= 24 or a >= 96:
                continue
            empty = r["empty"] == "1"
            left.plot((a, b), (axis[r["origin"]], axis[r["destination"]]), color=FLEET[r["ship"]],
                      linestyle="--" if empty else "-", lw=1.05, alpha=.68 if empty else .9)
        right.axvspan(61, 69, color="#E48070", alpha=.17, lw=0)
        right.set_xlim(59.5, 72)
        right.set_yticks((1, 2, 3, 4), ("Main 1", "Main 2", "Tie-up 3", "Tie-up 4"))
        right.invert_yaxis()
        right.grid(axis="y", alpha=.18)
        for r in berth_data:
            if r["scenario"] != name or r["port"] != "1":
                continue
            start, end = float(r["start_min"]) / 60, max(float(r["end_min"]), float(r["start_min"])+1) / 60
            y = int(r["berth"])
            if 59.5 <= end and start <= 72:
                right.barh(y, end - start, left=start, height=.56, color=FLEET[r["ship"]], linewidth=0)
    panes[-1, 0].set_xlabel("Hours from start of 96-hour window")
    panes[-1, 1].set_xlabel("Hours from start of window")
    panes[0, 0].set_title("Sailing and deadhead movements", loc="left", fontsize=10)
    panes[0, 1].set_title("Anacortes berth assignments", loc="left", fontsize=10)
    handles = [Line2D([0], [0], color=c, label=v) for v, c in zip(("Chelan", "Tillikum", "Yakima", "Samish"), FLEET.values())]
    handles += [Line2D([0], [0], color=DARK, linestyle="--", label="Deadhead")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.012))
    fig.tight_layout(rect=(0, 0, 1, .965))
    write(fig, "01_班表与泊位时空")


def policy():
    cases = read("策略对比")
    sweep = read("间隔政策扫描")
    coverage = read("社区保底与断档")
    labels, recommended = displayed_strategies()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    offsets = {"A": (4, 5), "B": (5, 6), "S0": (5, 7), "S0+": (6, -11), "R": (5, 11)}
    for r in cases:
        k = r["scenario"]
        if k not in labels:
            continue
        a, b = float(r["person_hours"]), float(r["halfday_void"])
        axes[0].scatter(a / 1000, b, marker="D" if k == recommended else "o", s=50, color=TAGS[k])
        axes[0].annotate(labels[k], (a / 1000, b), xytext=offsets[k], textcoords="offset points")
    axes[0].set_xlabel("Passenger queue-hours (thousands)")
    axes[0].set_ylabel("Uncovered OD × mode × half-day cells")
    axes[0].set_title("(a) Realized policy comparison", loc="left")
    points = defaultdict(set)
    for row in sweep:
        y = row.get("lower_bound_gap") or row.get("worst_gap_min")
        if row["threshold"] != "inf" and y:
            key = float(row["threshold"]), float(y), row["status"]
            points[key].add(row["strategy"])
    for (limit, gap, status), strategies in sorted(points.items()):
        if len(strategies) == 2:
            color, marker = WARM if "infeasible" in status else COOL, "x"
        else:
            strategy = next(iter(strategies))
            color, marker = TAGS[strategy], "o" if strategy == "A" else "s"
        axes[1].scatter(limit, gap, color=color, marker=marker, s=40)
    if points:
        lower, upper = min(key[0] for key in points), max(key[0] for key in points)
        axes[1].plot((lower - 10, upper + 10), (lower - 10, upper + 10), "--", color="#808891", lw=1)
        axes[1].set_xticks(sorted({key[0] for key in points}))
    witness = next((r for r in sweep if r["status"] == "optimistic_union_infeasible"
                    and r.get("witness_origin") and r.get("witness_destination")), None)
    if witness:
        origin, destination = (SHORT[witness[k]] for k in ("witness_origin", "witness_destination"))
        mode = "vehicles" if witness["witness_mode"] == "car" else "walk-on"
        caption = (f"Day {witness['witness_day']}: {origin} → {destination} ({mode})\n"
                   f"No eligible sailing in the {witness['lower_bound_gap']}-min window")
        axes[1].text(.03, .82, caption, transform=axes[1].transAxes, va="top", fontsize=8, color=DARK)
    axes[1].set_xlabel("Policy cap on service gap (min)")
    axes[1].set_ylabel("Worst gap or optimistic lower bound (min)")
    axes[1].set_title("(b) Gap limits versus available service", loc="left")
    for tag in labels:
        subset = [r for r in coverage if r["scenario"] == tag and r["mode"] == "car"]
        total = sum(int(r["demand_people"]) for r in subset)
        unserved = sum(int(r["not_boarded_in_period"]) for r in subset)
        axes[2].bar(labels[tag], 100 * unserved / max(total, 1), color=TAGS[tag], width=.6,
                    hatch="//" if tag == recommended else None, edgecolor="white", linewidth=.5)
    axes[2].set_xlabel("Schedule")
    axes[2].set_ylabel("Vehicle-party riders not boarded in period (%)")
    axes[2].set_title("(c) Actual boarding within service cells", loc="left")
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    write(fig, "02_效率与社区保底")


def transfer():
    effects = read("分方向旅程得失")
    labels, recommended = displayed_strategies()
    by_od = defaultdict(float)
    by_case = defaultdict(lambda: [0., 0.])
    for r in effects:
        dt = float(r["delta_person_minutes"]) / 60
        by_case[r["scenario"]][dt > 0] += abs(dt)
        if r["scenario"] == "R":
            by_od[r["origin"], r["destination"], r["mode"]] += dt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [0.8, 1.4]})
    case_order = [s for s in labels if s != "S0"]
    for i, label in enumerate(case_order):
        gain, loss = by_case[label]
        left.barh(i, gain / 1000, color=COOL)
        left.barh(i, -loss / 1000, color=WARM)
        left.scatter((gain - loss) / 1000, i, c=DARK, marker="D", s=24, zorder=5)
    left.set_yticks(range(len(case_order)), [labels[s] for s in case_order])
    left.invert_yaxis()
    left.set_xlabel("Local savings (+) and losses (−), thousand passenger-hours")
    left.set_title("(a) Matched local gains and losses versus S0", loc="left")
    keys = sorted(by_od, key=lambda k: -abs(by_od[k]))[:12]
    keys.sort(key=lambda k: by_od[k])
    od_labels = [f"{SHORT[o]} → {SHORT[d]} · {'vehicle' if m == 'car' else m}" for o, d, m in keys]
    values = [by_od[k] / 1000 for k in keys]
    right.barh(od_labels, values, color=[COOL if v < 0 else WARM for v in values])
    right.invert_yaxis()
    right.set_xlabel(f"Change under {labels[recommended]}, thousand passenger queue-hours")
    right.set_title("(b) Largest directed changes by original journey", loc="left")
    for ax in (left, right):
        ax.axvline(0, color=DARK, lw=.9)
        ax.grid(axis="x", alpha=.18)
    left.legend(handles=[Line2D([0], [0], marker="D", color=DARK, linestyle="none", label="Net saving")],
                loc="lower right")
    fig.tight_layout()
    write(fig, "03_调入收益与调出损失")


def sensitivities():
    alternatives = read("反效果")
    sensitivity = read("敏感性")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2),
                                      gridspec_kw={"width_ratios": [1, 1]})
    for i, family in enumerate(FAMILIES):
        subset = [r for r in alternatives if r["family"] == family]
        for j, r in enumerate(subset):
            v = float(r["delta_person_hours"]) / 1000
            woven = ((j * 7) % 13 - 6) / 65
            left.scatter(v, i + woven, c=WARM if v > 0 else COOL, alpha=.75, s=24)
    left.set_yticks(range(len(FAMILIES)), list(FAMILIES.values()))
    left.invert_yaxis()
    left.set_xlabel("Change versus paired reference (thousand queue-hours)")
    left.set_title("(a) Tested actions and sign reversals", loc="left")
    grouped = defaultdict(list)
    for row in sensitivity:
        grouped[row["scenario"]].append(row)
    show = []
    for rows in grouped.values():
        selected = next((r for r in rows if r["status"] == "replayed"), rows[-1])
        fixed_certified = all(r["status"] != "fixed_calendar_not_certified" for r in rows)
        show.append((selected, fixed_certified))
    for i, (r, fixed_certified) in enumerate(show):
        if r["status"] != "replayed":
            right.scatter(0, i, facecolors="white", edgecolors=WARM, s=23, zorder=3)
            note = "No admissible replan"
        else:
            saved = float(r["saved_hours"]) / 1000
            replan = r["kind"] == "bounded_replan"
            right.barh(i, saved, color=WARM if saved < 0 else BLUE if replan else COOL,
                       hatch="//" if replan else None, edgecolor="white", linewidth=.5)
            if saved == 0:
                right.scatter(0, i, color=BLUE, marker="D", s=19, zorder=3)
                note = "0 (bounded replan)"
            elif not fixed_certified:
                note = "Bounded replan"
            else:
                continue
        x = max(0, float(r["saved_hours"] or 0) / 1000)
        right.annotate(note, (x, i), xytext=(7, 0), textcoords="offset points",
                       va="center", fontsize=7.5)
    names = {
        "demand_080": "Demand −20%", "demand_120": "Demand +20%",
        "patience_120": "Patience 120 min", "patience_240": "Patience 240 min",
        "tide_daypeaks": "Tidal / daytime peaks", "tier_daypeaks": "Tier / daytime peaks",
        "anacortes_early": "Earlier closure", "lopez_single": "Lopez closure",
        "clearance_3": "+3 min clearance", "restricted_mooring": "Restricted tie-up",
        "turn_3": "+3 min turnaround", "turn_5": "+5 min turnaround", "crew_budget_15": "Crew window",
        "strict_fit": "Tighter berth fit", "closure_notice": "Late closure notice", "sailing_110_new_legs": "New sailing +10%",
    }
    right.set_yticks(range(len(show)), [names.get(r["scenario"], r["scenario"]) for r, _ in show], fontsize=8)
    right.invert_yaxis()
    right.set_xlabel("Saving versus matched S0 (thousand queue-hours)")
    right.set_title("(b) Demand and operating sensitivity", loc="left")
    for ax in (left, right):
        ax.axvline(0, color=DARK, lw=.9)
        ax.grid(axis="x", alpha=.18)
    fig.tight_layout()
    write(fig, "04_反事实逆转与稳健性")


if __name__ == "__main__":
    timetables()
    policy()
    transfer()
    sensitivities()
