"""Compile the Q5 result report and English operations brief from archived ledgers."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "问题五计算结果"
REPLAY_ARCHIVE = OUT / "复现归档"
Q4 = ROOT / "outputs" / "问题四计算结果"
REPORT = ROOT / "reports"
BASE = "D30_R24"
PORT = {"1":"Anacortes","10":"Friday Harbor","13":"Lopez","15":"Orcas","18":"Shaw"}


def load(name):
    return pd.read_csv(OUT/f"{name}.csv").rename(columns={"scenario":"case"})


def merge_retries():
    for name in ("补跑_tidal","补跑_failures","补跑_observation","补跑_extra"):
        source = OUT/name
        if not source.is_dir():
            source = REPLAY_ARCHIVE/name
        if not source.is_dir():
            continue
        for item in sorted(source.glob("*.csv")):
            target = OUT/item.name
            new = pd.read_csv(item)
            if target.is_file():
                old = pd.read_csv(target)
                fields = [k for k in ("suite","scenario","method","policy","mode")
                          if k in old and k in new]
                # Group CSV's mode is the passenger mode and appears in both histories.
                replacement = set(map(tuple,new[fields].to_numpy()))
                old = old.loc[[key not in replacement for key in map(tuple,old[fields].to_numpy())]]
                new = pd.concat([old,new],ignore_index=True)
            new.to_csv(target,index=False,encoding="utf-8-sig")
    pairs = load("固定与滚动对照")
    core = pairs[pairs.suite=="core"]
    summary = OUT/"运行摘要.json"
    audit = json.loads(summary.read_text(encoding="utf-8-sig"))
    successful = set(zip(pairs.suite,pairs.case,pairs.policy))
    errors_path = OUT/"运行错误.csv"
    if not errors_path.is_file():
        errors_path = REPLAY_ARCHIVE/"运行错误.csv"
    unresolved = []
    if errors_path.exists():
        errors = pd.read_csv(errors_path)
        unresolved = sorted(set(zip(errors.suite,errors.scenario,errors.policy))-successful)
    audit.update(cases=len(core),worst=float(core.wait_saved.min()),median=float(core.wait_saved.median()),
                 unresolved=unresolved,merged_retries=True)
    summary.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")


def clock(n,local=False):
    if pd.isna(n):
        return "窗内未确认"
    n = int(n)
    if local:
        return f"第 {1+n//1440} 天 {n%1440//60:02d}:{n%60:02d}"
    return f"{n//60:02d}:{n%60:02d}"


def english_clock(n):
    n = int(n)
    return f"{n%1440//60:02d}:{n%60:02d} PDT on Day {1+n//1440}"


def table(headers,rows):
    return "\n".join("| " + " | ".join(map(str,row)) + " |"
                     for row in [headers,["---"]*len(headers),*rows])


def compare(d):
    return table(
        ["情景","固定候渡","滚动候渡","节省人·小时","P90 减少分钟","新增完成","参考失接变化","滚动支出美元","2 倍净增益美元"],
        [(r.case,f"{r.fixed_wait:,.1f}",f"{r.adaptive_wait:,.1f}",f"{r.wait_saved:+,.1f}",
          f"{r.p90_saved:+.0f}",f"{r.completed_gain:+.0f}",f"{-r.missed_reduction:+.0f}",
          f"{r.adaptive_cost:,.0f}",f"{r.net2:+,.0f}") for r in d.itertuples()])


def main():
    audit = json.loads((OUT/"运行摘要.json").read_text(encoding="utf-8-sig"))
    q4_handoff = json.loads((Q4/"Q5备用调用清单.json").read_text(encoding="utf-8-sig"))
    budget = q4_handoff["budget"]
    q4_cost = q4_handoff["thresholds"][0]["total_cost"]
    lopez_options = pd.read_csv(Q4/"Lopez车辆保底对照.csv")
    lopez_cost = lopez_options.loc[lopez_options.acceptable & lopez_options.gap_min.le(480),"cost"].min()
    pairs = load("固定与滚动对照")
    data = load("分情景绩效")
    groups = load("分群服务承诺")
    contracts = load("合同及逐班")
    guards = load("筛选诊断")
    quotes = load("报价轨迹")
    events = load("安全与恢复日志")
    core = pairs[pairs.suite=="core"]
    n = len(core)
    x = core[core.case==BASE].iloc[0]
    nominal = data[(data.suite=="core") & (data.case==BASE)].set_index("method")
    f,a = nominal.loc["fixed"],nominal.loc["rolling"]
    works = contracts[(contracts.suite=="core") & (contracts.case==BASE) & (contracts["mode"]=="rolling")]
    winners = int(core.wait_saved.gt(0).sum())
    cost_winners = [int(core[f"net{i}"].gt(0).sum()) for i in (1,2)]
    worst, best = core.loc[core.wait_saved.idxmin()],core.loc[core.wait_saved.idxmax()]
    median = core.wait_saved.median()
    step = audit["compute"]["step"]
    confirmation = events[events.suite.eq("core") & events.case.eq(BASE) &
                          events.method.eq("rolling") & events.event.eq("recovery_confirmed")]
    q5_recovery = clock(confirmation.minute.min())
    charter = (f"名义格在 **{clock(works.call.min(),True)}** 调用 **{a.charters}**，合同支出 **{a.cost:,.0f} 美元**。"
               if len(works) else "名义格执行既有船滚动排程。")
    detail = table(["指标","固定","滚动"],[
        ("候渡人·小时",f"{f.wait_hours:,.1f}",f"{a.wait_hours:,.1f}"),
        ("车辆候渡车·小时",f"{f.vehicle_hours:,.1f}",f"{a.vehicle_hours:,.1f}"),
        ("累计行程人·小时",f"{f.journey_hours:,.1f}",f"{a.journey_hours:,.1f}"),
        ("P90 分钟",int(f.p90),int(a.p90)),
        ("步行／携车 P90 分钟",f"{f.p90_walk:.0f}／{f.p90_car:.0f}",f"{a.p90_walk:.0f}／{a.p90_car:.0f}"),
        ("新增旅客完成",f"{f.completed:,}／{f.people:,}（{f.completion_rate:.2%}）",
         f"{a.completed:,}／{a.people:,}（{a.completion_rate:.2%}）"),
        ("待运／在途／放弃",f"{f.waiting}／{f.transit}／{f.abandoned}",f"{a.waiting}／{a.transit}／{a.abandoned}"),
        ("人次拒载事件",f"{f.blocked_people:,}",f"{a.blocked_people:,}"),
        ("参考失接",f"{f.missed:,}",f"{a.missed:,}"),
        ("比较覆盖集内半日无班格",int(f.void),int(a.void)),
        ("支出美元",f"{f.cost:,.0f}",f"{a.cost:,.0f}"),
    ])
    recovery = table(["港口","固定峰值车辆","滚动峰值车辆","固定窗口起点","滚动窗口起点","滚动后续最大反弹"],
                     [(PORT[p],int(f[f"peak_{p}"]),int(a[f"peak_{p}"]),
                       clock(f[f"recovery_{p}"]),clock(a[f"recovery_{p}"]),
                       f"{a[f'rebound_{p}']:.0f}" if pd.notna(a[f"rebound_{p}"]) else "—")
                      for p in ("1","10","13")])
    schedule = (table(["船","调用","离港","到港","起港","终港"],
                      [(r.vessel,clock(r.call,True),clock(r.depart,True),clock(r.arrive,True),
                        PORT[str(r.origin)],PORT[str(r.destination)]) for r in works.itertuples()])
                if len(works) else "名义格没有备用船航段。")
    pressure = pairs[pairs.suite=="pressure"]
    extra = pairs[~pairs.suite.isin(["core","pressure"]) & ~pairs.suite.str.startswith("pilot")]
    extra_table = table(["对照","情景数","中位节时人·小时","最小节时","滚动费用范围美元","2 倍净增益中位美元"],
                        [(f"{suite}／{policy}",len(z),f"{z.wait_saved.median():+,.1f}",f"{z.wait_saved.min():+,.1f}",
                          f"{z.adaptive_cost.min():,.0f}–{z.adaptive_cost.max():,.0f}",f"{z.net2.median():+,.0f}")
        for (suite,policy),z in extra.groupby(["suite","policy"],sort=False)])
    redline = extra[extra.suite=="missed234"].iloc[0]
    delay = extra[extra.suite=="wait_one_round"].iloc[0]
    delay_loss = round((delay.adaptive_wait-x.adaptive_wait)*60)/60
    q2_wait = audit["regression"]["q2_wait_min"]/60
    q4_wait = audit["regression"]["q4_F_wait_min"]/60
    compound = pressure[pressure.case=="compound"].iloc[0]
    card = extra[(extra.suite=="ablation_card") & (extra.case=="compound")].iloc[0]
    authorization = data[data.suite.str.startswith("authorized") & data.method.eq("rolling")]
    price = quotes[quotes.suite.eq("core") & quotes.case.eq(BASE) &
                   quotes.method.eq("rolling") & quotes.minute.eq(int(works.call.min())) &
                   quotes.action.eq("hire:F:10:2")].iloc[0]
    reviews = quotes[quotes.suite.eq("wait_one_round") & quotes.case.eq(BASE) &
                     quotes.action.eq("hire:F:10:2") & quotes.minute.isin([1680,1800,1890])].sort_values("minute")
    quote_table = table(["第 2 天 PDT","报价美元","联合上限美元","两档核验"],
        [(clock(r.minute,True),f"{r.quote:,.0f}",f"{min(r.ceiling,r.quote+r.nb1):,.0f}",
          "两档通过" if r.reason=="admissible" else "1 倍档未通过" if r.nb2>0 else "两档均未通过")
         for r in reviews.itertuples()])
    all_groups = groups[(groups.suite=="core") & (groups.origin.astype(str)=="all")]
    commitment = []
    for mode in ("walk","car"):
        for limit in (60,120,240):
            rates = {}
            for method in ("fixed","rolling"):
                z = all_groups[(all_groups.method==method) & (all_groups["mode"]==mode)]
                rates[method] = z[f"within_{limit}"]/z[f"eligible_{limit}"]
            lo = rates["rolling"].min()
            grade = max([0,*[p for p in (.8,.9,.95) if p<=lo]])
            commitment.append(("步行" if mode=="walk" else "携车",limit,
                               f"{rates['fixed'].min():.1%}–{rates['fixed'].max():.1%}",
                               f"{lo:.1%}–{rates['rolling'].max():.1%}",f"{grade:.0%}" if grade else "低于 80%"))
    reliability = table(["方式","首登船时限分钟","固定情景范围","滚动情景范围","可支持目标档"],commitment)
    four_hour = groups[groups.method.eq("rolling") & groups.suite.isin(["core","pressure"])].copy()
    four_hour["rate"] = four_hour.within_240 / four_hour.eligible_240
    floor = four_hour.loc[four_hour.groupby(["suite","origin","mode"]).rate.idxmin()]
    floor_rates = floor.set_index(["suite","origin","mode"]).rate
    regional = table(["来源港","方式","九格最小达标率","最不利九格","扩展压力最小达标率","最不利压力情景"],
        [(PORT.get(o,"全网"),"步行" if m=="walk" else "携车",f"{z.loc['core','rate']:.1%}",
          z.loc["core","case"],f"{z.loc['pressure','rate']:.1%}",z.loc["pressure","case"])
         for (o,m),block in floor.groupby(["origin","mode"],sort=False)
         for z in [block.set_index("suite")]])
    rejection = guards[guards.suite=="core"].groupby("reason")["count"].sum()
    archive_note = ("历史报错及补跑明细移入[复现归档](<../outputs/问题五计算结果/复现归档/>)，已合并结果以正式表为准。"
                    if REPLAY_ARCHIVE.is_dir() else "")
    scoped = data[data.suite=="core"]
    count = int(scoped[scoped.method=="rolling"].revisions.sum())
    result = f"""# 问题五计算结果与结论

相同应急起点下，滚动策略在 **{n} 格中的 {winners} 格**减少候渡，节时中位数为 **{median:,.1f} 人·小时**。
1 倍和 2 倍估值下，全网净增益为正的格数分别为 **{cost_winners[0]}、{cost_winners[1]}**。
{charter} 名义格少等 **{x.wait_saved:,.1f} 人·小时（{x.wait_pct:.2%}）**，候渡 P90
从 **{f.p90:.0f}** 降至 **{a.p90:.0f} 分钟**，完成由 **{f.completed:,}** 变为 **{a.completed:,} 人**，
参考失接由 **{f.missed:,}** 变为 **{a.missed:,} 人次**。若以 **{f.missed:,} 人次**为硬上限，采用失接红线分支，
仍节省 **{redline.wait_saved:,.1f} 人·小时**，候渡 P90 为 **{f.p90-redline.p90_saved:.0f} 分钟**。
默认滚动的双档净增益为 **{x.net1:,.0f}、{x.net2:,.0f} 美元**。

## 1. 求解与公平对照

两种策略从第 2 天 00:00 共享修复初报、需求画像、已发生状态和事前应急计划。固定策略执行预定任务和安全处置，
滚动策略按已收公告、当前队列、合法船链和报价复核。计算档为 **{step} 分钟**例行复核、最多 **{audit['compute']['count']} 条**
入围候选、三至五个前瞻分支，评价至 **{audit['compute']['horizon']/60:g} 小时**上限。关键资源变动即时审查。
执行全网 5%、分群 25% 的等待准入，低基准组用人均 15 分钟绝对容差，并保护岛陆步行半日服务。九格统一计算档，
主实验采用无专项授权的普通采购约束。

名义格的初始决策是维持应急安全计划。Q5 固定组执行 {f.served} 航段，候渡 **{f.wait_hours:,.1f} 人·小时**。
Q2 S0 执行 240 航段，候渡 **{q2_wait:,.1f} 人·小时**。两基线相差 **{q2_wait-f.wait_hours:,.1f} 人·小时**。
Q2 S0 与 Q5 滚动相差 **{q2_wait-a.wait_hours:,.1f} 人·小时**，用于跨问量级比较。
后续滚动复核的增量使用 Q5 同一起点下的配对差 **{x.wait_saved:,.1f} 人·小时**。

[Q2 受扰基线](问题二计算结果.md) · [运行摘要](<../outputs/问题五计算结果/运行摘要.json>) · [情景公告](<../outputs/问题五计算结果/情景与公告.csv>)

## 2. 九格固定与滚动配对

候渡量采用全窗人·小时。净增益扣除相对固定计划的新增支出。

{compare(core)}

节时最大为 **{best.case}（{best.wait_saved:+,.1f} 人·小时）**，最小为 **{worst.case}（{worst.wait_saved:+,.1f} 人·小时）**。
D10 和 D30 分别为参考峰窗需求增加 10% 和 30%。D50 同时切换为日间潮汐宽峰底盘并增加 50%。
R18、R24 分别为双船停用 18、24 小时，Rdiff 为 Tillikum、Yakima 分别停用 30、36 小时。
九格的受保护岛陆步行半日无班格均为零。参考失接在 {int(core.missed_reduction.lt(0).sum())} 格增加、
{int(core.missed_reduction.gt(0).sum())} 格减少。

[九格表](<../outputs/问题五计算结果/固定与滚动对照.csv>) · [九格主图](<../figures/问题五计算结果/02_九格固定滚动配对收益.pdf>)

## 3. 名义格部署与恢复

{schedule}

本地班次均为 PDT。计费从调用开始，共 {works.hours.iloc[0]:g} 小时。该链调用时的最差前瞻分支在 1 倍和 2 倍估值下，
扣除船价的增量净值为 {price.nb1:,.0f} 和 {price.nb2:,.0f} 美元。
普通采购须同时通过两档，因此在当时状态和候选集下，估值较低的一档先把报价空间压到约 **{price.quote+price.nb1:,.0f} 美元**。

在 {budget:,.0f} 美元预算下，Q5 名义格余 **{budget-a.cost:,.0f} 美元**，Q4 冻结 B 班表的 F 方案余 **{budget-q4_cost:,.0f} 美元**。
Q4 的 B＋F 候渡为 **{q4_wait:,.1f} 人·小时**，与 Q5 滚动相差 **{a.wait_hours-q4_wait:,.1f} 人·小时（{(a.wait_hours-q4_wait)/q4_wait:.2%}）**。
两案的底层班表、调用时点及可用动作不同，这个差额用于对照量级。签约前优先核验 Friday Harbor 的滚装接口，签后才发现失配的压力格仍承担 {a.cost:,.0f} 美元合同支出。

{detail}

恢复时刻自研究开始计。以 Q1 正常车辆队列为参照，首个合格窗口须连续 60 分钟无额外积压，且包含至少一次适格余位机会。
最早确认晚一小时。若有反弹，记录确认后相对正常队列的最大额外车辆数。

{recovery}

名义格滚动调度在研究时钟 **{q5_recovery}** 记录运行恢复核验。分港窗口确认时刻、运营恢复核验及正常班次实际生效须各自记录。
这次核验说明队列符合恢复信号，每条常态船链仍须核对接回时的船位、泊位与已发布承诺。

[Q4 冻结班表采购对照](问题四计算结果.md) · [合同与逐班表](<../outputs/问题五计算结果/合同及逐班.csv>) · [通知、队列与动作时间线](<../figures/问题五计算结果/01_信息揭示与调度时间线.pdf>)

## 4. 压力测试、授权与消融

{compare(pressure)}

{extra_table}

**参考失接红线。** 名义格将全网参考失接上限设为 234 人次，滚动仍节省 {redline.wait_saved:,.1f} 人·小时，P90 为 {f.p90-redline.p90_saved:.0f} 分钟。
与默认滚动相比少节约 {x.wait_saved-redline.wait_saved:,.1f} 人·小时，避免增加 31 人次参考失接。

**立即签约或等待。** 只跳过名义格第 2 天 06:00 的签约动作，06:30 起恢复正常复核。延后组最终未签约，候渡收益减少
**{delay_loss:,.1f} 人·小时**。该差额由未舍入的候渡量计算。

{quote_table}

三个复核点的候选均为 Anacortes–Friday Harbor 两组往返。延后组的候选首班由 12:30 推至 14:30，四个航段整体后移。
图 04 的上限取双档、预算和适用的同层备选价中最紧的约束。本例由 1 倍档限制，报价也有变化。
上述对照核验了一次调用机会，其余动作的事后误触发率仍缺少逐次配对证据。

**纯操作卡。** 名义格节时为 0，复合高压格节时 {card.wait_saved:,.1f} 人·小时，保留完整滚动节时的 {card.wait_saved/compound.wait_saved:.2%}。
两格均未签约。跳过在线多分支评分后，许多动作无法通过简化版本的保守准入核查。
本次消融支持把操作卡用于触发复核，并用在线回放决定可执行动作。

**分群护栏。** 保持全网 5% 线时，关闭分群护栏或将其放宽至 50%，两个复核格的采购和半日覆盖结果与默认 25% 档一致。
沿用 25% 档为小社区提供前置保护。

核心格滚动组共实施 **{count} 次**事发后主动动作。筛查日志中，被全网等待、分群等待、受保护覆盖拦下的
候选轮次记录分别为 **{int(rejection.get('network_wait',0))}、{int(rejection[rejection.index.str.startswith('group_wait')].sum())}、
{int(rejection.get('protected_halfday',0))}**。这三项统计的是候选遭拒，实际动作日志另计。
专项试验中 15 万美元档完成九格，20 万美元档完成名义格。{len(authorization)} 次滚动试验的专项支出合计为
{authorization.authorized_cost.sum():,.0f} 美元，Friday Harbor→Lopez 的最大合法车辆服务间隔仍为
{authorization.gap_fh_lopez.max():.0f} 分钟，目标为 480 分钟。现有候选中没有找到同时通过资格、泊位适配、准入与服务目标检验的船链。
Q4 中**有新增岛际车运许可、两端坡道相容**时验证过 {lopez_cost:,.0f} 美元的保底链，可作另行授权和核验的参照。

[筛选记录](<../outputs/问题五计算结果/筛选诊断.csv>) · [报价轨迹](<../outputs/问题五计算结果/报价轨迹.csv>) · [压力图](<../figures/问题五计算结果/04_调用报价与压力测试.pdf>)

## 5. 服务承诺与分群下界

{reliability}

以下为各港出发的 240 分钟首登船下界，九格主实验和 12 个额外压力情景分开计算，均按完整观察分母统计。

{regional}

首登船率纳入拥有完整观察期的新增原旅程。截止前放弃且未登船计未达标。待运、在途、终到完成和右截尾分开记账。
比例由已测试场景的回放得到。九格支持全网步行 4 小时首登船的 90% 档。
纳入扩展压力后，全网步行下界为 **{floor_rates['pressure','all','walk']:.1%}**，携车下界为 **{floor_rates['pressure','all','car']:.1%}**。
Lopez 出发的携车旅客在九格与扩展压力下的下界分别为 **{floor_rates['core','13','car']:.1%}、{floor_rates['pressure','13','car']:.1%}**。
九格中受保护的岛陆步行半日服务保持全覆盖。
运营时按放行、单泊降级和仍待确认等信息分别发布适用的班次及下一次复核时间。逐班准点、专项车辆服务和零放弃均不作无条件承诺。
岛陆双向按步行和携车分别报告合法半日发航，专项车运的适配、资格、预算和实际装载单列。

[分群达标人数和分母](<../outputs/问题五计算结果/分群服务承诺.csv>) · [社区覆盖](<../outputs/问题五计算结果/社区覆盖.csv>) ·
[分群可靠性图](<../figures/问题五计算结果/03_分群可靠性与社区覆盖.pdf>)

## 6. 验收与结论边界

参考回归确认 Q1 正常候渡 2,071,010 人·分钟、Q2 S0 候渡 5,711,705 人·分钟及 Q4 B＋F 候渡 3,886,754 人·分钟，
Q4 六班备用船逐班载荷对账。正式格整组容量越界记录 **{int(scoped.violations.sum())}**。逐事件检查人车守恒，候渡以精确队列分段对账。
跨需求及维修组核对后，观测相同的事件前缀上，主动动作及已付承诺逐项相同。在线策略只读取已入网状态及已收公告。
调度动作来自有限局部任务链，结论以已重放的需求、兼容性与维修情景为限。分群承诺表按整个情景汇总，运行状态用于限定发布范围。
合同按当前可证实的给定计费实施，缺少可执行的续退条款时对已承诺费用作保守记账。
{archive_note}

运营上先保护四岛双向步行半日服务。以合格候载量除以扣除续乘后的净运力得压力比 $r$。
连续两班 $r>1$、连续两班容量留队，或有候载且合法服务间隔超过 180 分钟时启动复核。
签约前核验两端泊位、轮值、报价和动员截止。撤援前核验船位重接、连续 60 分钟积压达标及后两班 $r<0.8$，
再公告第一班可执行的常态服务。可公开承诺的服务以分群表和适用条件为准。

[运营总监一页备忘录](问题五运营总监备忘录.md)
"""
    memo = f"""# Operations Memorandum

**To** Director of Ferry Operations  
**Subject** San Juan emergency dispatch and service commitments

**Protect service.** Maintain basic two-way mainland–island walk-on service in each half-day and
honor published commitments, subject to safety. Review every {step} minutes and on urgent updates.
The card triggers review. Issue an order only after checking net capacity, both berths, the full vessel
rotation and economic gates. Limit forecast waiting increases to 5% network-wide and 25% by group,
with a 15-minute-per-person allowance where baseline waits are low.

| Observe | Trigger | Confirm | Act | Step back when | Check before action |
| --- | --- | --- | --- | --- | --- |
| Queues and net capacity | Two consecutive sailings forecast over capacity or leaving eligible passengers behind, or a gap over 180 min with eligible demand | Check the donor's half-day service | Retime or reassign | Limits are breached | Passenger and vehicle capacity, berth, crew and notice |
| Backup lead time and price | Persistent overload or a service gap | Verify both ends and pass both economic gates | Call before the viable window closes | Fit or price fails | Ramp, berth, crew and budget |
| Contract and remaining work | Loss of fit or a contract deadline | Check paid and avoidable costs | Stop an unsafe chain and arrange safe return | Review at the next deadline | Use documented terms |
| Repairs and backlog | Released vessels can rejoin | 60 min without excess backlog, a sailing with spare capacity, and the next two ratios below 0.8 | Publish first verified regular sailings | Backlog reaches the entry threshold | Position, berth, crew and notice |

**Deploy backup F.** The rolling plan called F at {english_clock(works.call.min())} for two Anacortes–Friday Harbor
round trips. It saved {x.wait_saved:,.1f} person-hours and added {a.missed-f.missed:.0f} reference missed connections.
If 234 missed connections is a hard limit, use the capped plan, which saves {redline.wait_saved:,.1f} person-hours.
Skipping the 06:00 call in the replay reduced time savings by {delay_loss:,.1f} person-hours.

**Approve and verify.** The ${budget/1_000_000:g} million ceiling leaves ${budget-a.cost:,.0f} after the rolling plan
(${a.cost:,.0f}) or ${budget-q4_cost:,.0f} after the preplanned Q4 option (${q4_cost:,.0f}). Check the Friday Harbor
vehicle ramp before signing. The post-signing failure case incurred ${a.cost:,.0f} without running F.
Consider the separate ${lopez_cost:,.0f} Friday Harbor–Lopez option only after securing vehicle authority and verifying both ramps.

**Tell passengers.** Give the next verified sailing and the next update time. Walk-on first boarding within four hours
was {commitment[2][3]} across nine main cases, with a {floor_rates['pressure','all','walk']:.1%} floor under added stress.
The Lopez vehicle floor was {floor_rates['core','13','car']:.1%} in the nine main cases and {floor_rates['pressure','13','car']:.1%}
under added stress. Publish the operating conditions and the relevant port-specific range.
"""
    (REPORT/"问题五计算结果.md").write_text(result,encoding="utf-8")
    (REPORT/"问题五运营总监备忘录.md").write_text(memo,encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-retries",action="store_true")
    args = parser.parse_args()
    if args.merge_retries:
        merge_retries()
    main()
