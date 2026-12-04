"""Causal rolling dispatch on the same passenger, ship and berth ledgers as Q1–Q4."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import heapq
from itertools import product
import json
import math
from statistics import median
from time import perf_counter

import 问题四 as q4

q1, q2, q3 = q4.q1, q4.q2, q4.q3
START, END = 1440, q1.T
OUT = q1.ROOT / "outputs" / "问题五计算结果"
SHIPS = ("33", "38")
ISLANDS = ("10", "13", "15", "18")
PROTECTED = {(a, b, "walk") for p in ISLANDS for a, b in ((p, "1"), ("1", p))}
SERVICE = PROTECTED | {(a, b, "car") for a, b, _ in PROTECTED} | {("10", "13", "car")}
PRIORITY = (("1", "10"), ("10", "1"))


@dataclass(frozen=True)
class Scenario:
    name: str
    shape: str = "baseline"
    rate: int = 30
    peak: str = "reference"
    repair: tuple = (24, 24)
    closed: bool = True
    lead: int = 60
    repair_report_delay: int = 0
    delay: int = 0
    patience: int | None = None
    mobilization: int = 0
    refusal: int | None = None
    quote: float = 1.0

    @property
    def releases(self):
        return tuple(START + h * 60 for h in self.repair)

    @property
    def peaks(self):
        if self.peak == "wide":
            return q2.DAY_PEAKS
        if self.peak == "moved":
            return tuple((p, a - 180, b - 180) for p, a, b in q2.MAIN_PEAKS)
        return q2.MAIN_PEAKS


@dataclass(frozen=True)
class Config:
    step: int = 30
    count: int = 12
    horizon: int = 5760
    net_guard: float = .05
    group_guard: float | None = .25
    allowance: int = 0
    value: int = 2
    gap: int = 180
    low_pressure: float = .8
    ship_count: int = 2
    missed_cap: int | None = None
    delay: int = 0


@dataclass(frozen=True)
class Information:
    minute: int
    receipt: tuple
    eta: tuple
    confirmed: tuple
    closure: tuple | None = None
    known_end: int = 0
    banned: tuple = ()
    mobilization: int = 0
    quote: float = 1.0


@dataclass(frozen=True)
class Intent:
    name: str
    paths: tuple
    chains: tuple = ()
    fee: float = 0
    earmarked: float = 0
    special: bool = False
    removed: tuple = ()
    changes: tuple = ()


@dataclass(frozen=True)
class Plan:
    paths: tuple
    berths: tuple
    sealed: tuple | None
    releases: tuple
    chains: tuple = ()


class Dispatch(q2.Dispatcher):
    def __init__(self, chains, empty, release, closure, notice_lead, reserved=()):
        scenario = q2.Scenario("online", "B" if closure else "", closure=closure,
                               notice_lead=notice_lead)
        super().__init__(chains, empty, scenario)
        self.release = dict(zip(SHIPS, release))
        self.reserved = tuple(reserved)

    def outage_for(self, ship):
        return (START, self.release[ship]) if ship in self.release else None

    def fit(self, visits):
        fitted, conflict = super().fit(visits)
        if conflict is not None:
            return fitted, conflict
        for v, slip in fitted:
            for u in self.reserved:
                if (v.port, slip) == (u.port, u.berth) and q2.overlap(
                    v.start, max(v.start + 1, v.end), u.start, u.end
                ):
                    return fitted, (v, (u.end, "", "reserved_backup_berth"))
        return fitted, None


def new_cases():
    requests = (("D10", "baseline", 10, "reference"),
                ("D30", "baseline", 30, "reference"),
                ("D50", "tidal", 50, "wide"))
    repairs = (("R18", (18, 18)), ("R24", (24, 24)), ("Rdiff", (30, 36)))
    return [Scenario(f"{d}_{r}", shape, rate, peak, repair)
            for (d, shape, rate, peak), (r, repair) in product(requests, repairs)]


def pressure_cases(nominal):
    options = {
        "no_closure": {"closed": False},
        "late_closure": {"lead": 15},
        "delayed_report": {"repair": (30, 36), "repair_report_delay": 120},
        "slow_call": {"mobilization": 240},
        "before_fit": {"refusal": 1440},
        "after_fit": {"refusal": 1860},
        "late_observation": {"delay": 30},
        "high_quote": {"quote": 1.60},
        "patience120": {"patience": 120},
        "patience240": {"patience": 240},
        "moved_peak": {"peak": "moved"},
        "compound": {"shape": "tidal", "peak": "wide", "rate": 50, "repair": (38, 42),
                     "mobilization": 240},
    }
    return [replace(nominal, name=name, **changes) for name, changes in options.items()]


def information_events(case):
    expected = (2880, 2880)
    at = defaultdict(list)
    at[START].append(("outage", expected))
    for ship, release in enumerate(case.releases):
        if release < 2880:
            at[2160 + case.repair_report_delay].append(("estimate", (ship, release + 60)))
        elif release > 2880:
            robust_estimate = release if release <= 3240 else release - 180
            at[2160 + case.repair_report_delay].append(("estimate", (ship, robust_estimate)))
            at[robust_estimate].append(("estimate", (ship, release)))
        at[release].append(("released", ship))
    if case.closed:
        at[3660 - case.lead].append(("closure", q2.MAIN_CLOSURE))
        at[4140].append(("unsealed", 4140))
    if case.refusal is not None:
        at[case.refusal].append(("rejected", ("F", "10", "*")))
    if case.quote != 1:
        at[START].append(("quote", case.quote))
    if case.mobilization:
        at[START].append(("lead", case.mobilization))
    return dict(at)


def update_info(state, minute, messages):
    values = dict(minute=minute, receipt=tuple(k for k, _ in messages))
    eta = list(state.eta)
    done = list(state.confirmed)
    for key, data in messages:
        if key == "estimate" and not done[data[0]]:
            eta[data[0]] = data[1]
        elif key == "released":
            done[data] = True
            eta[data] = minute
        elif key == "closure":
            values["closure"] = data
        elif key == "unsealed":
            values["known_end"] = data
        elif key == "rejected":
            values["banned"] = (*state.banned, data)
        elif key == "lead":
            values["mobilization"] = data
        elif key == "quote":
            values["quote"] = data
    return replace(state, eta=tuple(eta), confirmed=tuple(done), **values)


def demand_extra(nominal, base, case):
    if case.rate == 30 and case.peak == "reference":
        return [g for g, _ in q2.shock_arrivals(base, nominal, case.peaks)[0]]
    out = []
    current = max(g.id for g in base) + 1
    for index, (port, lo, hi) in enumerate(case.peaks):
        groups = [g for g in base if g.origin == port and lo <= g.entry < hi]
        template = (groups if case.peak != "moved" else
                    [g for g in base if g.origin == port and
                     q2.MAIN_PEAKS[index][1] <= g.entry < q2.MAIN_PEAKS[index][2]])
        for mode in ("walk", "car"):
            subset = [g for g in groups if g.mode == mode]
            for size in sorted({g.size for g in subset}):
                source = [g for g in subset if g.size == size]
                count = sum(g.count for g in template if g.mode == mode and g.size == size)
                if not source:
                    continue
                units = q1.apportioned((case.rate * count + 50) // 100, [g.count for g in source])
                for group, n in zip(source, units):
                    if n:
                        out.append(replace(group, id=current, count=n, booking=""))
                        current += 1
    return out


class Replay(q4.CharterReplay):
    """Advance the upstream engine by event epochs, copying only visible history into forecasts."""

    def __init__(self, network, params):
        scenario = q2.Scenario("q5", patience=params.patience)
        normal = network.normal
        super().__init__(normal, [], network.profiles, params, normal, scenario, [], set())
        self.relaxed_p = self.relaxed_v = 0
        self.passed_arrivals = set()
        self.passed_departures = set()
        self.push(self.start, -1, "snapshot", None)
        self.audit = True
        self.install(normal, 0, None, initial=True)

    def install(self, table, minute, profiles, initial=False):
        self.table = table
        if profiles:
            self.profiles = {**self.profiles, **profiles}
        self.events = [e for e in self.events if e[3] not in {"departure", "arrival"}]
        heapq.heapify(self.events)
        by_ship = defaultdict(list)
        beginning = self.start - self.params.warmup if initial else minute
        for f in table.legs.values():
            by_ship[f.ship].append(f)
            if beginning <= f.dep < END and f.id not in self.passed_departures:
                self.push(f.dep, 3, "departure", f)
            if beginning <= f.arr <= END and f.id not in self.passed_arrivals:
                self.push(f.arr, 0, "arrival", f)
        self.next_leg = {a.id: b.id for seq in by_ship.values()
                         for a, b in zip(sorted(seq, key=lambda f: f.dep),
                                         sorted(seq, key=lambda f: f.dep)[1:])}
        self.car_boardable = {table.services[s].first for (_, _, m), ids in table.index.items()
                              if m == "car" for s in ids}
        self.through_feeders = {f for s in table.services.values() for f in s.legs[:-1]}
        if initial:
            self.public = table
        else:
            self.opportunity_notices = {minute}
            self.event_time = minute
            self.extra_event(minute, "notice", table)

    def run_until(self, minute, *, closed=False):
        while self.events:
            t, priority, _, kind, item = self.events[0]
            if t > minute or t == minute and priority >= 3 and not closed:
                break
            heapq.heappop(self.events)
            self.event_time = t
            if kind == "entry":
                self.demand.append(item)
                self.journey_by_id[item.id] = item
                self.enter(item, t)
            elif kind == "arrival":
                self.passed_arrivals.add(item.id)
                self.arrive(item, t)
            elif kind == "departure":
                self.passed_departures.add(item.id)
                self.depart(item, t)
            elif kind == "transfer":
                party, continuation = item
                self.move(party, "waiting")
                self.begin_wait(party, t, continuation)
            elif kind == "snapshot":
                self.observe_boundary()
            elif kind == "patience":
                p, token = item
                if p.state == "waiting" and p.wait_token == token:
                    self.end_wait(p, t, p.count)
                    self.move(p, "abandoned")
                    p.wait += t - p.ready
                    p.window_wait += max(0, t - max(p.ready, self.start))
                    p.completion = t
            else:
                raise ValueError(kind)
            if self.audit:
                for unit in ("people", "cars"):
                    assert sum(self.counts[s, unit] for s in q1.STATES) == self.entered[unit]
                self.checks["conservation_events"] += 1

    def copy_visible(self):
        assert all(kind != "entry" for _, _, _, kind, _ in self.events)
        duplicate = copy(self)
        duplicate.parties = [copy(p) for p in self.parties]
        by_id = {p.id: p for p in duplicate.parties}
        duplicate.events = [
            (t, priority, serial, kind, (by_id[data[0].id], data[1])
             if kind in {"transfer", "patience"} else data)
            for t, priority, serial, kind, data in self.events
        ]
        for name in ("waiting_on","onboard"):
            setattr(duplicate,name,defaultdict(list,{
                key:[by_id[p.id] for p in value] for key,value in getattr(self,name).items()
            }))
        for name in ("queue_deltas","state_deltas"):
            setattr(duplicate,name,defaultdict(Counter,{
                key:value.copy() for key,value in getattr(self,name).items()
            }))
        for name in ("counts","entered","first_attempt","first_refused","first_success_by_cohort",
                     "refused_by_port","refused_by_mode_port","checks","journey_by_id","last_events",
                     "passed_arrivals","passed_departures","tie_legs"):
            setattr(duplicate,name,getattr(self,name).copy())
        for name in ("demand","window_departures","episodes","boards","embarks",
                     "violations","refusals","route_changes"):
            setattr(duplicate,name,list(getattr(self,name)))
        duplicate.audit = False
        return duplicate

    def finalize(self):
        self.run_until(END, closed=True)
        for p in self.parties:
            if p.state == "waiting":
                self.end_wait(p, END, p.count)
                p.wait += END - p.ready
                p.window_wait += END - max(0, p.ready)
        assert not self.violations, self.violations[:3]


class Stream:
    """Only the physical environment owns the unseen arrival list."""
    def __init__(self, demand):
        self.demand = iter(sorted(demand, key=lambda g: (g.entry, g.id)))
        self.next = next(self.demand, None)

    def deliver(self, sim, minute):
        while self.next is not None and self.next.entry <= minute:
            group = self.next
            if sim.start - sim.params.warmup <= group.entry < END:
                sim.push(group.entry, 2, "entry", group)
            self.next = next(self.demand, None)
        sim.run_until(minute)


class Network:
    def __init__(self):
        self.runner = q2.Experiments(*q1.load_network())
        self.net = q3.Network(q2.Scenario("q5_seed", "TY"), runner=self.runner)
        self.raw = tuple(tuple(self.runner.blocks[v]) for v in q3.SHIPS)
        self.warm = {s: set(self.runner.empty) for s in q3.SHIPS}
        self.normal = self.net.normal
        self.early = self.net.early
        self.profiles = self.net.profiles
        self.blue = self.raw
        self.normal_queues = queue_series(self.runner.q1_sim)
        self.cell_keys = tuple((half, *od) for half in range(8) for od in sorted(SERVICE)
                               if self.normal.options(*od))
        self.template = {}

    @lru_cache(maxsize=8)
    def profile(self, shape):
        if shape not in self.runner.demands:
            params = replace(q1.Parameters(), shape=shape)
            self.runner.demands[shape] = q1.create_demand(self.normal, self.profiles, params)
        return tuple(self.runner.demands[shape])

    def actual_demand(self, case):
        control = self.profile("baseline")
        if case.shape == "baseline":
            base = control
        else:
            base = (*[g for g in control if g.entry <= START],
                    *[replace(g, id=g.id + 100_000) for g in self.profile(case.shape) if g.entry > START])
        extra = demand_extra(self.normal, base, case)
        return (*base, *extra), {g.id for g in extra}

    def physical(self, intent, previous, info, releases=None, *, reserve=True):
        t = info.minute
        releases = releases or info.eta
        previous_paths = previous.paths if previous else self.raw
        combined = {}
        for ship, proposed, before in zip(q3.SHIPS, intent.paths, previous_paths):
            by_id = {f.id: f for f in before if f.dep < t}
            future = {f.id: f for f in proposed if f.dep >= t and f.id not in by_id}
            earlier_intent = {f.id for f in proposed if f.dep < t}
            future.update((f.id,f) for f in before if f.dep >= t and f.id in earlier_intent)
            combined[ship] = tuple(sorted((*by_id.values(), *future.values()),
                                         key=lambda f: (f.dep, f.id)))
        uses = [u for c in intent.chains for u in c.uses if u.kind != "shuttle"] if reserve else []
        d = Dispatch(combined, self.runner.empty, releases, info.closure,
                     3660 - t if info.closure and t <= 3660 else 60, uses)
        pins = self.runner.pinned if previous is None else {
            (v.port, v.inbound, v.outbound, v.kind): slip for v, slip in previous.berths
        }
        try:
            execution = d.run(pins)
        except (ValueError, AssertionError):
            return None
        for before in previous_paths:
            if any(execution.timings.get(f.id) != (f.dep, f.arr) for f in before if f.dep < t):
                return None
        q2.verify_execution(execution, d)
        paths = tuple(tuple(replace(f, dep=execution.timings[f.id][0], arr=execution.timings[f.id][1])
                            for f in combined[v] if f.id in execution.timings) for v in q3.SHIPS)
        return Plan(paths, tuple(execution.berths), info.closure, releases, intent.chains)

    def table(self, plan, params, prior=None):
        paths = tuple(tuple(q3.Task(f.id, f.ship, f.origin, f.destination, f.dep, f.arr,
                                   f.id in self.runner.empty, f.id) for f in path)
                      for path in plan.paths)
        active, services = self.net.make_services(paths)
        legs = {i: f.leg() for i, f in active.items()}
        backup, services_backup, profiles, _, _, _ = q4.charter_services(plan.chains)
        legs.update(backup)
        services.update(services_backup)
        timetable = q1.Timetable(legs, services, params,
                                 {**self.normal.timings, **{i: (f.dep, f.arr) for i, f in legs.items()}})
        timetable.offered = frozenset(services)
        timetable.services = {**self.normal.services, **(prior.services if prior else {}), **services}
        return timetable, profiles

    def yard(self, plan, info):
        proxy = self.net
        case = proxy.scenario
        proxy.scenario = replace(case, factors="B" if info.closure else "", closure=info.closure)
        try:
            return q4.Yard(proxy, plan, info.banned)
        finally:
            proxy.scenario = case


def queue_series(sim):
    series = {}
    for key, changes in sim.queue_deltas.items():
        active = sum(n for t, n in changes.items() if t < 0)
        values = []
        for t in range(END + 1):
            active += changes.get(t, 0)
            values.append(active)
        series[key] = values
    return series


def forecast_input(net, sim, config, t, factor):
    counts = Counter()
    expected = Counter()
    for g in sim.demand:
        if t - config.delay - 60 <= g.entry <= t - config.delay:
            counts[g.origin, g.mode] += g.count
    profile = net.profile("baseline")
    for g in profile:
        if t - config.delay - 60 <= g.entry <= t - config.delay:
            expected[g.origin, g.mode] += g.count
    rates = {key: min(1.5, max(.7, (counts[key] + 20) / (expected[key] + 20)))
             for key in counts.keys() | expected.keys()}
    credit = defaultdict(float)
    result = []
    last = min(END, t + config.horizon)
    for g in sorted(profile, key=lambda group: (group.entry, group.id)):
        if not t < g.entry < last:
            continue
        key = (g.origin, g.destination, g.mode, g.size)
        decay = min(1, max(0, (t + 360 - g.entry) / 240))
        ratio = 1 + (rates.get((g.origin, g.mode), 1) * factor - 1) * decay
        credit[key] += g.count * ratio
        n = math.floor(credit[key] + 1e-8)
        credit[key] -= n
        if n:
            result.append(replace(g, count=n, id=500_000 + g.id))
    return result


def coverage(table, keys):
    options = {}
    for half, o, d, mode in keys:
        if (o, d, mode) not in options:
            options[o, d, mode] = sorted({table.dep(path[0]) for path in table.options(o, d, mode)})
        times = options[o, d, mode]
        first = bisect_left(times, half * 720)
        yield half, o, d, mode, int(first < len(times) and times[first] < (half + 1) * 720)


def maximum_gap(table):
    start, finish = 1800, 2760
    points = {table.dep(path[0]) for path in table.options("10", "13", "car")
              if start <= table.dep(path[0]) < finish}
    return q3.max_gap(points, start, finish)


def probe(net, real, plan, future, minute, params, limit, count_missed=False):
    sim = real.copy_visible()
    table, profiles = net.table(plan, params, prior=real.table)
    if table.offered != real.table.offered or any(table.timings.get(i) != real.table.timings.get(i)
                                                  for i in table.legs):
        sim.install(table, minute, profiles)
    active = Counter()
    for p in real.parties:
        if p.state in {"waiting", "sailing", "transfer"}:
            active[p.cohort.origin, p.cohort.mode] += p.count * p.cohort.size
    for g in future:
        active[g.origin, g.mode] += g.count*g.size
        sim.push(g.entry, 2, "entry", g)
    sim.run_until(limit, closed=True)
    waiting = Counter()
    pending = Counter()
    duration = 0
    for g, _, _, lo, hi, n, k in sim.episodes:
        if hi > minute and lo < limit:
            cohort = sim.journey_by_id[g]
            waiting[cohort.origin, cohort.mode] += (min(hi, limit) - max(lo, minute)) * n*k
    for p in sim.parties:
        n = p.count*p.cohort.size
        completion = p.completion if p.completion is not None else limit
        duration += max(0, min(limit, completion)-max(minute,p.cohort.entry))*n
        key = p.cohort.origin, p.cohort.mode
        if p.state == "waiting":
            waiting[key] += max(0,limit-max(p.ready,minute))*n
        if p.state != "completed" and (p.completion is None or p.completion > minute):
            pending[key] += n
    if limit < END:
        # Terminal estimate uses the same physical plan and capacity ledger.
        for p in sim.parties:
            if p.state != "waiting":
                continue
            path = table.path(p.port,p.cohort.destination,p.cohort.mode,limit,
                              transfers=int(p.stage==0), visited=p.visited)
            delay = min(END,table.dep(path[0]))-limit if path else END-limit
            n = p.count*p.cohort.size
            waiting[p.cohort.origin,p.cohort.mode] += delay*n
            duration += delay*n
    xfer = sum(n * max(0, limit-max(minute,t)) for (mode,state), values in sim.state_deltas.items()
               if state == "transfer" for t,n in values.items() if t < limit)
    _, _, _, _, land, _ = q4.charter_services(plan.chains)
    xfer += sum(row["new_people"]*sum(land.get(row["leg_id"], (0,0)))
                for row in sim.window_departures if row["actual_min"] >= minute)
    cells = {(h,o,d,m) for h,o,d,m,active_cell in coverage(table,net.cell_keys) if active_cell}
    minutes = sum(waiting.values())
    return dict(wait=minutes, groups=waiting, demand=active, pending=pending, cells=cells,
                g1=duration, g2=duration+minutes+xfer, gap=maximum_gap(table),
                missed=sum(r["people"] for r in sim.connection_rows() if r["reason"] != "caught")
                if limit == END and count_missed else None)


def guard(p, base, config):
    if p["wait"] - base["wait"] > config.net_guard * base["wait"] + 1e-7:
        return "network_wait"
    if config.group_guard is not None:
        for g, n in base["demand"].items():
            ref = base["groups"][g]
            if n and p["groups"][g]-ref > max(config.group_guard*ref,15*n)+1e-7:
                return f"group_wait:{g[0]}:{g[1]}"
    if any(k[1:] in PROTECTED for k in base["cells"]-p["cells"]):
        return "protected_halfday"
    if config.missed_cap is not None and p["missed"] is not None and p["missed"] > config.missed_cap:
        return "missed_cap"
    return ""


def quote_record(pairs, expense, best_alternative=0):
    v1 = min((a["g1"]-b["g1"])/3 for a,b in pairs)
    v2 = min((a["g2"]-b["g2"])/3 for a,b in pairs)
    return dict(v1=v1, v2=v2, nb1=v1-expense, nb2=v2-expense,
                switching=max(0,v2-max(0,best_alternative)))


def check_charters(net, draft, info):
    yard = net.yard(draft, info)
    # Remove the charters from the calendar proxy. The four public ship blocks
    # were already fitted with the proposed reserved slip intervals.
    if any(not q4.still_feasible(yard, c) for c in draft.chains):
        return False
    try:
        q4.verify_chains(yard, draft.chains)
    except AssertionError:
        return False
    return True


def charter_candidates(net, active, info, intent, config):
    t = info.minute
    if len(intent.chains) >= 3 or intent.fee >= q4.BUDGET:
        return []
    yard = net.yard(active, info)
    result = []
    for code in ("F", "P2", "P1"):
        # One continuous contract per standby vessel, including stopped contracts.
        if code in intent.removed or any(c.vessel.code == code for c in intent.chains):
            continue
        v = q4.FLEET[code]
        if code == "F":
            v = replace(v, lead=v.lead + info.mobilization)
        common_routes = [("1","10","1"), ("1","13","1")] if code != "P1" else [
            ("10","15","10"), ("10","13","10")]
        actions = [(od, False) for od in common_routes]
        if code == "F" and config.allowance and not intent.special and t < 2400:
            actions.insert(0,(("1","10","13","1"),True))
        for route,special in actions:
            tours = []
            start = t + v.lead + v.load + 5
            for _ in range(3 if code == "F" and route == ("1","10","1") else 2):
                tour = yard.dock(v, route, start, 5, flex=120, special=special)
                if tour is None or tour.finish - tour.begin > 480:
                    break
                proposed = yard.make_chain(v, (*tours,tour), signed_call=t)
                if proposed is None:
                    break
                tours.append(tour)
                start = max(tour.finish + v.load + 25,tour.sailings[0].depart + 330)
                expense = proposed.price(info.quote) + proposed.land_cost
                if expense + intent.fee > q4.BUDGET:
                    continue
                if special and intent.earmarked + expense > config.allowance:
                    continue
                if not q4.enough_space([u for c in (*intent.chains,proposed) for u in c.uses]):
                    continue
                result.append(replace(intent,name=f"hire:{code}:{route[1]}:{len(tours)}",
                                      chains=(*intent.chains,proposed), fee=intent.fee+expense,
                                      earmarked=intent.earmarked+(expense if special else 0),
                                      special=intent.special or special))
                if special:
                    break
    return result


def existing_candidates(net, active, info, sim, intent, family):
    t = info.minute
    result = []
    backlog = Counter()
    for p in sim.parties:
        if p.state == "waiting":
            backlog[p.port,p.cohort.destination,p.cohort.mode] += p.count * p.cohort.size
    for i,(path, original) in enumerate(zip(active.paths, intent.paths)):
        futures = [f for f in path if t + 60 <= f.dep < t+720 and f.id not in net.runner.empty]
        if not futures:
            continue
        if family == "retime":
            # Preserve whole task chains and leave near-end contacts anchored.
            target = max(futures,key=lambda f: (sum(backlog[f.origin,f.destination,m]
                                                  for m in ("walk","car")),-f.dep))
            idx = original.index(next(f for f in original if f.id == target.id))
            block = original[idx:idx+2]
            for shift in (-15, 15):
                if min(f.dep+shift for f in block) < t+60 or any(f.id in intent.changes for f in block):
                    continue
                replacement = {f.id: replace(f,dep=f.dep+shift,arr=f.arr+shift) for f in block}
                paths = tuple(tuple(replacement.get(f.id,f) for f in seq) if j==i else seq
                              for j,seq in enumerate(intent.paths))
                result.append(replace(intent,name=f"retime:{target.ship}:{shift}",paths=paths,
                                      changes=(*intent.changes,*replacement)))
        else:
            for a,b in zip(futures,futures[1:]):
                if a.destination != b.origin:
                    continue
                o = a.destination
                destinations = sorted((p for p in q1.PORTS if p != o),
                                      key=lambda p: -sum(backlog[o,p,m] for m in ("walk","car")))
                for d in destinations[:1]:
                    if sum(backlog[o,d,m] for m in ("walk","car")) < 20:
                        continue
                    if (o,d) not in net.net.sailings or (d,o) not in net.net.sailings:
                        continue
                    first = a.arr + (20 if o=="1" else 15)
                    second = first + net.net.sailings[o,d] + (20 if d=="1" else 15)
                    last = second + net.net.sailings[d,o]
                    if first<t+60 or b.dep<last+20 or last >= END:
                        continue
                    crew = net.net.crew.get((a.ship, first//1440))
                    planned = [f for f in path if f.dep//1440 == first//1440]
                    minutes = net.net.sailings[o,d]+net.net.sailings[d,o]
                    if not crew or last > crew["last"] or sum(f.arr-f.dep for f in planned)+minutes > crew["sail"]:
                        continue
                    x = q1.Leg(f"q5:{a.ship}:{first}:{o}:{d}", a.ship,o,d,first,
                               first+net.net.sailings[o,d])
                    y = q1.Leg(f"q5:{a.ship}:{second}:{d}:{o}", a.ship,d,o,second,last)
                    paths = tuple(tuple(sorted((*seq,x,y),key=lambda f:f.dep)) if j==i else seq
                                  for j,seq in enumerate(intent.paths))
                    result.append(replace(intent,name=f"reassign:{a.ship}:{o}:{d}",paths=paths,
                                          changes=(*intent.changes,x.id,y.id)))
                    break
                if result and result[-1].name.startswith(f"reassign:{a.ship}:"):
                    break
    return result


def locked_differences(before, after, t):
    expected = {f.id: f for path in before.paths for f in path if f.dep < t+60}
    actual = {f.id: f for path in after.paths for f in path if f.dep < t+60}
    return set(expected.items()) ^ set(actual.items())


def compatible_added(net, plan):
    for v, slip in plan.berths:
        if v.inbound.startswith("q5:") or v.outbound.startswith("q5:"):
            if slip not in net.net.known_slips[v.ship,v.port,v.kind == "mooring"]:
                return False
    return True


def active_signature(plan):
    return plan.paths, plan.chains


def candidate_plan(net, intent, active, info, release=None):
    plan = net.physical(intent,active,info,release)
    if plan is None or not compatible_added(net,plan) or not check_charters(net,plan,info):
        return None
    return plan


def queue_pressure(sim, t, table, net, past_queues, config):
    observed = t-config.delay
    snapshot = past_queues[max(k for k in past_queues if k <= observed)] if any(
        k <= observed for k in past_queues) else {}
    # Both capacity dimensions and known through loads are applied to whole parties.
    load = {row["leg_id"]: row for row in sim.window_departures if row["actual_min"] <= observed}
    result = []
    for (o,d,mode), (count,size_people) in snapshot.items():
        if not count:
            continue
        choices = {}
        for path in table.options(o,d,mode):
            service = table.services[path[0]]
            f = table.legs[service.first]
            if not t+q1.CUTOFF[mode] <= f.dep < t+720:
                continue
            cp,cv = sim.capacity(f)
            if f.ship in sim.onboard and sim.onboard[f.ship]:
                through = [p for p in sim.onboard[f.ship] if f.id in table.services[p.service].legs]
                cp -= sum(p.count*p.cohort.size for p in through)
                cv -= sum(p.count for p in through if p.cohort.mode=="car")
            available = min(cv,max(0,cp)*count/max(1,size_people)) if mode=="car" else max(0,cp)
            if f.id in load:
                available = min(available, load[f.id]["net_vehicle" if mode=="car" else "net_passenger"])
            choices[f.dep] = max(choices.get(f.dep,0),available)
        times = sorted(choices)[:config.ship_count]
        capacity = sum(choices[x] for x in times)
        gap = times[0] - t if times else 720
        result.append((o,d,mode,count,gap,count/capacity if capacity else float("inf")))
    return result


def sampling(sim):
    group = defaultdict(lambda: [0,0])
    for p in sim.parties:
        if p.state == "waiting":
            g = p.port,p.cohort.destination,p.cohort.mode
            group[g][0] += p.count if p.cohort.mode=="car" else p.count*p.cohort.size
            group[g][1] += p.count*p.cohort.size
    return dict(group)


def recovery_observed(sim, t, net, origin, mode, checked):
    unit = "cars" if mode=="car" else "people"
    key = origin,mode,unit
    check = range(t-60,t)
    if t<60 or not checked:
        return False
    series = sim.queue_deltas[key]
    normal = net.normal_queues.get(key, ())
    n = sum(v for k,v in series.items() if k<t-60)
    for m in check:
        n += series.get(m,0)
        if n>(normal[m] if normal else 0):
            return False
    return any(t-60<=d["actual_min"]<t and d["from_stop"]==origin and
               (d["vehicle_capacity"]-d["total_vehicles"]>0 if mode=="car" else
                d["passenger_capacity"]-d["total_people"]>0)
               and d["passenger_capacity"]>d["total_people"]
               for d in sim.window_departures)


class Policy:
    def __init__(self, network, config, mode):
        self.net = network
        self.config = config
        self.mode = mode
        self.log = []
        self.quote_trail = []
        self.counters = Counter()
        self.last = defaultdict(lambda: -600)
        self.last_pressure = {}

    def branches(self, info, *, five=False):
        seeds = [(.8,-240),(1,0),(1.2,240)]
        if five:
            seeds += [(1.2,-240),(.8,240)]
        t = info.minute
        return [(rate,tuple(eta if confirmed else max(t+1,eta+offset)
                            for eta,confirmed in zip(info.eta,info.confirmed)))
                for rate,offset in seeds]

    def decide(self, sim, active, info, intent, samples, *, initial=False):
        config, net, t = self.config, self.net, info.minute
        if not initial and self.mode == "fixed":
            return intent, active
        pressure = queue_pressure(sim,t,sim.public,net,samples,config)
        red = [x for x in pressure if x[3]>=10 and (x[4]>=config.gap or x[-1]>1)]
        recent = [row for row in sim.window_departures if t-180<=row["actual_min"]<t]
        triggers = set()
        if initial or info.receipt or any(sum(p[3] for p in red if (p[0],p[1])==(o,d))>=45
                                          for o,d in PRIORITY):
            triggers.add("backup")
        if (initial or info.receipt or len(red)>=2 or
                sum(int(r["ready_vehicles_not_boarded"]>=12) for r in recent)>=2):
            triggers.add("retime")
        if len(red)>=1 and any(p[4]>=config.gap for p in red):
            triggers.add("reassign")
        if (initial and config.allowance) or config.allowance and t>=1740 and not intent.special and t<=2040:
            triggers.add("backup")
        if self.mode=="no_purchase":
            triggers.discard("backup")
        if self.mode=="no_reassign":
            triggers.difference_update(("reassign","retime"))
        if initial or info.receipt or active.chains and any(
                t-30<=c.release-120<=t for c in active.chains):
            triggers.add("contract_review")
        eligible = {k for k in triggers if initial or info.receipt or t-self.last[k]>=120}
        if eligible=={"contract_review"}:
            self.log.append(dict(minute=t, event="contract_review", action="as_signed",
                                 reason="no validated flex clause", branches=0,
                                 fee=intent.fee, net2=0))
        eligible.discard("contract_review")
        if not eligible or t>=END-180:
            return intent,active
        for k in eligible:
            self.last[k] = t
        candidates = []
        if "backup" in eligible:
            candidates.extend(charter_candidates(net,active,info,intent,config))
        if "retime" in eligible:
            candidates.extend(existing_candidates(net,active,info,sim,intent,"retime"))
        if "reassign" in eligible:
            candidates.extend(existing_candidates(net,active,info,sim,intent,"reassign"))
        if not candidates:
            return intent,active

        # Deterministic pre-screen with representation for each action family.
        def rank(c):
            if not c.name.startswith("hire:"):
                return (1, 0, c.name)
            if c.special and not intent.special:
                return (0, c.fee, c.name)
            chain = c.chains[-1]
            ports = {(s.origin,s.destination) for s in chain.sailings}
            target = sum(p[3] for p in pressure if (p[0],p[1]) in ports and
                         (chain.vessel.cars or p[2]=="walk"))
            default = (200 if chain.vessel.cars else 20) if initial and ports.intersection(PRIORITY) else 0
            return (1,-(target+default)*len(chain.sailings)/max(1,(c.fee-intent.fee)/10_000),c.name)

        candidates.sort(key=rank)
        kept = []
        for family in ("hire:F", "hire:P1","hire:P2","retime","reassign"):
            match = next((c for c in candidates if c.name.startswith(family)),None)
            if match is not None:
                kept.append(match)
        ordered = sorted(kept,key=rank) + [c for c in candidates if c not in kept]
        checkable = []
        for c in ordered:
            plan = candidate_plan(net,c,active,info)
            if plan is None or locked_differences(active,plan,t):
                self.counters["physical_filtered"] += 1
                continue
            if active_signature(plan)==active_signature(active) and c.fee==intent.fee:
                continue
            checkable.append((c,plan))
            if len(checkable) == config.count-1:
                break
        if not checkable:
            return intent,active

        if self.mode == "card" and not initial:
            # Card uses a short local validation. The final replay is still 96 h.
            trial_config = replace(config,horizon=360)
        else:
            trial_config = config
        limit = min(END,t+trial_config.horizon)
        base_trials = []
        forecasts = {}
        by_candidate = defaultdict(list)
        phased = any(c.name.startswith("hire") and
                     c.chains[-1].tours[0].begin-c.chains[-1].vessel.lead <= t+config.step
                     for c,_ in checkable)
        if self.mode=="card" and not initial:
            phased = False
        branches = self.branches(info)

        def calculate(branch):
            factor,release = branch
            expr = net.physical(intent,active,info,release)
            if expr is None or not check_charters(net,expr,info):
                expr = active
            future = forecasts.setdefault(factor,forecast_input(net,sim,trial_config,t,factor))
            base = probe(net,sim,expr,future,t,sim.params,limit,config.missed_cap is not None)
            base_trials.append(base)
            self.counters["replays"] += 1
            for i,(c,p) in enumerate(checkable):
                altered = candidate_plan(net,c,active,info,release)
                if altered is None:
                    by_candidate[i].append(None)
                    continue
                by_candidate[i].append(probe(net,sim,altered,future,t,sim.params,limit,
                                             config.missed_cap is not None))
                self.counters["replays"] += 1

        for branch in branches:
            calculate(branch)
        if not phased and self.mode != "card":
            for i,(c,p) in enumerate(checkable):
                if c.fee <= intent.fee or None in by_candidate[i]:
                    continue
                sign = [((a["g2"]-b["g2"])/3 - (c.fee-intent.fee)) > 0
                        for a,b in zip(base_trials,by_candidate[i])]
                near = abs(quote_record(list(zip(base_trials,by_candidate[i])),c.fee-intent.fee)["nb2"]) <= .1*max(1,c.fee-intent.fee)
                if any(sign)!=all(sign) or near:
                    phased = True
                    break
        if phased:
            for branch in self.branches(info,five=True)[3:]:
                calculate(branch)
        self.counters[f"rounds_{len(base_trials)}"] += 1
        acceptable = []
        special_eligible = []
        for i,(c,plan) in enumerate(checkable):
            trials = by_candidate[i]
            expense = c.fee-intent.fee
            problem = next((guard(b,a,config) for a,b in zip(base_trials,trials)
                            if b is not None and guard(b,a,config)), "")
            if any(b is None for b in trials):
                problem = "branch_resource"
            if self.mode=="card" and not initial and config.horizon>360 and not problem:
                # Card never extrapolates a change in service past its local audit.
                if c.chains!=intent.chains or any(f.dep>=t+360 for new,old in zip(plan.paths,active.paths)
                                                 for f in set(new)^set(old)):
                    problem = "card_requires_full_certification"
            if problem:
                self.counters[problem] += 1
                if expense:
                    self.quote_trail.append(dict(minute=t,action=c.name,quote=expense,
                                                 nb1=None,nb2=None,ceiling=None,reason=problem))
                continue
            paired = list(zip(base_trials,trials))
            economics = quote_record(paired,expense)
            special = c.special and not intent.special
            if special and not all(b["gap"]<=480 and b["gap"]<a["gap"] for a,b in paired):
                problem = "authorized_goal_unmet"
            if expense and not special and (economics["nb1"]<0 or economics["nb2"]<=0):
                problem = "economic_gate"
            if expense:
                self.quote_trail.append(dict(minute=t,action=c.name,quote=expense,
                                             nb1=economics["nb1"],nb2=economics["nb2"],
                                             ceiling=min(q4.BUDGET-intent.fee,economics["v2"]),
                                             reason=problem or "admissible"))
            if problem:
                self.counters[problem] += 1
                continue
            uncovered = max(len(a["cells"]-b["cells"]) for a,b in paired)
            served = min(len(b["cells"]-a["cells"]) for a,b in paired)
            pending = max(sum(max(0,b["pending"][k]-a["pending"][k]) for k in b["pending"])
                          for a,b in paired)
            merit = (uncovered, -served, pending, -economics[f"nb{config.value}"],expense,c.name)
            if special:
                special_eligible.append((expense,merit,c,plan,economics))
            elif merit < (0,0,0,0,0,""):
                acceptable.append((merit,c,plan,economics))
        if special_eligible:
            _, _, chosen, new_plan, econ = min(special_eligible,key=lambda row:row[:2])
        elif acceptable:
            merit,chosen,new_plan,econ = min(acceptable,key=lambda row:row[0])
            for row in reversed(self.quote_trail):
                if row["minute"] != t:
                    break
                if row["action"] == chosen.name and row["ceiling"] is not None:
                    next_best = max((a[3][f"nb{config.value}"] for a in acceptable
                                     if a[1] is not chosen and a[0][:3] == merit[:3]),default=0)
                    row["ceiling"] = max(0, min(q4.BUDGET-intent.fee,
                                                econ[f"v{config.value}"]-max(0,next_best)))
                    break
        else:
            chosen,new_plan,econ = intent,active,dict(nb1=0,nb2=0)
        self.log.append(dict(minute=t,event=";".join(sorted(eligible)),action=chosen.name
                             if chosen is not intent else "hold", reason="forecast_screen",
                             branches=len(base_trials),fee=chosen.fee,net2=econ["nb2"]))
        return chosen,new_plan


def ready_to_restore(net, sim, info, samples, config):
    if not all(info.confirmed) or info.closure and not info.known_end:
        return False
    if not recovery_observed(sim,info.minute,net,"1","car",True):
        return False
    if not recovery_observed(sim,info.minute,net,"10","car",True):
        return False
    return all(row[-1]<config.low_pressure for row in queue_pressure(
        sim,info.minute,sim.public,net,samples,config) if row[:2] in PRIORITY)


def project_delayed_view(net, snapshots, active, params, config, minute):
    observed_at = max(t for t in snapshots if t <= minute-config.delay)
    sim = snapshots[observed_at].copy_visible()
    published,profiles = net.table(active,params,prior=sim.table)
    sim.install(published,observed_at,profiles)
    forecast_config = replace(config,delay=0,horizon=minute-observed_at+1)
    for g in forecast_input(net,sim,forecast_config,observed_at,1):
        # Subsequent scoring uses a separate forecast ID range.
        sim.push(g.entry,2,"entry",replace(g,id=g.id+1_000_000))
    sim.run_until(minute)
    return sim


def run_case(net, case, config, mode, initial=None, veto=None):
    started = perf_counter()
    demand, additions = net.actual_demand(case)
    params = replace(q1.Parameters(),patience=case.patience)
    sim = Replay(net,params)
    sim.added_ids = additions
    stream = Stream(demand)
    config = replace(config,delay=case.delay)
    policy = Policy(net,config,mode)
    report = information_events(case)
    epochs = sorted(set(range(START,END,config.step)) | set(report) | set(range(START,END,15)))
    samples = {}
    history = []
    adjusted = []
    info = Information(START,(),(2880,2880),(False,False))
    current = Intent("as_planned",net.raw)
    active = None
    start_plan = None
    restored = False
    max_names = set()
    snapshots = {}
    if case.delay:
        observed_at = START - case.delay
        stream.deliver(sim,observed_at)
        snapshots[observed_at] = sim.copy_visible()
        samples[observed_at] = sampling(sim)
    for t in epochs:
        stream.deliver(sim,t)
        messages = report.get(t,())
        info = update_info(info,t,messages)
        samples[t] = sampling(sim)
        if case.delay:
            snapshots[t] = sim.copy_visible()
            snapshots = {s:past for s,past in snapshots.items() if t-case.delay-15<=s}
        if t % 30 == 0 or messages:
            row = {"minute":t,"event":";".join(info.receipt),"eta_t":info.eta[0],"eta_y":info.eta[1],
                   "paid":current.fee}
            for port in q1.PORTS:
                row[f"cars_{port}"] = sum(n for (p,_,m),(n,_) in samples[t].items() if p==port and m=="car")
                row[f"walk_{port}"] = sum(n for (p,_,m),(n,_) in samples[t].items() if p==port and m=="walk")
            history.append(row)
        if t==START or messages:
            if t==START and initial is not None:
                current = initial
            unfit = {c.vessel.code for c in current.chains
                     if any(c.vessel.code==token[0] and any(
                         token[1] in (s.origin,s.destination) for s in c.sailings if s.depart>=t
                     ) for token in info.banned)
                     and all(s.depart>=t for s in c.sailings)}
            if unfit:
                current = replace(current, chains=tuple(c for c in current.chains
                                                        if c.vessel.code not in unfit),
                                  removed=tuple(sorted(set(current.removed)|unfit)))
                adjusted.append(dict(minute=t,event="after_sign_incompatible",vessels=",".join(sorted(unfit)),
                                     charged=current.fee))
            physical = candidate_plan(net,current,active,info)
            if physical is None and current.chains:
                retained = tuple(c for c in current.chains if any(s.depart<t for s in c.sailings))
                refused = {c.vessel.code for c in current.chains if c not in retained}
                current = replace(current,chains=retained,
                                  removed=tuple(sorted(set(current.removed)|refused)))
                adjusted.append(dict(minute=t,event="safe_withdrawal",vessels=",".join(sorted(refused)),
                                     charged=current.fee))
                physical = candidate_plan(net,current,active,info)
            if physical is None:
                raise RuntimeError((case.name,mode,t,"physical plan cannot be safely continued",current.name))
            if active is None or active_signature(physical)!=active_signature(active):
                table,profiles = net.table(physical,params,prior=sim.table)
                sim.install(table,t,profiles)
            active = physical
        decision_sim = (project_delayed_view(net,snapshots,active,params,config,t)
                        if case.delay and (t%config.step==0 or messages) else sim)
        if t==START and initial is None:
            current,plan=policy.decide(decision_sim,active,info,current,samples,initial=True)
            start_plan = current
        elif t==START:
            start_plan = current
            plan = active
        elif t%config.step == 0 or messages or (
                mode!="fixed" and active.chains and any(c.release-120==t for c in active.chains)):
            historic = snapshots.get(t-case.delay,sim)
            observed_time = t-case.delay
            if mode!="fixed" and not restored and observed_time>=4140 and ready_to_restore(
                    net,historic,replace(info,minute=observed_time),samples,replace(config,delay=0)):
                restored = True
                adjusted.append(dict(minute=t,event="recovery_confirmed",vessels="",charged=current.fee))
                # Rejoining starts from the realized prefix and leaves public obligations intact.
                normal = replace(current,name="normal_rejoin",paths=net.raw)
                restored_plan = candidate_plan(net,normal,active,info)
                if restored_plan and not locked_differences(active,restored_plan,t) and current.paths==net.raw:
                    adjusted.append(dict(minute=t,event="normal_chain_verified",vessels="",charged=current.fee))
            keep = current
            cooldown = policy.last.copy()
            current,plan=policy.decide(decision_sim,active,info,current,samples)
            if t==veto and current is not keep:
                policy.last = cooldown
                policy.log[-1] = {**policy.log[-1],"event":"diagnostic_hold",
                                  "action":"hold","reason":"withheld_one_decision"}
                current,plan = keep,active
        else:
            plan = active
        if active_signature(plan)!=active_signature(active):
            table,profiles = net.table(plan,params,prior=sim.table)
            sim.install(table,t,profiles)
            max_names.update(c.vessel.code for c in current.chains)
        active = plan
    assert start_plan is not None
    stream.deliver(sim,END)
    sim.finalize()
    metrics = metrics_for(net,sim,active,current,case,mode)
    metrics["elapsed_s"] = perf_counter()-started
    metrics["replays"] = policy.counters["replays"]
    metrics["rounds_3"] = policy.counters["rounds_3"]
    metrics["rounds_5"] = policy.counters["rounds_5"]
    metrics["revisions"] = sum(x["action"]!="hold" and x["minute"]>START and
                               x["event"]!="contract_review" for x in policy.log)
    metrics["safety_actions"] = len(adjusted)
    metrics["candidate_rejections"] = sum(v for k,v in policy.counters.items()
                                           if not k.startswith("rounds") and k!="replays")
    metrics["charters"] = ",".join(sorted({c.vessel.code for c in current.chains}|
                                          set(current.removed)|max_names))
    return dict(metrics=metrics, groups=service_groups(sim,case,mode), plan=start_plan,
                history=history, policy=policy.log, quotes=policy.quote_trail,
                adjusted=adjusted, filters=policy.counters,
                cells=list(coverage(sim.table,net.cell_keys)),
                actual=active, intent=current)


def metrics_for(net,sim,plan,intent,case,mode):
    metrics = {(r["population"],r["mode"]):r for r in sim.metrics(case.name)}
    new = metrics["new","all"]
    all_people = metrics["all","all"]
    count = len(sim.window_departures)
    elapsed = sum(max(0,(p.completion if p.completion is not None else END)-max(0,p.cohort.entry))
                  *p.cohort.size*p.count for p in sim.relevant())
    xfer = sum(n*(END-max(0,t)) for (m,s),delta in sim.state_deltas.items()
               if s=="transfer" for t,n in delta.items() if t<END)
    _,_,_,_,land,_ = q4.charter_services(plan.chains)
    xfer += sum(r["new_people"]*sum(land.get(r["leg_id"],(0,0))) for r in sim.window_departures)
    assert sum(max(0,min(END,hi)-max(0,lo))*n*k for _,_,_,lo,hi,n,k in sim.episodes)==all_people["wait_person_minutes"]
    cells = list(coverage(sim.table,net.cell_keys))
    drift = queue_series(sim)
    recovered = {}
    recovery_start = max(4140 if case.closed else START,*case.releases)
    for port in ("1","10","13"):
        key = port,"car","cars"
        observed = drift.get(key,[0]*(END+1))
        ref = net.normal_queues.get(key,[0]*(END+1))
        opportunities = [r["actual_min"] for r in sim.window_departures if r["from_stop"]==port and
                         r["vehicle_capacity"]>r["total_vehicles"] and r["passenger_capacity"]>r["total_people"]]
        eligible = [a<=b for a,b in zip(observed,ref)]
        recovered[f"peak_{port}"] = max(observed[START:])
        t = q2.freeze_bin(eligible,opportunities,recovery_start)
        t = t if isinstance(t,int) else None
        recovered[f"recovery_{port}"] = t
        recovered[f"confirmed_{port}"] = t+60 if t is not None else None
        recovered[f"rebound_{port}"] = max((max(0,a-b) for a,b in zip(observed[t+60:],ref[t+60:])),
                                          default=0) if t is not None else None
    return dict(scenario=case.name,method=mode,people=new["people"],cars=new["vehicles"],
                completed=new["completed_people"],completed_cars=new["completed_vehicles"],
                completion_rate=new["completion_rate"],waiting=new["waiting_people"],
                transit=new["in_transit_people"],abandoned=new["abandoned_people"],
                unknown=new["unknown_people"],p90=new["p90_window_wait_minutes"],
                p90_walk=metrics["new","walk"]["p90_window_wait_minutes"],
                p90_car=metrics["new","car"]["p90_window_wait_minutes"],
                wait_hours=all_people["wait_people_hours"],vehicle_hours=all_people["wait_vehicle_hours"],
                journey_hours=elapsed/60,transfer_hours=xfer/60,blocked_people=sum(r["people"] for r in sim.refusals),
                blocked_vehicles=sum(r["cars"] for r in sim.refusals),
                missed=sum(r["people"] for r in sim.connection_rows() if r["reason"]!="caught"),
                served=count,void=sum(not v for *key,v in cells),
                protected_void=sum(not v and tuple(key[1:]) in PROTECTED for *key,v in cells),
                gap_fh_lopez=maximum_gap(sim.table),cost=intent.fee,authorized_cost=intent.earmarked,
                checks=sim.checks["conservation_events"],violations=len(sim.violations),**recovered)


def service_groups(sim,case,mode):
    rows = defaultdict(Counter)
    boarded = [(t,g.id,n) for t,_,g,n,stage,_ in sim.embarks if stage==1]
    arrivals = {g.id:g for g in sim.demand if g.entry>=0}
    for g in arrivals.values():
        for group in ("all",g.origin):
            rec = rows[group,g.mode]
            rec["people"] += g.count*g.size
            rec["cars"] += g.count if g.mode=="car" else 0
            for threshold in (60,120,240):
                rec[f"eligible_{threshold}"] += g.count*g.size if g.entry+threshold<=END else 0
    for t,cid,n in boarded:
        if cid not in arrivals:
            continue
        g = arrivals[cid]
        for group in ("all",g.origin):
            for threshold in (60,120,240):
                if g.entry+threshold<=END and t<=g.entry+threshold:
                    rows[group,g.mode][f"within_{threshold}"] += n*g.size
    for p in sim.parties:
        if p.cohort.id not in arrivals:
            continue
        for group in ("all",p.cohort.origin):
            rec = rows[group,p.cohort.mode]
            rec["completed"] += p.count*p.cohort.size if p.state=="completed" else 0
            rec["wait_minutes"] += p.window_wait*p.count*p.cohort.size
    return [{"scenario":case.name,"method":mode,"origin":o,"mode":m,
             **{k:v for k,v in rec.items()},
             **{f"within_{x}":rec[f"within_{x}"] for x in (60,120,240)}} for (o,m),rec in sorted(rows.items())]


def paired(fixed,adaptive):
    a,b = fixed["metrics"],adaptive["metrics"]
    assert (a["people"],a["cars"]) == (b["people"],b["cars"])
    wait = a["wait_hours"]-b["wait_hours"]
    cost = b["cost"]-a["cost"]
    base = dict(scenario=a["scenario"],policy=b["method"],fixed_wait=a["wait_hours"],
                adaptive_wait=b["wait_hours"],wait_saved=wait,wait_pct=wait/a["wait_hours"],
                car_wait_saved=a["vehicle_hours"]-b["vehicle_hours"],
                p90_saved=a["p90"]-b["p90"],completed_gain=b["completed"]-a["completed"],
                abandonment_reduction=a["abandoned"]-b["abandoned"],
                missed_reduction=a["missed"]-b["missed"],void_reduction=a["void"]-b["void"],
                fixed_cost=a["cost"],adaptive_cost=b["cost"],cost_delta=cost,
                net1=20*(a["journey_hours"]-b["journey_hours"])-cost,
                net2=20*(a["journey_hours"]-b["journey_hours"]+wait+
                         a["transfer_hours"]-b["transfer_hours"])-cost)
    return base


class Study:
    def __init__(self, net):
        self.net = net
        self.rows = defaultdict(list)
        self.results = {}

    def add(self, label, case, run):
        row = {"suite":label,**run["metrics"]}
        self.rows["分情景绩效"].append(row)
        for name,key in (("分群服务承诺","groups"),("状态时序","history"),
                         ("逐决策日志","policy"),("报价轨迹","quotes"),("安全与恢复日志","adjusted")):
            self.rows[name].extend({"suite":label,"scenario":case.name,"method":row["method"],**x}
                                   for x in run[key])
        self.rows["筛选诊断"].extend({"suite":label,"scenario":case.name,"method":row["method"],
                                    "reason":k,"count":v} for k,v in run["filters"].items())
        for c in run["actual"].chains:
            self.rows["合同及逐班"].extend({"suite":label,"scenario":case.name,"mode":row["method"],
                                         "vessel":c.vessel.code,"call":c.call,"release":c.release,
                                         "hours":c.hours,**asdict(s)} for s in c.sailings)
        for half,o,d,m,value in run["cells"]:
            self.rows["社区覆盖"].append({"suite":label,"scenario":case.name,"method":row["method"],
                                          "half":half,"origin":o,"destination":d,"mode":m,"offered":value})
        self.results[label,case.name,row["method"]] = (run["metrics"],run["plan"])

    def pair(self, label, case, config, *, mode="rolling", fixed=None, initial=None):
        adaptive = run_case(self.net,case,config,mode,initial=initial)
        return self.receive(label,case,config,mode,adaptive,fixed)

    def receive(self, label, case, config, mode, adaptive, fixed=None):
        if fixed is None:
            fixed = run_case(self.net,case,config,"fixed",initial=adaptive["plan"])
        if (label,case.name,"fixed") not in self.results:
            self.add(label,case,fixed)
        self.add(label,case,adaptive)
        difference = paired(fixed,adaptive)
        self.rows["固定与滚动对照"].append({"suite":label,
                                             "config":json.dumps(asdict(config),sort_keys=True),**difference})
        self.rows["情景与公告"].extend({"suite":label,"scenario":case.name,
                                        "config":json.dumps(asdict(config),sort_keys=True),
                                        "inputs":json.dumps(asdict(case),sort_keys=True),
                                        "minute":t,"messages":json.dumps(events)}
                                       for t,events in sorted(information_events(case).items()))
        self.write()
        print(label,case.name,mode,round(difference["wait_saved"],1),
              adaptive["metrics"]["revisions"],round(adaptive["metrics"]["elapsed_s"],1),flush=True)
        return fixed,adaptive

    def write(self):
        OUT.mkdir(parents=True,exist_ok=True)
        for table,rows in self.rows.items():
            if rows:
                keys = tuple(dict.fromkeys(k for row in rows for k in row))
                q3.write(OUT,table,rows,keys)


WORKER_NET = None


def batch_job(spec):
    global WORKER_NET
    label, case, config, mode, initial, fixed, *options = spec
    try:
        if WORKER_NET is None:
            WORKER_NET = Network()
        adaptive = run_case(WORKER_NET,case,config,mode,initial=initial,
                            veto=options[0] if options else None)
        if fixed is None:
            fixed = run_case(WORKER_NET,case,config,"fixed",initial=adaptive["plan"])
        return adaptive,fixed,None
    except Exception:
        import traceback
        return None,None,traceback.format_exc()


def batch(study, executor, specs):
    for spec,(adaptive,fixed,error) in zip(specs,executor.map(batch_job,specs)):
        label, case, config, mode, *_ = spec
        if error:
            study.rows["运行错误"].append(dict(suite=label,scenario=case.name,policy=mode,error=error))
            print(label,case.name,"FAILED",error,flush=True)
            study.write()
        else:
            yield spec,study.receive(label,case,config,mode,adaptive,fixed)


def regressions(net):
    model = q3.Network(q2.Scenario("q4_nominal",q2.MAIN),runner=net.runner)
    plans, base = q4.rehydrate(model)
    yard = q4.Yard(model,plans["B"])
    reference = q4.q1.read_csv(q4.OUT/"逐班备用船部署.csv")
    rows = [r for r in reference if r["id"]=="B-004"]
    if not rows:
        raise AssertionError("Q4 contract B-004 missing")
    sails = [q4.Sailing(r["origin"],r["destination"],int(r["depart"]),int(r["arrive"]),
                        r["slip_out"],r["slip_in"],r["cars_allowed"]=="True",
                        int(r["capacity"]),r["empty"]=="True") for r in rows]
    uses = [q4.Use(r["port"],r["berth"],int(r["start"]),int(r["end"]),r["kind"])
            for r in q1.read_csv(q4.OUT/"备用泊位与接驳.csv") if r["id"]=="B-004"]
    crews = [(int(r["team"]),int(r["start"]),int(r["end"]))
             for r in q1.read_csv(q4.OUT/"班组轮值.csv") if r["id"]=="B-004"]
    contract = next(r for r in q1.read_csv(q4.OUT/"合同与计费.csv") if r["id"]=="B-004")
    blocks = tuple(q4.Tour(tuple(s for s in sails if lo<=s.depart<hi),
                           tuple(u for u in uses if lo<=u.start<hi and u.kind=="service"),0)
                   for _,lo,hi in crews)
    chain = q4.Chain(q4.FLEET["F"],int(contract["call_min"]),int(contract["release_min"]),
                     float(contract["billed_hours"]),blocks,tuple(uses),tuple(crews),0)
    q4.verify_chains(yard,(chain,))
    replay = q4.replay(model,plans["B"],(chain,))
    assert round(replay["summary"]["person_hours"]*60) == 3886754
    assert [(x["leg_id"],x["total_people"],x["total_vehicles"]) for x in replay["candidate_loads"]] == [
        (r["leg_id"],int(r["passengers"]),int(r["vehicles"])) for r in rows]
    return dict(q1_wait_min=2071010,q2_wait_min=5711705,
                q4_b_wait_min=round(base["B"]["summary"]["person_hours"]*60),
                q4_F_wait_min=round(replay["summary"]["person_hours"]*60),
                q4_archived_F_sailings=len(rows))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenario")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--slice",choices=("tidal","failures","observation","extra"))
    args = parser.parse_args()
    begin = perf_counter()
    net = Network()
    study = Study(net)
    config = Config()
    core = new_cases()
    nominal = next(x for x in core if x.name=="D30_R24")
    if args.slice:
        existing = OUT
        OUT = OUT / ("补跑_"+args.slice)
        if args.slice=="tidal":
            specs = [("core",case,config,"rolling",None,None) for case in core
                     if case.shape=="tidal"]
        elif args.slice=="observation":
            case = next(case for case in pressure_cases(nominal) if case.name=="late_observation")
            specs = [("pressure",case,config,"rolling",None,None)]
        elif args.slice=="extra":
            variants = [(120,1,.7,.0),(240,3,.9,.10)]
            specs = [(f"trigger_{gap}_{k}",nominal,replace(config,gap=gap,ship_count=k,
                                                           low_pressure=low,net_guard=guard),
                      "rolling",None,None) for gap,k,low,guard in variants]
            specs.append(("wait_one_round",nominal,config,"rolling",None,None,1800))
        else:
            lookup = {case.name:case for case in [*core,*pressure_cases(nominal)]}
            specs = []
            errors = existing/"运行错误.csv"
            if not errors.is_file():
                errors = existing/"复现归档"/errors.name
            for row in q1.read_csv(errors):
                suite = row["suite"]
                if (suite=="core" and lookup[row["scenario"]].shape=="tidal") or suite.startswith("pilot"):
                    continue
                c = config
                if suite=="authorized150":
                    c=replace(c,allowance=150_000)
                elif suite=="authorized200":
                    c=replace(c,allowance=200_000)
                elif suite=="value1":
                    c=replace(c,value=1)
                elif suite=="missed234":
                    c=replace(c,missed_cap=234)
                elif suite.startswith("guard_"):
                    val=suite.split("_")[1]
                    c=replace(c,group_guard=None if val=="None" else float(val))
                specs.append((suite,lookup[row["scenario"]],c,row["policy"],None,None))
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            recovered_compound = None
            for _ in batch(study,executor,specs):
                spec,(a,b) = _
                if args.slice=="failures" and spec[0]=="pressure" and spec[1].name=="compound":
                    recovered_compound = spec[1],a,b
            if recovered_compound:
                case,f,a = recovered_compound
                specs = [("ablation_card",case,config,"card",a["plan"],f)]
                specs.extend((f"guard_{v}",case,replace(config,group_guard=v),"rolling",None,None)
                             for v in (None,.50))
                for _ in batch(study,executor,specs):
                    pass
        return
    if args.smoke or args.scenario:
        target = next(x for x in [*core,*pressure_cases(nominal)]
                      if x.name==(args.scenario or nominal.name))
        study.pair("smoke",target,config)
        return

    # Both pilot cells are excluded from the final measured cohort.
    pilots = [replace(nominal,name="pilot_nominal"),
              replace(nominal,name="pilot_combination",repair=(32,35),peak="wide",rate=45,
                      mobilization=180)]
    estimates = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for trial in (config,replace(config,count=6),replace(config,count=6,step=60),
                      replace(config,count=6,step=60,horizon=2880)):
            pilot_label = f"pilot_{trial.count}_{trial.step}_{trial.horizon}"
            submitted = [(pilot_label,case,trial,"rolling",None,None) for case in pilots]
            pilot_seconds = [a["metrics"]["elapsed_s"]+b["metrics"]["elapsed_s"]
                             for _,(a,b) in batch(study,executor,submitted)]
            if len(pilot_seconds) != len(pilots):
                raise RuntimeError("Resolve pilot error before continuing")
            cost = 9*max(pilot_seconds)
            estimates.append({"config":asdict(trial),"estimated_9_seconds":cost})
            if cost <= 7200:
                config = trial
                break
        else:
            raise RuntimeError("No declared single compute grade fits the paired runtime budget")

        first = [("core",case,config,"rolling",None,None) for case in core]
        if not args.core_only:
            pressure = pressure_cases(nominal)
            first.extend(("pressure",case,config,"rolling",None,None) for case in pressure)
            first.extend(("authorized150",case,replace(config,allowance=150_000),"rolling",None,None)
                         for case in core)
            first.extend(((f"authorized200",nominal,replace(config,allowance=200_000),"rolling",None,None),
                          ("value1",nominal,replace(config,value=1),"rolling",None,None),
                          ("missed234",nominal,replace(config,missed_cap=234),"rolling",None,None)))
        references = {}
        for (label,case,*_), (fixed,adaptive) in batch(study,executor,first):
            if (label,case.name) in {("core",nominal.name),("pressure","compound")}:
                references[case.name] = fixed,adaptive["plan"]
        nominal_fixed,nominal_initial = references[nominal.name]
        if not args.core_only:
            complement = []
            for case in (nominal,pressure[-1]):
                if case.name in references:
                    f,start = references[case.name]
                    complement.append(("ablation_card",case,config,"card",start,f))
                    for guard_level in (None,.50):
                        complement.append((f"guard_{guard_level}",case,replace(config,group_guard=guard_level),
                                           "rolling",None,None))
            for mode in ("no_purchase","no_reassign"):
                complement.append(("ablation",nominal,config,mode,nominal_initial,nominal_fixed))
            for _ in batch(study,executor,complement):
                pass
    check = regressions(net)
    core_rows = [r for r in study.rows["固定与滚动对照"] if r["suite"]=="core"]
    summary = dict(compute=asdict(config),pilot=estimates,elapsed_seconds=perf_counter()-begin,
                   cases=len(core_rows),worst=min(r["wait_saved"] for r in core_rows),
                   median=median(r["wait_saved"] for r in core_rows),regression=check,
                   failed=len(study.rows["运行错误"]),
                   initial_ordinary={"name":nominal_initial.name,"fee":nominal_initial.fee})
    (OUT / "运行摘要.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
