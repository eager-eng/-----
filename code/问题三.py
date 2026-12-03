"""Q3 ferry rescheduling with berth-constrained path selection and integer replay."""

import argparse
import csv
import hashlib
import json
import math
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import 问题二 as q2

q1 = q2.q1
END = q2.END
OUT = q1.ROOT / "outputs" / "问题三计算结果"
PREP = q1.ROOT / "outputs" / "问题三准备"
SHIPS = ("2", "33", "38", "69")
REGULAR = (360, 1320)
PHASES = ((1440, 2880), (2880, 3600), (3600, 4140), (4140, END))
POLICY = (None, 360, 300, 270, 240, 210, 180)
PROXY_STEP = 15


@dataclass(frozen=True)
class Task:
    id: str
    ship: str
    origin: str
    destination: str
    dep: int
    arr: int
    empty: bool = False
    source: str = ""

    def leg(self):
        return q1.Leg(self.id, self.ship, self.origin, self.destination, self.dep, self.arr)


@dataclass(frozen=True)
class Approach:
    port: str
    ship: str
    arrival: int
    departure: int
    inbound: str
    outbound: str


@dataclass(frozen=True)
class Slot:
    port: str
    berth: str
    start: int
    end: int
    kind: str


@dataclass
class Plan:
    paths: tuple
    berths: list
    labels: tuple = ()


@dataclass(frozen=True)
class Column:
    tasks: tuple
    labels: tuple
    contacts: tuple


def write(directory, name, rows, fields=None):
    directory.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def clip(lo, hi, left=0, right=END):
    return max(0, min(hi, right) - max(lo, left))


def contact(left, right):
    return Approach(left.destination, left.ship, left.arr, right.dep, left.id, right.id)


def key_for(visit):
    return Approach(visit.port, visit.ship, visit.start, visit.end, visit.inbound, visit.outbound)


def max_gap(points, lo, hi):
    ordered = sorted({lo, hi, *(p for p in points if lo <= p <= hi)})
    return max(b - a for a, b in zip(ordered, ordered[1:]))


def summary_counts(tasks):
    return sum(not f.empty and 0 <= f.dep < END for f in tasks)


class Replay(q2.Replay):
    """Keep Q2's original references while comparing newly advertised alternatives."""

    def __init__(self, *args, opportunity_notices=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.opportunity_notices = set(opportunity_notices)
        self.boundaries = {}
        self.embarks = []
        self.journey_by_id = {g.id: g for g in self.demand}
        self.last_events = {}

    def pattern(self, service_id):
        if service_id in self.nominal.services:
            return super().pattern(service_id)
        service = self.table.services[service_id]
        return (service.origin, *(self.table.legs[f].destination for f in service.legs))

    def run(self):
        for instant in (1440, 2880, 3600, 3660, 4140, END):
            self.push(instant, -1 if instant < END else 5, "q3_boundary", instant)
        return super().run()

    def extra_event(self, time, kind, table):
        if kind == "q3_boundary":
            self.boundaries[time] = {
                "states": {f"{state}_{unit}": self.counts[state, unit]
                           for state in q1.STATES for unit in ("people", "cars")},
                "queue": [[p.cohort.id, p.port, p.cohort.destination, p.cohort.mode, p.ready,
                           p.count, p.cohort.size, p.booking, list(p.path)]
                          for p in self.parties if p.state == "waiting"],
                "onboard": {v: [[p.cohort.id, p.count, p.service] for p in parties]
                            for v, parties in self.onboard.items()},
                "last_events": dict(self.last_events),
            }
            return
        super().extra_event(time, kind, table)
        if time not in self.opportunity_notices or not self.scenario.reroute:
            return
        for p in self.parties:
            if p.state != "waiting" or p.booking or not p.path:
                continue
            old = p.path
            new = table.path(p.port, p.cohort.destination, p.cohort.mode, max(time, p.ready),
                             transfers=int(p.stage == 0), visited=p.visited)
            if new and new != old and table.arr(new[-1]) < table.arr(old[-1]):
                prior = table.services[old[0]].first
                self.waiting_on[prior] = [entry for entry in self.waiting_on[prior] if entry is not p]
                p.path = new
                self.waiting_on[table.services[new[0]].first].append(p)
                self.route_changes.append({
                    "minute": time, "cohort_id": p.cohort.id, "port": p.port,
                    "people": p.count * p.cohort.size, "mode": p.cohort.mode,
                    "old": " ".join(old), "new": " ".join(new), "reason": "faster_published",
                })

    def depart(self, leg, time):
        prior = {p.id for p in self.onboard[leg.ship]}
        super().depart(leg, time)
        self.last_events[leg.ship] = ("departure", leg.id, time, leg.origin, leg.destination)
        for party in self.onboard[leg.ship]:
            if party.id in prior:
                continue
            if time >= 0:
                assert party.service in getattr(self.public, "offered", self.public.services)
                self.embarks.append((time, leg.origin, party.cohort, party.count, party.stage, party.service))

    def arrive(self, leg, time):
        super().arrive(leg, time)
        self.last_events[leg.ship] = ("arrival", leg.id, time, leg.origin, leg.destination)


class Network:
    def __init__(self, scenario, runner=None, extra_turn=0, stricter=False, weather=1.0, crew_trim=0):
        self.runner = runner or q2.Experiments(*q1.load_network())
        self.scenario = scenario
        self.extra_turn = extra_turn
        self.stricter = stricter
        self.weather = weather
        self.crew_trim = crew_trim
        self.normal = self.runner.nominal
        self.profiles = self.runner.profiles
        self.raw_paths = self.runner.blocks
        self.raw = {f.id: f for block in self.raw_paths.values() for f in block}
        self.orig_next = {a.id: b.id for block in self.raw_paths.values() for a, b in zip(block, block[1:])}
        self.origin_times = {f.id: (f.dep, f.arr) for f in self.raw.values()}
        self.reference = self.runner.schedule(scenario)
        outage = replace(scenario, factors=scenario.factors.replace("B", ""), clear=0)
        self.early = self.runner.schedule(outage)
        self.slips = {}
        self.tie_up = {}
        for row in q1.read_csv(q1.COMMON / "码头与泊位.csv"):
            p = row["gtfs_stop_id"]
            self.slips[p] = row["main_slip_numbers"].split(";")
            self.tie_up[p] = row["tie_up_slip_numbers"].split(";") if row["tie_up_slip_numbers"] else []
        self.sailings = {(row["from_stop"], row["to_stop"]): int(row["scheduled_sailing_max_minutes"])
                         for row in q1.read_csv(q1.COMMON / "计划航时参考.csv")}
        self.direct_car = {(s.origin, s.destination) for s in self.normal.services.values()
                           if len(s.legs) == 1 and s.car_status == "allowed" and "1" in (s.origin, s.destination)}
        self.car_on_tillikum = {(s.origin, s.destination) for s in self.normal.services.values()
                               if len(s.legs) == 1 and s.car_status == "allowed"
                               and self.normal.legs[s.first].ship == "33"}
        self.actual = {}
        self.baseline_paths = []
        self.fixed_visits = {}
        self.known_slips = defaultdict(set)
        self.partition_reference()
        self.baseline_paths = tuple(self.baseline_paths)
        self.anchor_maps = [{f.id: f for f in path if f.dep < 1500 or f.dep >= END}
                            for path in self.baseline_paths]
        for v, b in self.runner.base.berths:
            self.known_slips[v.ship, v.port, v.kind == "mooring"].add(b)
        self.demand, self.added = self.make_demand(scenario)
        self.groups = {g.id: g for g in self.demand}
        self.baseline = Plan(self.baseline_paths, [(v, s) for v, s in self.reference.berths], ("reference",))
        self.seed_results = self.run_baseline()
        self.probed_od = self.make_policy_grid()
        self.crew = self.crew_envelopes()
        self.recorded_net = {}
        self.set_feedback(self.seed_results)
        self.solver_log = []

    def make_demand(self, scenario, demand_scale=1):
        if scenario.shape not in self.runner.demands or demand_scale != 1:
            params = replace(q1.Parameters(), shape=scenario.shape, demand_scale=demand_scale)
            base = q1.create_demand(self.normal, self.profiles, params)
        else:
            base = self.runner.demands[scenario.shape]
        extra = q2.shock_arrivals(base, self.normal, scenario.peaks)[0] if "C" in scenario.factors else []
        return [*base, *(g for g, _ in extra)], {g.id for g, _ in extra}

    def partition_reference(self):
        for ship in SHIPS:
            path = tuple(Task(f.id, ship, f.origin, f.destination, *self.reference.timings[f.id],
                              f.id in self.runner.empty, f.id)
                         for f in self.raw_paths[ship] if f.id in self.reference.timings)
            self.actual.update((f.id, f) for f in path)
            self.baseline_paths.append(path)
            for left, right in zip(path, path[1:]):
                self.fixed_visits[contact(left, right)] = []
        membership = {(c.ship, c.inbound, c.outbound): c for c in self.fixed_visits}
        for v, s in self.reference.berths:
            c = membership.get((v.ship, v.inbound, v.outbound))
            if c:
                self.fixed_visits[c].append(Slot(v.port, s, v.start, v.end, v.kind))

    def run_baseline(self):
        return self.runner.run(self.scenario)

    def set_feedback(self, result):
        self.recorded_net.update({
            row["leg_id"]: (row["continuing_people"], row["continuing_vehicles"])
            for row in result["sim"].window_departures
        })
        previous_demand = Counter()
        exposure = Counter()
        for g in self.demand:
            if 0 <= g.entry < END:
                h = g.entry // PROXY_STEP
                previous_demand[g.origin, h, "P"] += g.count * g.size
                if g.mode == "car":
                    previous_demand[g.origin, h, "V"] += g.count
        for ident, p, mode, lo, hi, n, size in result["sim"].episodes:
            for h in range(max(0, lo) // PROXY_STEP, (min(END, hi) + PROXY_STEP - 1) // PROXY_STEP):
                length = clip(lo, hi, h * PROXY_STEP, (h + 1) * PROXY_STEP)
                exposure[p, h, "P"] += n * size * length
                if mode == "car":
                    exposure[p, h, "V"] += n * length
        self.exposure = exposure
        self.proxy_demand = previous_demand

    def crew_envelopes(self):
        result = {}
        for ship, base in zip(SHIPS, self.baseline_paths):
            nominal = self.raw_paths[ship]
            for day in range(1, 5):
                lo, hi = day * 1440, (day + 1) * 1440
                a = [f for f in nominal if lo <= f.dep < hi]
                b = [f for f in base if lo <= f.dep < hi]
                if not a and not b:
                    continue
                result[ship, day] = {
                    "first": min(f.dep for f in a + b), "last": max(f.arr for f in a + b),
                    "sail": max(self.work(a)[0], self.work(b)[0]),
                    "work": max(self.work(a)[1], self.work(b)[1]),
                }
        return result

    @staticmethod
    def work(seq):
        sail = sum(f.arr - f.dep for f in seq)
        port_work = sum(min(20, max(0, b.dep - a.arr)) for a, b in zip(seq, seq[1:]))
        return sail, sail + port_work + (10 if seq else 0)

    def inherited(self, a, b):
        return (a.id in self.raw and b.id in self.raw and self.orig_next.get(a.id) == b.id
                and a.ship == self.raw[a.id].ship == self.raw[b.id].ship)

    def turn(self, left, right):
        if self.inherited(left, right):
            gap = self.raw[right.id].dep - self.raw[left.id].arr
            return min(gap, 20) + (self.extra_turn if gap > 0 else 0)
        if left.destination == "1":
            return 20 + self.extra_turn
        if left.origin != right.destination and not left.empty and not right.empty:
            return 7 + self.extra_turn
        return (10 if left.ship == "33" else 15) + self.extra_turn

    def allowed_slots(self, c):
        inherited = self.fixed_visits.get(c)
        if inherited:
            candidates = [tuple(inherited)]
            # The fitted single-berth assignment is a reproducible seed. Open a
            # second ANA option on paths that change this part of the calendar.
            return candidates
        p, start, end = c.port, c.arrival, c.departure
        main = self.slips[p]
        tie = self.tie_up[p] if self.scenario.parking else []
        if self.stricter:
            main = [s for s in main if s in self.known_slips[c.ship, p, False]]
            tie = [s for s in tie if s in self.known_slips[c.ship, p, True]]
        sealed = self.scenario.sealed
        def usable(s):
            return (not sealed or (s.port, s.berth) != sealed[:2]
                    or not q2.overlap(s.start, max(s.start + 1, s.end), *sealed[2:]))

        kind = "through" if start == end else "service"
        choices = [(Slot(p, s, start, end, kind),) for s in main]
        if end - start >= 60 and tie:
            choices += [(Slot(p, a, start, start + 5, "unload_to_moor"),
                         Slot(p, t, start + 5, end - 5, "mooring"),
                         Slot(p, b, end - 5, end, "moor_to_load"))
                        for a, t, b in product(main, tie, main)]
        return [opt for opt in choices if all(usable(s) for s in opt)]

    def validate_path(self, tasks, base, min_notice=1440):
        base_map = {f.id: f for f in base}
        index = SHIPS.index(base[0].ship)
        ship = SHIPS[index]
        observed = {f.id: f for f in tasks}
        if len(observed) != len(tasks) or tasks[0] != base[0] or tasks[-1] != base[-1]:
            return False
        if any(observed.get(i) != f for i, f in self.anchor_maps[index].items()):
            return False
        if any(observed.get(i) != f and f.dep < min_notice + 60 for i, f in base_map.items()):
            return False
        daily = defaultdict(list)
        for f in tasks:
            if f == base_map.get(f.id):
                continue
            original = self.raw.get(f.id)
            notice = 3600 if 3660 <= f.dep < 4400 and self.scenario.sealed == q2.MAIN_CLOSURE else min_notice
            ready = min(f.dep, original.dep) if original else f.dep
            if ready < max(min_notice, notice) + 60 or f.dep >= END:
                return False
            if f.dep < 1440 or f.arr <= f.dep or (f.origin, f.destination) not in self.sailings:
                return False
            if ship in self.scenario.stopped and q2.overlap(f.dep, f.arr, *q2.OUTAGE):
                return False
            env = self.crew.get((ship, f.dep // 1440))
            if env is None or not env["first"] <= f.dep or f.arr > env["last"]:
                return False
            daily[f.dep // 1440].append(f)
        for day in daily:
            seq = [f for f in tasks if f.dep // 1440 == day]
            sail, work = self.work(seq)
            env = self.crew[ship, day]
            if sail > env["sail"] - self.crew_trim or work > env["work"] - self.crew_trim:
                return False
        for a, b in zip(tasks, tasks[1:]):
            if a.destination != b.origin or a.arr > b.dep:
                return False
            c = contact(a, b)
            if c not in self.fixed_visits and (b.dep - a.arr < self.turn(a, b) or not self.allowed_slots(c)):
                return False
        return True

    def make_policy_grid(self):
        params = q1.Parameters()
        active = {(g.origin, g.destination, g.mode) for g in self.runner.demands["baseline"] if 1440 <= g.entry < END}
        cells = []
        for day in range(1, 4):
            lo, hi = day * 1440 + REGULAR[0], day * 1440 + REGULAR[1]
            for o, d, m in sorted(active):
                choices = self.normal.options(o, d, m)
                starts = [self.normal.dep(p[0]) for p in choices
                          if lo <= self.normal.dep(p[0]) < hi and self.normal.arr(p[-1]) <= (day + 1) * 1440 + 180]
                if starts:
                    cells.append((day, o, d, m, tuple(starts)))
        return cells

    def make_services(self, paths):
        index = {task.id: task for path in paths for task in path if not task.empty}
        next_id = {f.id: h.id for path in paths for f, h in zip(path, path[1:])}
        services = {}
        for s in self.normal.services.values():
            if any(key not in index for key in s.legs):
                continue
            if any(next_id.get(a) != b for a, b in zip(s.legs, s.legs[1:])):
                continue
            ship = index[s.first].ship
            old_ship = self.normal.legs[s.first].ship
            car = s.car_status
            if ship != old_ship and "1" not in (s.origin, s.destination) and car == "allowed" and ship != "33":
                car = "unverified"
            services[s.id] = replace(s, car_status=car)
        for f in index.values():
            if f.id in self.normal.services:
                continue
            od = f.origin, f.destination
            car = od in self.direct_car or (f.ship == "33" and od in self.car_on_tillikum)
            services[f.id] = q1.Service(f.id, *od, (f.id,), "allowed" if car else "unverified", False)
        # Multi-stop templates offer through journeys for walkers. Vehicle
        # permissions are attached only to certified original OD services.
        for path in paths:
            for i, first in enumerate(path):
                if first.empty:
                    continue
                for size in (2, 3):
                    seq = path[i:i + size]
                    if len(seq) != size or any(f.empty for f in seq):
                        continue
                    if not all(0 <= b.dep - a.arr <= 12 for a, b in zip(seq, seq[1:])):
                        continue
                    if not any(f.id.startswith("q3:") for f in seq):
                        continue
                    od = first.origin, seq[-1].destination
                    if od[0] == od[1] or len({first.origin, *(f.destination for f in seq)}) <= size:
                        continue
                    keys = tuple(f.id for f in seq)
                    ident = "q3:through:" + hashlib.sha1("|".join(keys).encode()).hexdigest()[:13]
                    services[ident] = q1.Service(ident, *od, keys, "unverified", False)
        return index, services

    def tables(self, plan, params, delayed_notice=False):
        active, offered = self.make_services(plan.paths)
        all_services = {**self.normal.services, **offered}
        all_times = {**self.normal.timings, **{i: (f.dep, f.arr) for i, f in active.items()}}

        def table(selected, index, times):
            item = q1.Timetable({i: f.leg() for i, f in index.items()}, selected, params, times)
            item.offered = set(selected)
            item.services = all_services
            return item

        final = table(offered, active, all_times)
        early_legs = {
            i: Task(i, self.raw[i].ship, self.raw[i].origin, self.raw[i].destination, *xy)
            for i, xy in self.early.timings.items() if i in self.normal.legs
        }
        closing = self.scenario.sealed
        if not closing:
            return final, [(1440, final)]
        reveal = closing[2] - self.scenario.notice_lead
        late_guard = reveal + 60
        # Closures are announced through the Q2 channel. Only tasks that could
        # legally be announced before the reveal are grafted into that version.
        pre = {}
        for i, f in early_legs.items():
            nominal_dep = self.raw[i].dep
            if nominal_dep >= late_guard or f.dep >= late_guard:
                pre[i] = f
            elif i in active:
                pre[i] = active[i]
        if not delayed_notice:
            for i, f in active.items():
                if f.dep < late_guard:
                    pre[i] = f
        early_paths = tuple(tuple(sorted((f for f in pre.values() if f.ship == v),
                                         key=lambda f: (f.dep, f.arr, f.id))) for v in SHIPS)
        _, pre_services = self.make_services(early_paths)
        # Preserve immutable reference definitions even if a leg is withdrawn.
        all_services.update({i: s for i, s in pre_services.items() if i not in all_services})
        early_times = {**all_times, **{i: (f.dep, f.arr) for i, f in pre.items()}}
        notices = [(1440, table(pre_services, pre, early_times)), (reveal, final)]
        return final, notices

    def replay(self, plan, scenario=None, demand=None, added=None, baseline=None, delayed_notice=False, hold=0):
        scenario = scenario or self.scenario
        demand = self.demand if demand is None else demand
        added = self.added if added is None else added
        params = replace(q1.Parameters(), patience=scenario.patience, downstream_hold=hold)
        if baseline:
            execution = self.reference
            table = q2.executable_table(self.normal, execution, params)
            early = q2.executable_table(self.normal, self.early, params)
            notices = [(1440, early)]
            if scenario.sealed:
                notices.append((scenario.sealed[2] - scenario.notice_lead, table))
            elif self.early.timings != execution.timings:
                notices.append((2880, table))
        else:
            table, notices = self.tables(plan, params, delayed_notice)
        instants = [] if baseline else [t for t, _ in notices]
        sim = Replay(table, demand, self.profiles, params, self.normal, scenario, notices, added,
                     opportunity_notices=instants).run()
        return measure(self, plan, sim, table)

    def shift_versions(self, base, phase):
        lo, hi = PHASES[phase]
        for i, first in enumerate(base[1:-1], 1):
            if not lo <= first.dep < hi or first.dep < 1500:
                continue
            for size in (1, 2, 3, 5):
                changed = base[i:i + size]
                if len(changed) != size or changed[-1].dep >= hi:
                    continue
                if phase == 2 and not any("1" in (f.origin, f.destination) for f in changed):
                    continue
                shifts = (-25, -20, -15, -10, -5, 5, 10, 15, 20, 25) if phase == 2 else (-30, -15, 15, 30)
                for delta in shifts:
                    edited = tuple(replace(f, dep=f.dep + delta, arr=f.arr + delta) for f in changed)
                    yield base[:i] + edited + base[i + size:], "C2" if phase == 2 else "retime"

    def restoration_versions(self, base, pure):
        ship = base[0].ship
        nominal = self.raw_paths[ship]
        positions = {f.id: i for i, f in enumerate(nominal)}
        for i, left in enumerate(base[:-1]):
            if not 2880 <= left.dep < 5200:
                continue
            for j in range(i + 1, min(i + 6, len(base))):
                right = base[j]
                raw = nominal[positions[left.id] + 1:positions[right.id]]
                if not raw or not any(f.id not in self.actual for f in raw):
                    continue
                if pure and (raw[0].dep < 3660 or raw[0].dep > 4270):
                    continue
                for delta in (0, 5, 10, 15, 20, 25, -5, -10, -15, -20, -25):
                    result = []
                    previous = left
                    for f in raw:
                        sample = Task(f.id, ship, f.origin, f.destination, f.dep, f.arr, f.id in self.runner.empty, f.id)
                        d = max(sample.dep + delta, previous.arr + self.turn(previous, sample))
                        if abs(d - f.dep) > (25 if pure else 30):
                            break
                        sample = replace(sample, dep=d, arr=d + f.arr - f.dep)
                        result.append(sample)
                        previous = sample
                    if len(result) == len(raw):
                        yield base[:i + 1] + tuple(result) + base[j:], "C2"

    def make_task(self, ship, origin, dest, dep, empty=False, source=""):
        duration = math.ceil(self.sailings[origin, dest] * self.weather)
        code = f"q3:{ship}:{dep}:{origin}:{dest}:{int(empty)}"
        return Task(code, ship, origin, dest, dep, dep + duration, empty, source)

    def bridges(self, start, end):
        paths = []
        for n in (0, 1, 2):
            for middle in product(q1.PORTS, repeat=n):
                seq = (start, *middle, end)
                od = list(zip(seq, seq[1:]))
                if all(a != b and (a, b) in self.sailings for a, b in od):
                    paths.append(seq)
        return paths

    def bridge_versions(self, base, long=False):
        ship = base[0].ship
        for i, left in enumerate(base[:-1]):
            if not 1480 <= left.arr < 5480:
                continue
            for j in range(i + 1, min(i + (10 if long else 8), len(base))):
                right = base[j]
                span = right.dep - left.arr
                if span < 70 or span > (730 if long else 585):
                    continue
                removed = base[i + 1:j]
                if any(f.dep < 1500 or f.dep >= END for f in removed):
                    continue
                for ports in self.bridges(left.destination, right.origin):
                    if len(ports) == 2 and any(f.origin == ports[0] and f.destination == ports[1]
                                               for f in removed) and len(removed) == 1:
                        continue
                    if not any(p in {"1", "10", "13"} for p in ports):
                        continue
                    for mode in ("service", "empty_first"):
                        if mode == "empty_first" and (len(ports) < 3 or ports[1] != "10"):
                            continue
                        if mode == "empty_first" and not removed:
                            continue
                        offsets = (0, 15, 30, 45, 60, 90, 120) if long else (0, 15, 30, 60)
                        for offset in offsets:
                            tasks = []
                            prev = left
                            for idx, (o, d) in enumerate(zip(ports, ports[1:])):
                                prototype = self.make_task(ship, o, d, prev.arr,
                                                           mode == "empty_first" and idx == 0)
                                dep = prev.arr + self.turn(prev, prototype) + (offset if idx == 0 else 0)
                                if 3600 <= dep < 3660 and self.scenario.sealed == q2.MAIN_CLOSURE:
                                    dep = 3660
                                prototype = self.make_task(ship, o, d, dep, prototype.empty)
                                if prototype.arr >= right.dep:
                                    break
                                tasks.append(prototype)
                                prev = prototype
                            if len(tasks) != len(ports) - 1:
                                continue
                            if right.dep - prev.arr < self.turn(prev, right):
                                continue
                            # Through programmes with small positive dwell can
                            # be sold as a single walking journey.
                            marine = (len(ports) >= 4 and len(set(ports)) >= 3)
                            if mode == "empty_first":
                                family = "C1"
                            elif marine:
                                family = "C4"
                            elif "10" in ports and "1" in ports:
                                family = "C3"
                            elif ship == "33" and "1" not in ports:
                                family = "island_loop"
                            elif any("1" in (f.origin, f.destination) and 3660 <= f.dep < 4140 for f in tasks):
                                family = "C2"
                            else:
                                family = "local"
                            yield base[:i + 1] + tuple(tasks) + base[j:], family

    def substitutions(self, base):
        """Recover another boat's withdrawn direct ticketed service if it fits."""
        ship = base[0].ship
        foreign = defaultdict(list)
        for f in self.raw.values():
            if (f.ship != ship and f.id not in self.actual and f.id in self.normal.services
                    and 1500 <= f.dep < END and f.id not in self.runner.empty):
                foreign[f.origin, f.destination].append(f)
        for i, left in enumerate(base[:-2]):
            if not 1500 <= left.arr < END:
                continue
            for j in range(i + 1, min(i + 6, len(base))):
                right = base[j]
                for f in foreign[left.destination, right.origin]:
                    if not left.arr <= f.dep < right.dep:
                        continue
                    for shift in (0, 15, -15):
                        t = self.make_task(ship, f.origin, f.destination, f.dep + shift, False, f.id)
                        t = replace(t, id=f.id)
                        if left.arr + self.turn(left, t) <= t.dep and t.arr + self.turn(t, right) <= right.dep:
                            yield base[:i + 1] + (t,) + base[j:], "substitute"

    def contacts(self, path):
        return tuple(contact(a, b) for a, b in zip(path, path[1:])
                     if a.arr < END + 360 and b.dep > 1440)

    def column(self, path, labels):
        return Column(path, labels, self.contacts(path))

    def proxy_score(self, path, policy, reference=None):
        score = 0.0
        modified = {f.id for f in path if f != self.actual.get(f.id)}
        for f in path:
            if f.empty or not 1440 <= f.dep < END:
                continue
            cap = self.profiles[f.ship]
            carry = self.recorded_net.get(f.id, self.recorded_net.get(f.source, (100, 20)))
            h = f.dep // PROXY_STEP
            a = {}
            s = self.normal.services.get(f.id)
            car_ok = (s is not None and s.car_status == "allowed" and
                      ("1" in (f.origin, f.destination) or f.ship == "33")
                      or s is None and ((f.origin, f.destination) in self.direct_car or
                                        f.ship == "33" and (f.origin, f.destination) in self.car_on_tillikum))
            for m, capname, continued in (
                    ("P", "vesselwatch_max_passengers", carry[0]),
                    ("V", "vesselwatch_max_vehicles", carry[1])):
                if m == "V" and not car_ok:
                    continue
                pressure = self.exposure.get((f.origin, h, m), 0) / PROXY_STEP
                demand = self.proxy_demand[f.origin, h, m]
                units = min(max(0, int(cap[capname]) - continued), max(5, demand + pressure))
                a[m] = units * (1 + min(3, pressure / (70 if m == "P" else 25))) / (250 if m == "P" else 70)
            boost = 1
            if policy == "A" and {f.origin, f.destination} == {"1", "10"}:
                boost = 2.8
            if policy == "B":
                boost = 1.9 if f.origin in {"13", "18"} else 1.3 if f.destination in {"13", "18"} else 1
            score += boost * sum(a.values())
        score += 0.12 * summary_counts(path)
        score -= 0.02 * len(modified)
        score -= 0.008 * sum(f.arr - f.dep for f in path if f.empty and f.id in modified)
        return score

    def library(self, pure=False, wider=False, phase_set=(0, 1, 2, 3), min_notice=1440, anchor=None):
        all_ships = []
        for vessel_index, base in enumerate(self.baseline_paths):
            seed = anchor.paths[vessel_index] if anchor else base
            seen = {seed: ("seed",)}
            if not anchor:
                seen[base] = ("reference",)
            raw = []
            for p in phase_set:
                if not pure or p == 2:
                    raw.extend(self.shift_versions(seed, p))
            if not anchor:
                raw.extend(self.restoration_versions(seed, pure))
                if not pure:
                    raw.extend(self.bridge_versions(seed, wider))
                    raw.extend(self.substitutions(seed))
            checked = []
            for path, label in raw:
                if path in seen:
                    continue
                seen[path] = (label,)
                changed = self.changed_phase(path, seed)
                if not changed.issubset(set(phase_set)):
                    continue
                if pure and (changed - {2, 3} or any(
                        f.id not in self.raw or f.ship != self.raw[f.id].ship for f in path)):
                    continue
                if self.validate_path(path, base, min_notice):
                    checked.append(self.column(path, (label,)))
            groups = defaultdict(list)
            for candidate in checked:
                bucket = (tuple(self.changed_phase(candidate.tasks, base)), candidate.labels[0])
                groups[bucket].append(candidate)
            retained = {seed: self.column(seed, ("seed",))}
            for group in groups.values():
                for policy in ("A", "B"):
                    group.sort(key=lambda c: (-self.proxy_score(c.tasks, policy), self.signature(c.tasks)))
                    for candidate in group[:(10 if wider else 5)]:
                        retained[candidate.tasks] = candidate
            if not pure and not anchor:
                combined = self.combine_edits(base, list(retained.values()), min_notice, wider)
                for candidate in combined:
                    retained[candidate.tasks] = candidate
            all_ships.append(tuple(retained.values()))
        return tuple(all_ships)

    @staticmethod
    def changed_phase(path, base):
        one, two = {f.id: f for f in path}, {f.id: f for f in base}
        changed = {v.dep for i in set(one) | set(two) if one.get(i) != two.get(i)
                   for v in (one.get(i), two.get(i)) if v}
        return {p for p, (lo, hi) in enumerate(PHASES) if any(lo <= t < hi for t in changed)}

    @staticmethod
    def signature(path):
        return tuple((f.dep, f.id) for f in path)

    def combine_edits(self, base, columns, min_notice, wider):
        grouped = defaultdict(list)
        for c in columns:
            key = self.changed_phase(c.tasks, base)
            if len(key) == 1:
                grouped[next(iter(key))].append(c)
        out = {}
        for p, q in combinations(sorted(grouped), 2):
            for policy in ("A", "B"):
                left = sorted(grouped[p], key=lambda c: -self.proxy_score(c.tasks, policy))[:(6 if wider else 3)]
                right = sorted(grouped[q], key=lambda c: -self.proxy_score(c.tasks, policy))[:(6 if wider else 3)]
                for a, b in product(left, right):
                    first, second = PHASES[p], PHASES[q]
                    items = [f for f in base if not (first[0] <= f.dep < first[1] or second[0] <= f.dep < second[1])]
                    items.extend(f for f in a.tasks if first[0] <= f.dep < first[1])
                    items.extend(f for f in b.tasks if second[0] <= f.dep < second[1])
                    path = tuple(sorted(items, key=lambda f: (f.dep, f.arr, f.id)))
                    if path not in out and self.validate_path(path, base, min_notice):
                        out[path] = self.column(path, a.labels + b.labels)
        return list(out.values())


class Linear:
    def __init__(self):
        self.coeff = []
        self.integrality = []
        self.upper = []
        self.rows = []

    def var(self, objective=0, upper=1, integral=True):
        idx = len(self.coeff)
        self.coeff.append(objective)
        self.upper.append(upper)
        self.integrality.append(int(integral))
        return idx

    def row(self, items, lo=-np.inf, hi=np.inf):
        coefficients = Counter()
        for idx, number in items:
            coefficients[idx] += number
        self.rows.append(({k: v for k, v in coefficients.items() if v}, lo, hi))

    def solve(self, seconds):
        ii, jj, values = [], [], []
        for row_idx, (items, _, _) in enumerate(self.rows):
            ii.extend([row_idx] * len(items))
            jj.extend(items)
            values.extend(items.values())
        matrix = coo_matrix((values, (ii, jj)), shape=(len(self.rows), len(self.coeff))).tocsc()
        lo = [r[1] for r in self.rows]
        hi = [r[2] for r in self.rows]
        return milp(np.array(self.coeff), integrality=self.integrality,
                    bounds=Bounds(0, self.upper), constraints=LinearConstraint(matrix, lo, hi),
                    options={"time_limit": seconds, "mip_rel_gap": 0.002})


class Scheduler:
    def __init__(self, network, columns, policy, floor=True, family=None, limit=None,
                 force_ship=None, extra_clear=0):
        self.network = network
        self.policy = policy
        self.model = Linear()
        self.columns = {}
        self.ship_choices = []
        self.occupied = defaultdict(list)
        self.actions = {}
        self.policy_traces = []
        self.horizon_slots = {}
        self.name = str(policy)
        self.extra_clear = extra_clear
        references = defaultdict(set)
        source_contacts = defaultdict(set)
        for ship, ship_columns in zip(SHIPS, columns):
            choices = []
            for col in ship_columns:
                idx = self.model.var(objective=-0.001 * network.proxy_score(col.tasks, policy))
                self.columns[idx] = col
                self.actions[idx] = col.labels
                choices.append(idx)
                for c in col.contacts:
                    source_contacts[c].add(idx)
                for f in col.tasks:
                    if f.id in network.raw and 1440 <= f.dep < END:
                        references[f.id].add(idx)
            self.model.row(((x, 1) for x in choices), 1, 1)
            self.ship_choices.append(tuple(choices))
        for ids in references.values():
            if len(ids) > 1:
                self.model.row(((x, 1) for x in ids), hi=1)
        if family:
            family = {family} if isinstance(family, str) else set(family)
            ids = [x for x, labels in self.actions.items() if family.intersection(labels)
                   and (force_ship is None or self.columns[x].tasks[0].ship == force_ship)]
            self.model.row(((x, 1) for x in ids), lo=1)
        self.berths(source_contacts)
        self.capacities()
        self.events = self.service_events()
        self.policy_bound = self.policies(floor, limit)

    def berths(self, source_contacts):
        reference_horizon = {(c.ship, c.inbound, c.outbound) for path in self.network.baseline_paths
                             for c in self.network.contacts(path)}
        self.fixed = [(v, s) for v, s in self.network.reference.berths
                      if (v.ship, v.inbound, v.outbound) not in reference_horizon]
        clear = self.extra_clear
        for c, ids in source_contacts.items():
            options = self.network.allowed_slots(c)
            equations = [(x, -1) for x in ids]
            for option in options:
                x = self.model.var(integral=len(options) > 1)
                equations.append((x, 1))
                self.horizon_slots[x] = (c, option)
                for s in option:
                    end = max(s.start + 1, s.end)
                    if clear and s.kind != "mooring" and s.start >= 2880:
                        end = max(s.start + 1, s.end + clear)
                    self.occupied[s.port, s.berth].append((s.start, end, x))
            self.model.row(equations, 0, 0)
        for v, slip in self.fixed:
            end = max(v.start + 1, v.end)
            self.occupied[v.port, slip].append((v.start, end, None))
        for rows in self.occupied.values():
            changes = defaultdict(list)
            for lo, hi, idx in rows:
                changes[lo].append((idx, 1))
                changes[hi].append((idx, -1))
            active = Counter()
            last = None
            for t in sorted(changes):
                for idx, direction in changes[t]:
                    active[idx] += direction
                    if active[idx] == 0:
                        del active[idx]
                fixed = active[None]
                assert fixed <= 1, (t, active)
                present = tuple(sorted((x, value) for x, value in active.items() if x is not None))
                row = present, 1 - fixed
                if present and row != last and sum(k for _, k in present) > row[1]:
                    self.model.row(present, hi=row[1])
                last = row

    def capacities(self):
        by_slot = defaultdict(Counter)
        net = self.network
        for col_id, col in self.columns.items():
            for f in col.tasks:
                if f.empty or not 1440 <= f.dep < END:
                    continue
                stats = net.profiles[f.ship]
                p, v = net.recorded_net.get(f.id, net.recorded_net.get(f.source, (100, 20)))
                s = net.normal.services.get(f.id)
                od = f.origin, f.destination
                allowed = (s and s.car_status == "allowed" and ("1" in od or f.ship == "33")
                           or not s and (od in net.direct_car or f.ship == "33" and od in net.car_on_tillikum))
                h = f.dep // PROXY_STEP
                by_slot[f.origin, h, "P"][col_id] += max(0, int(stats["vesselwatch_max_passengers"]) - p)
                if allowed:
                    by_slot[f.origin, h, "V"][col_id] += max(0, int(stats["vesselwatch_max_vehicles"]) - v)
        for key, supply in by_slot.items():
            _, _, mode = key
            pressure = net.exposure[key] / PROXY_STEP
            estimated = int(net.proxy_demand[key] + pressure)
            if estimated < 1:
                continue
            normalization = 250 if mode == "P" else 70
            weight = 1 + min(3, pressure / normalization)
            idx = self.model.var(-weight / normalization, estimated, integral=False)
            self.model.row([(idx, 1), *((x, -y) for x, y in supply.items())], hi=0)

    def service_events(self):
        events = defaultdict(lambda: defaultdict(set))
        for col_id, col in self.columns.items():
            active, services = self.network.make_services((col.tasks,))
            for s in services.values():
                start, end = active[s.first], active[s.last]
                if not 1440 <= start.dep < END + 180:
                    continue
                for m in q1.MODES:
                    if m == "car" and s.car_status != "allowed":
                        continue
                    events[s.origin, s.destination, m][start.dep, end.arr, start.ship].add(col_id)
        return {key: sorted((d, a, v, tuple(sorted(ids))) for (d, a, v), ids in val.items())
                for key, val in events.items()}

    def opportunities(self, o, d, m, lo, hi, latest):
        """Canonical OR-of-paths opportunity at each departure minute."""
        moments = defaultdict(set)
        for dep, arr, _, ids in self.events.get((o, d, m), ()):
            if lo <= dep < hi and arr <= latest:
                moments[dep].update((x,) for x in ids)
        if m == "car":
            return moments
        for p in q1.PORTS:
            if p in {o, d}:
                continue
            tail = [entry for entry in self.events.get((p, d, m), ()) if entry[1] <= latest]
            for dep, arr, ship, first in self.events.get((o, p, m), ()):
                if not lo <= dep < hi:
                    continue
                second = {x for d2, _, v, ids in tail if v != ship and d2 >= arr + 15 for x in ids}
                if second:
                    moments[dep].add((first, tuple(sorted(second))))
        return moments

    def policies(self, floor, limit):
        prepared = []
        pessimistic = []
        for day, o, d, m, starts in self.network.probed_od:
            lo, hi = day * 1440 + 360, day * 1440 + 1320
            moments = self.opportunities(o, d, m, lo, hi, (day + 1) * 1440 + 180)
            gates = sorted(t - q1.CUTOFF[m] for t, terms in moments.items() if terms)
            gap = max_gap(gates, lo, hi)
            if limit and gap > limit:
                pessimistic.append((day + 1, o, d, m, gap))
            prepared.append((day, o, d, m, starts, lo, hi, moments))
        if pessimistic:
            return sorted(pessimistic, key=lambda z: -z[4])
        and_vars = {}
        for day, o, d, m, starts, lo, hi, moments in prepared:
            # A period closure can remove all original opportunities. Keep
            # exact failures visible instead of declaring them supply choices.
            sealed = self.network.scenario.sealed
            forced = sealed and sealed[0] in {o, d} and len(self.network.slips[sealed[0]]) == 1 and (
                sealed[2] <= lo and sealed[3] >= hi)
            converted = {}
            for t, terms in sorted(moments.items()):
                direct = set()
                for term in terms:
                    if len(term) == 1:
                        direct.add(term[0])
                        continue
                    f, r = term
                    pair = (f, r)
                    if pair not in and_vars:
                        z = self.model.var(integral=False)
                        self.model.row([(z, 1), *((x, -1) for x in f)], hi=0)
                        self.model.row([(z, 1), *((x, -1) for x in r)], hi=0)
                        and_vars[pair] = z
                    direct.add(and_vars[pair])
                converted[t] = direct
            if floor and "1" in (o, d) and not forced:
                total = set().union(*converted.values())
                self.model.row(((x, 1) for x in sorted(total)), lo=1)
            if limit and not forced:
                gates = sorted((d0 - q1.CUTOFF[m], ids) for d0, ids in converted.items())
                # A minimal set of distinct window rows implements the exact
                # endpoint convention used by the final policy audit.
                rows = {tuple(sorted({x for c, ids in gates if t <= c < t + limit for x in ids}))
                        for t in range(lo + 1, hi - limit + 1)}
                for row in sorted(rows):
                    self.model.row(((x, 1) for x in row), lo=1)
            if self.policy == "B":
                for left, right in ((lo, day * 1440 + 780), (day * 1440 + 780, hi)):
                    if not any(left <= t < right for t in starts):
                        continue
                    ids = {x for t, xx in converted.items() if left <= t < right for x in xx}
                    if ids:
                        z = self.model.var(-8.0, integral=False)
                        self.model.row([(z, 1), *((x, -1) for x in sorted(ids))], hi=0)
            elif self.policy == "A" and {o, d} == {"1", "10"}:
                for t in range(lo, hi, 30):
                    for offset in (75, 150, 240):
                        ids = {x for d0, xx in converted.items()
                               if t + q1.CUTOFF[m] <= d0 <= t + offset for x in xx}
                        if ids:
                            z = self.model.var(-2.0, integral=False)
                            self.model.row([(z, 1), *((x, -1) for x in sorted(ids))], hi=0)
        return []

    def solve(self, count=2, seconds=12):
        if self.policy_bound:
            return [], [{"status": "bounded_infeasible", "witnesses": self.policy_bound[:8]}]
        plans = []
        log = []
        for _ in range(count):
            result = self.model.solve(seconds)
            log.append({
                "status": int(result.status), "message": result.message,
                "nodes": getattr(result, "mip_node_count", None),
                "proxy": result.fun, "bound": getattr(result, "mip_dual_bound", None),
                "gap": getattr(result, "mip_gap", None),
                "variables": len(self.model.coeff), "constraints": len(self.model.rows),
            })
            if result.x is None:
                break
            selected = [idx for idx in self.columns if result.x[idx] > 0.5]
            assert len(selected) == len(SHIPS)
            choices = [self.columns[x] for x in selected]
            labels = tuple(y for c in choices for y in c.labels)
            berths = list(self.fixed)
            for x, (c, ss) in self.horizon_slots.items():
                if result.x[x] > 0.5:
                    for s in ss:
                        berths.append((q2.Visit(c.port, c.ship, s.start, s.end, c.inbound, c.outbound, s.kind), s.berth))
            plans.append(Plan(tuple(c.tasks for c in choices), berths, labels))
            self.model.row(((x, 1) for x in selected), hi=len(SHIPS) - 1)
        return plans, log


def audit_berths(net, plan, extra_clear=None):
    extra_clear = net.scenario.clear if extra_clear is None else extra_clear
    slots = defaultdict(list)
    pairs = {(a.ship, a.id, b.id) for path in plan.paths for a, b in zip(path, path[1:])}
    pairs |= {(path[0].ship, "", path[0].id) for path in plan.paths}
    pairs |= {(path[-1].ship, path[-1].id, "") for path in plan.paths}
    actual_pairs = set()
    for v, s in plan.berths:
        assert (v.ship, v.inbound, v.outbound) in pairs, (v, s)
        actual_pairs.add((v.ship, v.inbound, v.outbound))
        by_kind = net.tie_up if v.kind == "mooring" else net.slips
        assert s in by_kind[v.port], (v, s)
        closure = net.scenario.sealed
        stop = max(v.start + 1, v.end)
        if closure and (v.port, s) == closure[:2]:
            assert not q2.overlap(v.start, stop, *closure[2:]), (v, s, closure)
        if extra_clear and v.start >= 2880 and v.kind != "mooring":
            stop = max(v.start + 1, v.end + extra_clear)
        slots[v.port, s].append((v.start, stop, v.ship))
    for key, use in slots.items():
        use.sort()
        for i, (a, b, ship) in enumerate(use):
            for c, d, ship2 in use[i + 1:]:
                if c >= b:
                    break
                if ship2 != ship:
                    raise AssertionError((key, a, b, ship, c, d, ship2))
    assert pairs == actual_pairs
    for path, base in zip(plan.paths, net.baseline_paths):
        if path != base:
            assert net.validate_path(path, base), path[0].ship
    return {"berth_visits": len(plan.berths), "resource_conflicts": 0, "ships": len(plan.paths)}


def policy_outcome(net, table, sim):
    rows = []
    demand = Counter()
    boarded = Counter()
    group = {g.id: g for g in sim.demand}
    for g in group.values():
        day = g.entry // 1440
        rel = g.entry % 1440
        if 1 <= day <= 3 and 360 <= rel < 1320:
            demand[day, g.origin, g.destination, g.mode, int(rel >= 780)] += g.count * g.size
    for t, _, g, n, stage, _ in sim.embarks:
        if stage == 1 and 1 <= g.entry // 1440 <= 3 and 360 <= g.entry % 1440 < 1320:
            key = g.entry // 1440, g.origin, g.destination, g.mode, int(g.entry % 1440 >= 780)
            right = key[0] * 1440 + (1320 if key[-1] else 780)
            if t < right:
                boarded[key] += n * g.size
    main_sum = main_weight = 0
    floor = 0
    worst_gap = 0
    community = defaultdict(Counter)
    for day, o, d, m, starts in net.probed_od:
        lo, hi = day * 1440 + REGULAR[0], day * 1440 + REGULAR[1]
        opts = table.options(o, d, m)
        times = sorted({table.dep(p[0]) for p in opts if lo <= table.dep(p[0]) < hi
                        and table.arr(p[-1]) <= (day + 1) * 1440 + 180})
        gap = max_gap([t - q1.CUTOFF[m] for t in times], lo, hi)
        worst_gap = max(worst_gap, gap)
        if "1" in (o, d) and not times:
            floor += 1
        if {o, d} == {"1", "10"}:
            for t in range(lo, hi, 15):
                idx = bisect_left(times, t + q1.CUTOFF[m])
                delay = min(240, times[idx] - t) if idx < len(times) else 240
                # Fixed historical distribution bins. Floors support the full
                # operating window even where no synthetic group was sampled.
                weight = 1 + 2 * sum(t <= x < t + 60 for x in starts)
                main_sum += delay * weight
                main_weight += weight
        for half, (start, end) in enumerate(((lo, day * 1440 + 780), (day * 1440 + 780, hi))):
            if not any(start <= t < end for t in starts):
                continue
            key = day, o, d, m, half
            opportunities = sum(start <= t < end for t in times)
            community[d if o == "1" else o]["cells"] += 1
            community[d if o == "1" else o]["void"] += not opportunities
            rows.append({"day": day + 1, "origin": o, "destination": d, "mode": m,
                         "half": half + 1, "opportunities": opportunities, "demand_people": demand[key],
                         "boarded_people": boarded[key], "not_boarded_in_period": demand[key] - boarded[key],
                         "scheduled_gap_min": gap})
    return {"coverage": rows, "worst_gap_min": worst_gap, "daily_floor_deficits": floor,
            "halfday_void": sum(c["void"] for c in community.values()),
            "worst_community_gap_rate": max((c["void"] / c["cells"] for c in community.values()), default=0),
            "main_wait_probe_min": main_sum / max(1, main_weight)}


def measure(net, plan, sim, table):
    q1metrics = sim.metrics("q3")
    groups = {(r["population"], r["mode"]): r for r in q1metrics}
    new, all_people = groups["new", "all"], groups["all", "all"]
    completed = new["completed_people"]
    elapsed = sum(max(0, (END if p.completion is None else min(END, p.completion)) -
                      max(0, p.cohort.entry)) * p.cohort.size * p.count for p in sim.relevant())
    accumulated = sum(clip(lo, hi) * n * size for _, _, _, lo, hi, n, size in sim.episodes)
    assert accumulated == all_people["wait_person_minutes"], accumulated
    cars = sum(clip(lo, hi) * n for _, _, mode, lo, hi, n, _ in sim.episodes if mode == "car")
    assert cars == all_people["wait_vehicle_minutes"]
    conns = sim.connection_rows()
    missed = sum(r["people"] for r in conns if r["reason"] != "caught")
    policy = policy_outcome(net, table, sim)
    audit = audit_berths(net, plan)
    changed = {f.id: f for path in plan.paths for f in path if 1440 <= f.dep < END and not f.empty}
    base = {f.id: f for path in net.baseline_paths for f in path if 1440 <= f.dep < END and not f.empty}
    condition = {
        "new_people": new["people"], "new_cars": new["vehicles"], "completed": completed,
        "completed_cars": new["completed_vehicles"], "completion_rate": new["completion_rate"],
        "waiting": new["waiting_people"], "in_transit": new["in_transit_people"],
        "abandoned": new["abandoned_people"], "unknown": new["unknown_people"], "uncompleted": new["people"] - completed,
        "person_hours": accumulated / 60, "vehicle_hours": cars / 60, "journey_hours": elapsed / 60,
        "p90": new["p90_window_wait_minutes"], "missed": missed,
        "refused_events": sum(r["people"] for r in sim.refusals), "refused_vehicle_events": sum(r["cars"] for r in sim.refusals),
        "first_vehicle_refused": sim.first_refused["car", "new_units"], "first_vehicle_attempted": sim.first_attempt["car", "new_units"],
        "sailed": len(sim.window_departures), "recovered_reference": sum(i not in base and i in net.normal.legs for i in changed),
        "new_legs": sum(i not in net.normal.legs for i in changed), "lost_s0": sum(i not in changed for i in base),
        "changed_public_legs": sum(changed.get(i) != base.get(i) for i in set(changed) | set(base)),
        "empty_minutes": sum(clip(f.dep, f.arr) for path in plan.paths for f in path if f.empty),
        "checks": sim.checks["conservation_events"], "capacity_violations": len(sim.violations),
        **audit, **{k: v for k, v in policy.items() if k != "coverage"},
    }
    return {"summary": condition, "sim": sim, "plan": plan, "table": table,
            "coverage": policy["coverage"], "groups": groups, "connections": conns}


def compact(net, library, families=None, limit=100, phase=None):
    """Keep diversified scarce-window alternatives before joint integer search."""
    result = []
    for base, pool in zip(net.baseline_paths, library):
        selected = {base: net.column(base, ("reference",))}
        groups = defaultdict(list)
        for col in pool:
            phase_key = tuple(sorted(net.changed_phase(col.tasks, base)))
            if phase is not None and phase not in phase_key:
                continue
            if families and not (set(col.labels) & set(families)):
                continue
            groups[col.labels[0], phase_key].append(col)
        for policy in ("A", "B"):
            ordering = sorted((col for group in groups.values() for col in group),
                              key=lambda c: (-net.proxy_score(c.tasks, policy), net.signature(c.tasks)))
            for col in ordering[: max(8, limit // 4)]:
                selected[col.tasks] = col
        for group in groups.values():
            for policy in ("A", "B"):
                col = max(group, key=lambda c: net.proxy_score(c.tasks, policy))
                selected[col.tasks] = col
        result.append(tuple(selected.values()))
    return tuple(result)


def merit(result, policy):
    r = result["summary"]
    common = (r["uncompleted"], r["person_hours"], r["journey_hours"], r["missed"],
              r["empty_minutes"], r["changed_public_legs"])
    if policy == "A":
        return (r["daily_floor_deficits"], r["main_wait_probe_min"], *common)
    if policy == "B":
        return (r["daily_floor_deficits"], r["worst_community_gap_rate"], r["halfday_void"], *common)
    return common


def scenario_record(result, name):
    return dict(scenario=name, **result["summary"], options=" ".join(result["plan"].labels))


def select_recommendation(named, reference):
    ref = reference["summary"]
    passed = [
        (name, r) for name, r in named
        if not r["summary"]["daily_floor_deficits"] and r["summary"]["daily_floor_deficits"] <= ref["daily_floor_deficits"]
        and r["summary"]["person_hours"] <= ref["person_hours"] and r["summary"]["uncompleted"] <= ref["uncompleted"]
        and r["summary"]["changed_public_legs"]
    ]
    if not passed:
        return "S0", reference
    existing = {(row["day"], row["origin"], row["destination"], row["mode"], row["half"])
                for row in reference["coverage"] if row["opportunities"]}

    def rank(item):
        _, result = item
        added_void = sum(not row["opportunities"] and
                         (row["day"], row["origin"], row["destination"], row["mode"], row["half"]) in existing
                         for row in result["coverage"])
        return (added_void > 0, *merit(result, "B"), added_void)

    return min(passed, key=rank)


class Experiments:
    def __init__(self, net, seconds):
        self.net = net
        self.seconds = seconds
        self.log = []
        self.cache = {}

    def eval(self, plan):
        if plan.paths not in self.cache:
            self.cache[plan.paths] = self.net.replay(plan, baseline=plan.paths == self.net.baseline_paths)
        return self.cache[plan.paths]

    def solve(self, name, library, policy, number=2, **kwargs):
        kwargs.setdefault("extra_clear", self.net.scenario.clear)
        m = Scheduler(self.net, library, policy, **kwargs)
        plans, log = m.solve(number, self.seconds)
        self.log.extend(dict(experiment=name, candidate=i + 1, **entry) for i, entry in enumerate(log))
        results = [self.eval(p) for p in plans]
        for i, r in enumerate(results):
            self.log[-len(log) + i].update(actual_wait=r["summary"]["person_hours"], actual_u=r["summary"]["uncompleted"])
        print(name, [l["status"] for l in log], [round(r["summary"]["person_hours"], 1) for r in results], flush=True)
        return results, log

    def core(self, wider=False):
        net = self.net
        reference = self.eval(net.baseline)
        source_row = net.seed_results["summary"]
        checks = {"new_people": "new_people", "completed": "new_completed", "new_cars": "new_cars",
                  "person_hours": "all_wait_person_hours", "vehicle_hours": "all_wait_vehicle_hours",
                  "p90": "new_p90", "missed": "missed_connections", "sailed": "executed", "refused_events": "refused_people"}
        assert all(reference["summary"][a] == source_row[b] for a, b in checks.items())
        assert reference["sim"].window_departures == net.seed_results["sim"].window_departures
        assert reference["sim"].connection_rows() == net.seed_results["sim"].connection_rows()
        stored = {row["leg_id"]: row for row in q1.read_csv(q2.OUTPUT / "主情景逐班装载.csv")}
        assert stored.keys() == {r["leg_id"] for r in reference["sim"].window_departures}
        fields = ("actual_min", "total_people", "total_vehicles", "new_people", "new_vehicles", "continuing_people",
                  "continuing_vehicles")
        assert all(int(stored[r["leg_id"]][k]) == r[k] for r in reference["sim"].window_departures for k in fields)
        pure = net.library(True, wider, (2, 3), 3600)
        timing, _ = self.solve("S0+_initial", pure, "S0+", number=6, floor=False)
        pure_best = min([reference, *timing], key=lambda r: merit(r, "S0+"))
        all_columns = net.library(wider=wider)
        small = compact(net, all_columns, limit=96 if not wider else 150)
        full = []
        for choices, only in zip(small, pure):
            pool = {c.tasks: c for c in (*only, *choices)}
            full.append(tuple(pool.values()))
        full = tuple(full)
        portfolios = {"A": [], "B": []}
        for mode in ("A", "B"):
            candidates, _ = self.solve(mode + "_joint", full, mode, number=3)
            portfolios[mode].extend(candidates)
            for ph in (0, 2, 3):
                local = compact(net, all_columns, phase=ph, limit=48)
                # Phase-only options supply smaller, auditable fallback
                # neighborhoods when the full model reaches its time limit.
                base_local = {0: {0}, 2: {1, 2}, 3: {2, 3}}[ph]
                local = tuple(tuple(c for c in pool if net.changed_phase(c.tasks, base) <= base_local)
                              for pool, base in zip(local, net.baseline_paths))
                candidates, _ = self.solve(f"{mode}_phase{ph + 1}", local, mode, number=2)
                portfolios[mode].extend(candidates)
        for mode, results in portfolios.items():
            early = [r for r in results if all(net.changed_phase(path, base) <= {0}
                                             for path, base in zip(r["plan"].paths, net.baseline_paths))]
            if not early:
                continue
            for suffix, index in ((pure_best, 1), (reference, 2)):
                local = []
                for k, base in enumerate(net.baseline_paths):
                    options = {suffix["plan"].paths[k]: net.column(suffix["plan"].paths[k], ("postoutage",))}
                    for candidate in early:
                        left = candidate["plan"].paths[k]
                        right = suffix["plan"].paths[k]
                        chain = tuple(f for f in left if f.dep < 2880) + tuple(f for f in right if f.dep >= 2880)
                        if net.validate_path(chain, base):
                            options[chain] = net.column(chain, ("outage+postoutage",))
                    local.append(tuple(options.values()))
                mix, _ = self.solve(f"{mode}_stitched{index}", tuple(local), mode, number=3)
                results.extend(mix)
        return reference, pure_best, portfolios, all_columns, full

    def improve(self, portfolios, columns, reference):
        for mode, values in portfolios.items():
            if not values:
                continue
            incumbent = min(values, key=lambda r: merit(r, mode))
            self.net.set_feedback(incumbent)
            stagnant = 0
            for phase in (0, 2, 3):
                if stagnant >= 2:
                    break
                frozen = incumbent["plan"]
                choices = self.net.library(phase_set=(phase,), anchor=frozen)
                expanded = []
                for base, legs, available, prior in zip(self.net.baseline_paths, frozen.paths, choices, columns):
                    affected = set(range(len(PHASES))) - {phase}
                    def unaffected(path):
                        return {(a.id, a.dep, a.arr, a.ship) for a in path
                                if any(PHASES[i][0] <= a.dep < PHASES[i][1] for i in affected)}
                    expected = unaffected(legs)
                    valid = [c for c in prior if unaffected(c.tasks) == expected]
                    valid.sort(key=lambda c: -self.net.proxy_score(c.tasks, mode))
                    expanded.append(tuple({c.tasks: c for c in (*available, *valid[:22])}.values()))
                results, _ = self.solve(f"{mode}_feedback{phase + 1}", tuple(expanded), mode, number=2)
                values.extend(results)
                best = min([incumbent, *results], key=lambda r: merit(r, mode))
                if best is incumbent:
                    stagnant += 1
                else:
                    stagnant = 0
                    incumbent = best
                    self.net.set_feedback(incumbent)
        self.net.set_feedback(reference)

    def policy_sweep(self, full, selected):
        values = []
        for policy in ("A", "B"):
            r = selected[policy]
            values.append(dict(strategy=policy, threshold="inf", status="verified", **r["summary"]))
            for limit in POLICY[1:]:
                name = f"{policy}_H{limit}"
                solver = Scheduler(self.net, full, policy, limit=limit)
                plans, log = solver.solve(1, self.seconds)
                self.log.extend(dict(experiment=name, **x) for x in log)
                status = log[0]["status"]
                if plans:
                    r = self.eval(plans[0])["summary"]
                    tag = "verified" if r["worst_gap_min"] <= limit else "replay_gap"
                    values.append(dict(strategy=policy, threshold=limit, status=tag, **r))
                elif status == "bounded_infeasible":
                    day, origin, dest, mode, gap = solver.policy_bound[0]
                    values.append(dict(strategy=policy, threshold=limit, status="optimistic_union_infeasible",
                                       witness_day=day, witness_origin=origin, witness_destination=dest,
                                       witness_mode=mode, lower_bound_gap=gap))
                else:
                    values.append(dict(strategy=policy, threshold=limit,
                                       status="milp_infeasible" if status == 2 else "undetermined"))
        return values

    def counterfactuals(self, library, reference, pure_best, recommendation):
        summaries = []
        variants = {}
        for label in ("C1", "C2", "C3", "C4", "island_loop", "substitute"):
            for phase in ((0, 1, 2) if label in {"C1", "C3", "C4"} else (2,)):
                # Only one hull is edited in each first-pass causal contrast.
                for ship, path, candidates in zip(SHIPS, self.net.baseline_paths, library):
                    match = [c for c in candidates if label in c.labels
                             and self.net.changed_phase(c.tasks, path) == {phase}]
                    if not match:
                        continue
                    match.sort(key=lambda c: -self.net.proxy_score(c.tasks, "A" if label in {"C1", "C3"} else "B"))
                    sample = match[:8]
                    if label == "C1":
                        sample = tuple({c.tasks: c for c in (*sample, *sorted(
                            match, key=lambda c: sum(f.arr-f.dep for f in c.tasks if f.empty))[:5])}.values())
                    local = tuple(tuple(sample) if v == ship else (self.net.column(p, ("reference",)),)
                                  for v, p in zip(SHIPS, self.net.baseline_paths))
                    task = Scheduler(self.net, local, "B", floor=False, family=label, force_ship=ship)
                    plans, logs = task.solve(min(2, len(sample)), min(5, self.seconds))
                    self.log.extend(dict(experiment=f"{label}_{phase}_{ship}", **log) for log in logs)
                    for ordinal, plan in enumerate(plans, 1):
                        r = self.eval(plan)
                        name = f"{label}_P{phase+1}_v{ship}_{ordinal}"
                        variants[name] = r
                        summaries.append(counter_summary(name, label, r, reference, self.net))
        for label in ("C1", "C4", "island_loop"):
            for phase in ((0, 1, 2) if label == "C1" else (2,)):
                pool = compact(self.net, library, (label, "C2", "retime", "local"), 66, phase)
                candidates = []
                for base, choices in zip(self.net.baseline_paths, pool):
                    candidates.append(tuple(c for c in choices if self.net.changed_phase(c.tasks, base) <= {phase}))
                if any(any(label in c.labels for c in group) for group in candidates):
                    pairs, _ = self.solve(f"{label}_linked_p{phase}", tuple(candidates), "B", number=2,
                                          floor=False, family=label)
                    for i, r in enumerate(pairs, 1):
                        name = f"{label}_linked_p{phase}_{i}"
                        summaries.append(counter_summary(name, label, r, reference, self.net))
        for phase in (2, 3):
            constrained = compact(self.net, library, ("C2", "island_loop"), 32, phase)
            if any(len(c) > 1 for c in constrained):
                more, _ = self.solve(f"C2_linked_{phase}", constrained, "B", number=1, floor=False, family=("C2", "island_loop"))
                for r in more:
                    summaries.append(counter_summary(f"C2_linked_{phase}", "C2", r, pure_best, self.net, "S0+"))
        if recommendation["plan"].paths != reference["plan"].paths:
            fixed = replace(self.net.scenario, reroute=False)
            r = self.net.replay(recommendation["plan"], scenario=fixed)
            summaries.append(counter_summary("recommendation_fixed_pattern", "C3", r, recommendation, self.net,
                                             "recommendation"))
            r = self.net.replay(recommendation["plan"], hold=0.10)
            summaries.append(counter_summary("recommendation_downstream_hold10", "C4", r, recommendation,
                                             self.net, "recommendation"))
        return summaries, variants


def journey_groups(result):
    total = defaultdict(Counter)
    for p in result["sim"].relevant():
        g = p.cohort
        key = g.origin, g.destination, g.mode, max(-1, g.entry // 360)
        row = total[key]
        people = p.count * g.size
        row["people"] += people
        row["wait"] += p.window_wait * people
        if g.mode == "car":
            row["vehicle_wait"] += p.window_wait * p.count
        if p.state == "completed":
            row["completed"] += people
    return total


def compare(result, ref):
    second = journey_groups(result)
    first = journey_groups(ref)
    out = []
    for origin, dest, mode, bin_ in sorted(set(first) | set(second)):
        a, b = first[origin, dest, mode, bin_], second[origin, dest, mode, bin_]
        assert a["people"] == b["people"]
        out.append({"origin": origin, "destination": dest, "mode": mode, "readiness_6h_bin": bin_,
                    "people": a["people"], "reference_hours": a["wait"] / 60, "candidate_hours": b["wait"] / 60,
                    "delta_person_minutes": b["wait"] - a["wait"],
                    "delta_vehicle_hours": (b["vehicle_wait"] - a["vehicle_wait"]) / 60,
                    "delta_completed": b["completed"] - a["completed"]})
    old, new = ref["summary"], result["summary"]
    assert math.isclose(sum(r["delta_person_minutes"] for r in out) / 60,
                        new["person_hours"] - old["person_hours"], abs_tol=1e-8)
    return out


def counter_summary(name, family, result, ref, net, reference_name="S0"):
    one, two = result["summary"], ref["summary"]
    rows = compare(result, ref)
    minutes = [r["delta_person_minutes"] for r in rows]
    spells = [f for path in result["plan"].paths for f in path if f != net.actual.get(f.id) and 1440 <= f.dep < END]
    return {
        "scenario": name, "family": family, "reference": reference_name,
        "delta_person_hours": one["person_hours"] - two["person_hours"],
        "delta_journey_hours": one["journey_hours"] - two["journey_hours"],
        "delta_uncompleted": one["uncompleted"] - two["uncompleted"],
        "delta_missed": one["missed"] - two["missed"],
        "delta_halfday_void": one["halfday_void"] - two["halfday_void"],
        "delta_car_hours": one["vehicle_hours"] - two["vehicle_hours"],
        "gain_hours": sum(-x for x in minutes if x < 0) / 60,
        "loss_hours": sum(x for x in minutes if x > 0) / 60,
        "recipient_FH_hours": sum(r["delta_person_minutes"] for r in rows if "10" in (r["origin"], r["destination"])) / 60,
        "first_changed_min": min((f.dep for f in spells), default=""),
        "changed_departures": len(spells),
        "new_empty_minutes": sum(f.arr - f.dep for f in spells if f.empty),
        "empty_delta_min": one["empty_minutes"] - two["empty_minutes"],
    }


def robustness(e, reference, recommendation, library, quick):
    net = e.net
    rows = []

    def record(name, kind, one, two, note=""):
        a, b = one["summary"], two["summary"]
        rows.append(dict(scenario=name, kind=kind, status="replayed", note=note,
                         reference_hours=a["person_hours"], candidate_hours=b["person_hours"],
                         saved_hours=a["person_hours"] - b["person_hours"],
                         reference_completed=a["completed"], candidate_completed=b["completed"],
                         reference_abandoned=a["abandoned"], candidate_abandoned=b["abandoned"],
                         delta_missed=b["missed"] - a["missed"], candidate_halfday_void=b["halfday_void"]))

    variants = [
        ("demand_080", net.scenario, 0.8),
        ("demand_120", net.scenario, 1.2),
        ("patience_120", replace(net.scenario, patience=120), 1),
        ("patience_240", replace(net.scenario, patience=240), 1),
        ("tide_daypeaks", replace(net.scenario, shape="tidal", peaks=q2.DAY_PEAKS), 1),
        ("tier_daypeaks", replace(net.scenario, shape="s_tier", peaks=q2.DAY_PEAKS), 1),
    ]
    for name, incident, scale in variants:
        demand, extra = net.make_demand(incident, scale)
        a = net.replay(reference["plan"], incident, demand, extra, baseline=True)
        b = net.replay(recommendation["plan"], incident, demand, extra)
        record(name, "fixed_demand", a, b)
    cases = [
        ("anacortes_early", dict(scenario=replace(net.scenario, closure=("1", "2", 3240, 3720)))),
        ("lopez_single", dict(scenario=replace(net.scenario, closure=("13", "1", 3660, 4140)))),
        ("clearance_3", dict(scenario=replace(net.scenario, clear=3))),
        ("restricted_mooring", dict(scenario=replace(net.scenario, parking=False))),
        ("turn_3", dict(extra_turn=3)),
        ("turn_5", dict(extra_turn=5)),
        ("sailing_110_new_legs", dict(weather=1.10)),
        ("crew_budget_15", dict(crew_trim=15)),
        ("strict_fit", dict(stricter=True)),
    ]
    for name, args in cases:
        alt_scenario = args.pop("scenario", net.scenario)
        physical = Network(alt_scenario, runner=net.runner, **args)
        probe = Experiments(physical, min(5, e.seconds))
        a = probe.eval(physical.baseline)
        incumbent = recommendation["plan"]
        frozen_choices = [physical.column(path, ("frozen",)) for path in incumbent.paths]
        can_replay = all(path == base or physical.validate_path(path, base)
                         for path, base in zip(incumbent.paths, physical.baseline_paths))
        if alt_scenario.sealed != net.scenario.sealed or alt_scenario.clear != net.scenario.clear:
            can_replay = False
        if physical.weather > 1:
            can_replay = can_replay and not any(f.id.startswith("q3:") for path in incumbent.paths for f in path)
        if can_replay:
            solved, _ = probe.solve(f"{name}_frozen", tuple((col,) for col in frozen_choices), "B",
                                    number=1, floor=False)
            if solved:
                record(name, "fixed_resources", a, solved[0])
                continue
        rows.append(dict(scenario=name, kind="fixed_resources", status="fixed_calendar_not_certified",
                         reference_hours=a["summary"]["person_hours"], reference_completed=a["summary"]["completed"]))
        if quick:
            continue
        if alt_scenario.sealed == net.scenario.sealed and not args and alt_scenario.parking == net.scenario.parking:
            c = tuple(tuple(col for col in pool if physical.validate_path(col.tasks, base))
                      for pool, base in zip(library, physical.baseline_paths))
        elif alt_scenario.sealed == net.scenario.sealed and args.get("weather", 1) == 1 and alt_scenario == net.scenario:
            c = tuple(tuple(col for col in pool if physical.validate_path(col.tasks, base))
                      for pool, base in zip(library, physical.baseline_paths))
        else:
            # Keep day-2 scope for alternate resource layouts. The suffix is
            # repaired by the corresponding upstream safe Q2 calendar.
            c = physical.library(phase_set=(0,)) if args.get("weather", 1) == 1 else physical.library(phase_set=(2, 3))
        c = compact(physical, c, limit=44)
        results, logs = probe.solve(f"{name}_replan", c, "B", number=1)
        e.log.extend(probe.log)
        if results:
            b = select_recommendation([("bounded_replan", r) for r in results], a)[1]
            record(name, "bounded_replan", a, b, "Restricted scenario-specific candidate library")
        else:
            rows.append(dict(scenario=name, kind="bounded_replan", status="no_admissible_portfolio",
                             reference_hours=a["summary"]["person_hours"], reference_completed=a["summary"]["completed"],
                             note=str(logs[0]["status"])))
    if not quick:
        surprise = replace(net.scenario, name="outage_only_visible", factors=net.scenario.factors.replace("B", ""))
        early_net = Network(surprise, runner=net.runner)
        early_experiment = Experiments(early_net, min(6, e.seconds))
        early_library = compact(early_net, early_net.library(phase_set=(0,)), limit=55)
        plans, _ = early_experiment.solve("closure_notice_before_reveal", early_library, "A", number=2)
        early_reference = early_experiment.eval(early_net.baseline)
        _, before = select_recommendation([("outage_preview", r) for r in plans], early_reference)
        e.log.extend(early_experiment.log)
        reveal = net.scenario.sealed[2] - net.scenario.notice_lead
        release = reveal + 60
        stack = []
        for base, prefix, options in zip(net.baseline_paths, before["plan"].paths, library):
            fixed_prefix = tuple(f for f in prefix if f.dep < release)
            cols = {}
            for item in options:
                joint = fixed_prefix + tuple(f for f in item.tasks if f.dep >= release)
                if net.validate_path(joint, base):
                    cols[joint] = net.column(joint, ("late_notice",))
            stack.append(tuple(cols.values()))
        if all(stack):
            small = compact(net, tuple(stack), limit=50)
            eligible = tuple(tuple(c for c in picked if c.tasks in {x.tasks for x in allowed})
                             for picked, allowed in zip(small, stack))
            late, logs = e.solve("closure_notice_after_reveal", eligible, "B", number=1)
        else:
            late, logs = [], [{"status": "frozen_prefix_cannot_join"}]
        if late:
            # A compact neighborhood always includes the S0 seed. Admit only
            # candidates preserving the pre-reveal decision for every hull.
            candidate = late[0]
            if all(tuple(f for f in p if f.dep < release) == tuple(f for f in b if f.dep < release)
                   for p, b in zip(candidate["plan"].paths, before["plan"].paths)):
                record("closure_notice", "staged_information", reference, candidate,
                       "Day 2 chosen with outage-only model; published prefix locked at the berth notice")
            else:
                rows.append(dict(scenario="closure_notice", kind="staged_information",
                                 status="no_admissible_portfolio", note="candidate did not preserve preview commitments"))
        else:
            rows.append(dict(scenario="closure_notice", kind="staged_information",
                             status="no_admissible_portfolio", note=str(logs[0]["status"])))
    return rows


def berth_rows(plan, scenario):
    return [dict(scenario=scenario, port=v.port, berth=b, ship=v.ship, start_min=v.start, end_min=v.end,
                 inbound=v.inbound, outbound=v.outbound, kind=v.kind)
            for v, b in sorted(plan.berths, key=lambda x: (x[0].start, x[0].port, x[1], x[0].ship))]


def sail_rows(net, result, scenario):
    records = []
    loads = {r["leg_id"]: r for r in result["sim"].window_departures}
    for path in result["plan"].paths:
        for leg in path:
            if leg.arr < 0 or leg.dep >= END + 360:
                continue
            row = loads.get(leg.id, {})
            old = net.actual.get(leg.id)
            changed = leg != old
            pub = (max(1440, 3600 if leg.dep >= 3660 else 1440) if changed else
                   3600 if old and net.early.timings.get(leg.id) != (old.dep, old.arr) and old.dep >= 3600 else "")
            records.append({
                "scenario": scenario, "leg_id": leg.id, "original_leg": leg.source, "ship": leg.ship,
                "vessel": net.profiles[leg.ship]["vessel_name"], "origin": leg.origin, "destination": leg.destination,
                "depart": leg.dep, "arrive": leg.arr, "empty": int(leg.empty), "changed": int(changed),
                "publication_min": pub, "s0_depart": old.dep if old else "", "s0_arrive": old.arr if old else "",
                "continuing_people": row.get("continuing_people"), "continuing_vehicles": row.get("continuing_vehicles"),
                "net_passenger": row.get("net_passenger"), "net_vehicle": row.get("net_vehicle"),
                "new_people": row.get("new_people"), "new_vehicles": row.get("new_vehicles"),
                "total_people": row.get("total_people"), "total_vehicles": row.get("total_vehicles"),
                "passenger_capacity": row.get("passenger_capacity"), "vehicle_capacity": row.get("vehicle_capacity"),
            })
    return records


def unused_berths(net, plan):
    output = []
    calendars = defaultdict(list)
    for v, s in plan.berths:
        calendars[v.port, s].append((v.start, max(v.start + 1, v.end)))
    if net.scenario.sealed:
        p, s, a, b = net.scenario.sealed
        calendars[p, s].append((a, b))
    for p in q1.PORTS:
        for s in [*net.slips[p], *net.tie_up[p]]:
            merged = [(0, 0)]
            for a, b in sorted(calendars[p, s]):
                if a >= END or b <= 0:
                    continue
                a, b = max(a, 0), min(b, END)
                if a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
                else:
                    merged.append((a, b))
            merged.append((END, END))
            for (_, a), (b, _) in zip(merged, merged[1:]):
                if a < b:
                    output.append(dict(port=p, berth=s, berth_role="main" if s in net.slips[p] else "tie_up",
                                       start_min=a, end_min=b, available_minutes=b - a))
    return output


def residual_rows(result):
    sim, table = result["sim"], result["table"]
    groups = {g.id: g for g in sim.demand}
    deltas = defaultdict(Counter)
    for g, port, mode, a, b, count, size in sim.episodes:
        lo = max(0, math.ceil(a / 15) * 15)
        hi = min(END, math.ceil(b / 15) * 15)
        if lo < hi:
            key = (port, groups[g].origin, groups[g].destination, mode)
            deltas[key][lo] += count * size
            deltas[key][hi] -= count * size
            if mode == "car":
                deltas[(*key, "vehicles")][lo] += count
                deltas[(*key, "vehicles")][hi] -= count
    rows = []
    for key, diff in list(deltas.items()):
        if len(key) != 4:
            continue
        port, origin, dest, mode = key
        p = v = 0
        for t in range(0, END, 15):
            p += diff[t]
            v += deltas.get((*key, "vehicles"), {}).get(t, 0)
            if p:
                offer = table.path(port, dest, mode, t)
                dep = table.dep(offer[0]) if offer else ""
                rows.append(dict(minute=t, current_port=port, original_origin=origin, destination=dest,
                                 mode=mode, waiting_people=p, waiting_vehicles=v, structural_next_departure=dep))
    return rows


def recovery_rows(net, result, name):
    data = q2.queue_minutes(result["sim"])
    normal = q2.queue_minutes(net.runner.q1_sim)
    stats = []
    series = []
    for port, mode, unit in data:
        if (mode, unit) == ("car", "people"):
            continue
        key = port, mode, unit
        offered = [r["actual_min"] for r in result["sim"].window_departures
                   if r["from_stop"] == port and r["passenger_capacity"] > r["total_people"]
                   and (mode == "walk" or r["net_vehicle"] > 0 and r["leg_id"] in result["sim"].car_boardable)]
        values = data[key]
        excess = [a - b for a, b in zip(values, normal[key])]
        clear = q2.freeze_bin([v <= 0 for v in excess], offered, 4140)
        stats.append(dict(scenario=name, port=port, mode=mode, unit=unit, peak=max(values),
                          peak_min=values.index(max(values)), first_recovered_min=clear,
                          excess_after_recovery=any(x > 0 for x in excess[clear + 60:]) if clear != "" else "",
                          candidate_total_queue_hours=sum(values[:-1]) / 60))
        series.extend(dict(scenario=name, port=port, mode=mode, unit=unit, minute=t, queue=values[t])
                      for t in range(0, END + 1, 15))
    return stats, series


def save(e, named, recommendation, recommended_name, policies, contrasts, robustness_rows, library, elapsed):
    net = e.net
    s0 = named[0][1]
    write(PREP, "有向航段与空驶证据", [dict(origin=o, destination=d, conservative_minutes=m,
          evidence="directed_public_timetable", new_empty_capacity=0) for (o, d), m in sorted(net.sailings.items())])
    write(PREP, "逐泊位适配与作业代理", [dict(ship=v, port=p, berth=slip,
          kind=kind, evidence="reference_fitted" if slip in net.known_slips[v,p,kind=="tie_up"] else "assumed",
          move_each_end_min=5) for v in SHIPS for p in q1.PORTS
          for kind, choices in (("main", net.slips[p]), ("tie_up", net.tie_up[p])) for slip in choices])
    write(PREP, "阶段边界与冻结承诺", [
        dict(ship=v, minute=t, status="sailing" if flight else "at_port",
             port="" if flight else next((f.destination for f in reversed(path) if f.arr <= t), ""),
             next_port=flight.destination if flight else "", remaining_minutes=flight.arr-t if flight else "",
             active_task=flight.id if flight else "")
        for v, path in zip(SHIPS, net.baseline_paths) for t in (1440, 2880, 3600, 3660, 4140, END)
        for flight in [next((f for f in path if f.dep < t < f.arr), None)]])
    write(PREP, "分时预测与积压代理", [dict(port=p, minute=h*PROXY_STEP, capacity_kind=m, arrivals=d,
          reference_queue_person_or_vehicle_minutes=net.exposure[p,h,m]) for (p,h,m),d in sorted(net.proxy_demand.items())])
    options = []
    for base, pool in zip(net.baseline_paths, library):
        existing = {f.id: f for f in base}
        for i, c in enumerate(pool):
            chosen = {f.id: f for f in c.tasks}
            for ident in sorted(set(existing) | set(chosen)):
                old, f = existing.get(ident), chosen.get(ident)
                if old == f:
                    continue
                x = f or old
                options.append(dict(ship=x.ship, library_index=i, variant=" ".join(c.labels), leg_id=ident,
                                    source=x.source, origin=x.origin, destination=x.destination, action="operate" if f else "withdraw",
                                    departure=f.dep if f else "", arrival=f.arr if f else "", empty=x.empty,
                                    earliest_publication_min=3600 if x.dep >= 3660 else 1440))
    write(PREP, "候选任务及公告", options)
    write(OUT, "策略对比", [scenario_record(r, label) for label, r in named])
    write(OUT, "间隔政策扫描", policies)
    write(OUT, "推荐逐班执行表", sail_rows(net, recommendation, "recommendation"))
    write(OUT, "各策略船舶时空", (row for name, r in named for row in sail_rows(net, r, name)))
    write(OUT, "船链与泊位日历", (row for name, r in named for row in berth_rows(r["plan"], name)))
    write(OUT, "社区保底与断档", (dict(scenario=name, **row) for name, r in named for row in r["coverage"]))
    write(OUT, "分群绩效", (dict(row, scenario=name) for name, r in named for row in r["groups"].values()))
    write(OUT, "分方向旅程得失", (dict(scenario=name, **row) for name, r in named[1:] for row in compare(r, s0)))
    write(OUT, "参考衔接与失接", (dict(scenario=name, **row) for name, r in named for row in r["connections"]))
    write(OUT, "反效果", contrasts)
    write(OUT, "敏感性", robustness_rows)
    write(OUT, "Q4残余分时需求", residual_rows(recommendation))
    write(OUT, "Q4单号泊位空档", unused_berths(net, recommendation["plan"]))
    write(OUT, "推荐逐班装载", recommendation["sim"].window_departures)
    write(OUT, "推荐公告重选", recommendation["sim"].route_changes)
    write(OUT, "推荐期末旅程状态", [
        dict(cohort_id=p.cohort.id, origin=p.cohort.origin, destination=p.cohort.destination, last_port=p.port,
             mode=p.cohort.mode, ready=p.ready, people=p.count*p.cohort.size, cars=p.count if p.cohort.mode=="car" else 0,
             wait_min=p.window_wait, completed_min=p.completion, state=p.state)
        for p in recommendation["sim"].relevant()])
    combined_recovery = [recovery_rows(net, result, name) for name, result in named]
    write(OUT, "队列恢复与峰值", (row for st, _ in combined_recovery for row in st))
    write(OUT, "队列15分钟时序", (row for _, sr in combined_recovery for row in sr))
    states = recommendation["sim"].boundaries
    for t, state in states.items():
        for path in recommendation["plan"].paths:
            v = path[0].ship
            flight = next((f for f in path if f.dep < t < f.arr), None)
            state.setdefault("physical_ship_state", {})[v] = (
                {"sailing_id": flight.id, "ETA": flight.arr, "destination": flight.destination}
                if flight else {"port": next((f.destination for f in reversed(path) if f.arr <= t), "")})
    with (OUT / "Q5状态与公告.json").open("w", encoding="utf-8") as file:
        json.dump(dict(scenario=recommended_name, notices=[t for t, _ in recommendation["sim"].notices],
                       state=states, closure=net.scenario.sealed, outage=q2.OUTAGE), file, ensure_ascii=False)
    with (OUT / "运行摘要.json").open("w", encoding="utf-8") as file:
        json.dump(dict(recommended=recommended_name, elapsed_seconds=elapsed,
                       alternatives=[scenario_record(r, label) for label, r in named],
                       verified_unique_plans=len(e.cache), raw_column_counts=[len(x) for x in library],
                       interventions=len(contrasts), optimizer=e.log, python=__import__("sys").executable),
                  file, indent=2, ensure_ascii=False, default=str)


def audit_published_results():
    """Reconcile the reported tail waits and missed connections from saved ledgers."""
    original = {
        r["cohort_id"]: int(r["people"])
        for r in q1.read_csv(q1.OUTPUT / "基准需求组.csv")
        if 0 <= int(r["ready_min"]) < END
    }
    comparisons = (
        ("Q1", q1.OUTPUT / "期末旅程账本.csv", "window_wait_minutes"),
        ("Q2", q2.OUTPUT / "主情景期末旅程状态.csv", "wait_min"),
        ("Q3_recommended", OUT / "推荐期末旅程状态.csv", "wait_min"),
    )
    p90_rows = []
    people = sum(original.values())
    for scenario, ledger, wait_field in comparisons:
        seen = Counter()
        wait = Counter()
        for row in q1.read_csv(ledger):
            cohort = row["cohort_id"]
            if cohort in original:
                n = int(row["people"]) if "people" in row else int(row["units"]) * int(row["size"])
                seen[cohort] += n
                wait[int(row[wait_field])] += n
        assert seen == original, (scenario, "Common cohort weights differ from Q1")
        running = 0
        for minutes, n in sorted(wait.items()):
            running += n
            if running >= (9 * people + 9) // 10:
                p90_rows.append(dict(scenario=scenario, people=people, p90_minutes=minutes, source=ledger.name))
                break
    write(OUT, "共同需求候渡P90", p90_rows)

    missed = defaultdict(Counter)
    completed = Counter()
    strategies = q1.read_csv(OUT / "策略对比.csv")
    for row in q1.read_csv(OUT / "参考衔接与失接.csv"):
        if row["reason"] != "caught":
            s = row["scenario"]
            key = (row["cohort_id"], row["incoming_service"], row["outgoing_service"])
            n = int(row["people"])
            missed[s][key] += n
            if row["final_state"] == "completed":
                completed[s] += n
    baseline = sum(missed["S0"].values())
    reference_wait = next(float(r["person_hours"]) for r in strategies if r["scenario"] == "S0")
    missed_rows = []
    for row in strategies:
        s = row["scenario"]
        gains = sum((missed[s] - missed["S0"]).values())
        losses = sum((missed["S0"] - missed[s]).values())
        total = int(row["missed"])
        assert total == sum(missed[s].values()) == baseline + gains - losses
        saved = reference_wait - float(row["person_hours"])
        missed_rows.append(dict(
            scenario=s, reference_missed=total, completed_after_reference_miss=completed[s],
            missed_increases_by_cohort_connection=gains, missed_decreases_by_cohort_connection=losses,
            net_change_vs_S0=total - baseline, saved_queue_person_hours=saved,
            saved_hours_per_net_additional_miss=saved / (total - baseline) if total > baseline else "",
        ))
    write(OUT, "参考衔接权衡核对", missed_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10, help="time limit per sparse-MILP invocation")
    parser.add_argument("--wide", action="store_true", help="expand routing offsets and column counts")
    parser.add_argument("--quick", action="store_true", help="skip scenario-specific reoptimization")
    parser.add_argument("--audit-results", action="store_true", help="audit saved ledgers without rescheduling")
    options = parser.parse_args()
    if options.audit_results:
        audit_published_results()
        return
    started = time.monotonic()
    n = Network(q2.Scenario("TYBC", "TYBC"))
    e = Experiments(n, options.seconds)
    s0, s0plus, portfolios, library, full = e.core(options.wide)
    e.improve(portfolios, full, s0)
    for values in portfolios.values():
        assert any(r["plan"].paths != s0["plan"].paths for r in values), "No distinct strategy found"
    chosen = {mode: min((r for r in values if r["plan"].paths != s0["plan"].paths), key=lambda r: merit(r, mode))
              for mode, values in portfolios.items()}
    assert chosen["A"]["plan"].paths != chosen["B"]["plan"].paths
    candidates = [("S0+", s0plus), *chosen.items()]
    candidates.extend((f"{mode}_portfolio", v) for mode in ("A", "B") for v in portfolios[mode])
    preferred, recommendation = select_recommendation(candidates, s0)
    named = [("S0", s0), ("S0+", s0plus), ("A", chosen["A"]), ("B", chosen["B"]), ("R", recommendation)]
    policies = e.policy_sweep(full, chosen)
    print("Selected", preferred, recommendation["summary"], flush=True)
    contrasts, _ = e.counterfactuals(library, s0, s0plus, recommendation)
    sensitivity = robustness(e, s0, recommendation, full, options.quick)
    save(e, named, recommendation, preferred, policies, contrasts, sensitivity, library, time.monotonic() - started)
    audit_published_results()
    print("Saved", OUT, flush=True)


if __name__ == "__main__":
    main()
