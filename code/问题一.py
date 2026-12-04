"""Q1 timetable-based discrete-event model for scheduled ferry journeys."""

import csv
import heapq
import json
import math
import platform
import statistics
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from pathlib import Path

from 五问共用数据整理 import (
    FEED, START, read_sailings, separate_segments, validate_published_examples,
    validate_through_paths,
)

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "outputs" / "五问共用准备"
INPUT = ROOT / "outputs" / "问题一准备"
OUTPUT = ROOT / "outputs" / "问题一计算结果"
T = 5760
PORTS = {"1": "Anacortes", "10": "Friday Harbor", "13": "Lopez", "15": "Orcas", "18": "Shaw"}
IDS = {name: port for port, name in PORTS.items()}
PERIODS = ((0, 660), (660, 840), (840, 1080), (1080, 1440))
MODES = ("walk", "car")
CUTOFF = {"walk": 5, "car": 15, "reserved": 30}
LEADS = {"walk": (10, 30), "car": (30, 60), "reserved": (45, 60)}
TRANSFER = {"walk": 10, "car": 20}
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
TIER_WEIGHTS = {"UF": 0.45, "SF": 0.70, "OF": 0.90, "LF": 1.10}
STATES = ("completed", "abandoned", "waiting", "sailing", "transfer", "unknown")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows, fields=None):
    path = OUTPUT / (name + ".csv")
    if not rows and fields is None:
        raise ValueError(f"Missing schema for {name}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def minutes(timestamp):
    return (timestamp - START) // timedelta(minutes=1)


def clock(time):
    return (START + timedelta(minutes=time)).strftime("%Y-%m-%d %H:%M")


def apportioned(total, weights):
    """Largest-remainder allocation with a stable input order."""
    if not weights:
        raise ValueError("Empty distribution")
    weight_sum = sum(weights)
    if not weight_sum > 0:
        raise ValueError("Zero total weight")
    exact = [total * weight / weight_sum for weight in weights]
    counts = [math.floor(n) for n in exact]
    ranked = sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in ranked[:total - sum(counts)]:
        counts[i] += 1
    assert sum(counts) == total
    return counts


@dataclass(frozen=True)
class Leg:
    id: str
    ship: str
    origin: str
    destination: str
    dep: int
    arr: int


@dataclass(frozen=True)
class Service:
    id: str
    origin: str
    destination: str
    legs: tuple
    car_status: str
    reservable: bool

    @property
    def first(self):
        return self.legs[0]

    @property
    def last(self):
        return self.legs[-1]


@dataclass(frozen=True)
class Parameters:
    demand_scale: float = 1
    shape: str = "baseline"
    inbound_share: float = 0.5
    reserve_share: float = 0.5
    readiness_shift: int = 0
    car_capacity: float = 1
    occupancy_shift: float = 0
    walk_transfer: int = 10
    patience: int | None = None
    downstream_hold: float = 0
    unknown_vehicle_allowed: bool = False
    cars_first: bool = False
    warmup: int = 1440
    start: int = 0
    relax: str = ""
    nominal_gate: bool = False
    tillikum_historical_capacity: bool = False
    efficient_walk_anchors: bool = False


@dataclass(frozen=True)
class Cohort:
    id: int
    origin: str
    destination: str
    entry: int
    mode: str
    size: int
    count: int
    booking: str = ""
    reference: tuple = ()


@dataclass
class Party:
    id: int
    cohort: Cohort
    count: int
    port: str
    ready: int
    state: str = "waiting"
    wait: int = 0
    window_wait: int = 0
    attempted: bool = False
    boarded: bool = False
    stage: int = 0
    visited: tuple = ()
    booking: str = ""
    path: tuple = ()
    service: str = ""
    reference_ready: int | None = None
    reference_boarded: bool = False
    reference_denied: str = ""
    completion: int | None = None
    wait_token: int = 0


def load_network():
    with zipfile.ZipFile(FEED) as archive:
        groups = read_sailings(archive, day_offsets=range(-3, 6))
    sailings, through = separate_segments(groups)
    validate_through_paths(through, sailings)
    rows = [voyage for chain in sailings.values() for voyage in chain]
    profiles = {r["block_id"]: r for r in read_csv(COMMON / "船舶容量来源表.csv")}
    assert validate_published_examples(rows + through, {i: r["vessel_name"] for i, r in profiles.items()}) == 10
    legs_by_ship = {
        ship: [Leg(r.trip_id, ship, r.origin, r.destination, minutes(r.departure), minutes(r.arrival)) for r in chain]
        for ship, chain in sorted(sailings.items())
    }
    legs = {leg.id: leg for chain in legs_by_ship.values() for leg in chain}
    assert len(legs) == len(rows)
    assert sum(0 <= leg.dep < T for leg in legs.values()) == 287
    assert sum(leg.dep < 0 < leg.arr for leg in legs.values()) == 1
    for chain in legs_by_ship.values():
        assert all(a.arr <= b.dep for a, b in zip(chain, chain[1:]))
    blocked = {(r["reference_date"], r["from_stop"], r["to_stop"], r["departure_local"], r["reported_vessel"])
               for r in read_csv(INPUT / "登乘限制核验样例.csv")}
    used_blocks = set()
    services = {}
    for r in rows + through:
        if r.trip_id in legs:
            linked = (r.trip_id,)
        else:
            linked = tuple(leg.id for leg in legs_by_ship[r.block_id]
                           if minutes(r.departure) <= leg.dep and leg.arr <= minutes(r.arrival))
        key = (r.departure.date().isoformat(), r.origin, r.destination, r.departure.strftime("%H:%M"),
               profiles[r.block_id]["vessel_name"])
        # Mainland vehicle services and WSF's designated Tillikum interisland service
        # have positive route-level evidence. Specific prohibitions have precedence.
        if key in blocked:
            car_status = "prohibited"
            used_blocks.add(key)
        elif "1" in (r.origin, r.destination) or r.block_id == "33":
            car_status = "allowed"
        else:
            car_status = "unverified"
        reservable = r.origin == "1" or (r.destination == "1" and r.origin in {"10", "15"})
        services[r.trip_id] = Service(r.trip_id, r.origin, r.destination, linked, car_status, reservable)
    assert used_blocks == blocked
    return legs, legs_by_ship, services, profiles


class Timetable:
    """Vehicle eligibility, exact event times, and earliest paths of up to two services."""

    def __init__(self, legs, services, params, timings=None):
        self.legs = legs
        self.services = services
        self.timings = timings or {key: (leg.dep, leg.arr) for key, leg in legs.items()}
        self.transfer = {"walk": params.walk_transfer, "car": TRANSFER["car"]}
        self.index = defaultdict(list)
        self.from_port = defaultdict(list)
        self.cache = {}
        for s in services.values():
            self.index[s.origin, s.destination, "walk"].append(s.id)
            self.from_port[s.origin, "walk"].append(s.id)
            if s.car_status == "allowed" or (s.car_status == "unverified" and params.unknown_vehicle_allowed):
                self.index[s.origin, s.destination, "car"].append(s.id)
                self.from_port[s.origin, "car"].append(s.id)
        self.deps = {}
        for key, ids in self.index.items():
            ids.sort(key=lambda i: (self.dep(i), i))
            self.deps[key] = [self.dep(i) for i in ids]
        self.first_options = {}

    def dep(self, service):
        return self.timings[self.services[service].first][0]

    def arr(self, service):
        return self.timings[self.services[service].last][1]

    def direct(self, origin, dest, mode, ready, exclude_ship=None):
        key = (origin, dest, mode)
        pos = bisect_left(self.deps.get(key, ()), ready + CUTOFF[mode])
        best = None
        for sid in self.index.get(key, ())[pos:]:
            if best is not None and self.dep(sid) >= self.arr(best):
                break
            if self.legs[self.services[sid].first].ship != exclude_ship and (
                best is None or (self.arr(sid), self.dep(sid), sid) < (self.arr(best), self.dep(best), best)
            ):
                best = sid
        return best

    def options(self, origin, dest, mode, allowed_transfers=1, visited=()):
        key = (origin, dest, mode, allowed_transfers, visited)
        if key in self.first_options:
            return self.first_options[key]
        choices = {}
        for first in self.from_port[origin, mode]:
            s = self.services[first]
            if s.destination == dest:
                path = (first,)
            elif allowed_transfers and s.destination not in visited:
                # Water-to-water vehicle transfers require positive local procedural evidence.
                # No such vehicle transfer permission has been verified for this sample.
                if mode == "car":
                    continue
                next_id = self.direct(s.destination, dest, mode, self.arr(first) + self.transfer[mode],
                                      self.legs[s.last].ship)
                if next_id is None:
                    continue
                path = (first, next_id)
            else:
                continue
            if s.first not in choices or self.path_order(path) < self.path_order(choices[s.first]):
                choices[s.first] = path
        ordered = tuple(sorted(choices.values(), key=lambda path: (self.dep(path[0]), self.path_order(path))))
        self.first_options[key] = ordered
        return ordered

    def path_order(self, path):
        return self.arr(path[-1]), len(path), self.dep(path[0]), path

    def path(self, origin, dest, mode, ready, transfers=1, visited=(), booking="", depart_after=None):
        key = (origin, dest, mode, ready, transfers, visited, booking, depart_after)
        if key not in self.cache:
            options = self.options(origin, dest, mode, transfers, visited)
            if booking:
                s = self.services[booking]
                select = ((booking,),) if s.destination == dest and ready <= self.dep(booking) - CUTOFF["reserved"] else ()
            else:
                select = (p for p in options if self.dep(p[0]) >= ready + CUTOFF[mode]
                          and (depart_after is None or self.dep(p[0]) > depart_after))
            self.cache[key] = min(select, key=self.path_order, default=())
        return self.cache[key]


def load_guide():
    return {(row["origin_stop_id"], row["weekday"], row["scheduled_departure_local"]):
            row["vehicle_fill_category"] for row in read_csv(INPUT/"2026夏季车辆拥挤档位.csv")}


def guide_tier(guide, origin, departure):
    planned = START + timedelta(minutes=departure)
    return guide.get((origin, WEEKDAYS[planned.weekday()], planned.strftime("%H:%M")), "")


def create_demand(table, profiles, params):
    guide = load_guide() if params.shape == "s_tier" else {}
    mainland, island_cars = [], None
    raw_islands = read_csv(INPUT / "历史岛际步行载运量.csv")
    for row in read_csv(INPUT / "历史夏季载运量.csv"):
        name = row["wsf_report_row"]
        if name.startswith("Anacortes-"):
            a, b = (IDS[port] for port in name.split("-"))
            v, p, w = (int(row[c]) for c in ("vehicle_crossings", "reported_vehicle_passengers", "reported_foot_passengers"))
            assert v + p + w == int(row["reported_total_riders"])
            mainland.append((a, b, v, p, w))
        elif name == "InterIsland":
            island_cars = int(row["vehicle_crossings"])
    island_eta = 1 + sum(r[3] for r in mainland) / sum(r[2] for r in mainland)
    nominal_groups = []
    for mode in MODES:
        for a, b, v, p, w in mainland:
            target = (w if mode == "walk" else v) / 92 * params.demand_scale
            # Allocate the four nominal days jointly, conserving each pair and mode's sample anchor.
            daily = dict(zip(range(4), apportioned(round(4 * target), [1] * 4)))
            for day in range(-2, 6):
                total = daily.get(day, round(target))
                share = params.inbound_share
                if params.shape == "tidal" and 0 <= day <= 3:
                    share += 0.1 if day < 2 else -0.1
                share = min(1, max(0, share))
                counts = apportioned(total, [share, 1-share])
                eta = 1 if mode=="walk" else 1+p/v
                high_by_direction = (None,None)
                if eta!=math.floor(eta) and total and params.shape=="tidal" and 0<=day<=3:
                    low = math.floor(eta)
                    base_counts = apportioned(total,[params.inbound_share,1-params.inbound_share])
                    base_high = sum(apportioned(n,[low+1-eta,eta-low])[1] for n in base_counts)
                    high_by_direction = apportioned(base_high,counts)
                for (o,d),n,high in zip(((a,b),(b,a)),counts,high_by_direction):
                    nominal_groups.append((day,o,d,mode,n,eta,(0,1440),high))
    for day in range(-2, 6):
        weekend = (START + timedelta(days=day)).weekday() >= 5
        day_type = "weekend" if weekend else "weekday"
        entries = []
        for row in raw_islands:
            a, b = (IDS[port] for port in row["island_pair"].split("-"))
            for period, (lo, hi) in zip(("am", "midday", "pm", "evening"), PERIODS):
                entries.append((a, b, lo, hi, int(row[f"peak_{day_type}_{period}"])))
        weights = [e[4] for e in entries]
        for mode in MODES:
            target = sum(weights) if mode == "walk" else island_cars / 92
            for (a, b, lo, hi, _), count in zip(entries, apportioned(round(target * params.demand_scale), weights)):
                for (o, d), n in zip(((a, b), (b, a)), apportioned(count, [1, 1])):
                    eta = 1 if mode == "walk" else max(1, island_eta + params.occupancy_shift)
                    nominal_groups.append((day, o, d, mode, n, eta, (lo, hi),None))

    # Generate reference arrivals before adding perturbations. Vessel capacity variations
    # are downstream of the external party sizes and do not create new travellers.
    intents = []
    for day, o, d, mode, count, eta, (lo, hi),high in nominal_groups:
        if not count:
            continue
        t_lo, t_hi = day * 1440 + lo, day * 1440 + hi
        alternatives = table.options(o, d, mode)
        options = [p for p in alternatives if t_lo <= table.dep(p[0]) < t_hi]
        if mode == "walk" and params.efficient_walk_anchors:
            filtered = [path for path in options if not any(
                table.dep(other[0]) > table.dep(path[0]) and table.arr(other[-1]) <= table.arr(path[-1])
                for other in alternatives
            )]
            # Preserve the source OD, day and time bin when every option is dominated.
            options = filtered or options
        floor = math.floor(eta)
        sizes = (floor,) if floor == eta else (floor, floor + 1)
        size_counts = apportioned(count, [1] if len(sizes) == 1 else [floor+1-eta, eta-floor])
        if high is not None:
            size_counts = [count-high,high]
        if options:
            weights = []
            for p in options:
                departure = table.dep(p[0])
                local = departure % 1440
                tidal_peak = params.shape == "tidal" and 0 <= day <= 3 and (
                    (o == "1" and 540 <= local < 840) or (d == "1" and 840 <= local < 1080))
                weight = 1.5 if tidal_peak else 1
                if guide and mode == "car" and 0 <= day <= 3:
                    weight = TIER_WEIGHTS.get(guide_tier(guide, o, departure), 1.0)
                weights.append(weight)
            for size, n in zip(sizes, size_counts):
                for p, amount in zip(options, apportioned(n, weights)):
                    if amount:
                        intents.append((o, d, mode, size, amount, p[0]))
        else:
            lo = max(lo, 240) if (lo, hi) == (0, 1440) else lo
            ready_times = list(range(day*1440 + lo, t_hi, 5))
            for size, n in zip(sizes, size_counts):
                for t, amount in zip(ready_times, apportioned(n, [1]*len(ready_times))):
                    if amount:
                        intents.append((o, d, mode, size, amount, t))
    assert sum(i[4] for i in intents) == sum(g[4] for g in nominal_groups)
    reservable = defaultdict(list)
    for i, (_, _, mode, _, n, first) in enumerate(intents):
        if mode == "car" and isinstance(first, str) and table.services[first].reservable:
            reservable[table.services[first].first].append((i, n))
    reservations = {}
    for leg, batch in reservable.items():
        weights = [n for _, n in batch]
        cap = int(profiles[table.legs[leg].ship]["vesselwatch_max_vehicles"])
        reserved = min(round(sum(weights)*params.reserve_share), math.floor(cap*0.9))
        reservations.update(zip((i for i, _ in batch), apportioned(reserved, weights)))

    demand = []
    for i, (o, d, mode, size, count, first) in enumerate(intents):
        reserved = reservations.get(i, 0)
        if isinstance(first, int):
            entries = [(first, count, "")]
        else:
            entries = []
            for category, n, booking in (("reserved", reserved, first), (mode, count-reserved, "")):
                if not n:
                    continue
                minimum, maximum = LEADS[category]
                lead = list(range(minimum, maximum+1, 5))
                entries.extend((table.dep(first)-t, q, booking) for t,q in zip(lead, apportioned(n, [1]*len(lead))) if q)
        for time, n, booking in entries:
            ready = time + params.readiness_shift
            if booking and ready > table.dep(booking)-CUTOFF["reserved"]:
                booking = ""
            reference = table.path(o, d, mode, ready, booking=booking)
            demand.append(Cohort(len(demand)+1, o, d, ready, mode, size, n, booking, reference))
    assert sum(g.count for g in demand) == sum(g[4] for g in nominal_groups)
    return demand


class Simulation:
    """Apply one timetable, one fixed external demand list and one loading policy."""

    def __init__(self, timetable, demand, profiles, params, incident_at=None, nominal=None, detailed=False):
        self.table = timetable
        self.nominal = nominal or timetable
        self.params = params
        self.profiles = profiles
        self.start = params.start
        self.end = self.start+T
        self.incident_at = incident_at
        self.detailed = detailed
        self.events = []
        self.serial = 0
        self.waiting_on = defaultdict(list)
        self.onboard = defaultdict(list)
        self.parties = []
        self.episodes = []
        self.queue_deltas = defaultdict(Counter)
        self.counts = Counter()
        self.entered = Counter()
        self.window_departures = []
        self.first_attempt = Counter()
        self.first_refused = Counter()
        self.first_success_by_cohort = Counter()
        self.refused_by_port = Counter()
        self.tie_legs = set()
        self.checks = Counter()
        self.violations = []
        self.snapshot = None
        self.initial_records = []
        self.demand = demand

    def push(self, t, priority, kind, data):
        self.serial += 1
        heapq.heappush(self.events, (t, priority, self.serial, kind, data))

    def choose_table(self, t):
        return self.nominal if self.incident_at is not None and t < self.incident_at else self.table

    def flow(self, p, source, target, number):
        for unit, amount in (("people", p.cohort.size*number), ("cars", number if p.cohort.mode == "car" else 0)):
            if source:
                self.counts[source,unit] -= amount
            else:
                self.entered[unit] += amount
            self.counts[target,unit] += amount

    def move(self, p, target):
        self.flow(p, p.state, target, p.count)
        p.state = target

    def delta(self, p, t, number):
        self.queue_deltas[p.port,p.cohort.mode,"people"][t] += number*p.cohort.size
        if p.cohort.mode == "car":
            self.queue_deltas[p.port,p.cohort.mode,"cars"][t] += number

    def enter(self, g, t):
        p = Party(len(self.parties)+1, g, g.count, g.origin, t, visited=(g.origin,), booking=g.booking)
        self.parties.append(p)
        self.flow(p, None, "waiting", p.count)
        self.begin_wait(p, t)

    def route(self, p, t, after=None):
        table = self.choose_table(t)
        if p.booking and p.ready > self.nominal.dep(p.booking)-CUTOFF["reserved"]:
            p.booking = ""
        p.path = table.path(p.port, p.cohort.destination, p.cohort.mode, max(p.ready, t),
                            transfers=int(p.stage == 0), visited=p.visited, booking=p.booking,
                            depart_after=after)
        if p.booking and not p.path:
            p.booking = ""
            p.path = table.path(p.port, p.cohort.destination, p.cohort.mode, max(p.ready, t),
                                transfers=int(p.stage == 0), visited=p.visited, depart_after=after)
        if p.path:
            self.waiting_on[table.services[p.path[0]].first].append(p)

    def begin_wait(self, p, t, continuation=""):
        p.ready = t
        p.wait_token += 1
        self.delta(p, t, p.count)
        ref = p.cohort.reference
        if len(ref) == 2 and p.port == self.table.services[ref[1]].origin and p.stage:
            p.reference_ready = t
        table = self.choose_table(t)
        if continuation and t <= table.dep(continuation)-CUTOFF[p.cohort.mode]:
            p.path = (continuation,)
            self.waiting_on[table.services[continuation].first].append(p)
        else:
            self.route(p, t)
        if self.params.patience is not None:
            self.push(t + max(0,self.params.patience-p.wait), 4, "patience", (p,p.wait_token))

    def end_wait(self, p, time, n):
        self.delta(p,time,-n)
        if time > self.start and p.ready < self.end:
            self.episodes.append((p.cohort.id,p.port,p.cohort.mode,p.ready,time,n,p.cohort.size))

    def arrive(self, leg, t):
        keep = []
        for p in self.onboard[leg.ship]:
            s = self.table.services[p.service]
            if s.last != leg.id:
                keep.append(p)
                continue
            p.port = leg.destination
            if p.port == p.cohort.destination:
                self.move(p, "completed")
                p.completion = t
            else:
                self.move(p, "transfer")
                p.visited += (p.port,)
                self.push(t+self.table.transfer[p.cohort.mode], 2, "transfer",
                          (p,p.path[1] if len(p.path)==2 else ""))
        self.onboard[leg.ship] = keep

    def observe_boundary(self):
        start = self.start
        prior = [p for p in self.parties if p.state in {"waiting","sailing","transfer"}]
        if self.detailed:
            self.initial_records = [
                {"cohort_id":p.cohort.id,"subgroup_id":p.id,"state":p.state,"port":p.port,"units":p.count,
                 "people_per_unit":p.cohort.size,"mode":p.cohort.mode,"service_id":p.service,
                 "waiting_since":p.ready if p.state=="waiting" else None,
                 "elapsed_previous_wait":p.wait,"visited_ports":" ".join(p.visited),
                 "boarding_count":p.stage,"already_attempted_first":p.attempted,
                 "intended_service_path":" ".join(p.path),"current_booking":p.booking}
                for p in prior]
        self.snapshot = {f"{state}_{unit}":self.counts[state,unit] for state in ("waiting","sailing","transfer")
                         for unit in ("people","cars")}
        self.snapshot["start_min"] = start

    def exceed(self, checkpoint, leg, time, people, cars, cp, cv, party=None):
        self.checks[checkpoint+"_checks"] += 1
        num_p, num_v = people > cp, cars > cv
        if num_p or num_v:
            self.checks[checkpoint+"_violations"] += 1
            self.violations.append({"checkpoint":checkpoint,"leg":leg.id,"time":time,"group":party,
                                    "people":people,"vehicles":cars,"pax_exceeded":num_p,"vehicles_exceeded":num_v})

    def capacity(self, leg):
        profile = self.profiles[leg.ship]
        cp = int(profile["vesselwatch_max_passengers"])
        cv = math.floor(int(profile["vesselwatch_max_vehicles"]) * self.params.car_capacity)
        if leg.ship == "33" and self.params.tillikum_historical_capacity:
            cp = int(profile["alternative_study_passengers"])
        if self.params.relax == "pax":
            cp = self.relaxed_p
        if self.params.relax == "car":
            cv = self.relaxed_v
        return cp, cv

    def reserve_downstream(self, leg, cv):
        if not self.params.downstream_hold or self.params.relax == "car":
            return 0
        # Reserve only for the next island stop in an evidenced continuous west/east service,
        # and only if that stop itself has a vehicle boarding option on the same ship.
        if leg.destination == "1" or leg.id not in self.next_leg:
            return 0
        next_id = self.next_leg[leg.id]
        downstream = self.table.legs[next_id]
        if downstream.origin == leg.destination and next_id in self.car_boardable and leg.id in self.through_feeders:
            return math.floor(cv*self.params.downstream_hold)
        return 0

    def record_capacity_refusal(self, leg, party, units, reason):
        self.refused_by_port[leg.origin] += units*party.cohort.size

    def loading_key(self, item, tie):
        party, category = item
        return category != "reserved", party.ready, category != tie, party.id

    def depart(self, leg, t):
        cp,cv = self.capacity(leg)
        carry_p = sum(p.count*p.cohort.size for p in self.onboard[leg.ship])
        carry_v = sum(p.count for p in self.onboard[leg.ship] if p.cohort.mode=="car")
        self.exceed("continuing",leg,t,carry_p,carry_v,cp,cv)
        if any(p.service not in self.table.services or leg.id not in self.table.services[p.service].legs
               for p in self.onboard[leg.ship]):
            raise AssertionError(f"Continuing group incompatible with {leg.id}")
        candidates = []
        reasons = Counter()
        for p in self.waiting_on.pop(leg.id,()):
            if p.state != "waiting" or not p.path or self.table.services[p.path[0]].first != leg.id:
                continue
            s = self.table.services[p.path[0]]
            category = "reserved" if p.booking == s.id else p.cohort.mode
            eligible_cut = self.nominal.dep(s.id) if category=="reserved" or self.params.nominal_gate else t
            valid = s.car_status=="allowed" or (s.car_status=="unverified" and self.params.unknown_vehicle_allowed)
            if p.cohort.mode=="car" and not valid:
                reasons["eligibility_people"] += p.count*p.cohort.size
                p.booking = ""
                self.route(p,t,after=t)
            elif p.ready > eligible_cut-CUTOFF[category]:
                reasons["cutoff_people"] += p.count*p.cohort.size
                p.booking = ""
                self.route(p,t,after=t)
            else:
                candidates.append((p,category))
        ready_v = sum(p.count for p,_ in candidates if p.cohort.mode=="car")
        ready_p = sum(p.count*p.cohort.size for p,_ in candidates)
        times = defaultdict(set)
        for p,c in candidates:
            if c!="reserved":
                times[p.ready].add(c)
        if self.start<=t<self.end and any(len(kinds)==2 for kinds in times.values()):
            self.tie_legs.add(leg.id)
        tie = "car" if self.params.cars_first else "walk"
        candidates.sort(key=lambda item: self.loading_key(item,tie))
        boarded_p = boarded_v = boarded_reserved = 0
        hold = self.reserve_downstream(leg,cv)
        blocked = {}
        in_window = self.start <= t < self.end
        for p,category in candidates:
            mode = p.cohort.mode
            size = p.cohort.size
            first = not p.attempted
            p.attempted = True
            if first and in_window:
                self.first_attempt[mode,"people"] += p.count*size
                self.first_attempt[mode,"units"] += p.count
                if p.cohort.entry>=self.start:
                    self.first_attempt[mode,"new_people"] += p.count*size
                    self.first_attempt[mode,"new_units"] += p.count
            left_p = cp-carry_p-boarded_p
            left_v = cv-carry_v-boarded_v
            max_p = max(0,left_p//size)
            max_v = p.count if mode=="walk" else max(0,left_v-hold)
            if category=="reserved":
                published_quota = math.floor(int(self.profiles[leg.ship]["vesselwatch_max_vehicles"])*0.9)
                max_v = min(max_v,max(0,published_quota-boarded_reserved))
            lane = category
            n = 0 if lane in blocked else min(p.count,max_p,max_v)
            remaining = p.count-n
            if n:
                if first and in_window:
                    self.first_success_by_cohort[p.cohort.id] += n
                s = self.table.services[p.path[0]]
                if mode=="car" and s.car_status=="prohibited":
                    raise AssertionError(s.id)
                self.end_wait(p,t,n)
                added = min(t,self.end)-max(p.ready,self.start)
                if n==p.count:
                    rider = p
                    self.move(rider,"sailing")
                else:
                    rider = replace(p,id=len(self.parties)+1,count=n,state="sailing")
                    self.parties.append(rider)
                    self.flow(p,"waiting","sailing",n)
                    p.count -= n
                rider.wait += t-rider.ready
                rider.window_wait += max(0, added)
                rider.stage += 1
                rider.boarded = True
                rider.service = s.id
                ref = rider.cohort.reference
                if len(ref)==2 and self.table.services[ref[1]].first==leg.id:
                    rider.reference_boarded = True
                rider.booking = ""
                self.onboard[leg.ship].append(rider)
                boarded_p += n*size
                boarded_v += n if mode=="car" else 0
                boarded_reserved += n if category=="reserved" else 0
                self.exceed("load",leg,t,carry_p+boarded_p,carry_v+boarded_v,cp,cv,rider.cohort.id)
                assert added <= t-rider.ready
            if remaining:
                p_short = cp-carry_p-boarded_p < size
                v_short = mode=="car" and cv-carry_v-boarded_v < 1
                reason = blocked.get(lane) or ("both" if p_short and v_short else
                                               "pax" if p_short else "vehicle" if v_short else "quota")
                blocked[lane] = reason
                reasons[reason+"_people"] += remaining*size
                if mode=="car":
                    reasons[reason+"_vehicles"] += remaining
                if in_window and reason in {"pax","vehicle","both"}:
                    self.record_capacity_refusal(leg,p,remaining,reason)
                    if first:
                        self.first_refused[mode,"people"] += remaining*size
                        self.first_refused[mode,"units"] += remaining
                        if p.cohort.entry>=self.start:
                            self.first_refused[mode,"new_people"] += remaining*size
                            self.first_refused[mode,"new_units"] += remaining
                ref = p.cohort.reference
                if len(ref)==2 and self.table.services[ref[1]].first==leg.id:
                    p.reference_denied = reason
                p.booking = ""
                self.route(p,t,after=t)
        self.exceed("departure",leg,t,carry_p+boarded_p,carry_v+boarded_v,cp,cv)
        if in_window:
            base_v = cv-carry_v
            self.window_departures.append({
                "leg_id":leg.id,"ship":self.profiles[leg.ship]["vessel_name"],"block_id":leg.ship,
                "from_stop":leg.origin,"to_stop":leg.destination,"from_terminal":PORTS[leg.origin],
                "to_terminal":PORTS[leg.destination],"planned_min":leg.dep,"actual_min":t,"reference_clock":clock(t),
                "passenger_capacity":cp,"vehicle_capacity":cv,"continuing_people":carry_p,"continuing_vehicles":carry_v,
                "net_passenger":cp-carry_p,"net_vehicle":base_v,"ready_people":ready_p,"ready_vehicles":ready_v,
                "new_people":boarded_p,"new_vehicles":boarded_v,"new_reserved_vehicles":boarded_reserved,
                "total_people":carry_p+boarded_p,"total_vehicles":carry_v+boarded_v,
                "ready_vehicle_pressure":ready_v/base_v if base_v>0 else "",
                "zero_vehicle_capacity_with_demand":int(base_v==0 and ready_v>0),
                "ready_vehicles_not_boarded":ready_v-boarded_v,
                **{k:reasons[k] for kind in ("pax","vehicle","both","quota","cutoff","eligibility")
                   for k in (kind+"_people",kind+"_vehicles")},
            })

    def run(self):
        beginning = self.start-self.params.warmup
        self.relaxed_p = sum(g.count*g.size for g in self.demand)
        self.relaxed_v = sum(g.count for g in self.demand if g.mode=="car")
        self.next_leg = {}
        by_ship = defaultdict(list)
        for leg in self.table.legs.values():
            by_ship[leg.ship].append(leg)
        for chain in by_ship.values():
            chain.sort(key=lambda leg:leg.dep)
            self.next_leg.update((a.id,b.id) for a,b in zip(chain,chain[1:]))
        self.car_boardable = {self.table.services[s].first for (o,d,m), ids in self.table.index.items() if m=="car" for s in ids}
        self.through_feeders = {f for s in self.table.services.values() if len(s.legs)>1 for f in s.legs[:-1]}
        for leg in self.table.legs.values():
            t_dep,t_arr = self.table.timings[leg.id]
            if beginning<=t_dep<self.end:
                self.push(t_dep,3,"departure",leg)
            if beginning<=t_arr<=self.end:
                self.push(t_arr,0,"arrival",leg)
        for g in self.demand:
            if beginning<=g.entry<self.end:
                self.push(g.entry,2,"entry",g)
        self.push(self.start, -1, "snapshot", None)
        while self.events:
            t,_,_,kind,data = heapq.heappop(self.events)
            if t>self.end:
                break
            self.event_time = t
            if kind=="entry":
                self.enter(data,t)
            elif kind=="arrival":
                self.arrive(data,t)
            elif kind=="departure":
                self.depart(data,t)
            elif kind=="transfer":
                p,continuation = data
                self.move(p,"waiting")
                self.begin_wait(p,t,continuation)
            elif kind=="snapshot":
                self.observe_boundary()
            elif kind=="patience":
                p,token = data
                if p.state=="waiting" and p.wait_token==token:
                    self.end_wait(p,t,p.count)
                    self.move(p,"abandoned")
                    p.wait += t-p.ready
                    p.window_wait += max(0,t-max(p.ready,self.start))
                    p.completion = t
            else:
                self.extra_event(t, kind, data)
            for unit in ("people","cars"):
                assert sum(self.counts[s,unit] for s in STATES)==self.entered[unit]
            self.checks["conservation_events"] += 1
        assert self.snapshot is not None
        if self.violations:
            raise AssertionError(self.violations[:3])
        for p in self.parties:
            if p.state=="waiting":
                self.end_wait(p,self.end,p.count)
                p.wait += self.end-p.ready
                p.window_wait += self.end-max(p.ready,self.start)
        return self

    def extra_event(self, t, kind, data):
        raise ValueError(f"Unknown event {kind} at {t}")

    def relevant(self):
        return [p for p in self.parties if p.completion is None or p.completion >= self.start]

    def connection_rows(self):
        rows = []
        for p in self.relevant():
            if len(p.cohort.reference) != 2:
                continue
            a,b = p.cohort.reference
            dep = self.nominal.dep(b)
            if not self.start <= dep < self.end:
                continue
            s = self.table.services[b]
            latest = (self.nominal.dep(b) if self.params.nominal_gate else self.table.dep(b))-CUTOFF[p.cohort.mode]
            if p.reference_boarded:
                reason = "caught"
            elif self.table.dep(b) >= self.end:
                reason = "departure_outside_window"
            elif p.reference_ready is None:
                reason = "upstream_not_at_reference"
            elif p.reference_ready > latest:
                reason = "connection_cutoff"
            elif p.reference_denied:
                reason = p.reference_denied
            else:
                reason = "replacement_after_diversion"
            rows.append({"cohort_id":p.cohort.id,"mode":p.cohort.mode,"transfer_stop":s.origin,
                         "incoming_service":a,"outgoing_service":b,"reference_departure":clock(dep),
                         "slack_minutes":dep-CUTOFF[p.cohort.mode]-self.nominal.arr(a)-self.nominal.transfer[p.cohort.mode],
                         "actual_transfer_ready_min":p.reference_ready,"executed_cutoff_min":latest,
                         "people":p.cohort.size*p.count,"cars":p.count if p.cohort.mode=="car" else 0,
                         "reason":reason,"final_state":p.state})
        return rows

    def metrics(self, scenario):
        relevant = self.relevant()
        results = []
        for population in ("new","initial","all"):
            for mode in ("all",*MODES):
                people = Counter()
                cars = Counter()
                observed_waits = Counter()
                car_minutes = 0
                subset = [p for p in relevant if (mode=="all" or p.cohort.mode==mode) and
                          (population=="all" or (p.cohort.entry>=self.start)==(population=="new"))]
                for p in subset:
                    people[p.state] += p.count*p.cohort.size
                    if p.cohort.mode=="car":
                        cars[p.state] += p.count
                        car_minutes += p.count*p.window_wait
                    observed_waits[p.window_wait] += p.count*p.cohort.size
                n = sum(people.values())
                v = sum(cars.values())
                p90 = None
                if n:
                    accrued = 0
                    for w,k in sorted(observed_waits.items()):
                        accrued += k
                        if accrued >= math.ceil(n*0.9):
                            p90 = w
                            break
                pending = people["waiting"]
                minutes_spent = sum(w*k for w,k in observed_waits.items())
                results.append({
                    "scenario":scenario,"population":population,"mode":mode,"people":n,"vehicles":v,
                    "completed_people":people["completed"],"completed_vehicles":cars["completed"],
                    "completion_rate":people["completed"]/n if n else "",
                    "vehicle_completion_rate":cars["completed"]/v if v else "",
                    "abandoned_people":people["abandoned"],"waiting_people":pending,
                    "in_transit_people":people["sailing"]+people["transfer"],"unknown_people":people["unknown"],
                    "abandoned_vehicles":cars["abandoned"],"waiting_vehicles":cars["waiting"],
                    "in_transit_vehicles":cars["sailing"]+cars["transfer"],"unknown_vehicles":cars["unknown"],
                    "never_boarded_people":sum(p.count*p.cohort.size for p in subset if not p.boarded),
                    "wait_person_minutes":minutes_spent,"wait_people_hours":minutes_spent/60,
                    "wait_vehicle_minutes":car_minutes,"wait_vehicle_hours":car_minutes/60,
                    "mean_wait_minutes":minutes_spent/n if n else "",
                    "p90_window_wait_minutes":p90,"right_censored_people":pending,
                })
        assert results[0]["people"] == sum(g.count*g.size for g in self.demand if self.start<=g.entry<self.end)
        assert results[3]["people"] == sum(self.snapshot[state+"_people"] for state in ("waiting","sailing","transfer"))
        return results

    def queue_analysis(self):
        """Reconcile two independent wait ledgers, and return minute-exact areas."""
        episode_area = Counter()
        direction_area = defaultdict(Counter)
        cohorts = {g.id:g for g in self.demand}
        for cohort_id,port,mode,lo,hi,n,size in self.episodes:
            duration = max(0,min(self.end,hi)-max(self.start,lo))
            if duration:
                episode_area[port,mode,"people"] += duration*n*size
                direction_area[port,cohorts[cohort_id].origin,cohorts[cohort_id].destination,mode]["people"] += duration*n*size
                if mode=="car":
                    episode_area[port,mode,"cars"] += duration*n
                    direction_area[port,cohorts[cohort_id].origin,cohorts[cohort_id].destination,mode]["cars"] += duration*n
        ledger = Counter()
        snapshots = defaultdict(dict)
        hourly = defaultdict(Counter)
        port_peaks = defaultdict(int)
        for port in PORTS:
            for mode in MODES:
                for unit in ("people","cars"):
                    if mode=="walk" and unit=="cars":
                        continue
                    key = (port,mode,unit)
                    changes = self.queue_deltas[key]
                    level = sum(n for t,n in changes.items() if t<self.start)
                    bounds = sorted(set(range(self.start,self.end+1,15)) |
                                    {t for t in changes if self.start<=t<=self.end})
                    for lo,hi in zip(bounds,bounds[1:]):
                        level += changes[lo]
                        assert level>=0
                        ledger[key] += (hi-lo)*level
                        hourly[port,mode,unit][(lo-self.start)//60] += (hi-lo)*level
                        bin_t = (lo-self.start)//15*15
                        snapshots[key][bin_t] = max(snapshots[key].get(bin_t,0), level)
                        port_peaks[key] = max(port_peaks[key],level)
                    assert level+changes[self.end]==0
                    assert ledger[key] == episode_area[key], (key,ledger[key],episode_area[key])
        port_stats = [
            {"port":port,"terminal":name,"wait_people_hours":sum(ledger[port,m,"people"] for m in MODES)/60,
             "walk_wait_hours":ledger[port,"walk","people"]/60,"car_party_wait_people_hours":ledger[port,"car","people"]/60,
             "vehicle_wait_hours":ledger[port,"car","cars"]/60,"max_waiting_vehicles":port_peaks[port,"car","cars"],
             "max_waiting_walk_on":port_peaks[port,"walk","people"],
             "capacity_refused_boarding_attempt_people":self.refused_by_port[port]}
            for port,name in PORTS.items()]
        return ledger,port_stats,snapshots,hourly,direction_area


def delay_graph(legs, chains, keep_turn=False, extra_edges=()):
    """Build a forward, planned-event precedence graph for delay diagnosis."""
    scheduled, predecessors = {}, defaultdict(list)
    for leg in legs.values():
        a,b = (leg.id,"dep"),(leg.id,"arr")
        scheduled[a],scheduled[b] = leg.dep,leg.arr
        predecessors[b].append((a,leg.arr-leg.dep))
    for chain in chains.values():
        for a,b in zip(chain,chain[1:]):
            if a.destination==b.origin:
                predecessors[(b.id,"dep")].append(((a.id,"arr"),b.dep-a.arr if keep_turn else 0))
    for a,b,lag in extra_edges:
        predecessors[b].append((a,lag))
    order = sorted(scheduled,key=lambda event:(scheduled[event],event[1]!="arr",event[0]))
    preceding = {event:i for i,event in enumerate(order)}
    for event,deps in predecessors.items():
        assert all(preceding[a]<preceding[event] and scheduled[a]+lag <= scheduled[event] for a,lag in deps)
    return scheduled,predecessors,order


def propagate(graph, source=None, delta=0):
    planned, predecessors, order = graph
    time = {}
    for event in order:
        t = planned[event] + (delta if event==source else 0)
        for parent,lag in predecessors[event]:
            t = max(t,time[parent]+lag)
        time[event] = t
    return time


def to_timings(events, legs):
    return {id_:(events[id_,"dep"],events[id_,"arr"]) for id_ in legs}


def count_spread(legs, zero, changed, source):
    impacted = [leg for leg in legs.values() if 0<=leg.dep<T and leg.id!=source
                and changed[leg.id,"dep"]>zero[leg.id,"dep"]]
    return {
        "affected_departures":len(impacted),
        "affected_vessels":len({leg.ship for leg in impacted}),
        "affected_departure_minutes":sum(changed[leg.id,"dep"]-zero[leg.id,"dep"] for leg in impacted),
        "affected_arrivals":sum(0<=leg.dep<T and leg.id!=source and changed[leg.id,"arr"]>zero[leg.id,"arr"]
                                for leg in legs.values()),
        "affected_ids":" ".join(leg.id for leg in sorted(impacted,key=lambda l:l.dep)),
    }


def finding_berth_pair(chains):
    # Reference layout at Friday Harbor has one main berth. These intervals are
    # reconstructed from the timetable, so the pair is only a conditional trial.
    stays = sorted(((a.arr,b.dep,a,b) for chain in chains.values() for a,b in zip(chain,chain[1:])
                    if a.destination==b.origin=="10" and 0<=a.arr<b.dep<T and 5<=b.dep-a.arr<=60),
                   key=lambda item:(item[0],item[1],item[2].id))
    choices = []
    for lo,hi,a,b in stays:
        for lo2,hi2,c,d in stays:
            gap = lo2-hi
            if b.ship==c.ship or not 3<=gap<=20:
                continue
            if any(x.id not in {a.id,c.id} and low<hi2 and high>lo
                   for low,high,x,_ in stays):
                continue
            choices.append((gap,hi,b.id,c.id))
    return min(choices,default=None)


def rank_ports(rows):
    order = sorted(rows,key=lambda r:(-r["wait_people_hours"],-r["capacity_refused_boarding_attempt_people"],
                                     int(r["port"])))
    return {row["port"]:step for step,row in enumerate(order,1)}


def evaluate_guide(departures):
    guide = load_guide()
    ratings = tuple(TIER_WEIGHTS)
    annotated = []
    for r in departures:
        rating = guide_tier(guide, r["from_stop"], r["planned_min"])
        if rating in ratings:
            annotated.append({"leg_id":r["leg_id"],"terminal":r["from_terminal"],"planned":clock(r["planned_min"]),
                              "endpoints":"mainland" if "1" in (r["from_stop"],r["to_stop"]) else "island",
                              "tier":rating,"ready_vehicles":r["ready_vehicles"],
                              "nominal_vehicle_capacity":r["vehicle_capacity"],
                              "continuing_vehicles":r["continuing_vehicles"],"net_vehicles":r["net_vehicle"],
                              "ready_vehicle_pressure":r["ready_vehicle_pressure"],
                              "not_boarded_vehicles":r["ready_vehicles_not_boarded"],
                              "zero_vehicle_capacity_with_demand":r["zero_vehicle_capacity_with_demand"]})
    from scipy.stats import spearmanr

    equivalent = [r for r in annotated if r["ready_vehicle_pressure"]!=""]
    rs = spearmanr([ratings.index(r["tier"]) for r in equivalent],[r["ready_vehicle_pressure"] for r in equivalent]).statistic
    report = []
    for rating in ratings:
        samples = [r for r in annotated if r["tier"]==rating]
        load = [r["ready_vehicle_pressure"] for r in samples if r["ready_vehicle_pressure"]!=""]
        report.append({"tier":rating,"samples":len(samples),"with_positive_net_capacity":len(load),
                       "median_vehicle_pressure":statistics.median(load) if load else "",
                       "median_left_behind_vehicles":statistics.median(r["not_boarded_vehicles"] for r in samples),
                       "left_behind_sailings":sum(r["not_boarded_vehicles"]>0 for r in samples),
                       "zero_net_with_demand":sum(r["zero_vehicle_capacity_with_demand"] for r in samples)})
    checks = []
    for name in ("all","mainland","island",*PORTS.values()):
        sample = [r for r in equivalent if name=="all" or name in (r["endpoints"],r["terminal"])]
        if len(sample)<3 or len({r["tier"] for r in sample})<2:
            continue
        tier = [ratings.index(r["tier"]) for r in sample]
        a = spearmanr(tier,[r["ready_vehicle_pressure"] for r in sample]).statistic
        b = spearmanr(tier,[r["ready_vehicles"]/r["nominal_vehicle_capacity"] for r in sample]).statistic
        checks.append({"comparison_group":name,"sample_n":len(sample),"rho_net":float(a),"rho_nominal":float(b)})
    return report, annotated, None if math.isnan(rs) else float(rs),checks


def record_cohort(g, timetable):
    return {"cohort_id":g.id,"from_stop":g.origin,"to_stop":g.destination,"ready_min":g.entry,
            "reference_clock":clock(g.entry),"mode":g.mode,"party_size":g.size,"units":g.count,
            "people":g.count*g.size,"vehicles":g.count if g.mode=="car" else 0,
            "reserved_service":g.booking,"reference_services":" ".join(g.reference),
            "reference_connection_min":timetable.dep(g.reference[1]) if len(g.reference)==2 else ""}


def reference_wait_minutes(group, timetable, start, end):
    """Measure the frozen itinerary's shore waits inside the same observation window."""
    if not group.reference:
        return None
    ready = group.entry
    total = 0
    for service in group.reference:
        total += max(0, min(end, timetable.dep(service)) - max(start, ready))
        ready = timetable.arr(service) + timetable.transfer[group.mode]
    return total


def waiting_comparison(baseline, relaxed):
    """Compare both modes on the same directional OD, date and ready-time cells."""
    actual = Counter()
    without_vehicle_limit = Counter()
    for simulation, minutes_by_group in ((baseline, actual), (relaxed, without_vehicle_limit)):
        for party in simulation.relevant():
            minutes_by_group[party.cohort.id] += party.count * party.cohort.size * party.window_wait
    groups = defaultdict(Counter)
    for group in baseline.demand:
        if not baseline.start <= group.entry < baseline.end:
            continue
        day, local = divmod(group.entry, 1440)
        period = next(lo for lo, hi in PERIODS if lo <= local < hi)
        cell = groups[group.origin, group.destination, day, period, group.mode]
        people = group.count * group.size
        cell["people"] += people
        cell["observed_person_minutes"] += actual[group.id]
        cell["E2_vehicle_person_minutes"] += without_vehicle_limit[group.id]
        reference = reference_wait_minutes(group, baseline.nominal, baseline.start, baseline.end)
        if reference is not None:
            cell["people_with_reference"] += people
            cell["reference_person_minutes"] += reference * people
            cell["observed_with_reference_person_minutes"] += actual[group.id]

    fields = ("observed_person_minutes", "E2_vehicle_person_minutes", "reference_person_minutes",
              "observed_with_reference_person_minutes")
    details = []
    totals = defaultdict(Counter)
    matched = defaultdict(Counter)
    for (origin, destination, day, period, mode), counts in sorted(groups.items()):
        other = "car" if mode == "walk" else "walk"
        other_counts = groups.get((origin, destination, day, period, other), Counter())
        weight = min(counts["people"], other_counts["people"])
        reference_weight = min(counts["people_with_reference"], other_counts["people_with_reference"])
        standardized = matched[mode]
        standardized["weight"] += weight
        standardized["reference_weight"] += reference_weight
        for field in fields[:2]:
            standardized[field] += weight * counts[field] / counts["people"]
        if reference_weight:
            for field in fields[2:]:
                standardized[field] += reference_weight * counts[field] / counts["people_with_reference"]
        totals[mode].update(counts)
        details.append({"origin":origin,"destination":destination,"day":day+1,"ready_period_start_min":period,
                        "mode":mode,"people":counts["people"],"people_with_reference":counts["people_with_reference"],
                        "shared_weight":weight,"shared_reference_weight":reference_weight,
                        **{field:counts[field] for field in fields},
                        "E2_vehicle_saved_person_minutes":counts[fields[0]]-counts[fields[1]]})
    assert matched["walk"]["weight"] == matched["car"]["weight"]
    assert matched["walk"]["reference_weight"] == matched["car"]["reference_weight"]
    summary = []
    for mode in MODES:
        all_rows, matched_rows = totals[mode], matched[mode]
        for sample, counts, weight, ref_weight in (
            ("all_new", all_rows, all_rows["people"], all_rows["people_with_reference"]),
            ("common_od_day_period", matched_rows, matched_rows["weight"], matched_rows["reference_weight"]),
        ):
            summary.append({"sample":sample,"mode":mode,"weight":weight,"reference_weight":ref_weight,
                            "observed_mean":counts[fields[0]] / weight if weight else "",
                            "E2_vehicle_saved_mean":(counts[fields[0]]-counts[fields[1]]) / weight if weight else "",
                            "reference_mean":counts[fields[2]] / ref_weight if ref_weight else "",
                            "observed_reference_sample_mean":counts[fields[3]] / ref_weight if ref_weight else "",
                            "observed_minus_reference_mean":(counts[fields[3]]-counts[fields[2]]) / ref_weight if ref_weight else ""})
    return details, summary


def share_q2(port_tables, vessel_trials, departures, demand, sim, nominal, chains):
    ranks = {key:rank_ports(table) for key,table in port_tables.items()}
    stats = {key:{row["port"]:row for row in table} for key,table in port_tables.items()}
    candidates = []
    for port,name in PORTS.items():
        cap_refused = max(stats[key][port]["capacity_refused_boarding_attempt_people"] for key in ("baseline","tidal"))
        both_top = ranks["baseline"][port]<=2 and ranks["tidal"][port]<=2
        robust_rank = all(ranks[key][port]<=3 for key in ("demand_080","demand_120","tidal_080","tidal_120"))
        if both_top and cap_refused and robust_rank:
            kind = "stable"
        elif min(ranks["baseline"][port],ranks["tidal"][port])<=2 and cap_refused:
            kind = "conditional"
        elif both_top or max(stats[key][port]["capacity_refused_boarding_attempt_people"]
                             for key in ("demand_080","demand_120","tidal_080","tidal_120"))>0:
            kind = "watch"
        else:
            kind = "comparison"
        candidates.append({"port":port,"terminal":name,"tier":kind,"baseline_wait_rank":ranks["baseline"][port],
                           "tidal_wait_rank":ranks["tidal"][port],"capacity_refusal_in_one_shape":bool(cap_refused),
                           "s_tier_wait_rank":ranks["s_tier"][port],
                           "s_tier_capacity_refused_boarding_attempt_people":
                               stats["s_tier"][port]["capacity_refused_boarding_attempt_people"],
                           **{f"{name}_rank":ranks[name][port] for name in
                              ("demand_080","demand_120","tidal_080","tidal_120")}})
    vessel_trials.sort(key=lambda r:(-r["affected_departures"],-r["change_wait_hours"],
                                     -r["change_missed"],r["leg_id"]))
    for i,row in enumerate(vessel_trials,1):
        row["candidate_rank"] = i
    write_csv("Q2码头候选",candidates)
    write_csv("Q2船舶候选",vessel_trials)
    write_csv("基准需求组",[record_cohort(g,nominal) for g in demand if -1440<=g.entry<T])
    write_csv("窗首旅程状态",sim.initial_records,
              ["cohort_id","subgroup_id","state","port","units","people_per_unit","mode","service_id","waiting_since",
               "elapsed_previous_wait","visited_ports","boarding_count","already_attempted_first",
               "intended_service_path","current_booking"])
    write_csv("基准航段与装载",departures)
    write_csv("期末旅程账本",[
        {"cohort_id":p.cohort.id,"subgroup_id":p.id,"origin":p.cohort.origin,"destination":p.cohort.destination,
         "entry_min":p.cohort.entry,"mode":p.cohort.mode,"size":p.cohort.size,"units":p.count,
         "state":p.state,"last_port":p.port,"service":p.service,"window_wait_minutes":p.window_wait,
         "completed_or_abandoned_min":p.completion}
        for p in sim.relevant()])
    write_csv("四船时空图数据",[
        {"ship":sim.profiles[leg.ship]["vessel_name"],"leg_id":leg.id,"origin":leg.origin,
         "destination":leg.destination,"departure":leg.dep,"arrival":leg.arr}
        for chain in chains.values() for leg in chain if leg.arr>0 and leg.dep<T])
    return candidates


def scenario_parameters():
    base = Parameters()
    return {
        "baseline":base, "tidal":replace(base,shape="tidal"),
        "s_tier":replace(base,shape="s_tier"),
        "efficient_walk_anchors":replace(base,efficient_walk_anchors=True),
        "demand_080":replace(base,demand_scale=0.8), "demand_120":replace(base,demand_scale=1.2),
        "tidal_080":replace(base,shape="tidal",demand_scale=0.8), "tidal_120":replace(base,shape="tidal",demand_scale=1.2),
        "inbound_040":replace(base,inbound_share=0.4), "inbound_060":replace(base,inbound_share=0.6),
        "reserved_025":replace(base,reserve_share=0.25), "reserved_075":replace(base,reserve_share=0.75),
        "early_15":replace(base,readiness_shift=-15), "late_15":replace(base,readiness_shift=15),
        "car_capacity_085":replace(base,car_capacity=0.85),
        "occupancy_minus_025":replace(base,occupancy_shift=-0.25), "occupancy_plus_025":replace(base,occupancy_shift=0.25),
        "walk_transfer_05":replace(base,walk_transfer=5), "walk_transfer_15":replace(base,walk_transfer=15),
        "patience_120":replace(base,patience=120), "patience_240":replace(base,patience=240),
        "island_hold_010":replace(base,downstream_hold=0.1),
        "vehicle_eligibility_conditional":replace(base,unknown_vehicle_allowed=True),
        "cars_first_same_minute":replace(base,cars_first=True), "window_0300":replace(base,start=180),
        "warmup_48h":replace(base,warmup=2880),
        "tillikum_1061_historical":replace(base,tillikum_historical_capacity=True),
        "joint_high":replace(base,demand_scale=1.2,car_capacity=0.85),
        "E2_relax_pax":replace(base,relax="pax"),"E2_relax_vehicle":replace(base,relax="car"),
    }


def missing_connections(rows):
    return sum(r["people"] for r in rows if r["reason"]!="caught")


def aggregate_run(sim, label):
    metrics = sim.metrics(label)
    area,port_stats,snapshots,hourly,direction = sim.queue_analysis()
    assert sum(n for key,n in area.items() if key[-1]=="people")==metrics[6]["wait_person_minutes"]
    assert sum(n for key,n in area.items() if key[-1]=="cars")==metrics[6]["wait_vehicle_minutes"]
    for i in range(9):
        m = metrics[i]
        m["attempted_first_people"] = m["first_capacity_refused_people"] = ""
        m["attempted_first_vehicles"] = m["first_capacity_refused_vehicles"] = ""
        if m["population"] in {"new","all"}:
            mark = "" if m["population"]=="all" else "new_"
            modes = MODES if m["mode"]=="all" else (m["mode"],)
            m["attempted_first_people"] = sum(sim.first_attempt[mode,mark+"people"] for mode in modes)
            m["first_capacity_refused_people"] = sum(sim.first_refused[mode,mark+"people"] for mode in modes)
            if "car" in modes:
                m["attempted_first_vehicles"] = sim.first_attempt["car",mark+"units"]
                m["first_capacity_refused_vehicles"] = sim.first_refused["car",mark+"units"]
    assert metrics[0]["people"]+metrics[3]["people"]==metrics[6]["people"]
    return metrics,port_stats,snapshots,hourly,direction


def operate_experiments(legs,chains,services,profiles,nominal,demand,reference,baseline_connections):
    graph = delay_graph(legs,chains)
    zero = propagate(graph)
    assert zero==graph[0]
    scan = []
    representative = {}
    for leg in sorted(legs.values(),key=lambda l:(l.dep,l.id)):
        if not 0<=leg.dep<T:
            continue
        for delta in (10,15,20):
            changed = propagate(graph,(leg.id,"dep"),delta)
            spread = count_spread(legs,zero,changed,leg.id)
            row = {"leg_id":leg.id,"ship":profiles[leg.ship]["vessel_name"],"block_id":leg.ship,
                   "from_terminal":PORTS[leg.origin],"to_terminal":PORTS[leg.destination],
                   "reference_clock":clock(leg.dep),"shock_minutes":delta,**spread,
                   "CAS":spread["affected_departure_minutes"]/delta}
            scan.append(row)
            if delta==15:
                prev = representative.get(leg.ship)
                score = lambda r:(-r["affected_departures"],-r["affected_departure_minutes"],r["leg_id"])
                if prev is None or score(row)<score(prev):
                    representative[leg.ship] = row
    write_csv("发航微扰全扫描",scan)
    exposed = Counter()
    for g in demand:
        if len(g.reference)==2:
            f1,f2 = g.reference
            slack = nominal.dep(f2)-CUTOFF[g.mode]-nominal.arr(f1)-nominal.transfer[g.mode]
            if 0<=slack<15 and 0<=nominal.dep(f2)<T:
                exposed[services[f1].last] += g.count*g.size
    trial_map = {}
    for row in representative.values():
        trial_map[row["leg_id"]] = "vessel_representative"
    if exposed:
        trial_map.setdefault(min(exposed,key=lambda leg:(-exposed[leg],leg)),"tight_transfer")
    highest = max(representative.values(),key=lambda r:r["affected_departures"])
    high_leg = legs[highest["leg_id"]]
    comparison = [row for row in scan if row["shock_minutes"]==15 and row["leg_id"]!=high_leg.id
                  and row["from_terminal"]==highest["from_terminal"] and row["to_terminal"]==highest["to_terminal"]]
    if comparison:
        trial_map.setdefault(min(comparison,key=lambda r:(r["affected_departures"],
                                                          abs(legs[r["leg_id"]].dep-high_leg.dep),
                                                          r["leg_id"]))["leg_id"],"matched_low_exposure")
    berth_pair = finding_berth_pair(chains)
    if berth_pair:
        gap,_,source,arrival = berth_pair
        trial_map.setdefault(source,"berth_reference")

    transfer_witnesses = []

    def trial(leg_id, label, network):
        local_zero = propagate(network)
        assert local_zero==zero
        changed = propagate(network,(leg_id,"dep"),15)
        table = Timetable(legs,services,Parameters(),to_timings(changed,legs))
        branch = Simulation(table,demand,profiles,Parameters(),legs[leg_id].dep,nominal).run()
        metrics,_,_,_,_ = aggregate_run(branch,label)
        assert metrics[0]["people"]==reference[0]["people"]
        assert metrics[3]["people"]==reference[3]["people"]
        m = metrics[0]
        leg = legs[leg_id]
        spread = count_spread(legs,zero,changed,leg_id)
        connections = branch.connection_rows()
        if label in {"tight_transfer","berth_reference","E3_conditional_berth_3min"}:
            missed = defaultdict(int)
            for row in connections:
                if row["reason"]!="caught":
                    key = (row["incoming_service"],row["outgoing_service"],row["reason"],
                           row["actual_transfer_ready_min"],row["executed_cutoff_min"])
                    missed[key] += row["people"]
            for (first,second,reason,ready,cutoff),n in missed.items():
                transfer_witnesses.append({"case":label,"injected_leg":leg.id,
                                           "transfer_stop":PORTS[services[second].origin],
                                           "original_incoming_arrival":clock(nominal.arr(first)),
                                           "original_outgoing_departure":clock(nominal.dep(second)),
                                           "actual_outgoing_departure":clock(table.dep(second)),
                                           "actual_transfer_ready":clock(ready) if ready is not None else "",
                                           "actual_cutoff":clock(cutoff),"reason":reason,"people":n,
                                           "incoming_service":first,"outgoing_service":second})
        return {"case":label,"leg_id":leg_id,"ship":profiles[leg.ship]["vessel_name"],"clock":clock(leg.dep),
                "from_terminal":PORTS[leg.origin],"to_terminal":PORTS[leg.destination],**spread,
                "change_wait_hours":metrics[6]["wait_people_hours"]-reference[6]["wait_people_hours"],
                "change_missed":missing_connections(connections)-baseline_connections,
                "change_completed_people":m["completed_people"]-reference[0]["completed_people"],
                "change_completion_pp":100*(m["completion_rate"]-reference[0]["completion_rate"]),
                "change_p90_minutes":m["p90_window_wait_minutes"]-reference[0]["p90_window_wait_minutes"]}

    trials = [trial(leg,kind,graph) for leg,kind in trial_map.items()]
    conditional = trial(high_leg.id,"retain_entire_scheduled_turn_condition",delay_graph(legs,chains,keep_turn=True))
    trials.append(conditional)
    if berth_pair:
        pair_graph = delay_graph(legs,chains,extra_edges=[((source,"dep"),(arrival,"arr"),3)])
        trials.append(trial(source,"E3_conditional_berth_3min",pair_graph))
    gaps=[]
    for r in read_csv(COMMON/"船舶链缺口.csv"):
        prior,next_ = r["previous_trip_id"],r["next_trip_id"]
        if prior in legs and next_ in legs and r["scheduled_sailing_max_minutes"]:
            gaps.append(((prior,"arr"),(next_,"dep"),int(r["scheduled_sailing_max_minutes"])))
    if gaps:
        gap_graph=delay_graph(legs,chains,extra_edges=gaps)
        candidates = [edge[0][0] for edge in gaps if 0<=legs[edge[0][0]].dep<T]
        if candidates:
            target=min(candidates,key=lambda id_:next(legs[e[1][0]].dep-legs[id_].arr-e[2]
                                                      for e in gaps if e[0][0]==id_))
            if target not in trial_map:
                trials.append(trial(target,"reposition_reference",graph))
            trials.append(trial(target,"7_repositions_conditional",gap_graph))
    write_csv("代表性微扰与机制对照",trials)
    write_csv("代表性失接时间线",transfer_witnesses,
              ["case","injected_leg","transfer_stop","original_incoming_arrival","original_outgoing_departure",
               "actual_outgoing_departure","actual_transfer_ready","actual_cutoff","reason","people",
               "incoming_service","outgoing_service"])
    return trials,[row.copy() for row in trials if row["case"]=="vessel_representative"],berth_pair


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    legs,chains,services,profiles=load_network()
    matrices=scenario_parameters()
    nominal=Timetable(legs,services,Parameters())
    fixed_demand=create_demand(nominal,profiles,Parameters())
    baseline=None
    base_context=None
    all_metrics=[]
    port_tables={}
    sensitivity=[]
    validation=[]
    guide_report={}
    guide_cases={}
    clock_groups={}
    vehicle_relaxation=None
    for label,params in matrices.items():
        table=nominal if params.walk_transfer==TRANSFER["walk"] and not params.unknown_vehicle_allowed else Timetable(legs,services,params)
        changes_demand=(params.demand_scale,params.shape,params.inbound_share,params.reserve_share,
                        params.readiness_shift,params.occupancy_shift,params.walk_transfer,
                        params.efficient_walk_anchors)!=(1,"baseline",0.5,0.5,0,0,10,False)
        demand=create_demand(table,profiles,params) if changes_demand else fixed_demand
        sim=Simulation(table,demand,profiles,params,nominal=table,detailed=label=="baseline").run()
        m, ports,snapshots,hourly,direction=aggregate_run(sim,label)
        conn=sim.connection_rows()
        misses=missing_connections(conn)
        new=m[0]
        summary={"scenario":label,"people_new":new["people"],"completion_rate":new["completion_rate"],
                 "vehicles_new":new["vehicles"],"vehicle_completion_rate":new["vehicle_completion_rate"],
                 "wait_people_hours":m[6]["wait_people_hours"],"wait_vehicle_hours":m[6]["wait_vehicle_hours"],
                 "new_p90_minutes":new["p90_window_wait_minutes"],"missed_connections":misses,
                 "first_attempt_people_new":new["attempted_first_people"],
                 "first_refused_people_new":new["first_capacity_refused_people"],
                 "first_attempt_vehicles_new":new["attempted_first_vehicles"],
                 "first_refused_vehicles_new":new["first_capacity_refused_vehicles"],
                 "departures_with_cross_mode_ties":len(sim.tie_legs)}
        sensitivity.append(summary)
        validation.append({"scenario":label,"official_schedule_matches":10,"conservation_events":sim.checks["conservation_events"],
                           "continuing_checks":sim.checks["continuing_checks"],"load_checks":sim.checks["load_checks"],
                           "departure_checks":sim.checks["departure_checks"],"capacity_violations":len(sim.violations),
                           "wait_person_min_reconciled":m[6]["wait_person_minutes"],
                           "wait_vehicle_min_reconciled":m[6]["wait_vehicle_minutes"]})
        port_tables[label]=ports
        all_metrics.extend(m)
        if label in {"baseline","tidal"}:
            levels,annotated,rho,checks=evaluate_guide(sim.window_departures)
            assert len(annotated)==177
            guide_report[label]={"rho":rho,"levels":levels,"comparison_groups":checks}
            guide_cases[label]={row["leg_id"]:row for row in annotated if row["ready_vehicle_pressure"]!=""}
            write_csv(f"拥挤档位校核_{label}",annotated)
            write_csv(f"拥挤档位分层诊断_{label}",checks)
        if label=="baseline":
            baseline=m
            base_context=(sim,conn,snapshots,hourly,direction)
        if label=="E2_relax_vehicle":
            vehicle_relaxation=sim
        if label in {"baseline","window_0300"}:
            completed=Counter({g.id:0 for g in demand if params.start<=g.entry<params.start+T})
            for party in sim.relevant():
                if party.state=="completed" and party.cohort.id in completed:
                    completed[party.cohort.id]+=party.count*party.cohort.size
            clock_groups[label]=dict(completed)
        print(label,round(new["completion_rate"]*100,3),round(m[6]["wait_people_hours"],1),misses,flush=True)
    sim,conn,snapshots,hourly,direction=base_context
    assert vehicle_relaxation.demand is sim.demand
    wait_details,wait_summary=waiting_comparison(sim,vehicle_relaxation)
    for row in baseline[1:3]:
        assert sum(cell["observed_person_minutes"] for cell in wait_details if cell["mode"]==row["mode"]) == row["wait_person_minutes"]
    write_csv("等待分解_同起讫日时段",wait_details)
    write_csv("等待分解_分群对照",wait_summary)
    write_csv("分群绩效",all_metrics)
    write_csv("敏感性",sensitivity)
    write_csv("验收记录",validation)
    write_csv("参考衔接与失接",conn,["cohort_id","mode","transfer_stop","incoming_service","outgoing_service",
                                      "reference_departure","slack_minutes","actual_transfer_ready_min",
                                      "executed_cutoff_min","people","cars","reason","final_state"])
    write_csv("码头场景汇总",[{"scenario":key,"rank":rank_ports(rows)[row["port"]],**row}
                             for key,rows in port_tables.items() for row in rows])
    write_csv("队列15分钟峰值",[
        {"port":port,"terminal":name,"minute":t,
         "walk_people":snapshots[port,"walk","people"][t],
         "car_party_people":snapshots[port,"car","people"][t],
         "vehicles":snapshots[port,"car","cars"][t]}
        for port,name in PORTS.items() for t in range(0,T,15)])
    write_csv("码头分小时等待",[
        {"port":port,"terminal":name,"hour":h,"walk_people_hours":hourly[port,"walk","people"][h]/60,
         "car_people_hours":hourly[port,"car","people"][h]/60,"vehicle_hours":hourly[port,"car","cars"][h]/60}
        for port,name in PORTS.items() for h in range(96)])
    write_csv("逐方向等待",[
        {"queue_port":port,"origin":o,"destination":d,"mode":mode,"person_hours":counter["people"]/60,
         "vehicle_hours":counter["cars"]/60}
        for (port,o,d,mode),counter in sorted(direction.items())])
    write_csv("水陆接驳时刻例",[{"port":"Anacortes","ferry_arrival":"08:35","bus_departure":"09:00",
                               "transfer_minutes_assumed":12,"slack_minutes":13,
                               "assumed_arrival_delay_minutes":15,"miss_under_assumption":True,
                               "passenger_miss_count":"unknown_no_observed_joint_demand"}])
    holdout_ids=clock_groups["baseline"].keys() & clock_groups["window_0300"].keys()
    clock_overlap={
        "same_people":sum(g.count*g.size for g in fixed_demand if g.id in holdout_ids),
        "same_vehicles":sum(g.count for g in fixed_demand if g.id in holdout_ids and g.mode=="car"),
        "completed_0000":sum(clock_groups["baseline"][i] for i in holdout_ids),
        "completed_0300":sum(clock_groups["window_0300"][i] for i in holdout_ids),
    }
    write_csv("时窗共同需求",[clock_overlap])
    write_csv("可乘服务资格",[
        {"service_id":s.id,"origin":s.origin,"destination":s.destination,"block_id":legs[s.first].ship,
         "first_leg_id":s.first,"last_leg_id":s.last,"departure":clock(legs[s.first].dep),
         "arrival":clock(legs[s.last].arr),"baseline_vehicle_status":s.car_status,"reservation_allowed":s.reservable}
        for s in sorted(services.values(),key=lambda s:(legs[s.first].dep,s.id)) if legs[s.last].arr>0 and legs[s.first].dep<T])
    trials,vessels,berth_pair=operate_experiments(legs,chains,services,profiles,nominal,fixed_demand,baseline,
                                                missing_connections(conn))
    candidates=share_q2(port_tables,vessels,sim.window_departures,fixed_demand,sim,nominal,chains)
    from scipy.stats import spearmanr

    same_guide = sorted(guide_cases["baseline"].keys() & guide_cases["tidal"].keys())
    order = {"UF":0,"SF":1,"OF":2,"LF":3}
    guide_report["common_positive_capacity"] = {
        "sample_n":len(same_guide),
        **{label:float(spearmanr(
           [order[guide_cases[label][key]["tier"]] for key in same_guide],
           [guide_cases[label][key]["ready_vehicle_pressure"] for key in same_guide]).statistic)
           for label in ("baseline","tidal")},
    }
    all_notes={
        "python":platform.python_version(),"reference_start":START.isoformat(),"baseline":baseline,
        "initial_state":sim.snapshot,"port_stats":port_tables["baseline"],"guide":guide_report,
        "connections":{name:sum(r["people"] for r in conn if r["reason"]==name)
                       for name in sorted({r["reason"] for r in conn})},
        "scenario_parameters":{label:asdict(p) for label,p in matrices.items()},
        "berth_pair":berth_pair,"trials":trials,"q2_candidates":candidates,"baseline_validation":validation[0],
        "clock_overlap":clock_overlap,
        "wait_comparison":wait_summary,
        "s_tier_weights":TIER_WEIGHTS,
        "vehicle_eligibility_evidence":"WSF mainland services and Tillikum designated interisland; explicit matched date footnotes; conditional expansion for other island services",
        "permission_limits": "Vehicle water-to-water transfers excluded pending positive procedural evidence. Skagit 410 passenger counts not identifiable.",
        "model_evidence":"Simulated timetable outcomes; historical August origin-destination day-direction inputs are unobserved.",
    }
    (OUTPUT/"运行摘要.json").write_text(json.dumps(all_notes,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Q1 model results written to", OUTPUT,flush=True)


if __name__ == "__main__":
    main()
