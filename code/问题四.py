"""Finite charter task chains with the Q1–Q3 passenger replay and budget checks."""

import argparse
import json
import math
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product

import 问题三 as q3

q2, q1 = q3.q2, q3.q1
END, FIRST_CALL, BUDGET = q3.END, 1440, 1_200_000
OUT = q1.ROOT / "outputs" / "问题四计算结果"
PREP = q1.ROOT / "outputs" / "问题四准备"
PORTS = tuple(q1.PORTS)
ACCESS = {"1": 30, "10": 5, "13": 20, "15": 10, "18": 10}
DRIVE = {"1": 25, "13": 15}
DOCK = {"1": "Cap Sante Marina", "10": "Friday Harbor Marina", "13": "Odlin County Park",
        "15": "SJC Public Works Dock", "18": "Shaw General Store Dock"}
COMBOS = tuple(c for n in range(4) for c in combinations(("F", "P1", "P2"), n))
TYPES = {
    "F": (
        ("1", "10", "1"), ("1", "13", "1"), ("1", "15", "1"), ("1", "18", "1"),
        ("1", "10", "13", "1"), ("1", "13", "10", "1"), ("1", "10", "15", "1"),
        ("1", "15", "10", "1"), ("1", "13", "15", "1"),
    ),
    "P1": (
        ("10", "1", "10"), ("10", "15", "10"), ("10", "13", "10"),
        ("10", "15", "18", "13", "10"), ("10", "13", "18", "15", "10"),
        ("10", "1", "15", "10"), ("10", "13", "1", "10"),
    ),
    "P2": (
        ("1", "10", "1"), ("1", "13", "1"), ("1", "15", "1"),
        ("1", "10", "15", "1"), ("1", "15", "10", "1"), ("1", "10", "13", "1"),
        ("1", "10", "18", "15", "1"),
    ),
}


@dataclass(frozen=True)
class Vessel:
    code: str
    base: str
    passengers: int
    cars: int
    lead: int
    hours: int
    fixed: int
    hourly: int
    unload: int
    load: int
    crew_people: int
    independent: bool = False


FLEET = {
    x.code: x for x in (
        Vessel("F", "1", 748, 64, 360, 48, 60_000, 6500, 10, 25, 12),
        Vessel("P1", "10", 49, 0, 120, 36, 10_000, 1500, 5, 10, 3, True),
        Vessel("P2", "1", 250, 0, 240, 36, 20_000, 2800, 5, 10, 6),
    )
}


@dataclass(frozen=True, order=True)
class Use:
    port: str
    berth: str
    start: int
    end: int
    kind: str


@dataclass(frozen=True, order=True)
class Sailing:
    origin: str
    destination: str
    depart: int
    arrive: int
    slip_out: str
    slip_in: str
    cars_allowed: bool
    capacity: int
    empty: bool = False


@dataclass(frozen=True)
class Tour:
    sailings: tuple
    uses: tuple
    score: float

    @property
    def begin(self):
        return min(u.start for u in self.uses)

    @property
    def finish(self):
        return max(u.end for u in self.uses if u.kind != "shuttle")


@dataclass(frozen=True)
class Chain:
    vessel: Vessel
    call: int
    release: int
    hours: float
    tours: tuple
    uses: tuple
    crew: tuple
    score: float

    @property
    def sailings(self):
        return tuple(s for tour in self.tours for s in tour.sailings)

    @property
    def land_cost(self):
        shuttle = [u for u in self.uses if u.kind == "shuttle"]
        return 1000 * len({u.port for u in shuttle}) + 10 * sum(u.end-u.start for u in shuttle)

    def price(self, multiplier=1.0):
        return multiplier * (self.vessel.fixed + self.vessel.hourly * self.hours)


def paths_from_archive(net, name):
    rows = [r for r in q1.read_csv(q3.OUT / "各策略船舶时空.csv") if r["scenario"] == name]
    visits = [r for r in q1.read_csv(q3.OUT / "船链与泊位日历.csv") if r["scenario"] == name]
    assert rows and visits, name
    paths = []
    for base in net.baseline_paths:
        ship = base[0].ship
        recorded = tuple(q3.Task(r["leg_id"], ship, r["origin"], r["destination"],
                                 int(r["depart"]), int(r["arrive"]), r["empty"] == "1", r["original_leg"])
                         for r in rows if r["ship"] == ship)
        tasks = tuple(f for f in base if f.arr < 0) + recorded + tuple(f for f in base if f.dep >= END+360)
        assert len({f.id for f in tasks}) == len(tasks)
        paths.append(tasks)
    berths = [(q2.Visit(r["port"], r["ship"], int(r["start_min"]), int(r["end_min"]),
                        r["inbound"], r["outbound"], r["kind"]), r["berth"]) for r in visits]
    return q3.Plan(tuple(paths), berths, (name,))


def rehydrate(net):
    plans = {"B": paths_from_archive(net, "B"), "S0": net.baseline,
             "S0+": paths_from_archive(net, "S0+")}
    baseline = {name: net.replay(plan, baseline=name == "S0") for name, plan in plans.items()}
    for name, count, minutes, miss in (
        ("B", 248, 5023662, 310), ("S0", 240, 5711705, 234), ("S0+", 241, 5524205, 229)
    ):
        result = baseline[name]
        got = result["summary"]
        assert (got["sailed"], round(got["person_hours"]*60), got["missed"]) == (count, minutes, miss), (name, got)
        assert (got["new_people"], got["completed"], got["new_cars"], got["completed_cars"]) == (
            33821, 33288, 12999, 12785)
    archived = q1.read_csv(q3.OUT / "推荐逐班执行表.csv")
    expected = {r["leg_id"]: r for r in archived if r["total_people"]}
    loads = baseline["B"]["sim"].window_departures
    assert len(expected) == len(loads)
    for row in loads:
        for field in ("total_people", "total_vehicles", "continuing_people", "continuing_vehicles"):
            assert row[field] == int(expected[row["leg_id"]][field]), (row["leg_id"], field)
    return plans, baseline


def enough_space(uses):
    end_by_key = {}
    for use in sorted(uses):
        key = use.port, use.berth
        if use.start < end_by_key.get(key, 0):
            return False
        end_by_key[key] = use.end
    return True


class Yard:
    def __init__(self, net, plan, unavailable=(), clear=3, latest_finish=END):
        self.net, self.clear, self.latest_finish = net, clear, latest_finish
        self.unavailable = set(unavailable)
        self.free = defaultdict(list)
        for row in q3.unused_berths(net, plan):
            self.free[row["port"], row["berth"]].append((row["start_min"], row["end_min"]))
        for port in PORTS:
            self.free[port, "float"] = [(d+360,d+1320) for d in range(0, END, 1440)]
        self.free["10", "float_hold"] = [(0, END)]

    def windows(self, vessel, port, parking=False):
        slips = (("float_hold",) if parking else ("float",)) if vessel.independent else (
            self.net.tie_up[port] if parking else self.net.slips[port])
        for berth in slips:
            if any(k in self.unavailable for k in ((vessel.code, port, berth), (vessel.code, port, "*"))):
                continue
            for first, last in self.free[port, berth]:
                yield berth, first, min(last, self.latest_finish)

    def duration(self, vessel, origin, destination, weather=1.0):
        time = self.net.sailings[origin, destination]
        return math.ceil((time + (10 if vessel.independent else 0)) * weather)

    def dock(self, vessel, route, requested, grid, flex=65, special=False, weather=1.0, empty_indices=()):
        """Place full dock occupancies, with time spent waiting ashore occupying the same slip."""
        sailings, uses, road = [], [], []
        current = None
        for i, (origin, destination) in enumerate(zip(route, route[1:])):
            empty = i in empty_indices
            travel = self.duration(vessel, origin, destination, weather)
            start = requested if current is None else current[0] + vessel.unload + vessel.load
            start = (start+grid-1)//grid*grid
            choices = []
            for slip_out, time_a, time_b in self.windows(vessel, origin):
                if current is not None and (slip_out, time_a, time_b) != current[1:]:
                    continue
                earliest = max(start, time_a + vessel.load + (5 if current is None else 0))
                for slip_in, time_c, time_d in self.windows(vessel, destination):
                    unload = vessel.unload + (5 if i == len(route)-2 else 0)
                    first = max(earliest, time_c+self.clear-travel)
                    first = (first+grid-1)//grid*grid
                    last = min(start+flex,time_b-self.clear,time_d-unload-travel)
                    for dep in range(first,last+1,grid):
                        arr = dep + travel
                        begin = dep-vessel.load-5 if current is None else current[0]-self.clear
                        if begin < time_a:
                            continue
                        trip_roads = []
                        if vessel.independent and not empty:
                            if origin in DRIVE:
                                land = DRIVE[origin]
                                trip_roads.append(Use(origin,"bus",dep-vessel.load-ACCESS[origin],
                                                     dep-vessel.load+land,"shuttle"))
                            if destination in DRIVE:
                                land = DRIVE[destination]
                                trip_roads.append(Use(destination,"bus",arr+vessel.unload-land,
                                                     arr+vessel.unload+land+5,"shuttle"))
                            if any(u.end>self.latest_finish for u in trip_roads):
                                break
                            if not enough_space(tuple(road)+tuple(trip_roads)):
                                continue
                        choices.append((dep, slip_out, slip_in, time_c, time_d, begin, tuple(trip_roads)))
                        break
            if not choices:
                return None
            dep, slip_out, slip_in, time_c, time_d, begin, trip_roads = min(choices)
            arr = dep + travel
            car = vessel.cars > 0 and ((origin,destination) in self.net.direct_car or
                                       special and (origin,destination)==("10","13"))
            capacity = min(vessel.passengers, 20) if trip_roads else vessel.passengers
            sailings.append(Sailing(origin,destination,dep,arr,slip_out,slip_in,car,capacity,empty))
            uses.append(Use(origin,slip_out,begin,dep+self.clear,"service"))
            current = arr, slip_in, time_c, time_d
            road.extend(trip_roads)
        last = sailings[-1]
        uses.append(Use(last.destination,last.slip_in,last.arrive-self.clear,last.arrive+vessel.unload+5,"service"))
        # Keep passenger land timings within the study and the charter commitments.
        if any(s.depart-ACCESS[s.origin]-vessel.load<FIRST_CALL
               for s in sailings if vessel.independent and not s.empty):
            return None
        if not enough_space(uses + road):
            return None
        return Tour(tuple(sailings), tuple(sorted(uses + road)), 0)

    def make_chain(self, vessel, tours, minimum=8, teams=3, billing_step=.25, signed_call=None):
        first, last = tours[0], tours[-1]
        call = ((first.begin-vessel.lead)//30)*30 if signed_call is None else signed_call
        if call<FIRST_CALL or last.finish>self.latest_finish:
            return None
        release = max(u.end for u in last.uses)
        hours = max(minimum, math.ceil((release-call)/(60*billing_step))*billing_step)
        if hours > vessel.hours:
            return None
        crew, rests = [], [0]*teams
        if first.begin<call+vessel.lead:
            return None
        for tour in tours:
            if tour.finish-tour.begin>480 or tour.sailings[0].origin!=vessel.base or tour.sailings[-1].destination!=vessel.base:
                return None
            if crew and tour.begin < crew[-1][2]+20:
                return None
            team = min(range(teams),key=lambda i: (rests[i],i),default=None)
            if team is None or rests[team] > tour.begin:
                return None
            crew.append((team+1,tour.begin,tour.finish))
            rests[team]=tour.finish+720
        uses = [u for tour in tours for u in tour.uses]
        holds = [(call,first.begin), *((a.finish,b.begin) for a,b in zip(tours,tours[1:]))]
        for start,end in holds:
            if start>=end:
                continue
            options = [slip for slip,a,b in self.windows(vessel,vessel.base,parking=True) if a<=start and end<=b]
            if not options:
                return None
            uses.append(Use(vessel.base,min(options),start,end,"mooring"))
        if not enough_space(uses):
            return None
        return Chain(vessel,call,release,hours,tuple(tours),tuple(sorted(uses)),tuple(crew),
                     sum(t.score for t in tours))


class Pressure:
    def __init__(self, result):
        self.queue = Counter()
        for r in q3.residual_rows(result):
            key = r["current_port"],r["destination"],r["mode"],r["minute"]//15
            self.queue[key] += r["waiting_people"] if r["mode"]=="walk" else r["waiting_vehicles"]
        table = result["table"]
        self.times = {}
        for a,b in product(PORTS,repeat=2):
            if a==b:
                continue
            for mode in q1.MODES:
                self.times[a,b,mode] = sorted({table.dep(path[0]) for path in table.options(a,b,mode)})

    def score(self, tour):
        raw = 0.0
        for s in tour.sailings:
            if s.empty:
                continue
            for mode,cap,weight in (("car",64,2.0),("walk",s.capacity,1.0)):
                if mode=="car" and not s.cars_allowed:
                    continue
                base = (s.origin,s.destination,mode)
                t = s.depart//15
                count = max(self.queue[(*base,i)] for i in (t-1,t))
                times = self.times[base]
                next_i = bisect_right(times,s.depart)
                gap = min(300,times[next_i]-s.depart) if next_i<len(times) else 180
                raw += weight * min(cap,count) * max(15,gap) / 60
        return replace(tour,score=raw)


def make_library(yard, pressure, vessel, *, fine=False, minimum=8, teams=3, special=False,
                 weather=1.0, billing_step=.25):
    tours = {}
    grid = 5
    step = 15 if fine else 30
    first = FIRST_CALL + vessel.lead + vessel.load + 5
    routes = TYPES[vessel.code]
    for route in routes:
        for at in range((first+step-1)//step*step, min(END-90,yard.latest_finish), step):
            if max(0, at-FIRST_CALL)>72*60:
                continue
            tour = yard.dock(vessel,route,at,grid,weather=weather,special=special)
            if tour and tour.finish-tour.begin<=480:
                tours[tour.sailings] = pressure.score(tour)
            if vessel.code=="F" and special and route==("1","10","13","1"):
                tour = yard.dock(vessel,route,at,grid,weather=weather,special=True,empty_indices=(0,2))
                if tour and tour.finish-tour.begin<=480:
                    tours[tour.sailings] = pressure.score(tour)
    def make(seq):
        return yard.make_chain(vessel,seq,minimum,teams,billing_step)
    raw = [c for tour in tours.values() if (c:=make((tour,))) is not None]
    seeds = sorted(raw,key=lambda c:(-c.score,c.call,c.hours))
    # Retain diversity by physical route and 4-hour deployment window before pairing shifts.
    bins = Counter()
    pool = []
    for c in seeds:
        key = c.call//240,tuple((s.origin,s.destination) for s in c.sailings)
        if bins[key] < (4 if fine else 2):
            pool.append(c)
            bins[key] += 1
    for first in pool:
        viable = [c for c in pool if first.release+20<=c.tours[0].begin and c.release-first.call<=vessel.hours*60]
        distinct = {}
        for second in viable:
            key = second.tours[0].begin//240
            if key not in distinct and (candidate:=make(first.tours+second.tours)) is not None:
                distinct[key] = candidate
        raw.extend(distinct.values())
    frontier = [c for c in raw if len(c.tours)==2]
    for _ in range(4):
        expanded = []
        for first in sorted(frontier,key=lambda c:-c.score)[:90 if fine else 45]:
            followers = [c for c in pool if first.release+20<=c.tours[0].begin and
                         c.release-first.call<=vessel.hours*60]
            for last in followers[:20 if fine else 10]:
                longer = make(first.tours+last.tours)
                if longer is not None:
                    expanded.append(longer)
        if not expanded:
            break
        raw.extend(expanded)
        frontier = expanded
    unique = {(c.call,c.sailings):c for c in raw}
    if fine:
        for c in sorted(unique.values(),key=lambda c:-c.score)[:16]:
            for shift in (-4,-2,2,4):
                revised = []
                for tour in c.tours:
                    first = tour.sailings[0]
                    route = (first.origin,*(s.destination for s in tour.sailings))
                    option = yard.dock(vessel,route,first.depart+shift,1,special=special,weather=weather,
                                       empty_indices=tuple(i for i,s in enumerate(tour.sailings) if s.empty))
                    if option is None:
                        break
                    revised.append(pressure.score(option))
                if len(revised)==len(c.tours) and (near:=make(revised)) is not None:
                    unique[near.call,near.sailings]=near
    return list(unique.values())


def label(chains):
    return "+".join(c.vessel.code for c in chains) or "0"


def pairs_key(c):
    return c.vessel.code,c.call,c.sailings,c.hours


def compose(yard, chains):
    """Assign shared mooring slots after combination choice; service slots stay fixed."""
    fixed = [u for c in chains for u in c.uses if u.kind!="mooring"]
    if not enough_space(fixed):
        return None
    tasks = [(i,u) for i,c in enumerate(chains) for u in c.uses if u.kind=="mooring"]
    assigned = [[] for _ in chains]
    def fit(j):
        if j==len(tasks):
            return True
        i,u = tasks[j]
        for slip,a,b in yard.windows(chains[i].vessel,u.port,parking=True):
            if not a<=u.start<u.end<=b:
                continue
            alt = replace(u,berth=slip)
            if not enough_space([*fixed,*(v for seq in assigned for v in seq),alt]):
                continue
            assigned[i].append(alt)
            if fit(j+1):
                return True
            assigned[i].pop()
        return False
    if not fit(0):
        return None
    return tuple(replace(c,uses=tuple(sorted([*(u for u in c.uses if u.kind!="mooring"),*assigned[i]])))
                 for i,c in enumerate(chains))


def money(chains, factors=None, extra=0):
    factors = factors or {}
    return sum(c.price(factors.get(c.vessel.code,1)) + c.land_cost for c in chains)+extra


def shortlist(library, limit):
    # Include contracts at all duration breakpoints and preserve the low-cost surface.
    selected = {}
    for limit_h in (8,12,24,36,48):
        possible = [c for c in library if c.hours<=limit_h]
        if not possible:
            continue
        for c in sorted(possible,key=lambda c:(-c.score,c.hours,c.call))[:limit]:
            selected[pairs_key(c)] = c
        for c in sorted(possible,key=lambda c:(-c.score/(c.price()+c.land_cost),c.hours,c.call))[:limit]:
            selected[pairs_key(c)] = c
        for c in sorted(possible,key=lambda c:(c.hours,-c.score,c.call))[:2]:
            selected[pairs_key(c)] = c
    return list(selected.values())


def nominate(yard, libraries, *, wide=False, factors=None, cap=BUDGET, count=8):
    short = {name:shortlist(pool,4 if wide else 3) for name,pool in libraries.items()}
    nominations, diagnostics = {}, []
    for combo in COMBOS:
        if not combo or any(name not in short for name in combo):
            continue
        stats = Counter()
        feasible = []
        for chains in product(*(short[name] for name in combo)):
            stats["tested"]+=1
            c = money(chains,factors)
            if c>cap:
                stats["budget"]+=1
                continue
            group = compose(yard,chains)
            if group is None:
                stats["resources"]+=1
                continue
            feasible.append((sum(t.score for t in group),c,group))
        diagnostics.append(dict(combo="+".join(combo),tested=stats["tested"],over_budget=stats["budget"],
                                resource_conflicts=stats["resources"],feasible=len(feasible)))
        chosen = {}
        keys = (
            lambda z:(-z[0],z[1]), lambda z:(-z[0]/z[1],z[1]),
            lambda z:(z[1],-z[0]), lambda z:(-(z[0]*40-z[1]),z[1]),
        )
        for key, n in zip(keys,(count,count,3,count)):
            for _,_,p in sorted(feasible,key=key)[:n]:
                chosen[tuple(pairs_key(c) for c in p)] = p
        nominations[combo] = list(chosen.values())
    return nominations, diagnostics


class CharterReplay(q3.Replay):
    def __init__(self,*args, priority=(), **kwargs):
        super().__init__(*args,**kwargs)
        self.priority = set(priority)

    def depart(self, leg, time):
        # Reuse the engine's berth, FIFO, cutoff and capacity accounting. Within
        # an eligible lane, temporarily advance the priority entry for sorting.
        if self.priority and leg.id.startswith("q4:"):
            # Group priority is enforced through the boarding sort hook below.
            self.priority_departure = leg.id
        super().depart(leg,time)
        self.priority_departure = None

    def loading_key(self, item, tie):
        p,category = item
        priority = bool(getattr(self,"priority_departure",None) and p.cohort.id in self.priority and
                        (p.cohort.mode=="walk" or self.event_time-p.ready>=30))
        return not priority, *super().loading_key(item,tie)


def charter_services(chains):
    legs, services, profiles, fresh, lands, physical = {}, {}, {}, {}, {}, {}
    for chain in chains:
        vessel = chain.vessel
        for i, sailing in enumerate(chain.sailings):
            if sailing.empty:
                continue
            leg_id = f"q4:{vessel.code}:{sailing.depart}:{sailing.origin}:{sailing.destination}"
            block = f"P1:{i}" if vessel.independent else vessel.code
            a = ACCESS[sailing.origin]+vessel.load if vessel.independent else 0
            b = ACCESS[sailing.destination]+vessel.unload if vessel.independent else 0
            dep,arr = sailing.depart-a, sailing.arrive+b
            legs[leg_id] = q1.Leg(leg_id,block,sailing.origin,sailing.destination,dep,arr)
            services[leg_id] = q1.Service(leg_id,sailing.origin,sailing.destination,(leg_id,),
                                          "allowed" if sailing.cars_allowed else "prohibited",False)
            profiles[block] = dict(vessel_name=vessel.code, vesselwatch_max_passengers=sailing.capacity,
                                   vesselwatch_max_vehicles=vessel.cars)
            # Cargo ferries can advertise the chain once called, with at least
            # 60 minutes of notice between call and passenger boarding.
            fresh[leg_id] = chain.call
            lands[leg_id] = (a,b)
            physical[leg_id] = sailing
            assert chain.call+60<=dep and sailing.arrive+b<=END
    return legs, services, profiles, fresh, lands, physical


def extend_table(table, legs, services, available, params):
    selected = {s:table.services[s] for s in table.offered}
    selected.update((i,services[i]) for i in available)
    times = {**table.timings, **{i:(leg.dep,leg.arr) for i,leg in legs.items()}}
    combined = q1.Timetable({**table.legs, **{i:legs[i] for i in available}},selected,params,times)
    combined.offered = set(selected)
    combined.services = {**table.services, **services}
    return combined


def replay(net, plan, chains=(), *, scenario=None, demand=None, added=None, priority=(), baseline=False):
    scenario = scenario or net.scenario
    demand = net.demand if demand is None else demand
    added = net.added if added is None else added
    params = replace(q1.Parameters(),patience=scenario.patience)
    if baseline:
        final = q2.executable_table(net.normal,net.reference,params)
        early = q2.executable_table(net.normal,net.early,params)
        notices = [(1440,early),(scenario.sealed[2]-scenario.notice_lead,final)]
    else:
        final,notices = net.tables(plan,params)
    legs,services,profiles,fresh,lands,physical = charter_services(chains)
    timetable = extend_table(final,legs,services,legs,params)
    instants = sorted({t for t,_ in notices} | set(fresh.values()))
    public = []
    for t in instants:
        current = next(table for instant,table in reversed(notices) if instant<=t)
        new = [i for i in fresh if fresh[i]<=t]
        public.append((t,extend_table(current,legs,services,new,params)))
    opportunities = instants if not baseline else list(set(fresh.values()))
    sim = CharterReplay(timetable,demand,{**net.profiles,**profiles},params,net.normal,scenario,public,added,
                        opportunity_notices=opportunities,priority=priority).run()
    result = q3.measure(net,plan,sim,timetable)
    # Commodity counts include initial visitors but exclude warm-up completers.
    transfer = sum(value for (mode,state),changes in sim.state_deltas.items() if state=="transfer"
                   for t,n in changes.items() if t<END
                   for value in (n*(END-max(0,t)),))
    land = sum(row["new_people"]*sum(lands.get(row["leg_id"],(0,0))) for row in sim.window_departures)
    total = round(result["summary"]["journey_hours"]*60)
    waiting = round(result["summary"]["person_hours"]*60)
    other = total-waiting-transfer-land
    assert min(transfer,land,other)>=0
    loads = []
    for row in sim.window_departures:
        i=row["leg_id"]
        if i not in physical:
            continue
        assert row["total_vehicles"]==0 if row["ship"]!="F" else True
        assert row["total_people"]<=physical[i].capacity
        assert row["actual_min"]>=fresh[i]+60
        loads.append({**row,**asdict(physical[i]), "announcement_min":fresh[i],
                      "access_minutes":lands[i][0],"egress_minutes":lands[i][1]})
    result.update(chains=chains,transfer_hours=(transfer+land)/60,land_hours=land/60,
                  other_hours=other/60,candidate_loads=loads)
    return result


def economics(result, reference, expense):
    savings = reference["summary"]["person_hours"]-result["summary"]["person_hours"]
    land = reference["transfer_hours"]-result["transfer_hours"]
    other = reference["other_hours"]-result["other_hours"]
    return dict(wait_saved=savings,access_saved=land,other_saved=other,g1=savings+land+other,
                g2=2*(savings+land)+other, nb1=20*(savings+land+other)-expense,
                nb2=20*(2*(savings+land)+other)-expense)


def contract_gate(result, reference, expense, cap=BUDGET, missed=None):
    result_rows = result["coverage"]
    ref = {(r["day"],r["origin"],r["destination"],r["mode"],r["half"]):r for r in reference["coverage"]}
    lost = sum(not r["opportunities"] and ref[(r["day"],r["origin"],r["destination"],r["mode"],r["half"])]
               ["opportunities"]>0 for r in result_rows)
    reasons = []
    if expense>cap:
        reasons.append("budget")
    if lost or result["summary"]["daily_floor_deficits"]>reference["summary"]["daily_floor_deficits"]:
        reasons.append("coverage")
    for mode in q1.MODES:
        a,b = result["groups"]["new",mode],reference["groups"]["new",mode]
        p,q = result["groups"]["all",mode],reference["groups"]["all",mode]
        if a["completed_people"]<b["completed_people"] or a["completed_vehicles"]<b["completed_vehicles"]:
            reasons.append(mode+"_completed")
        if p["wait_person_minutes"]>q["wait_person_minutes"] or p["wait_vehicle_minutes"]>q["wait_vehicle_minutes"]:
            reasons.append(mode+"_wait")
    if missed is not None and result["summary"]["missed"]>missed:
        reasons.append("connections")
    return reasons,lost


def summary(result, reference, expense, identifier, baseline, *, cap=BUDGET, missed=None):
    flags,lost = contract_gate(result,reference,expense,cap,missed)
    groups = result["groups"]
    ref = reference["groups"]
    s = result["summary"]
    return dict(
        id=identifier,baseline=baseline,combo=label(result["chains"]),cost=expense,budget_left=cap-expense,
        acceptable=not flags,flags=";".join(flags),lost_service_cells=lost,
        booked_hours=sum(c.hours for c in result["chains"]),extra_sailings=len(result["candidate_loads"]),
        charter_people=sum(r["new_people"] for r in result["candidate_loads"]),
        charter_cars=sum(r["new_vehicles"] for r in result["candidate_loads"]),
        **{f: s[f] for f in ("person_hours","vehicle_hours","journey_hours","p90","completed","completed_cars",
                            "waiting","in_transit","abandoned","unknown","missed","halfday_void","checks")},
        walk_wait_saved=ref["all","walk"]["wait_people_hours"]-groups["all","walk"]["wait_people_hours"],
        car_wait_saved=ref["all","car"]["wait_people_hours"]-groups["all","car"]["wait_people_hours"],
        car_hours_saved=reference["summary"]["vehicle_hours"]-s["vehicle_hours"],
        walk_p90=groups["new","walk"]["p90_window_wait_minutes"],
        car_p90=groups["new","car"]["p90_window_wait_minutes"],
        walk_completed=groups["new","walk"]["completed_people"],
        car_people_completed=groups["new","car"]["completed_people"],
        **economics(result,reference,expense),
    )


def best(candidates, weight=2, cap=BUDGET):
    field = f"nb{weight}"
    accepted = [(r,c) for r,c in candidates if r["acceptable"] and r["cost"]<=cap]
    return max(accepted,key=lambda x:(x[0][field],-x[0]["cost"],x[0]["id"]),default=None)


def scan(net, plan, base, nominations, name, seen=None, cost_add=0, max_miss=None):
    records = []
    seen = {} if seen is None else seen
    for combo, groups in nominations.items():
        for chains in groups:
            key = tuple(pairs_key(c) for c in chains)
            if key in seen:
                records.append(seen[key])
                continue
            ident = f"{name}-{len(seen)+1:03d}"
            res = replay(net,plan,chains,baseline=name=="S0")
            row = summary(res,base,money(chains,extra=cost_add),ident,name,missed=max_miss)
            seen[key] = row,chains
            records.append(seen[key])
        print(name,"+".join(combo) or "0",len(groups),len(seen),flush=True)
    return records


def write(name, rows, fields=None, preparation=False):
    q3.write(PREP if preparation else OUT,name,rows,fields)


def verify_chains(yard,chains):
    all_uses = [u for c in chains for u in c.uses]
    assert enough_space(all_uses)
    for c in chains:
        assert FIRST_CALL<=c.call<c.release<=END and c.release-c.call<=c.hours*60<=c.vessel.hours*60
        assert c.tours[0].begin>=c.call+c.vessel.lead
        assert c.sailings[0].origin==c.sailings[-1].destination==c.vessel.base
        for a,b in zip(c.sailings,c.sailings[1:]):
            assert a.destination==b.origin and a.arrive<=b.depart
        for n,(team,lo,hi) in enumerate(c.crew):
            assert hi-lo<=480
            assert n==0 or lo>=c.crew[n-1][2]+20
            assert all(t!=team or lo>=end+720 for t,begin,end in c.crew[:n])
        for u in c.uses:
            assert c.call<=u.start<u.end<=c.release
            if u.kind!="shuttle":
                assert any(u.berth==b and t<=u.start and u.end<=e
                           for b,t,e in yard.windows(c.vessel,u.port,u.kind=="mooring"))
        for s in c.sailings:
            assert any(u.port==s.origin and u.berth==s.slip_out and u.start<=s.depart-c.vessel.load
                       and u.end>=s.depart+yard.clear for u in c.uses)
            assert any(u.port==s.destination and u.berth==s.slip_in and u.start<=s.arrive-yard.clear
                       and u.end>=s.arrive+c.vessel.unload for u in c.uses)


def frontiers(records):
    rows = []
    for weight in (1,2):
        g = f"g{weight}"
        last = None
        for r,c in sorted(records,key=lambda x:(x[0]["cost"],-x[0][g],x[0]["id"])):
            if not r["acceptable"] or last is not None and r[g]<=last[g]+1e-9:
                continue
            rows.append(dict(weight=weight,**r,
                             marginal_dollars_per_hour=(r["cost"]-last["cost"])/(r[g]-last[g]) if last else "",
                             hours_saved_per_10000=r["wait_saved"]*10000/r["cost"] if r["cost"] else ""))
            last = r
    return rows


def value_envelope(records):
    accepted = [r for r,c in records if r["acceptable"]]
    slopes = {r["id"]:20*(r["wait_saved"]+r["access_saved"]) for r in accepted}
    levels = {r["id"]:20*r["other_saved"]-r["cost"] for r in accepted}
    cuts = {1.0,2.0}
    for a,b in combinations(accepted,2):
        dx = slopes[a["id"]]-slopes[b["id"]]
        if abs(dx)>1e-9:
            cut = (levels[b["id"]]-levels[a["id"]])/dx
            if 1<cut<2:
                cuts.add(cut)
    intervals = []
    for point,right in zip(sorted(cuts),sorted(cuts)[1:]):
        mid = (point+right)/2
        choice = max(accepted,key=lambda r:(levels[r["id"]]+mid*slopes[r["id"]],-r["cost"]))
        if intervals and intervals[-1]["id"]==choice["id"]:
            intervals[-1]["to_weight"] = right
        else:
            intervals.append(dict(from_weight=point,to_weight=right,id=choice["id"],combo=choice["combo"],
                                  cost=choice["cost"], nb1=choice["nb1"],nb2=choice["nb2"]))
    return intervals


def thresholds(records, winners):
    rows = []
    for w,(r,_) in winners.items():
        rivals = [q[f"nb{w}"] for q,c in records if q["acceptable"] and q["id"]!=r["id"]]
        alt = max(rivals,default=0.0)
        land = r["cost"]-sum(c.price() for c in winners[w][1])
        value = r[f"g{w}"]*20
        rows.append(dict(weight=w,id=r["id"],combo=r["combo"],total_cost=r["cost"],additional_cost=land,
                         best_alternative_nb=alt, breakeven_allin=value, switching_allin=value-alt,
                         budget_ship=BUDGET-land, maximum_ship_quote=min(BUDGET,value,value-alt)-land))
    return rows


def charter_manifest(result, ident):
    sailings, use, contracts, crew = [], [], [], []
    for c in result["chains"]:
        v=c.vessel
        contracts.append(dict(id=ident,vessel=v.code,base=v.base,call_min=c.call,ready_min=c.call+v.lead,
                              release_min=c.release,billed_hours=c.hours,shipment_cost=c.price(),
                              shuttle_cost=c.land_cost,sail_hours=sum(s.arrive-s.depart for s in c.sailings)/60,
                              deadhead_hours=sum(s.arrive-s.depart for s in c.sailings if s.empty)/60))
        for u in c.uses:
            use.append(dict(id=ident,vessel=v.code,**asdict(u),landing=DOCK[u.port] if "float" in u.berth else "WSF"))
        for team,lo,hi in c.crew:
            crew.append(dict(id=ident,vessel=v.code,team=team,people=v.crew_people,start=lo,end=hi))
        loaded = {(r["origin"],r["destination"],r["depart"]):r for r in result["candidate_loads"]
                  if r["ship"]==v.code}
        for s in c.sailings:
            r=loaded.get((s.origin,s.destination,s.depart),{})
            sailings.append(dict(id=ident,vessel=v.code,**asdict(s),passengers=r.get("new_people",0),
                                 vehicles=r.get("new_vehicles",0),leg_id=r.get("leg_id",""),
                                 earliest_passenger_departure=r.get("actual_min",""),
                                 access_minutes=r.get("access_minutes",0),egress_minutes=r.get("egress_minutes",0)))
    return sailings,use,contracts,crew


def dock_check():
    net = q3.Network(q2.Scenario("TYBC","TYBC"))
    return net,*rehydrate(net)


def main_search(net,plans,quick):
    plan=plans["B"]
    base=replay(net,plan)
    zero=summary(base,base,0,"B-000","B")
    seen={(): (zero,())}
    diagnostics=[]
    yard=Yard(net,plan)
    pressure=Pressure(base)
    for wide in ((False,) if quick else (False,True)):
        libraries={k:make_library(yard,pressure,v,fine=wide) for k,v in FLEET.items()}
        print("库规模",wide,{k:len(v) for k,v in libraries.items()},flush=True)
        selected,stat=nominate(yard,libraries,wide=wide,count=5 if quick else 9)
        for row in stat:
            diagnostics.append(dict(fine=wide,**row))
        scan(net,plan,base,selected,"B",seen)
    # Retain high performers under actual traveller replay in the mixed search,
    # even where the queue-pressure proxy ranked their departure windows lower.
    more = defaultdict(list)
    for w in (1,2):
        for code in FLEET:
            solo=best([(r,c) for r,c in seen.values() if r["combo"]==code],w)
            if solo is None:
                continue
            for other in (k for k in FLEET if k!=code):
                ranked=[]
                for c in shortlist(libraries[other],3):
                    group=compose(yard,tuple(sorted((*solo[1],c),key=lambda a:a.vessel.code)))
                    if group and money(group)<=BUDGET:
                        ranked.append((c.score,money(group),group))
                for _,_,group in sorted(ranked,key=lambda row:(-row[0],row[1]))[:4]:
                    more[tuple(c.vessel.code for c in group)].append(group)
    scan(net,plan,base,more,"B",seen)
    records=list(seen.values())
    winners={w:best(records,w) for w in (1,2)}
    for w,(row,chains) in winners.items():
        verify_chains(yard,chains)
        print("BEST",w,row,flush=True)
    write("采购候选全表",[r for r,c in records])
    write("预算有效前沿",frontiers(records))
    write("估值翻转",value_envelope(records))
    write("报价阈值",thresholds(records,winners))
    write("组合筛选记录",diagnostics,preparation=True)
    write("备用船型情景",[asdict(v) for v in FLEET.values()],preparation=True)
    by_combo=[]
    for combo in COMBOS:
        group=[(r,c) for r,c in records if r["combo"]==("+".join(combo) or "0")]
        for w in (1,2):
            selection=best(group,w)
            if selection is not None:
                by_combo.append(dict(weight=w,search_status="feasible",**selection[0]))
            else:
                sample=max(group,key=lambda case:case[0][f"nb{w}"],default=None)
                by_combo.append(dict(weight=w,search_status="service_gate" if sample else "no_retained_chain",
                                     **(sample[0] if sample else dict(combo="+".join(combo),acceptable=False))))
    write("采购组合对照",by_combo)
    return base,records,winners,libraries


@dataclass(frozen=True)
class Stress:
    name: str
    shape: str = "baseline"
    scale: float = 1
    patience: int | None = None
    day_peaks: bool = False
    rates: tuple = (1,1,1)
    delays: tuple = (0,0,0)
    banned: tuple = ()
    clear: int = 3
    teams: int = 3
    weather: float = 1
    floor: int = 8
    daily: bool = False
    car_cap: int = 64
    cap: int = BUDGET

    @property
    def prices(self):
        return dict(zip(FLEET,self.rates))

    def fleet(self):
        return {k:replace(v,lead=max(60,v.lead+lag),cars=self.car_cap if k=="F" else v.cars)
                for (k,v),lag in zip(FLEET.items(),self.delays)}


STRESSES = (
    Stress("base"),
    Stress("demand_80",scale=.8), Stress("demand_120",scale=1.2),
    Stress("day_tidal",shape="tidal",day_peaks=True), Stress("day_tier",shape="s_tier",day_peaks=True),
    Stress("patience_120",patience=120), Stress("patience_240",patience=240),
    Stress("price_075",rates=(.75,.75,.75)), Stress("price_125",rates=(1.25,1.25,1.25)),
    Stress("price_160",rates=(1.6,1.6,1.6)), Stress("price_250",rates=(2.5,2.5,2.5)),
    Stress("F_price_125",rates=(1.25,1,1)), Stress("POF_price_125",rates=(1,1.25,1.25)),
    Stress("mobilize_early",delays=(-120,-60,-120)), Stress("mobilize_slow",delays=(240,120,240)),
    Stress("large_F_87",car_cap=87),Stress("large_F_124",car_cap=124),
    Stress("FH_road_interface",banned=(("F","10","*"),("P2","10","*"))),
    Stress("ANA_slip1",banned=(("F","1","1"),("P2","1","1"))),
    Stress("ANA_no_WSF",banned=(("F","1","1"),("F","1","2"),("P2","1","1"),("P2","1","2"))),
    Stress("FH_float_unavailable",banned=(("P1","10","float"),)),
    Stress("shuttle_ANA_unavailable",banned=(("P1","1","float"),)),
    Stress("clear_6",clear=6), Stress("crew_minus_one",teams=2),
    Stress("weather_120",weather=1.2),
    Stress("min_24h",floor=24), Stress("daily_billed",floor=24,daily=True),
    Stress("slow_and_FH",delays=(240,120,240),banned=(("F","10","*"),("P2","10","*"))),
    Stress("high_price_day_tidal",rates=(1.6,1.6,1.6),shape="tidal",day_peaks=True),
    Stress("budget_plus_100k",cap=1_300_000),
)


def stress_inputs(net,stress):
    scenario=replace(net.scenario,shape=stress.shape,patience=stress.patience,
                     peaks=q2.DAY_PEAKS if stress.day_peaks else net.scenario.peaks)
    return scenario,*net.make_demand(scenario,stress.scale)


def still_feasible(yard,chain):
    return all(u.kind=="shuttle" or any(u.berth==b and a<=u.start and u.end<=z
               for b,a,z in yard.windows(chain.vessel,u.port,u.kind=="mooring")) for u in chain.uses)


def reuse_contract(net,plan,stress,subject,mode="after"):
    """Replay a fixed priced commitment with only declared safe alternatives."""
    yard=Yard(net,plan,stress.banned,stress.clear)
    paid=0
    fulfilled=[]
    notes=[]
    fleet=stress.fleet()
    # Quotes are observed before acceptance. The contract clock is never reset on discovery.
    bill = [(max(stress.floor,math.ceil(c.hours/24)*24 if stress.daily else c.hours),c) for c in subject]
    if any(h>c.vessel.hours for h,c in bill):
        return (),0,"declined_contract_hours",0
    quotation=sum((c.vessel.fixed+c.vessel.hourly*h)*stress.prices[c.vessel.code]+c.land_cost for h,c in bill)
    if quotation>stress.cap:
        return (),0,"declined_budget",0
    for contracted_hours,old in bill:
        code=old.vessel.code
        vessel=fleet[code]
        same=(vessel.lead==old.vessel.lead and stress.clear==3 and stress.teams>=max(t[0] for t in old.crew)
              and stress.weather==1 and still_feasible(yard,old))
        if same:
            new=replace(old,vessel=vessel,hours=contracted_hours)
        else:
            # Substitute the opposite slip when possible, then retry the
            # advertised tour within its already paid service envelope.
            cutoff=min(END,old.call+int(contracted_hours*60))
            local=Yard(net,plan,stress.banned,stress.clear,cutoff)
            tours=[]
            for t in old.tours:
                route=(t.sailings[0].origin,*(s.destination for s in t.sailings))
                earliest=max(t.sailings[0].depart,old.call+vessel.lead+vessel.load+5)
                if tours:
                    earliest=max(earliest,tours[-1].finish+20+vessel.load+5)
                option=local.dock(vessel,route,earliest,5,weather=stress.weather,
                                  special=any(s.cars_allowed and (s.origin,s.destination)==("10","13") for s in t.sailings),
                                  empty_indices=tuple(i for i,s in enumerate(t.sailings) if s.empty))
                if option is None or option.finish-option.begin>480:
                    continue
                attempt=local.make_chain(vessel,(*tours,option),stress.floor,stress.teams,
                                         24 if stress.daily else .25,signed_call=old.call)
                if attempt and attempt.hours<=contracted_hours:
                    tours.append(option)
            new=(local.make_chain(vessel,tuple(tours),stress.floor,stress.teams,24 if stress.daily else .25,
                                  signed_call=old.call) if tours else None)
            if new:
                new=replace(new,hours=contracted_hours)
            notes.append(f"{code}:"+("retime_or_omit" if new else "stay_at_base"))
        if new and compose(yard,(*fulfilled,new)) is not None:
            fulfilled.append(new)
        elif new:
            notes.append(f"{code}:shared_resource_withdrawal")
        if mode=="after" or new and new in fulfilled:
            paid += (old.vessel.fixed+old.vessel.hourly*contracted_hours)*stress.prices[code]
    actual = compose(yard,tuple(fulfilled))
    assert actual is not None
    paid+=sum(c.land_cost for c in actual)
    if paid>stress.cap+1e-8:
        # Quoted ceiling covers the modeled original chain. Dispatch a smaller
        # pre-authorized set if extra shuttle expense would break that ceiling.
        while actual and paid>stress.cap:
            paid-=actual[-1].land_cost
            actual=actual[:-1]
        notes.append("shuttle_budget_withdrawal")
    verify_chains(yard,actual)
    return actual,paid,";".join(notes) or "as_signed",quotation


def representatives(records,winners):
    rep={}
    for w in (1,2):
        rep[winners[w][0]["id"]]=winners[w]
    for combo in ("0","F","P1","P2","F+P2"):
        group=[(r,c) for r,c in records if r["combo"]==combo]
        if (selected:=best(group)):
            rep[selected[0]["id"]]=selected
    return list(rep.values())


def stress_suite(net,plan,base,records,winners,quick=False):
    options=representatives(records,winners)
    focus={r["id"] for r,c in winners.values()}
    contexts={}
    evaluated={}
    rows=[]
    def line(stress,parent,chains,phase):
        key=(stress.shape,stress.scale,stress.patience,stress.day_peaks)
        if key not in contexts:
            s,d,a=stress_inputs(net,stress)
            contexts[key]=s,d,a,replay(net,plan,scenario=s,demand=d,added=a) if key!=("baseline",1,None,False) else base
        s,d,a,ref=contexts[key]
        actual,cost,state,quote=reuse_contract(net,plan,stress,chains,phase)
        simkey=key,tuple((pairs_key(c),c.vessel.passengers,c.vessel.cars) for c in actual)
        if simkey not in evaluated:
            replayed=replay(net,plan,actual,scenario=s,demand=d,added=a) if actual else ref
            # Costs vary without changing a trip's accounting.
            evaluated[simkey]=summary(replayed,ref,0,"","B")
        out=dict(evaluated[simkey])
        out.update(id=parent["id"],baseline="B",combo=label(chains),actual_combo=label(actual),
                   cost=cost,budget_left=stress.cap-cost,nb1=20*out["g1"]-cost,nb2=20*out["g2"]-cost,
                   scenario=stress.name,phase=phase,action=state,quoted=quote,reference_wait=ref["summary"]["person_hours"],
                   reference_abandoned=ref["summary"]["abandoned"],reference_completed=ref["summary"]["completed"])
        return out
    stresses=STRESSES if not quick else STRESSES[:15]
    for j,stress in enumerate(stresses):
        for r,c in options:
            rows.append(line(stress,r,c,"after"))
            if r["id"] in focus and stress.banned:
                rows.append(line(stress,r,c,"before"))
        if j%5==0:
            print("压力复验",stress.name,len(rows),flush=True)
    write("敏感性",rows)
    # Sampled perfect-information comparator on the same retained candidate set.
    regret=[]
    for stress in stresses:
        feasible=[r for r in rows if r["scenario"]==stress.name and r["phase"]=="after" and r["acceptable"]]
        max1=max(r["nb1"] for r in feasible)
        max2=max(r["nb2"] for r in feasible)
        lowest=min(r["person_hours"] for r in feasible)
        for r in rows:
            if r["scenario"]==stress.name and r["phase"]=="after":
                regret.append(dict(scenario=r["scenario"],id=r["id"],combo=r["combo"],
                                   service_regret=max(0,r["person_hours"]-lowest),
                                   economic_regret1=max(0,max1-r["nb1"]),economic_regret2=max(0,max2-r["nb2"]),
                                   meets_service_gate=r["acceptable"]))
    write("情景遗憾",regret)
    price=[]
    for f,p in product((.75,1,1.25,1.6,2.5),repeat=2):
        stress=Stress(f"price_{f}_{p}",rates=(f,p,p))
        scored=[]
        for row,chains in records:
            c=money(chains,stress.prices)
            if row["acceptable"] and c<=BUDGET:
                scored.append((row,c))
        for w in (1,2):
            r,c=max(scored,key=lambda z:(20*z[0][f"g{w}"]-z[1],-z[1]))
            price.append(dict(f_factor=f,pof_factor=p,weight=w,id=r["id"],combo=r["combo"],cost=c,nb=20*r[f"g{w}"]-c))
    write("相对价格翻转矩阵",price)
    return rows,regret


def other_baselines(net,plans,quick,winners):
    rows=[]
    for name in ("S0","S0+"):
        plan=plans[name]
        base=replay(net,plan,baseline=name=="S0")
        yard=Yard(net,plan)
        pressure=Pressure(base)
        libraries={k:make_library(yard,pressure,v) for k,v in FLEET.items()}
        choices,_=nominate(yard,libraries,count=2 if quick else 3)
        ceiling=234 if name=="S0+" else None
        candidates=[(summary(base,base,0,f"{name}-000",name,missed=ceiling),())]
        candidates+=scan(net,plan,base,choices,name,max_miss=ceiling)
        rows.extend(r for r,c in candidates)
        same=winners[2][1]
        if same:
            physical=compose(yard,same)
            if physical and all(still_feasible(yard,c) for c in physical):
                result=replay(net,plan,physical,baseline=name=="S0")
                rows.append(dict(reference_task=winners[2][0]["id"],**summary(
                    result,base,money(physical),f"{name}-paired-B",name,missed=ceiling)))
            else:
                rows.append(dict(id=f"{name}-paired-B",baseline=name,combo=label(same),
                                 reference_task=winners[2][0]["id"],acceptable=False,flags="archived_berth_conflict"))
    write("跨班表增援对照",rows)
    return rows


def coverage_gap(result, origin="10", destination="13", lo=1800, hi=2760):
    table=result["table"]
    departures=sorted({table.dep(path[0]) for path in table.options(origin,destination,"car")
                       if lo<=table.dep(path[0])<hi})
    count=sum(n for t,port,g,n,stage,service in result["sim"].embarks
              if port==origin and g.origin==origin and g.destination==destination and g.mode=="car"
              and stage==1 and lo<=t<hi)
    return q3.max_gap(departures,lo,hi),departures,count


def lifeline(net,plan,base):
    yard=Yard(net,plan)
    pressure=Pressure(base)
    selected=[]
    for c in sorted(make_library(yard,pressure,FLEET["F"],fine=True,special=True),
                    key=lambda x:(money((x,)),-x.score,x.call)):
        if any(s.cars_allowed and not s.empty and (s.origin,s.destination)==("10","13")
               and 1800<=s.depart<2760 for s in c.sailings):
            selected.append(c)
    results=[]
    best_result=None
    if selected:
        min_cost=money((selected[0],))
        # Resolve all minimum-price schedules and a small set of neighboring prices.
        to_test=[c for c in selected if money((c,))==min_cost]
        to_test.extend(c for c in selected[:22] if money((c,))>min_cost)
        for i,c in enumerate(to_test,1):
            verify_chains(yard,(c,))
            r=replay(net,plan,(c,))
            gap,dep,vehicles=coverage_gap(r)
            desc=summary(r,base,money((c,)),f"Lopez-{i:02d}","B")
            desc.update(gap_min=gap,departures=" ".join(map(str,dep)),vehicles_on_od=vehicles)
            results.append(desc)
            if desc["acceptable"] and vehicles>0 and gap<960 and (best_result is None or
                    (desc["cost"],desc["gap_min"],-desc["vehicles_on_od"]) <
                    (best_result[0]["cost"],best_result[0]["gap_min"],-best_result[0]["vehicles_on_od"])):
                best_result=desc,r
    write("Lopez车辆保底对照",results,
          list(results[0]) if results else ("id","gap_min","departures","vehicles_on_od"))
    return best_result


def retimed_plans(net,plan):
    old_visits=defaultdict(list)
    for v,b in plan.berths:
        old_visits[v.ship,v.inbound,v.outbound].append((v,b))
    for ix,path in enumerate(plan.paths):
        for i,task in enumerate(path[1:-2],1):
            if not 3660+15<=task.dep<=4140+90 or "1" not in (task.origin,task.destination):
                continue
            for size,step in product((1,2,3,4),(-15,-10,-5,5,10,15)):
                edited=path[i:i+size]
                if any(t.dep>=4320 or t.empty for t in edited):
                    continue
                seq=path[:i]+tuple(replace(t,dep=t.dep+step,arr=t.arr+step) for t in edited)+path[i+size:]
                if not net.validate_path(seq,net.baseline_paths[ix]):
                    continue
                revised=list(plan.paths)
                revised[ix]=seq
                contacts={}
                for a,b in zip(seq,seq[1:]):
                    contacts[a.ship,a.id,b.id]=(a.arr,b.dep)
                if not contacts:
                    continue
                uses=[]
                for key,entries in old_visits.items():
                    if key[0]!=task.ship or key not in contacts:
                        uses.extend(entries)
                        continue
                    new_a,new_b=contacts[key]
                    old_a=min(v.start for v,_ in entries)
                    old_b=max(v.end for v,_ in entries)
                    if new_b-new_a<old_b-old_a and len(entries)>1 and new_b-new_a<20:
                        break
                    for j,(v,b) in enumerate(sorted(entries,key=lambda seq:(seq[0].start,seq[0].end))):
                        begin=new_a if j==0 else v.start+(new_a-old_a if j==1 else new_b-old_b)
                        end=new_b if j==len(entries)-1 else v.end+(new_a-old_a if j==0 else new_b-old_b)
                        if begin>end:
                            break
                        uses.append((replace(v,start=begin,end=end),b))
                    else:
                        continue
                    break
                else:
                    option=q3.Plan(tuple(revised),uses,(task.id,str(step),str(size)))
                    try:
                        q3.audit_berths(net,option)
                    except AssertionError:
                        continue
                    yield option


def coordination(net,plan,base,winners,libraries,quick=False):
    rows=[]
    contract=winners[2][1]
    if not contract:
        return rows
    yard=Yard(net,plan)
    # Prefer shifts that make previously impossible compensating service feasible.
    pressure=Pressure(base)
    variant_budget=4 if quick else 10
    checked=0
    for alt in retimed_plans(net,plan):
        if checked>=variant_budget:
            break
        shifted=Yard(net,alt)
        code=contract[0].vessel.code
        try:
            same=compose(shifted,contract)
            if same is not None:
                verify_chains(shifted,same)
        except AssertionError:
            same=None
        # Compare an archive-compatible chain plus tours around the closure.
        candidate=None
        v=FLEET[code]
        options=[]
        for route in TYPES[code][:4]:
            for t in range(3675,4191,25):
                tour=shifted.dock(v,route,t,5)
                if tour and (trial:=shifted.make_chain(v,(pressure.score(tour),))) is not None:
                    options.append(trial)
        for candidate in sorted(options,key=lambda c:(-c.score,c.hours))[:8]:
            if not still_feasible(yard,candidate):
                break
        else:
            candidate=None
        if candidate is None and same is None:
            continue
        checked+=1
        ref=replay(net,alt)
        shifted_head=summary(ref,base,0,f"shift-{checked:02d}","B")
        rows.append(dict(test=checked,case="shift_only",shifted_leg=alt.labels[0],
                         shift=alt.labels[1],changed_count=alt.labels[2],**shifted_head))
        for family,ch in (("same",same),("new_slot",(candidate,) if candidate else None)):
            if ch is None:
                continue
            r=replay(net,alt,ch)
            metrics=summary(r,base,money(ch),f"shift-{checked:02d}-{family}","B")
            rows.append(dict(test=checked,case=family,shifted_leg=alt.labels[0],shift=alt.labels[1],
                             changed_count=alt.labels[2],increment_vs_shift=ref["summary"]["person_hours"]-metrics["person_hours"],
                             interaction_minutes=60*(ref["summary"]["person_hours"]-metrics["person_hours"]-
                                                     winners[2][0]["wait_saved"]) if family=="same" else "",
                             original_same_chain_possible=family=="same",**metrics))
    write("受限协同让泊",rows,list(dict.fromkeys(k for r in rows for k in r)) if rows else ("test","case"))
    return rows


def priority_trial(net,plan,base,contract):
    rows=[]
    costs=money(contract)
    groups=[g for g in net.demand if 1440<=g.entry<4320]
    # Deterministic stratified systematic sample inside original OD, mode and half-day.
    bins=defaultdict(list)
    for g in groups:
        bins[g.mode].append(g)
    for share in (.01,.03):
        selected=set()
        for batch in bins.values():
            batch.sort(key=lambda g:(g.origin,g.destination,g.entry//720,g.entry,g.id))
            count=round(share*len(batch))
            for i in range(count):
                selected.add(batch[(2*i+1)*len(batch)//(2*count)].id)
        baseline=replay(net,plan,contract)
        trial=replay(net,plan,contract,priority=selected)
        for name,r in (("zero_purchase",base),("charter_fifo",baseline),("charter_priority",trial)):
            for mode,flag in product(q1.MODES,(False,True)):
                chosen=[p for p in r["sim"].relevant() if p.cohort.mode==mode and (p.cohort.id in selected)==flag
                        and 1440<=p.cohort.entry<4320]
                people=sum(p.count*p.cohort.size for p in chosen)
                if not people:
                    continue
                waits=Counter()
                for p in chosen:
                    waits[p.window_wait]+=p.count*p.cohort.size
                rank=math.ceil(.9*people)
                p90=next(t for t in sorted(waits) if sum(waits[k] for k in waits if k<=t)>=rank)
                rows.append(dict(share=share,plan=name,mode=mode,priority=flag,people=people,p90=p90,
                                 completed=sum(p.count*p.cohort.size for p in chosen if p.state=="completed"),
                                 wait_hours=sum(t*n for t,n in waits.items())/60,
                                 first_attempt_boarded=sum(r["sim"].first_success_by_cohort[g.id]*g.size
                                                           for g in {p.cohort for p in chosen}),
                                 charter_cost=costs if name!="zero_purchase" else 0))
    write("优先旅客对照",rows)
    return rows


def audit_walk_effect(recommended, base):
    post={r["leg_id"]:r for r in recommended["sim"].window_departures}
    mechanism=[]
    for r in base["sim"].window_departures:
        other=post.get(r["leg_id"])
        if other is None:
            continue
        dx=other["total_vehicles"]-r["total_vehicles"]
        if dx:
            mechanism.append(dict(leg=r["leg_id"],minute=r["actual_min"],port=r["from_stop"],delta_cars=dx,
                                  before_pax=r["total_people"],after_pax=other["total_people"],
                                  base_pax_left=r["passenger_capacity"]-r["total_people"],
                                  base_veh_left=r["vehicle_capacity"]-r["total_vehicles"],
                                  base_pax_rejected=r["pax_vehicles"],
                                  base_both_rejected=r["both_vehicles"]))
    return mechanism


def recovery_with_confirmation(net,result,ident):
    stats,trace=q3.recovery_rows(net,result,ident)
    actual=q2.queue_minutes(result["sim"])
    normal=q2.queue_minutes(net.runner.q1_sim)
    for row in stats:
        start=row["first_recovered_min"]
        if start=="":
            row.update(confirmed_min="",max_later_excess="")
            continue
        end=start+60
        key=row["port"],row["mode"],row["unit"]
        excess=max((a-b for a,b in zip(actual[key][end:],normal[key][end:])),default=0)
        row.update(confirmed_min=end,max_later_excess=max(0,excess))
    return stats,trace


def publish(net,plan,base,records,winners,lopez):
    identities={r["id"]:(r,c) for r,c in winners.values()}
    for s in ("F","P1","P2","F+P2","F+P1+P2"):
        choice=best([(r,c) for r,c in records if r["combo"]==s])
        if choice:
            identities[choice[0]["id"]]=choice
    manifests=[[],[],[],[]]
    groups, directions, curves, peaks, connections, mechanism = [],[],[],[],[],[]
    recap={"constraints":{"budget":BUDGET,"confirmed_routes_are_scenario_conditional":True},
           "baseline":base["summary"],"selected":{str(w):r for w,(r,c) in winners.items()},
           "lopez":None if lopez is None else lopez[0],"replay_count":len(records)}
    published={name:replay(net,plan,c) for name,(r,c) in identities.items()}
    published["B-000"]=base
    if lopez:
        published[lopez[0]["id"]]=lopez[1]
    for name,r in published.items():
        for target,source in zip(manifests,charter_manifest(r,name)):
            target.extend(source)
        groups.extend(dict(id=name,**x) for x in r["groups"].values())
        directions.extend(dict(id=name,**x) for x in q3.compare(r,base))
        stats,trace=recovery_with_confirmation(net,r,name)
        peaks.extend(stats)
        curves.extend(trace)
        counter=Counter()
        for x in r["connections"]:
            counter[x["transfer_stop"],x["reason"]]+=x["people"]
        connections.extend(dict(id=name,terminal=key[0],reason=key[1],people=v) for key,v in sorted(counter.items()))
        if name in identities and identities[name][0]["combo"] in {"P1","P2"}:
            mechanism.extend(dict(id=name,**x) for x in audit_walk_effect(r,base))
    for name,rows in zip(("逐班备用船部署","备用泊位与接驳","合同与计费","班组轮值"),manifests):
        write(name,rows,list(rows[0]) if rows else ("id","vessel"))
    write("分群绩效",groups)
    write("分群与原OD增益",directions)
    write("队列15分钟时序",curves)
    write("队列峰值与恢复",peaks)
    write("参考衔接汇总",connections)
    write("纯客船对携车逐班核验",mechanism,
          list(mechanism[0]) if mechanism else ("id","leg","minute","port","delta_cars"))
    w=winners[2]
    chosen=published[w[0]["id"]]
    negotiate=thresholds(records,winners)
    catalog=[]
    for r,c in representatives(records,winners):
        if not c:
            continue
        catalog.append(dict(id=r["id"],combo=r["combo"],cost=r["cost"],economics={k:r[k] for k in ("nb1","nb2","g1","g2")},
                            contracts=charter_manifest(published[r["id"]] if r["id"] in published else replay(net,plan,c),
                                                       r["id"])[2]))
    latest=[]
    for code in FLEET:
        for weight in (1,2):
            positive=[(t.call,r,c) for r,c in records if r["acceptable"] and r[f"nb{weight}"]>0
                      for t in c if t.vessel.code==code]
            if positive:
                instant,row,_=max(positive,key=lambda x:(x[0],x[1][f"nb{weight}"]))
                latest.append(dict(vessel=code,weight=weight,latest_call_among_retained=instant,
                                   combo=row["combo"],comparison=row["id"]))
    write("最晚正收益调用",latest)
    menu=dict(
        source="Q4 scenario-conditioned finite search, not an observed availability guarantee",
        budget=BUDGET,thresholds=negotiate,contracts=catalog,latest_positive_calls=latest,
        recovery=dict(window_min=60,confirmation_after_min=60),
        authorization={"P1":"approved independent landing and complete shore connection",
                       "F":"fit and legal vehicle OD at both ends",
                       "P2":"approved bow-loading compatible WSF slips"},
        recourse=["verify quote before signing","use only approved alternate single berth",
                  "retime within the already paid window","stay in safe mooring or return and close contract"],
        do_not_use_as_observation="Q3 residual snapshots and Q4 matched full-window comparisons",
    )
    (OUT/"Q5备用调用清单.json").write_text(json.dumps(menu,ensure_ascii=False,indent=2),encoding="utf-8")
    return recap


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true",help="Reduce the search and stress panels for a smoke run")
    args=parser.parse_args()
    began=time.perf_counter()
    net,plans,_=dock_check()
    base,records,winners,libraries=main_search(net,plans,args.quick)
    alternatives=other_baselines(net,plans,args.quick,winners)
    lopez=lifeline(net,plans["B"],base)
    stresses,regrets=stress_suite(net,plans["B"],base,records,winners,args.quick)
    co=coordination(net,plans["B"],base,winners,libraries,args.quick)
    pri=priority_trial(net,plans["B"],base,winners[2][1])
    recap=publish(net,plans["B"],base,records,winners,lopez)
    recap.update(elapsed_seconds=time.perf_counter()-began,quick=args.quick,stress_rows=len(stresses),
                 regret_rows=len(regrets),coordination_rows=len(co),priority_rows=len(pri),alternative_rows=len(alternatives),
                 tests={"exact_B_and_Q2_baseline":True,"budget_and_charter_hours":True,"mode_and_capacity":True,
                        "physical_path_and_crew":True,"charter_dock_clearance":True})
    (OUT/"运行摘要.json").write_text(json.dumps(recap,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Q4 complete",recap["elapsed_seconds"],flush=True)


if __name__=="__main__":
    main()
