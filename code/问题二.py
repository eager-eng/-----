"""Replay Q2 disruptions on Q1's timetable, demand and integer loading engine."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from itertools import combinations

import 问题一 as q1

OUTPUT = q1.ROOT / "outputs" / "问题二计算结果"
START, END = -1440, q1.T
PLAN_END = END + 1440
OUTAGE = (1440, 2880)
MAIN_CLOSURE = ("1", "2", 3660, 4140)
MAIN_PEAKS = (("10", 3660, 3780), ("1", 4020, 4140))
DAY_PEAKS = (("1", 3420, 3720), ("10", 3690, 3990), ("15", 3690, 3990))
FACTORS = ("T", "Y", "B", "C")
MAIN = "TYBC"


@dataclass(frozen=True)
class Scenario:
    name: str
    factors: str = ""
    closure: tuple = MAIN_CLOSURE
    peaks: tuple = MAIN_PEAKS
    shape: str = "baseline"
    patience: int | None = None
    reroute_delay: int | None = None
    max_delay: int = 30
    clear: int = 0
    compress_turn: bool = False
    parking: bool = True
    reroute: bool = True
    notice_lead: int = 60
    ships: tuple = ("33", "38")
    strict_outage: bool = False

    @property
    def stopped(self):
        return {ship for factor, ship in zip(("T", "Y"), self.ships) if factor in self.factors}

    @property
    def sealed(self):
        return self.closure if "B" in self.factors else None

    @property
    def outage_notice(self):
        return OUTAGE[0]-60 if self.strict_outage else OUTAGE[0]


@dataclass(frozen=True)
class Visit:
    port: str
    ship: str
    start: int
    end: int
    inbound: str
    outbound: str
    kind: str = "service"


@dataclass
class Execution:
    timings: dict
    reasons: dict
    parents: dict
    berths: list
    empty: set


def clock_to_min(text):
    return q1.minutes(datetime.fromisoformat(text))


def physical_chains(chains):
    """Preserve the archived ship blocks and insert only evidenced gap types."""
    gap_minutes = {}
    exact_gap = {}
    for row in q1.read_csv(q1.COMMON / "船舶链缺口.csv"):
        duration = int(row["scheduled_sailing_max_minutes"])
        exact_gap[row["previous_trip_id"], row["next_trip_id"]] = duration
        gap_minutes[row["block_id"], row["from_stop"], row["to_stop"]] = duration
    result, empty = {}, set()
    for ship, chain in chains.items():
        inside = [leg for leg in chain if leg.arr >= START and leg.dep < PLAN_END]
        result[ship] = []
        for leg in inside:
            if result[ship] and result[ship][-1].destination != leg.origin:
                prior = result[ship][-1]
                duration = exact_gap.get((prior.id, leg.id))
                if duration is None and (leg.dep < 0 or prior.arr >= END):
                    duration = gap_minutes.get((ship, prior.destination, leg.origin))
                if duration is None:
                    raise ValueError(f"Unsupported reposition {prior.id} -> {leg.id}")
                available = leg.dep - prior.arr - duration
                assert available >= 0
                depart = prior.arr + available // 2
                move = q1.Leg(f"empty:{prior.id}", ship, prior.destination, leg.origin, depart, depart+duration)
                result[ship].append(move)
                empty.add(move.id)
            result[ship].append(leg)
    return result, empty


def overlap(a, b, c, d):
    return a < d and c < b


class Dispatcher:
    """Deterministic repairs to the frozen blocks and explicit berth calendar."""

    def __init__(self, chains, empty, scenario):
        self.chains = chains
        self.empty = empty
        self.scenario = scenario
        self.legs = {leg.id: leg for chain in chains.values() for leg in chain}
        self.next_planned = {a.id: b for chain in chains.values() for a, b in zip(chain, chain[1:])}
        self.slips = {}
        self.tie_up = {}
        for row in q1.read_csv(q1.COMMON / "码头与泊位.csv"):
            port = row["gtfs_stop_id"]
            self.slips[port] = row["main_slip_numbers"].split(";")
            self.tie_up[port] = row["tie_up_slip_numbers"].split(";") if row["tie_up_slip_numbers"] else []
        self.lower_bounds = {}
        self.cancelled = {}
        self.reasons = {}
        self.parents = {}
        self.pinned = {}

    def turn(self, prior, current):
        gap = max(0, current.dep - prior.arr)
        if self.next_planned.get(prior.id) == current and gap < 180:
            return min(gap, 10 if prior.ship == "33" else 15) if self.scenario.compress_turn else gap
        return min(gap, 10)

    def outage_for(self, ship):
        return OUTAGE if ship in self.scenario.stopped else None

    def build_blocks(self):
        blocks, schedule = {}, {}
        for ship, original in self.chains.items():
            block = []
            position = original[0].origin
            outage = self.outage_for(ship)
            for leg in original:
                if leg.id in self.cancelled:
                    continue
                prior = block[-1] if block else None
                depart = max(leg.dep, self.lower_bounds.get(leg.id, leg.dep))
                if prior:
                    depart = max(depart, schedule[prior.id][1] + self.turn(prior, leg))
                arrive = depart + leg.arr - leg.dep
                if outage and (
                    outage[0] <= leg.dep < outage[1] or outage[0] <= depart < outage[1]
                    or (leg.id in self.empty and overlap(depart, arrive, *outage))
                    or (self.scenario.strict_outage and depart < outage[0] < arrive)
                ):
                    self.cancelled[leg.id] = "vessel_outage"
                    continue
                if leg.origin != position:
                    self.cancelled[leg.id] = "vessel_out_of_position"
                    index = original.index(leg)
                    if index:
                        self.parents.setdefault(leg.id, original[index-1].id)
                    continue
                if depart > leg.dep + self.scenario.max_delay:
                    self.cancelled[leg.id] = "turn_or_upstream_delay"
                    if prior:
                        self.parents.setdefault(leg.id, prior.id)
                    continue
                schedule[leg.id] = depart, arrive
                if depart > leg.dep and leg.id not in self.reasons:
                    self.reasons[leg.id] = "upstream_turn"
                    if prior:
                        self.parents.setdefault(leg.id, prior.id)
                block.append(leg)
                position = leg.destination
            blocks[ship] = block
        return blocks, schedule

    def visits(self, blocks, schedule):
        result = []
        for ship, block in blocks.items():
            if not block:
                continue
            first = block[0]
            depart = schedule[first.id][0]
            result.append(Visit(first.origin, ship, depart-1, depart, "", first.id))
            for index, inbound in enumerate(block):
                arrival = schedule[inbound.id][1]
                outbound = block[index+1] if index+1 < len(block) else None
                departure = schedule[outbound.id][0] if outbound else min(PLAN_END+60, arrival+180)
                next_id = outbound.id if outbound else ""
                cancelled_before_next = self.next_planned.get(inbound.id) != outbound
                if departure == arrival:
                    # A through call still requires an available berth at that minute.
                    result.append(Visit(inbound.destination, ship, arrival, arrival, inbound.id, next_id, "through"))
                elif self.tie_up[inbound.destination] and (
                    departure-arrival >= 180
                    or (self.scenario.parking and cancelled_before_next and departure-arrival >= 60)
                ) and (self.scenario.parking or not cancelled_before_next):
                    port = inbound.destination
                    result.append(Visit(port, ship, arrival, arrival+5, inbound.id, next_id, "unload_to_moor"))
                    end = departure-5 if outbound else departure
                    result.append(Visit(port, ship, arrival+5, end, inbound.id, next_id, "mooring"))
                    if outbound:
                        result.append(Visit(port, ship, end, departure, inbound.id, next_id, "moor_to_load"))
                else:
                    result.append(Visit(inbound.destination, ship, arrival, departure, inbound.id, next_id))
        return result

    def fit(self, visits):
        calendars = defaultdict(list)
        rows = []
        sealed = self.scenario.sealed
        def priority(visit):
            if visit.inbound and visit.kind not in {"moor_to_load", "mooring"}:
                planned = self.legs[visit.inbound].arr
            else:
                planned = self.legs[visit.outbound].dep if visit.outbound else visit.start
            return visit.start, planned, visit.start == visit.end, visit.ship
        for visit in sorted(visits, key=priority):
            available = self.tie_up[visit.port] if visit.kind == "mooring" else self.slips[visit.port]
            key = visit.port, visit.inbound, visit.outbound, visit.kind
            preferred = self.pinned.get(key)
            if preferred in available:
                available = [preferred, *(slip for slip in available if slip != preferred)]
            earliest = []
            for slip in available:
                key = visit.port, slip
                blockers = []
                if sealed and key == sealed[:2] and overlap(visit.start, max(visit.end, visit.start+1), *sealed[2:]):
                    blockers.append((sealed[3], "", "berth_closure"))
                clear = self.scenario.clear if visit.kind != "mooring" and visit.start >= 2880 else 0
                for prior in calendars[key]:
                    prior_release = prior.end + (clear if prior.ship != visit.ship else 0)
                    busy = prior.start <= visit.start < prior_release
                    same_instant = prior.start == prior.end == visit.start == visit.end
                    if busy or same_instant:
                        blockers.append((max(prior_release, visit.start+1), prior.outbound or prior.inbound,
                                         "mooring_conflict" if visit.kind == "mooring" else "berth_conflict"))
                if blockers:
                    earliest.append(max(blockers))
                    continue
                calendars[key].append(visit)
                rows.append((visit, slip))
                break
            else:
                return rows, (visit, min(earliest))
        return rows, None

    def run(self, pinned=None):
        self.pinned = pinned or {}
        for _ in range(len(self.legs)*(self.scenario.max_delay+2)):
            blocks, schedule = self.build_blocks()
            rows, conflict = self.fit(self.visits(blocks, schedule))
            if conflict is None:
                return Execution(schedule, {**self.reasons, **self.cancelled}, self.parents, rows, self.empty)
            visit, (release, parent, reason) = conflict
            # If a ship is already in berth, delaying the inbound arrival moves the entire call.
            # A stand-alone loading interval is moved with its own outbound task.
            leg_id = visit.outbound if not visit.inbound or visit.kind == "moor_to_load" else visit.inbound
            if not leg_id:
                raise ValueError(f"No movable task for {visit}")
            leg = self.legs[leg_id]
            current = schedule[leg_id][0]
            shifted = current + max(1, release-visit.start)
            if self.scenario.sealed and reason == "berth_closure":
                notice = self.scenario.sealed[2]-self.scenario.notice_lead
                if current < notice:
                    raise ValueError(f"Closure conflicts with an already committed arrival: {leg_id}")
            self.reasons[leg_id] = reason
            if parent and parent != leg_id:
                self.parents[leg_id] = parent
            if shifted > leg.dep+self.scenario.max_delay:
                self.cancelled[leg_id] = reason
            else:
                self.lower_bounds[leg_id] = shifted
        raise AssertionError("Berth calendar did not converge")


def fit_baseline(legs, chains, services, profiles):
    chains, empty = physical_chains(chains)
    dispatcher = Dispatcher(chains, empty, Scenario("baseline"))
    execution = dispatcher.run()
    in_window = [leg for leg in legs.values() if START<=leg.dep<END or START<=leg.arr<=END]
    mismatches = [(leg.id, leg.dep, execution.timings.get(leg.id), execution.reasons.get(leg.id))
                  for leg in in_window if execution.timings.get(leg.id)!=(leg.dep,leg.arr)]
    assert not mismatches, mismatches[:10]
    nominal = q1.Timetable(legs, services, q1.Parameters())
    demand = q1.create_demand(nominal, profiles, q1.Parameters())
    sim = q1.Simulation(nominal, demand, profiles, q1.Parameters(), detailed=True).run()
    metrics, *_ = q1.aggregate_run(sim, "baseline")
    assert (len(sim.window_departures), metrics[0]["people"], metrics[0]["completed_people"],
            metrics[3]["people"], metrics[6]["wait_person_minutes"], metrics[6]["wait_vehicle_minutes"]
            ) == (287, 33484, 32951, 533, 2071010, 821105)
    actual = {row["leg_id"]: row for row in sim.window_departures}
    snapshot = q1.read_csv(q1.OUTPUT/"基准航段与装载.csv")
    assert len(actual) == len(snapshot)
    fields = ("actual_min", "total_people", "total_vehicles", "new_people", "new_vehicles",
              "continuing_people", "continuing_vehicles")
    for row in snapshot:
        assert all(int(row[field]) == actual[row["leg_id"]][field] for field in fields), row["leg_id"]
    return chains, empty, execution, nominal, demand, sim


def shock_arrivals(demand, nominal, peaks):
    """Round people and vehicles separately, preserving whole vehicle parties."""
    result, audit = [], []
    next_id = max(g.id for g in demand)+1
    for port, lo, hi in peaks:
        groups = [g for g in demand if g.origin == port and lo <= g.entry < hi]
        by_size = defaultdict(list)
        for group in groups:
            by_size[group.mode, group.size].append(group)
        people = sum(g.count*g.size for g in groups)
        cars = sum(g.count for g in groups if g.mode == "car")
        walk = sum(g.count for g in groups if g.mode == "walk")
        rounded = lambda count: (3*count+5)//10
        target_people, target_cars, target_walk = map(rounded, (people, cars, walk))
        sizes = sorted(size for mode,size in by_size if mode == "car")
        dp = {(0, 0): (0, ())}
        for size in sizes:
            count = sum(g.count for g in by_size["car", size])
            updated = {}
            for (units, riders), (cost, allocated) in dp.items():
                for take in range(min(count, target_cars-units)+1):
                    key = units+take, riders+take*size
                    candidate = cost+(10*take-3*count)**2, (*allocated, take)
                    if key not in updated or candidate < updated[key]:
                        updated[key] = candidate
            dp = updated
        _, (_, allocation) = min(((abs(riders-(target_people-target_walk)), value)
                                   for (units,riders),value in dp.items() if units == target_cars))
        quotas = {("car",size):n for size,n in zip(sizes,allocation)}
        quotas["walk",1] = target_walk
        before = len(result)
        for key, n in sorted(quotas.items()):
            if n == 0:
                continue
            source = by_size[key]
            allocations = q1.apportioned(n, [g.count for g in source])
            for group,count in zip(source,allocations):
                if count:
                    reference = nominal.path(group.origin,group.destination,group.mode,group.entry)
                    result.append((replace(group,id=next_id,count=count,booking="",reference=reference),group.id))
                    next_id += 1
        extra = [g for g,_ in result[before:]]
        audit.append({"port":port,"start_min":lo,"end_min":hi,"base_people":people,"base_cars":cars,
                      "added_people":sum(g.count*g.size for g in extra),
                      "added_cars":sum(g.count for g in extra if g.mode=="car"),
                      "target_people":target_people,"target_cars":target_cars})
    return result, audit


def executable_table(nominal, execution, params):
    operated = {key:leg for key,leg in nominal.legs.items() if key in execution.timings}
    intact = {key:service for key,service in nominal.services.items() if all(f in operated for f in service.legs)}
    table = q1.Timetable(operated,intact,params,{**nominal.timings,**execution.timings})
    table.offered = set(intact)
    # Retain planned references and the service identity of riders already at sea.
    table.services = nominal.services
    return table


class Replay(q1.Simulation):
    """Q1 loading with time-stamped notices and actual continuity checks."""

    def __init__(self, table, demand, profiles, params, nominal, scenario, notices, added_ids):
        super().__init__(table,demand,profiles,params,nominal=nominal,detailed=True)
        self.scenario = scenario
        self.public = nominal
        self.notices = notices
        self.added_ids = added_ids
        self.boards = []
        self.route_changes = []
        self.state_deltas = defaultdict(Counter)
        self.refused_by_mode_port = Counter()
        self.refusals = []

    def run(self):
        for moment, timetable in self.notices:
            self.push(moment,1,"notice",timetable)
        return super().run()

    def choose_table(self, t):
        return self.public

    def flow(self, party, source, target, number):
        super().flow(party,source,target,number)
        if source:
            self.state_deltas[party.cohort.mode,source][self.event_time] -= number*party.cohort.size
        self.state_deltas[party.cohort.mode,target][self.event_time] += number*party.cohort.size

    def pattern(self, service_id):
        service = self.nominal.services[service_id]
        return (service.origin, *(self.nominal.legs[f].destination for f in service.legs))

    def route(self, party, time, after=None):
        if party.booking and party.booking not in getattr(self.public,"offered",self.public.services):
            party.booking = ""
        if self.scenario.reroute or self.public is self.nominal or not party.cohort.reference:
            return super().route(party,time,after)
        remaining = party.cohort.reference[party.stage:]
        pattern = tuple(self.pattern(s) for s in remaining)
        table = self.public
        candidates = table.options(party.port,party.cohort.destination,party.cohort.mode,
                                   int(party.stage==0),party.visited)
        valid = [path for path in candidates if tuple(self.pattern(s) for s in path)==pattern
                 and table.dep(path[0]) >= max(party.ready,time)+q1.CUTOFF[party.cohort.mode]
                 and (after is None or table.dep(path[0])>after)]
        if party.booking and party.booking in getattr(table,"offered",()) and (
            table.dep(party.booking) >= max(party.ready,time)+q1.CUTOFF["reserved"]
        ):
            booked = [p for p in valid if p[0] == party.booking]
            if booked:
                valid = booked
            else:
                party.booking = ""
        else:
            party.booking = ""
        party.path = min(valid,key=table.path_order,default=())
        if party.path:
            self.waiting_on[table.services[party.path[0]].first].append(party)

    def extra_event(self, time, kind, table):
        assert kind == "notice"
        prior = self.public
        self.public = table
        if (getattr(prior,"offered",None)==table.offered
                and all(prior.timings[f]==table.timings[f] for f in table.legs)):
            return
        for party in self.parties:
            if party.state != "waiting":
                continue
            old = party.path
            unavailable = any(s not in table.offered for s in old)
            late = bool(old and self.scenario.reroute_delay is not None
                        and table.dep(old[0])-self.nominal.dep(old[0]) >= self.scenario.reroute_delay)
            blocked = False
            if len(old) == 2 and not unavailable:
                blocked = (table.arr(old[0])+table.transfer[party.cohort.mode]
                           > table.dep(old[1])-q1.CUTOFF[party.cohort.mode])
            if not old or unavailable or late or blocked:
                if old:
                    key = prior.services[old[0]].first
                    self.waiting_on[key] = [p for p in self.waiting_on[key] if p is not party]
                if party.booking and party.booking not in table.offered:
                    party.booking = ""
                self.route(party,time)
                if old != party.path and time >= self.start:
                    self.route_changes.append({"minute":time,"cohort_id":party.cohort.id,"port":party.port,
                                               "people":party.count*party.cohort.size,"mode":party.cohort.mode,
                                               "old":" ".join(old),"new":" ".join(party.path),
                                               "reason":"cancelled" if unavailable else "cutoff" if blocked
                                                        else "announced_delay" if late else "new_option"})

    def begin_wait(self, party, time, continuation=""):
        table = self.public
        if continuation and (continuation not in getattr(table,"offered",table.services)
                             or table.services[continuation].origin != party.port):
            continuation = ""
        super().begin_wait(party,time,continuation)

    def arrive(self, leg, time):
        aboard = self.onboard[leg.ship]
        forced = []
        for party in aboard:
            service = self.table.services[party.service]
            index = service.legs.index(leg.id)
            if index+1 < len(service.legs) and self.next_leg.get(leg.id) != service.legs[index+1]:
                forced.append(party)
        if forced:
            ids = {p.id for p in forced}
            self.onboard[leg.ship] = [p for p in aboard if p.id not in ids]
        super().arrive(leg,time)
        for party in forced:
            party.port = leg.destination
            party.visited += (leg.destination,)
            party.path = ()
            self.move(party,"transfer")
            self.push(time+self.table.transfer[party.cohort.mode],2,"transfer",(party,""))
            self.checks["forced_alight_people"] += party.count*party.cohort.size

    def depart(self, leg, time):
        prior = {party.id for party in self.onboard[leg.ship]}
        super().depart(leg,time)
        if time < self.start:
            return
        for party in self.onboard[leg.ship]:
            if party.id in prior:
                continue
            group = party.cohort
            stage = party.stage-1
            reference = group.reference[stage] if stage < len(group.reference) else ""
            changed_pattern = reference and self.pattern(reference) != self.pattern(party.service)
            changed_ship = reference and self.nominal.legs[self.nominal.services[reference].first].ship != leg.ship
            if changed_pattern or changed_ship:
                self.boards.append({"minute":time,"cohort_id":group.id,"origin":group.origin,
                                    "destination":group.destination,"port":leg.origin,"mode":group.mode,
                                    "leg_id":leg.id,"ship":leg.ship,"reference_service":reference,
                                    "reference_ship":self.nominal.legs[self.nominal.services[reference].first].ship,
                                    "service":party.service,"people":party.count*group.size,
                                    "cars":party.count if group.mode=="car" else 0,
                                    "different_pattern":bool(changed_pattern),"different_ship":bool(changed_ship)})

    def record_capacity_refusal(self, leg, party, units, reason):
        super().record_capacity_refusal(leg,party,units,reason)
        mode = party.cohort.mode
        people = units*party.cohort.size
        self.refused_by_mode_port[leg.origin,mode] += people
        self.refusals.append({"minute":self.event_time,"leg_id":leg.id,"ship":leg.ship,"port":leg.origin,
                              "cohort_id":party.cohort.id,"origin":party.cohort.origin,
                              "destination":party.cohort.destination,"mode":mode,"people":people,
                              "cars":units if mode=="car" else 0,"reason":reason})

    def connection_rows(self):
        rows = super().connection_rows()
        offered = getattr(self.table,"offered",self.table.services)
        for row in rows:
            if row["reason"] != "caught" and row["outgoing_service"] not in offered:
                row["reason"] = "outgoing_unavailable"
                row["executed_cutoff_min"] = ""
            elif row["reason"] == "upstream_not_at_reference" and row["incoming_service"] not in offered:
                row["reason"] = "incoming_unavailable"
        return rows


def verify_execution(execution, dispatcher):
    occupied = defaultdict(list)
    for visit, slip in execution.berths:
        key = visit.port, slip
        for prior in occupied[key]:
            assert not overlap(visit.start,max(visit.start+1,visit.end),prior.start,prior.end), (visit, prior)
            assert not (visit.start==visit.end==prior.start==prior.end), (visit, prior)
        occupied[key].append(visit)
        closed = dispatcher.scenario.sealed
        if closed and key == closed[:2]:
            assert not overlap(visit.start,max(visit.start+1,visit.end),*closed[2:]), visit
        assert slip in (dispatcher.tie_up[visit.port] if visit.kind=="mooring" else dispatcher.slips[visit.port])
    for ship, chain in dispatcher.chains.items():
        previous = None
        position = chain[0].origin
        for leg in chain:
            if leg.id not in execution.timings:
                continue
            depart,arrive = execution.timings[leg.id]
            assert position == leg.origin
            assert arrive-depart == leg.arr-leg.dep
            assert previous is None or previous <= depart
            assert leg.dep <= depart <= leg.dep+dispatcher.scenario.max_delay
            outage = dispatcher.outage_for(ship)
            if outage:
                assert not outage[0]<=depart<outage[1]
                if dispatcher.scenario.strict_outage:
                    assert not depart<outage[0]<arrive
            position = leg.destination
            previous = arrive


def scenarios():
    factorial = [Scenario("zero" if not s else "".join(s),"".join(s))
                 for k in range(5) for s in combinations(FACTORS,k)]
    main = factorial[-1]
    variants = [
        replace(main,name="Lopez",closure=("13","1",3660,4140)),
        replace(main,name="early_berth",closure=("1","2",3240,3720)),
        replace(main,name="no_early_reroute",reroute=False),
        *[replace(main,name=f"patience_{m}",patience=m) for m in (120,240)],
        *[replace(main,name=f"reroute_{m}",reroute_delay=m) for m in (20,30,60)],
        *[replace(main,name=f"max_delay_{m}",max_delay=m) for m in (15,60)],
        replace(main,name="compressed_turn",compress_turn=True),
        replace(main,name="no_assumed_parking",parking=False),
        replace(main,name="other_slip",closure=("1","1",3660,4140)),
        replace(main,name="clear_3",clear=3),
        replace(main,name="noon_berth",closure=("1","2",3600,4080)),
        replace(main,name="strict_outage_boundary",strict_outage=True),
        replace(main,name="Friday_Harbor_berth",closure=("10","1",3660,4140)),
        replace(main,name="Shaw_berth",closure=("18","1",3660,4140)),
        replace(main,name="Chelan_Tillikum",ships=("2","33")),
        replace(main,name="Samish_Chelan",ships=("69","2")),
        replace(main,name="day_peaks",peaks=DAY_PEAKS),
        replace(main,name="tidal_day_peaks",shape="tidal",peaks=DAY_PEAKS),
        replace(main,name="s_tier_day_peaks",shape="s_tier",peaks=DAY_PEAKS),
        replace(main,name="tidal",shape="tidal"),
        replace(main,name="s_tier",shape="s_tier"),
        Scenario("zero_tidal",shape="tidal"),
        Scenario("zero_s_tier",shape="s_tier"),
        Scenario("zero_patience_120",patience=120),
        Scenario("zero_patience_240",patience=240),
    ]
    return [*factorial,*variants]


def group_metrics(sim, label):
    results = []
    original = [g for g in sim.demand if 0<=g.entry<END and g.id not in sim.added_ids]
    extra = [g for g in sim.demand if g.id in sim.added_ids]
    relevant = sim.relevant()
    for population in ("initial","common","surge","new","all"):
        for mode in ("all",*q1.MODES):
            states, cars, waits = Counter(), Counter(), Counter()
            vehicle_wait = never_boarded = 0
            for party in relevant:
                g = party.cohort
                group = "initial" if g.entry<0 else "surge" if g.id in sim.added_ids else "common"
                if (population not in (group,"all") and not (population=="new" and group!="initial")
                    or mode not in (g.mode,"all")):
                    continue
                people = party.count*g.size
                states[party.state] += people
                waits[party.window_wait] += people
                if not party.boarded:
                    never_boarded += people
                if g.mode == "car":
                    cars[party.state] += party.count
                    vehicle_wait += party.count*party.window_wait
            total, vehicles = states.total(),cars.total()
            person_min = sum(minutes*n for minutes,n in waits.items())
            p90 = ""
            if total:
                rank = math.ceil(total*.9)
                for minutes, n in sorted(waits.items()):
                    rank -= n
                    if rank<=0:
                        p90 = minutes
                        break
            if population in {"surge","common","initial"}:
                expected = extra if population=="surge" else original
                if population=="initial":
                    modes = q1.MODES if mode=="all" else (mode,)
                    people_init = sum(row["units"]*row["people_per_unit"] for row in sim.initial_records
                                      if row["mode"] in modes)
                    cars_init = sum(row["units"] for row in sim.initial_records if row["mode"]=="car" and "car" in modes)
                    assert (total,vehicles)==(people_init,cars_init)
                else:
                    assert total==sum(g.count*g.size for g in expected if mode in (g.mode,"all"))
                    assert vehicles==sum(g.count for g in expected if g.mode=="car" and mode in ("car","all"))
            results.append({"scenario":label,"population":population,"mode":mode,"people":total,"cars":vehicles,
                            "completed_people":states["completed"],"completed_cars":cars["completed"],
                            "completion_rate":states["completed"]/total if total else "",
                            "car_completion_rate":cars["completed"]/vehicles if vehicles else "",
                            "wait_person_minutes":person_min,"wait_vehicle_minutes":vehicle_wait,
                            "wait_person_hours":person_min/60,"wait_vehicle_hours":vehicle_wait/60,
                            "mean_wait":person_min/total if total else "","p90_wait":p90,
                            "waiting_people":states["waiting"],"waiting_cars":cars["waiting"],
                            "in_transit_people":states["sailing"]+states["transfer"],
                            "in_transit_cars":cars["sailing"]+cars["transfer"],
                            "abandoned_people":states["abandoned"],"abandoned_cars":cars["abandoned"],
                            "unknown_people":states["unknown"],"unknown_cars":cars["unknown"],
                            "never_boarded_people":never_boarded})
    return results


def queue_minutes(sim):
    output = {}
    for port in q1.PORTS:
        for mode,unit in (("walk","people"),("car","people"),("car","cars")):
            delta = sim.queue_deltas[port,mode,unit]
            level = sum(n for t,n in delta.items() if t<0)
            values = []
            for t in range(END):
                level += delta[t]
                values.append(level)
            end = [p for p in sim.parties if p.state=="waiting" and p.port==port and p.cohort.mode==mode]
            values.append(sum(p.count*(1 if unit=="cars" else p.cohort.size) for p in end))
            output[port,mode,unit] = values
    return output


def shapley(values):
    """Exact integer or rational estimates before conversion for presentation."""
    return {i:sum(Fraction(math.factorial(len(s))*math.factorial(3-len(s)),24)*(values[s|{i}]-value)
                  for s,value in values.items() if i not in s) for i in FACTORS}


def factorial_report(runs):
    by_set = {frozenset(r["scenario"].factors):r for r in runs if r["scenario"].name in
              {"zero",*("".join(s) for k in range(1,5) for s in combinations(FACTORS,k))}}
    metrics = {
        "common_wait_person_min":lambda r: r["metrics"]["common","all"]["wait_person_minutes"],
        "common_unfinished":lambda r:r["metrics"]["common","all"]["people"]-r["metrics"]["common","all"]["completed_people"],
        "all_wait_person_min":lambda r:r["metrics"]["all","all"]["wait_person_minutes"],
        "all_capacity_refused_people":lambda r:r["refused"],
    }
    rows, spatial = [], []
    for name, function in metrics.items():
        values = {k:function(v) for k,v in by_set.items()}
        effects = shapley(values)
        key = frozenset
        baseline, full = values[key()],values[key(FACTORS)]
        assert sum(effects.values())==full-baseline
        dv = lambda s: values[key(s+"TY")]-values[key(s+"T")]-values[key(s+"Y")]+values[key(s)]
        db = lambda s: values[key(s+"TYB")]-values[key(s+"TY")]-values[key(s+"B")]+values[key(s)]
        rows.append({"metric":name,"zero":baseline,"full":full,"change":full-baseline,
                     **{f"phi_{k}":float(v) for k,v in effects.items()},
                     "dual_ship_interaction":dv(""),"dual_ship_given_berth_demand":dv("BC"),
                     "fleet_berth_interaction":db(""),"fleet_berth_given_demand":db("C"),
                     "total_group_interaction":full-values[key("TY")]-values[key("B")]-values[key("C")]+2*baseline})
    for metric in ("all_wait_person_min","common_wait_person_min","all_capacity_refused_people"):
        total = Counter()
        for port in q1.PORTS:
            for mode in q1.MODES:
                if metric == "all_capacity_refused_people":
                    values = {s:r["sim"].refused_by_mode_port[port,mode] for s,r in by_set.items()}
                elif metric == "common_wait_person_min":
                    values = {s:r["common_port"][port,mode] for s,r in by_set.items()}
                else:
                    values = {s:r["ledger"][port,mode,"people"] for s,r in by_set.items()}
                contributions = shapley(values)
                total.update(contributions)
                spatial.append({"metric":metric,"port":port,"mode":mode,
                                **{f"phi_{k}":float(v) for k,v in contributions.items()},
                                "change":values[frozenset(FACTORS)]-values[frozenset()]})
        assert dict(total)==shapley({s:metrics[metric](r) for s,r in by_set.items()})
    return rows, spatial


class Experiments:
    def __init__(self, legs, chains, services, profiles):
        self.legs = legs
        self.profiles = profiles
        self.blocks,self.empty,self.base,self.nominal,demand,self.q1_sim = fit_baseline(legs,chains,services,profiles)
        self.pinned = {(v.port,v.inbound,v.outbound,v.kind):s for v,s in self.base.berths}
        self.demands = {"baseline":demand}
        self.peak_cache = {}
        self.executions = {}

    def schedule(self, scenario):
        key = (tuple(sorted(scenario.stopped)),scenario.sealed,scenario.clear,scenario.compress_turn,
               scenario.max_delay,scenario.parking,scenario.notice_lead,scenario.strict_outage)
        if key not in self.executions:
            dispatcher = Dispatcher(self.blocks,self.empty,scenario)
            execution = dispatcher.run(self.pinned)
            verify_execution(execution,dispatcher)
            first_notice = min(scenario.outage_notice if scenario.stopped else END,
                               scenario.sealed[2]-scenario.notice_lead if scenario.sealed else END,
                               2880 if scenario.clear else END)
            for leg in self.legs.values():
                if START <= leg.dep < first_notice:
                    assert execution.timings.get(leg.id)==(leg.dep,leg.arr), (scenario.name,leg.id)
            self.executions[key] = execution
        return self.executions[key]

    def run(self, scenario):
        params = replace(q1.Parameters(),patience=scenario.patience)
        if scenario.shape not in self.demands:
            self.demands[scenario.shape] = q1.create_demand(self.nominal,self.profiles,replace(params,shape=scenario.shape))
        demand = self.demands[scenario.shape]
        added, arrival_audit = [], []
        if "C" in scenario.factors:
            key = scenario.shape,scenario.peaks
            if key not in self.peak_cache:
                self.peak_cache[key] = shock_arrivals(demand,self.nominal,scenario.peaks)
            added,arrival_audit = self.peak_cache[key]
        demand = [*demand,*(g for g,_ in added)]
        execution = self.schedule(scenario)
        table = executable_table(self.nominal,execution,params)
        notices = []
        if scenario.stopped:
            early = self.schedule(replace(scenario,factors=scenario.factors.replace("B",""),clear=0))
            early_table = executable_table(self.nominal,early,params)
            notices.append((scenario.outage_notice,early_table))
        if scenario.sealed:
            notice = scenario.sealed[2]-scenario.notice_lead
            before = early.timings if scenario.stopped else self.base.timings
            for leg_id, timing in before.items():
                if timing[0] < notice:
                    assert execution.timings.get(leg_id)==timing, (scenario.name,leg_id,notice)
            notices.append((notice,table))
        elif scenario.clear:
            notices.append((2880,table))
        sim = Replay(table,demand,self.profiles,params,self.nominal,scenario,notices,{g.id for g,_ in added}).run()
        q1_metrics = sim.metrics(scenario.name)
        ledger,port_stats,_,_,direction = sim.queue_analysis()
        metrics = {(r["population"],r["mode"]):r for r in group_metrics(sim,scenario.name)}
        assert metrics["all","all"]["wait_person_minutes"]==q1_metrics[6]["wait_person_minutes"]
        assert metrics["all","all"]["wait_vehicle_minutes"]==q1_metrics[6]["wait_vehicle_minutes"]
        if scenario.name=="zero":
            assert sim.window_departures==self.q1_sim.window_departures
            assert sim.initial_records==self.q1_sim.initial_records
            assert sim.connection_rows()==self.q1_sim.connection_rows()
        common_port = Counter()
        for cohort,port,mode,lo,hi,count,size in sim.episodes:
            if cohort not in sim.added_ids:
                common_port[port,mode] += max(0,min(END,hi)-max(0,lo))*count*size
        conns = sim.connection_rows()
        planned = [leg for leg in self.legs.values() if 0<=leg.dep<END]
        window = set(row["leg_id"] for row in sim.window_departures)
        cancelled = sum(f.id not in execution.timings for f in planned)
        outside = sum(f.id in execution.timings and f.id not in window for f in planned)
        delayed = sum(f.id in window and execution.timings[f.id][0]>f.dep for f in planned)
        late_minutes = sum(execution.timings[f.id][0]-f.dep for f in planned if f.id in window)
        missed = Counter()
        for r in conns:
            if r["reason"]!="caught":
                missed["all"] += r["people"]
                if r["cohort_id"] not in sim.added_ids:
                    missed["original"] += r["people"]
        population,common,total = (metrics[name,"all"] for name in ("new","common","all"))
        row = {"scenario":scenario.name,"factors":scenario.factors,"shape":scenario.shape,
               "new_people":population["people"],"new_cars":population["cars"],
               "new_completed":population["completed_people"],"completion_rate":population["completion_rate"],
               "common_completed":common["completed_people"],"common_completion_rate":common["completion_rate"],
               "new_abandoned":population["abandoned_people"],"new_waiting":population["waiting_people"],
               "new_in_transit":population["in_transit_people"],"new_completed_cars":population["completed_cars"],
               "new_wait_person_hours":population["wait_person_hours"],"all_wait_person_hours":total["wait_person_hours"],
               "all_wait_vehicle_hours":total["wait_vehicle_hours"],"new_p90":population["p90_wait"],
               "cancelled":cancelled,"delayed":delayed,"executed":len(window),"outside":outside,
               "departure_delay_min":late_minutes,"missed_connections":missed["all"],"original_missed":missed["original"],
               "first_refused_vehicles":sim.first_refused["car","new_units"],
               "first_attempt_vehicles":sim.first_attempt["car","new_units"],
               "refused_people":sum(r["people"] for r in sim.refusals),
               "refused_cars":sum(r["cars"] for r in sim.refusals),
               "forced_alight_people":sim.checks["forced_alight_people"],
               "parking_minutes":sum(max(0,min(END,v.end)-max(0,v.start)) for v,_ in execution.berths if v.kind=="mooring"),
               "changed_service_boarding_people":sum(r["people"] for r in sim.boards),
               "event_conservation_checks":sim.checks["conservation_events"],"capacity_violations":len(sim.violations)}
        return {"scenario":scenario,"execution":execution,"sim":sim,"metrics":metrics,"ledger":ledger,
                "port_stats":port_stats,"direction":direction,"summary":row,
                "common_port":common_port,"refused":row["refused_people"],"connections":conns,
                "arrival_audit":arrival_audit,"added":added}


def freeze_bin(eligible, opportunities, start, duration=60):
    for t in range(start,END-duration+1):
        if all(eligible[t:t+duration]) and any(t<=v<t+duration for v in opportunities):
            return t
    return ""


def recovery(run, baseline, legs):
    scenario = run["scenario"]
    actual, base = queue_minutes(run["sim"]),queue_minutes(baseline["sim"])
    resources_open = max(OUTAGE[1] if scenario.stopped else 0,scenario.sealed[3] if scenario.sealed else 0)
    start = max(resources_open,max(x[2] for x in scenario.peaks) if "C" in scenario.factors else 0)
    schedule = run["execution"].timings
    records = []
    for port in q1.PORTS:
        departures = [f for f in legs.values() if f.origin==port and resources_open<=f.dep<END]
        good = [f.dep for f in departures if f.id in schedule and schedule[f.id][0]==f.dep]
        bad = {f.dep for f in departures if f.id not in schedule or schedule[f.id][0]!=f.dep}
        scheduler = freeze_bin([m not in bad for m in range(END)],good,resources_open)
        for mode,unit in (("walk","people"),("car","people"),("car","cars")):
            eligible = [r["actual_min"] for r in run["sim"].window_departures if r["from_stop"]==port and
                        r["total_people"]<r["passenger_capacity"] and
                        (mode=="walk" or (r["net_vehicle"]>0 and r["leg_id"] in run["sim"].car_boardable))]
            a,b = actual[port,mode,unit],base[port,mode,unit]
            delta = [x-y for x,y in zip(a,b)]
            clear = freeze_bin([x<=0 for x in delta],eligible,start)
            records.append({"scenario":scenario.name,"port":port,"mode":mode,"unit":unit,
                            "resources_open":resources_open,"last_shock_end":start,
                            "schedule_recovered":scheduler,"queue_recovered":clear,
                            "queue_recovered_30":freeze_bin([x<=0 for x in delta],eligible,start,30),
                            "queue_recovered_120":freeze_bin([x<=0 for x in delta],eligible,start,120),
                            "queue_lag_min":clear-start if clear!="" else "",
                            "schedule_lag_min":scheduler-resources_open if scheduler!="" else "",
                            "peak_excess":max(delta),"peak_excess_min":delta.index(max(delta)),
                            "end_excess":delta[-1],"post_net_wait_min":sum(delta[start:END]),
                            "post_positive_wait_min":sum(max(x,0) for x in delta[start:END])})
    return records,actual,base


def output_csv(name, rows, fields=None):
    if not rows and fields is None:
        raise ValueError(f"Empty output {name} needs fields")
    with (OUTPUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exposure_cells(runner, disrupted, baseline):
    config = disrupted["scenario"]
    direct = set()
    for leg in runner.legs.values():
        if leg.ship in config.stopped and OUTAGE[0] <= leg.dep < OUTAGE[1]:
            direct.add(leg.id)
    if config.sealed:
        port, slip, start, end = config.sealed
        for visit, assigned in runner.base.berths:
            if visit.port == port and assigned == slip and overlap(visit.start,max(visit.start+1,visit.end),start,end):
                direct.update((visit.inbound,visit.outbound))
        direct.discard("")
    reference = {}
    for group in baseline["sim"].demand:
        hit = any(f in direct for s in group.reference for f in runner.nominal.services[s].legs)
        surge_window = "C" in config.factors and any(group.origin==p and lo<=group.entry<hi for p,lo,hi in config.peaks)
        reference[group.id] = group.origin,group.destination,group.mode,hit or surge_window
    counters = []
    for case in (baseline,disrupted):
        minutes = Counter()
        for group,_,_,lo,hi,n,size in case["sim"].episodes:
            if group in reference:
                minutes[reference[group]] += max(0,min(END,hi)-max(0,lo))*n*size
        counters.append(minutes)
    rows = []
    for cell in sorted(counters[0].keys() | counters[1].keys()):
        origin,dest,mode,hit = cell
        a,b = (counts[cell] for counts in counters)
        rows.append({"origin":origin,"destination":dest,"mode":mode,"direct_exposure":hit,
                     "baseline_wait_min":a,"disturbed_wait_min":b,"net_wait_min":b-a,
                     "positive_wait_min":max(0,b-a)})
    return rows


def execution_rows(runner, result):
    x = result["execution"]
    scenario = result["scenario"]
    for block in runner.blocks.values():
        for leg in block:
            if not (0<=leg.dep<END or leg.dep<0<=leg.arr):
                continue
            actual = x.timings.get(leg.id)
            path = []
            cur = leg.id
            while cur in x.parents and x.parents[cur] not in path:
                cur = x.parents[cur]
                path.append(cur)
            yield {"scenario":scenario.name,"leg_id":leg.id,"ship":leg.ship,
                   "vessel":runner.profiles[leg.ship]["vessel_name"],"origin":leg.origin,"destination":leg.destination,
                   "plan_depart":leg.dep,"plan_arrive":leg.arr,
                   "depart":actual[0] if actual else "","arrive":actual[1] if actual else "",
                   "outcome":"cancelled" if not actual else "delayed" if actual[0]>leg.dep else "on_time",
                   "reason":x.reasons.get(leg.id,"") if not actual or actual[0]>leg.dep else "",
                   "causal_predecessors":" ".join(path),"empty":leg.id in x.empty}


def snapshots(run, queues, base_queues):
    sim = run["sim"]
    end = sim.scenario.sealed[3] if sim.scenario.sealed else 0
    checkpoints = sorted(set(range(0,END+1,15)) | {OUTAGE[0],OUTAGE[1],end}
                         | {t for _,a,b in run["scenario"].peaks for t in (a,b)})
    rows = []
    for mode in q1.MODES:
        completed = sim.state_deltas[mode,"completed"]
        states = Counter()
        for minute in range(0,END+1):
            states["completed"] += completed[minute]
            # Counter addition discards negative entries, so preserve each signed component.
            states["in_transit"] += (sim.state_deltas[mode,"sailing"][minute]
                                     +sim.state_deltas[mode,"transfer"][minute])
            states["abandoned"] += sim.state_deltas[mode,"abandoned"][minute]
            if minute==0:
                states["in_transit"] += sum(n for target in ("sailing","transfer")
                                            for t,n in sim.state_deltas[mode,target].items() if t<0)
            if minute not in checkpoints:
                continue
            for port in q1.PORTS:
                a,b = queues[port,mode,"people"][minute],base_queues[port,mode,"people"][minute]
                rows.append({"scenario":sim.scenario.name,"minute":minute,"port":port,"mode":mode,
                             "waiting_people":a,"baseline_waiting_people":b,
                             "waiting_cars":queues[port,mode,"cars"][minute] if mode=="car" else 0,
                             "network_completed_people":states["completed"],"network_in_transit_people":states["in_transit"],
                             "network_abandoned_people":states["abandoned"]})
    return rows


def save_results(runner,runs):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases = {r["scenario"].name:r for r in runs}
    main = cases[MAIN]
    zero = cases["zero"]
    output_csv("情景总表",[r["summary"] for r in runs])
    output_csv("分群旅程账本",[m for r in runs for m in r["metrics"].values()])
    output_csv("分码头候渡与拒载",[{"scenario":r["scenario"].name,**p} for r in runs for p in r["port_stats"]])
    output_csv("峰段增量校验",[{"scenario":r["scenario"].name,**a} for r in runs for a in r["arrival_audit"]])
    output_csv("主情景新增旅程组",[{"source_cohort":source,**q1.record_cohort(g,runner.nominal)}
                               for g,source in main["added"]])
    effect,spatial = factorial_report(runs)
    output_csv("四因子交互与归因",effect)
    output_csv("分码头分群归因",spatial)
    detail = ("zero",MAIN,"Lopez","early_berth","tidal_day_peaks","s_tier_day_peaks",
              "patience_120","patience_240","no_early_reroute")
    operational_detail = (*detail,"strict_outage_boundary","Friday_Harbor_berth","Shaw_berth","Chelan_Tillikum","Samish_Chelan")
    output_csv("执行班表与根因",[row for name in operational_detail for row in execution_rows(runner,cases[name])])
    output_csv("船舶泊位履历",[
        {"scenario":name,"port":v.port,"slip":s,"ship":v.ship,"start_min":v.start,
         "end_min":v.end,"inbound":v.inbound,"outbound":v.outbound,"kind":v.kind}
        for name in operational_detail for v,s in cases[name]["execution"].berths if v.start<END and v.end>=0])
    output_csv("参考衔接与失接",[{"scenario":name,**row} for name in detail
                                 for row in cases[name]["connections"]])
    output_csv("异路线登乘明细",[{"scenario":name,**row} for name in detail
                                 for row in cases[name]["sim"].boards])
    output_csv("公告触发重选",[{"scenario":name,**row} for name in detail
                               for row in cases[name]["sim"].route_changes])
    output_csv("容量拒载明细",[{"scenario":name,**row} for name in detail
                               for row in cases[name]["sim"].refusals])
    output_csv("主情景逐班装载",main["sim"].window_departures)
    output_csv("主情景期末旅程状态",[
        {"cohort_id":p.cohort.id,"party_id":p.id,"layer":"surge" if p.cohort.id in main["sim"].added_ids
         else "initial" if p.cohort.entry<0 else "common","origin":p.cohort.origin,"destination":p.cohort.destination,
         "port":p.port,"mode":p.cohort.mode,"units":p.count,"people":p.count*p.cohort.size,
         "state":p.state,"wait_min":p.window_wait,"finished_min":p.completion,"service":p.service}
        for p in main["sim"].relevant()])

    recoveries,trajectories = [],[]
    for name in detail:
        r = cases[name]
        scenario = r["scenario"]
        if scenario.patience:
            counterpart = cases[f"zero_patience_{scenario.patience}"]
        else:
            counterpart = cases.get(f"zero_{scenario.shape}",zero)
        rows,actual,reference = recovery(r,counterpart,runner.legs)
        recoveries.extend(rows)
        trajectories.extend(snapshots(r,actual,reference))
    output_csv("恢复时钟",recoveries)
    output_csv("队列与旅程时序",trajectories)
    output_csv("主情景阶段损失",[
        {"phase":label,"start_min":lo,"end_min":hi,
         "scene_wait_person_hours":sum(sum(values[lo:hi]) for key,values in active.items() if key[-1]=="people")/60,
         "base_wait_person_hours":sum(sum(values[lo:hi]) for key,values in reference.items() if key[-1]=="people")/60}
        for active,reference in [(queue_minutes(main["sim"]),queue_minutes(zero["sim"]))]
        for label,lo,hi in (("pre_alert",0,1440),("outage",1440,2880),("before_berth",2880,3660),
                            ("berth_closed",3660,4140),("post_reopen",4140,END))])

    cells = exposure_cells(runner,main,zero)
    output_csv("跨线候渡溢出",cells)
    positive = sum(r["positive_wait_min"] for r in cells)
    other = [r for r in cells if not r["direct_exposure"]]
    output_csv("场景方向候渡",[
        {"scenario":name,"queue_port":p,"origin":o,"destination":d,"mode":m,
         "wait_person_min":w["people"],"wait_vehicle_min":w["cars"]}
        for name in detail for (p,o,d,m),w in sorted(cases[name]["direction"].items())])
    diagnostic = {"only_demand_common_completion_delta":cases["C"]["summary"]["common_completed"]-zero["summary"]["common_completed"],
                  "only_outage_refused_people_delta":cases["TY"]["refused"]-zero["refused"],
                  "other_route_positive_share":sum(r["positive_wait_min"] for r in other)/positive if positive else None,
                  "other_route_net_wait_hours":sum(r["net_wait_min"] for r in other)/60,
                  "scenario_count":len(runs),"main_closure":MAIN_CLOSURE,"main_peaks":MAIN_PEAKS,
                  "main_ships":[runner.profiles[v]["vessel_name"] for v in main["scenario"].ships],
                  "actual_first_after_outage":{
                      runner.profiles[ship]["vessel_name"]: min(
                          main["execution"].timings[f][0] for f,l in runner.legs.items()
                          if l.ship==ship and f in main["execution"].timings
                          and OUTAGE[1]<=main["execution"].timings[f][0]<END)
                      for ship in main["scenario"].ships},
                  "main_events_and_capacity_checked":main["summary"]["event_conservation_checks"],
                  "phase_recoveries":[r for r in recoveries if r["scenario"]==MAIN]}
    (OUTPUT/"运行摘要.json").write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    legs, chains, services, profiles = q1.load_network()
    runner = Experiments(legs, chains, services, profiles)
    print("Q1 berth and passenger regression passed: 287 legs, 33,484 arrivals, 32,951 completions.", flush=True)
    if args.fit_only:
        return
    runs = []
    for scenario in scenarios():
        result = runner.run(scenario)
        runs.append(result)
        r = result["summary"]
        print(scenario.name,r["cancelled"],r["delayed"],r["new_completed"],round(r["all_wait_person_hours"],1),
              r["refused_people"],r["missed_connections"],r["new_abandoned"],flush=True)
    save_results(runner,runs)


if __name__ == "__main__":
    main()
