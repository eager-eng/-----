"""整理五问共用的公开计划班表与运营证据。"""

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEED = ROOT / '题目' / '五问共用资料' / 'WSF_GTFS_20260808.zip'
OUTPUT = ROOT / 'outputs' / '五问共用准备'
STOP_IDS = {'1', '10', '13', '15', '18'}
PACIFIC_SUMMER = timezone(timedelta(hours=-7))
START = datetime(2026, 8, 21, tzinfo=PACIFIC_SUMMER)
END = START + timedelta(hours=96)
CONTEST_START = datetime(2027, 8, 20, tzinfo=PACIFIC_SUMMER)
WEEKDAYS = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')
# WSF Terminal Design Manual M 3082.06, Exhibit 330-5 lists the same class
# categories for all five terminals in STOP_IDS.
DESIGN_USE_CATEGORIES = {'Super': 'I', 'Olympic': 'I', 'Issaquah': 'I', 'Evergreen State': 'II'}


@dataclass(frozen=True)
class Sailing:
    trip_id: str
    route_id: str
    block_id: str
    service_date: str
    origin: str
    destination: str
    departure: datetime
    arrival: datetime


def read_table(archive, name):
    with archive.open(name + '.txt') as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))


def local_time(service_day, gtfs_time):
    hours, minutes, seconds = (int(value) for value in gtfs_time.split(':'))
    return service_day + timedelta(hours=hours, minutes=minutes, seconds=seconds)


def read_sailings(archive, stop_ids=STOP_IDS, day_offsets=range(-1, 5)):
    service_days = {}
    for offset in day_offsets:
        day = START + timedelta(days=offset)
        service_days[day.strftime('%Y%m%d')] = day

    calendar = {row['service_id']: row for row in read_table(archive, 'calendar')}
    for service_id, day in service_days.items():
        row = calendar[service_id]
        if not (row['start_date'] <= service_id <= row['end_date'] and row[WEEKDAYS[day.weekday()]] == '1'):
            raise ValueError(f'档案日历不支持 {service_id}')

    trips = {row['trip_id']: row for row in read_table(archive, 'trips') if row['service_id'] in service_days}
    stop_times = defaultdict(list)
    for row in read_table(archive, 'stop_times'):
        if row['trip_id'] in trips:
            stop_times[row['trip_id']].append(row)

    groups = defaultdict(list)
    for trip_id, rows in stop_times.items():
        if stop_ids is not None and not {row['stop_id'] for row in rows} <= stop_ids:
            continue
        if len(rows) != 2:
            raise ValueError(f'窗口数据应为成对码头记录，需复核 {trip_id}')
        origin, destination = sorted(rows, key=lambda row: int(row['stop_sequence']))
        trip = trips[trip_id]
        day = service_days[trip['service_id']]
        sailing = Sailing(trip_id, trip['route_id'], trip['block_id'], trip['service_id'],
                         origin['stop_id'], destination['stop_id'],
                         local_time(day, origin['departure_time']),
                         local_time(day, destination['arrival_time']))
        if sailing.arrival <= sailing.departure or not sailing.block_id:
            raise ValueError(f'配船编码或时间顺序错误 {trip_id}')
        groups[(sailing.service_date, sailing.block_id)].append(sailing)
    return groups


def separate_segments(groups):
    # 同船同日的 OD 直达记录可覆盖多次停靠。只有原始时刻存在精确的
    # 中间接续证据时，才将其从物理航段移至同船跨站记录。
    segments_by_block = defaultdict(list)
    through_candidates = []
    for (_, block_id), sailings in groups.items():
        starts = defaultdict(list)
        ends = defaultdict(list)
        for sailing in sailings:
            starts[(sailing.origin, sailing.departure)].append(sailing)
            ends[(sailing.destination, sailing.arrival)].append(sailing)
        for sailing in sailings:
            if any(first.destination == last.origin
                   and first.destination not in {sailing.origin, sailing.destination}
                   and first.arrival <= last.departure
                   for first in starts[(sailing.origin, sailing.departure)]
                   for last in ends[(sailing.destination, sailing.arrival)]):
                through_candidates.append(sailing)
            else:
                segments_by_block[block_id].append(sailing)

    for block_segments in segments_by_block.values():
        block_segments.sort(key=lambda sailing: sailing.departure)
    return segments_by_block, through_candidates


def overlaps_window(sailing):
    return sailing.departure < END and sailing.arrival > START


def validate_through_paths(through, by_block):
    for record in through:
        candidates = [segment for segment in by_block[record.block_id]
                      if record.departure <= segment.departure and segment.arrival <= record.arrival]
        if (len(candidates) < 2 or candidates[0].origin != record.origin
                or candidates[0].departure != record.departure
                or candidates[-1].destination != record.destination or candidates[-1].arrival != record.arrival
                or any(earlier.destination != later.origin or earlier.arrival > later.departure
                       for earlier, later in zip(candidates, candidates[1:]))):
            raise ValueError(f'同船跨站记录无法由相邻计划航段复核：{record.trip_id}')


def validate_published_examples(raw, vessels):
    with (OUTPUT / '日期班表抽查.csv').open(newline='', encoding='utf-8-sig') as stream:
        examples = list(csv.DictReader(stream))
    observed = {(record.service_date, record.origin, record.destination,
                 record.departure.strftime('%H:%M'), record.arrival.strftime('%H:%M'), vessels[record.block_id])
                for record in raw}
    for row in examples:
        key = (row['service_date'], row['from_stop'], row['to_stop'],
               row['departure_local'], row['arrival_local'], row['vessel'])
        if key not in observed:
            raise ValueError(f'归档与日期班表抽查不符：{key}')
    return len(examples)


def format_sailing(sailing, vessels, path_type):
    shifted_departure = CONTEST_START + (sailing.departure - START)
    shifted_arrival = CONTEST_START + (sailing.arrival - START)
    return {
        'trip_id': sailing.trip_id, 'route_id': sailing.route_id, 'block_id': sailing.block_id,
        'service_date': sailing.service_date, 'vessel_name': vessels[sailing.block_id],
        'from_stop': sailing.origin, 'to_stop': sailing.destination,
        'reference_departure': sailing.departure.isoformat(), 'reference_arrival': sailing.arrival.isoformat(),
        'scenario_departure': shifted_departure.isoformat(), 'scenario_arrival': shifted_arrival.isoformat(),
        'elapsed_departure_min': int((sailing.departure - START).total_seconds() / 60),
        'elapsed_arrival_min': int((sailing.arrival - START).total_seconds() / 60),
        'assignment_type': path_type,
    }


def write_csv(path, rows, columns=None):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_windows(network, subnetwork_by_block, terminal_names, vessels):
    network_sailings = [sailing for rows in network.values() for sailing in rows]
    local_segments = [sailing for rows in subnetwork_by_block.values() for sailing in rows]
    neighbors = defaultdict(set)
    blocks_by_date = defaultdict(set)
    for sailing in network_sailings:
        if START <= sailing.departure < END:
            blocks_by_date[sailing.departure.date().isoformat()].add(sailing.block_id)
            neighbors[sailing.origin].add(sailing.destination)
            neighbors[sailing.destination].add(sailing.origin)

    components = []
    remaining = set(neighbors)
    while remaining:
        pending = [min(remaining)]
        component = set()
        while pending:
            stop_id = pending.pop()
            if stop_id not in component:
                component.add(stop_id)
                pending.extend(neighbors[stop_id] - component)
        remaining -= component
        components.append(sorted(terminal_names[stop_id] for stop_id in component))

    windows = []
    for start_hour in (0, 3):
        start = START + timedelta(hours=start_hour)
        end = start + timedelta(hours=96)
        boundaries = []
        for day in range(5):
            boundary = start + timedelta(days=day)
            crossings = [s for s in local_segments if s.departure < boundary < s.arrival]
            boundaries.append({
                'boundary_local': boundary.isoformat(),
                'subnetwork_crossing_legs': [
                    {'trip_id': sailing.trip_id, 'vessel': vessels[sailing.block_id],
                     'from_stop': sailing.origin, 'to_stop': sailing.destination,
                     'departure': sailing.departure.isoformat(), 'arrival': sailing.arrival.isoformat()}
                    for sailing in sorted(crossings, key=lambda sailing: sailing.departure)
                ],
                'network_crossing_raw_gtfs_blocks': sorted({
                    s.block_id for s in network_sailings if s.departure < boundary < s.arrival
                }),
            })
        windows.append({
            'start_local': start.isoformat(), 'end_local_exclusive_for_departures': end.isoformat(),
            'subnetwork_legs_departing': sum(start <= s.departure < end for s in local_segments),
            'boundaries': boundaries,
        })
    audit = {
        'count_basis': 'published GTFS schedule; blocks are not proof of physical or emergency availability',
        'network_terminal_count': len(neighbors),
        'network_raw_blocks_by_calendar_date': {day: sorted(ids) for day, ids in sorted(blocks_by_date.items())},
        'network_undirected_ferry_only_components': components,
        'windows': windows,
    }
    (OUTPUT / '范围与时窗核验.json').write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def audit_timing_and_terminal_evidence(by_block, vessel_profiles, terminal_names, gaps, turns):
    times = defaultdict(list)
    stop_counts = Counter()
    for block_id, chain in by_block.items():
        for sailing in chain:
            if not START <= sailing.departure < END:
                continue
            minutes = (sailing.arrival - sailing.departure) // timedelta(minutes=1)
            times[sailing.origin, sailing.destination].append(minutes)
            stop_counts[block_id, sailing.origin, 'departure'] += 1
            stop_counts[block_id, sailing.destination, 'arrival'] += 1

    time_summary = {(origin, destination): {
        'scheduled_leg_samples': len(minutes),
        'scheduled_sailing_min_minutes': min(minutes),
        'scheduled_sailing_max_minutes': max(minutes),
    } for (origin, destination), minutes in times.items()}
    write_csv(OUTPUT / '计划航时参考.csv', [
        {'from_stop': origin, 'to_stop': destination, 'from_terminal': terminal_names[origin],
         'to_terminal': terminal_names[destination], **sample,
         'evidence': 'scheduled_passenger_legs_not_deadhead_or_engineering_minimum'}
        for (origin, destination), sample in sorted(time_summary.items())
    ])
    write_csv(OUTPUT / '同船计划周转间隔.csv', turns)

    for gap in gaps:
        sample = time_summary.get((gap['from_stop'], gap['to_stop']), {
            'scheduled_leg_samples': 0, 'scheduled_sailing_min_minutes': '',
            'scheduled_sailing_max_minutes': '',
        })
        gap.update(sample)
        gap['passenger_capacity_credit'] = 0
        gap['working_interpretation'] = 'possible_nonrevenue_reposition_unverified'
    write_csv(OUTPUT / '船舶链缺口.csv', gaps)

    write_csv(OUTPUT / '船舶码头使用证据.csv', [
        {'block_id': block_id, 'vessel': profile['vessel_name'], 'vessel_class': profile['vessel_class'],
         'stop_id': stop_id, 'terminal': terminal_names[stop_id],
         'scheduled_departures': stop_counts[block_id, stop_id, 'departure'],
         'scheduled_arrivals': stop_counts[block_id, stop_id, 'arrival'],
         'terminal_evidence': (
             'scheduled_call' if stop_counts[block_id, stop_id, 'departure']
             or stop_counts[block_id, stop_id, 'arrival'] else 'no_scheduled_call_in_reference_window'
         ),
         'terminal_design_use_category': DESIGN_USE_CATEGORIES[profile['vessel_class']],
         'design_evidence': 'WSF TDM M 3082.06 Exhibit 330-5',
         'verified_slip_id': '', 'specific_slip_compatibility_status': 'unverified'}
        for block_id, profile in sorted(vessel_profiles.items())
        for stop_id in sorted(STOP_IDS)
    ])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '船舶容量来源表.csv').open(newline='', encoding='utf-8-sig') as stream:
        vessel_profiles = {row['block_id']: row for row in csv.DictReader(stream)}
        vessels = {block_id: row['vessel_name'] for block_id, row in vessel_profiles.items()}
    with zipfile.ZipFile(FEED) as archive:
        metadata = read_table(archive, 'feed_info')[0]
        if read_table(archive, 'agency')[0]['agency_timezone'] != 'America/Los_Angeles':
            raise ValueError('档案时区与参考窗口不符')
        network = read_sailings(archive, stop_ids=None)
        terminal_names = {row['stop_id']: row['stop_name'] for row in read_table(archive, 'stops')}
    groups = {
        key: [s for s in sailings if {s.origin, s.destination} <= STOP_IDS]
        for key, sailings in network.items()
    }

    by_block, through = separate_segments(groups)
    if by_block.keys() != vessels.keys():
        raise ValueError(f'船舶编码未全部核验：{sorted(by_block.keys() ^ vessels.keys())}')
    segments = sorted((sailing for rows in by_block.values() for sailing in rows if overlaps_window(sailing)),
                      key=lambda sailing: (sailing.departure, sailing.block_id))
    through_in_window = [sailing for sailing in through if overlaps_window(sailing)]
    raw = sorted(segments + through_in_window, key=lambda sailing: (sailing.departure, sailing.trip_id))
    through_ids = {sailing.trip_id for sailing in through}
    departures = Counter(sailing.departure.date().isoformat() for sailing in segments if sailing.departure >= START)
    if len(raw) != len({sailing.trip_id for sailing in raw}) or len(departures) != 4:
        raise ValueError('航次编号重复或参考窗口无计划记录')
    validate_through_paths(through_in_window, by_block)
    published_example_count = validate_published_examples(raw, vessels)

    gaps = []
    turns = []
    start_states = []
    for block_id, block_segments in sorted(by_block.items()):
        previous = max((sailing for sailing in block_segments if sailing.departure <= START),
                       key=lambda sailing: sailing.departure)
        start_states.append({'block_id': block_id, 'vessel_name': vessels[block_id],
                             'previous_trip_id': previous.trip_id, 'previous_end_stop': previous.destination,
                             'previous_arrival': previous.arrival.isoformat(),
                             'window_start_planned_state': 'in_transit' if previous.arrival > START else 'last_known_stop',
                             'evidence': 'scheduled_leg_inference_not_actual_berth'})
        for earlier, later in zip(block_segments, block_segments[1:]):
            if later.departure < START or earlier.arrival >= END:
                continue
            if earlier.arrival > later.departure:
                raise ValueError(f'推得的物理航段重叠：{earlier.trip_id} / {later.trip_id}')
            interval = (later.departure - earlier.arrival) // timedelta(minutes=1)
            if earlier.destination != later.origin:
                gaps.append({'block_id': block_id, 'vessel_name': vessels[block_id],
                             'previous_trip_id': earlier.trip_id, 'next_trip_id': later.trip_id,
                             'from_stop': earlier.destination, 'to_stop': later.origin,
                             'earliest_local': earlier.arrival.isoformat(),
                             'latest_local': later.departure.isoformat(),
                             'available_minutes': interval,
                             'status': 'missing_link_not_passenger_capacity'})
            else:
                turns.append({'block_id': block_id, 'vessel_name': vessels[block_id],
                              'stop_id': later.origin, 'terminal': terminal_names[later.origin],
                              'previous_trip_id': earlier.trip_id, 'next_trip_id': later.trip_id,
                              'previous_arrival_local': earlier.arrival.isoformat(),
                              'next_departure_local': later.departure.isoformat(),
                              'scheduled_interval_minutes': interval,
                              'evidence': 'scheduled_interval_not_engineering_minimum'})

    write_csv(OUTPUT / '96小时计划物理航段.csv',
              [format_sailing(sailing, vessels, 'reconstructed_physical_segment') for sailing in segments])
    write_csv(OUTPUT / '96小时原始班次OD记录.csv',
              [format_sailing(sailing, vessels, 'same_vessel_through' if sailing.trip_id in through_ids else 'single_segment')
               for sailing in raw])
    write_csv(OUTPUT / '期初计划船位.csv', start_states)
    audit_windows(network, by_block, terminal_names, vessels)
    audit_timing_and_terminal_evidence(by_block, vessel_profiles, terminal_names, gaps, turns)
    audit = {'source_sha256': hashlib.sha256(FEED.read_bytes()).hexdigest(),
             'feed_version': metadata['feed_version'], 'reference_start': START.isoformat(),
             'reference_end_exclusive': END.isoformat(), 'contest_reference_start': CONTEST_START.isoformat(),
             'terminals': sorted(STOP_IDS), 'vessels': vessels, 'od_records': len(raw),
             'kept_physical_segments': len(segments), 'identified_through_records': len(through_in_window),
             'departures_by_calendar_date': dict(departures), 'continuity_gaps': len(gaps),
             'published_examples_matched': published_example_count}
    (OUTPUT / '班表核验摘要.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
