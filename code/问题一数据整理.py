"""核验 Q1 的车辆拥挤指南与共用参考班表的匹配范围。"""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / 'outputs' / '五问共用准备'
OUTPUT = ROOT / 'outputs' / '问题一准备'
WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')


def main():
    with (OUTPUT / '2026夏季车辆拥挤档位.csv').open(newline='', encoding='utf-8-sig') as stream:
        guide = list(csv.DictReader(stream))
    ratings = {
        (row['origin_stop_id'], row['weekday'], row['scheduled_departure_local']): row['vehicle_fill_category']
        for row in guide
    }
    rating_counts = Counter(ratings.values())
    if len(ratings) != len(guide) or rating_counts.keys() - {'UF', 'SF', 'OF', 'LF', 'no_sailing_in_guide'}:
        raise ValueError('车辆拥挤指南存在重复记录或无法识别的档位')
    matched = Counter()
    with (COMMON / '96小时计划物理航段.csv').open(newline='', encoding='utf-8-sig') as stream:
        for sailing in csv.DictReader(stream):
            if int(sailing['elapsed_departure_min']) < 0:
                continue
            departure = datetime.fromisoformat(sailing['reference_departure'])
            key = (sailing['from_stop'], WEEKDAYS[departure.weekday()], departure.strftime('%H:%M'))
            matched[ratings.get(key, 'unlisted')] += 1
    audit = {
        'guide_cells_by_rating': dict(sorted(rating_counts.items())),
        'window_legs_by_exact_origin_weekday_time_match': dict(sorted(matched.items())),
        'match_basis': 'descriptive vehicle fill rating at published departure; no demand or destination inference',
    }
    (OUTPUT / '车辆档位匹配摘要.json').write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
