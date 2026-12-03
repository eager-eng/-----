import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import 问题三 as q3


class FleetReschedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = q3.Network(q3.q2.Scenario("TYBC", "TYBC"))
        cls.replay = cls.net.replay(cls.net.baseline, baseline=True)

    def test_q2_replay_preserves_exact_people_vehicle_minutes_and_boarding(self):
        s = self.replay["summary"]
        self.assertAlmostEqual(s["person_hours"] * 60, 5711705)
        self.assertAlmostEqual(s["vehicle_hours"] * 60, 2358260)
        self.assertEqual((s["completed"], s["missed"], s["sailed"], s["refused_events"]), (33288, 234, 240, 7097))
        self.assertEqual(self.replay["sim"].window_departures, self.net.seed_results["sim"].window_departures)
        curves = q3.q2.queue_minutes(self.replay["sim"])
        self.assertEqual(sum(curves[p, m, "people"][2880] for p in q3.q1.PORTS for m in q3.q1.MODES), 2440)
        self.assertEqual(self.replay["sim"].boundaries[2880]["states"]["waiting_people"], 2434)

    def test_closure_rejects_occupied_slip_and_interruption_preserves_sailing(self):
        a = q3.Approach("1", "38", 3680, 3720, "a", "b")
        options = self.net.allowed_slots(a)
        self.assertTrue(options)
        self.assertTrue(all(slot.berth == "1" for option in options for slot in option))
        path = self.net.baseline_paths[1]
        boundary = next(f for f in path if f.dep < 1440 < f.arr)
        self.assertEqual((boundary.arr, boundary.destination), (1465, "10"))
        self.assertTrue(all(not 1440 <= f.dep < 2880 for f in path))

    def test_maximum_gap_counts_window_edges_and_no_service(self):
        self.assertEqual(q3.max_gap([], 360, 1320), 960)
        self.assertEqual(q3.max_gap([600], 360, 1320), 720)
        self.assertEqual(q3.max_gap([600, 1000, 1200], 360, 1320), 400)

    def test_frozen_four_ship_calendar_feasible_in_column_model(self):
        options = tuple((self.net.column(path, ("seed",)),) for path in self.net.baseline_paths)
        schedule = q3.Scheduler(self.net, options, "A")
        candidates, log = schedule.solve(1, 5)
        self.assertEqual(log[0]["status"], 0)
        self.assertEqual(candidates[0].paths, self.net.baseline_paths)
        self.assertEqual(q3.audit_berths(self.net, candidates[0])["resource_conflicts"], 0)

    def test_original_group_accounting_closes_wait_difference(self):
        deltas = q3.compare(self.replay, self.replay)
        self.assertTrue(deltas)
        self.assertTrue(all(r["delta_person_minutes"] == 0 and r["delta_completed"] == 0 for r in deltas))


if __name__ == "__main__":
    unittest.main()
