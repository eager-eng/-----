import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import 问题四 as q4


class CharterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.plan, cls.upstream = q4.dock_check()
        cls.base = q4.replay(cls.net, cls.plan["B"])
        cls.yard = q4.Yard(cls.net, cls.plan["B"])
        cls.pressure = q4.Pressure(cls.base)

    def test_b_replay_exact_wait_and_capacity(self):
        actual = self.base["summary"]
        self.assertEqual((actual["sailed"], actual["missed"], actual["p90"]), (248, 310, 450))
        self.assertEqual(round(actual["person_hours"] * 60), 5023662)
        self.assertEqual(self.base["sim"].window_departures, self.upstream["B"]["sim"].window_departures)

    def test_vehicle_and_passenger_docks_are_not_interchangeable(self):
        f = q4.FLEET["F"]
        p1 = q4.FLEET["P1"]
        p2 = q4.FLEET["P2"]
        self.assertEqual({b for b, a, z in self.yard.windows(f, "1")}, {"1","2"})
        self.assertEqual({b for b, a, z in self.yard.windows(p1, "1")}, {"float"})
        self.assertEqual({b for b, a, z in self.yard.windows(p2, "1")}, {"1","2"})
        self.assertTrue(all(z <= 3660 or a >= 4140 for b, a, z in self.yard.windows(f, "1") if b=="2"))

    def test_charter_chain_physical_and_passenger_audit(self):
        pool = q4.make_library(self.yard,self.pressure,q4.FLEET["P1"])
        c = max((chain for chain in pool if any(u.kind=="shuttle" for u in chain.uses)),key=lambda c:c.score)
        q4.verify_chains(self.yard,(c,))
        r=q4.replay(self.net,self.plan["B"],(c,))
        self.assertTrue(r["candidate_loads"])
        self.assertTrue(all(row["new_vehicles"]==0 for row in r["candidate_loads"]))
        self.assertEqual(r["summary"]["capacity_violations"],0)
        self.assertTrue(all(s["depart"]>s["actual_min"] for s in r["candidate_loads"]))
        self.assertGreater(r["land_hours"],0)
        self.assertTrue(any(u.kind=="shuttle" for u in c.uses))

    def test_access_capacity_and_cost_for_paired_road_service(self):
        tour=self.yard.dock(q4.FLEET["P1"],("10","1","10"),1800,5)
        self.assertEqual(len(tour.sailings),2)
        self.assertTrue(all(s.capacity==20 for s in tour.sailings))
        buses=sorted((u.start,u.end) for u in tour.uses if u.kind=="shuttle")
        self.assertLessEqual(buses[0][1],buses[1][0])
        out=tour.sailings[0]
        self.assertEqual(buses[0][0],out.arrive+5-25)

    def test_quote_gate_and_port_refusal_after_call(self):
        c=max(q4.make_library(self.yard,self.pressure,q4.FLEET["P1"]),key=lambda c:c.score)
        closed=q4.Stress("port",banned=(("P1","10","float"),))
        after,paid,action,_=q4.reuse_contract(self.net,self.plan["B"],closed,(c,))
        self.assertFalse(after)
        self.assertEqual(paid,c.price())
        self.assertIn("stay_at_base",action)
        _,before,_,_=q4.reuse_contract(self.net,self.plan["B"],closed,(c,),"before")
        self.assertEqual(before,0)
        _,paid,action,_=q4.reuse_contract(self.net,self.plan["B"],replace(closed,cap=1),(c,))
        self.assertEqual((paid,action),(0,"declined_budget"))

    def test_valuation_and_cost_crossing_use_same_physical_outcome(self):
        reference={"summary":{"person_hours":4000},"transfer_hours":0,"other_hours":0}
        candidate={"summary":{"person_hours":0},"transfer_hours":0,"other_hours":0}
        rates=q4.economics(candidate,reference,120800)
        self.assertEqual((rates["nb1"],rates["nb2"]),(-40800,39200))


if __name__ == "__main__":
    unittest.main()
