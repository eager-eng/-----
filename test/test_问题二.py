import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import 问题一 as q1
import 问题二 as q2


class DisruptionReplayTests(unittest.TestCase):
    def test_outage_preserves_departed_leg_and_blocks_new_departures(self):
        a = q1.Leg("a","33","13","1",1400,1445)
        b = q1.Leg("b","33","1","13",1500,1545)
        c = q1.Leg("c","33","1","13",2900,2945)
        dispatcher = q2.Dispatcher({"33":[a,b,c]},set(),q2.Scenario("test","T"))
        actual = dispatcher.run()
        q2.verify_execution(actual,dispatcher)
        self.assertEqual(actual.timings,{"a":(1400,1445),"c":(2900,2945)})
        self.assertEqual(actual.reasons["b"],"vessel_outage")
        self.assertTrue(any(v.kind=="mooring" and v.port=="1" for v,_ in actual.berths))

    def test_single_berth_closure_keeps_ship_at_last_valid_port(self):
        a = q1.Leg("a","38","1","13",3680,3720)
        b = q1.Leg("b","38","13","1",3730,3770)
        c = q1.Leg("c","38","1","10",3780,3820)
        dispatcher = q2.Dispatcher({"38":[a,b,c]},set(),q2.Scenario("test","B",closure=("13","1",3660,4140)))
        actual = dispatcher.run()
        q2.verify_execution(actual,dispatcher)
        self.assertEqual(actual.timings,{"c":(3780,3820)})
        self.assertEqual(actual.reasons["a"],"berth_closure")
        self.assertEqual(actual.reasons["b"],"vessel_out_of_position")

    def test_onboard_party_alights_at_last_operated_stop(self):
        a = q1.Leg("a","33","1","13",1400,1445)
        b = q1.Leg("b","33","13","10",1460,1500)
        service = q1.Service("through","1","10",("a","b"),"allowed",False)
        params = q1.Parameters()
        nominal = q1.Timetable({"a":a,"b":b},{"through":service},params)
        execution = q2.Execution({"a":(1400,1445)},{"b":"vessel_outage"},{},[],set())
        table = q2.executable_table(nominal,execution,params)
        demand = [q1.Cohort(1,"1","10",1370,"walk",1,7,reference=("through",))]
        profiles = {"33":{"vessel_name":"Tillikum","vesselwatch_max_passengers":200,"vesselwatch_max_vehicles":80}}
        sim = q2.Replay(table,demand,profiles,params,nominal,q2.Scenario("test","T"),[(1440,table)],set()).run()
        self.assertEqual(sim.checks["forced_alight_people"],7)
        self.assertEqual([(p.cohort.id,p.port,p.count,p.state) for p in sim.relevant()],[(1,"13",7,"waiting")])

    def test_cancelled_booking_releases_on_first_arrival_after_notice(self):
        a = q1.Leg("a","33","1","10",1500,1540)
        b = q1.Leg("b","38","1","10",1600,1640)
        services = {leg.id:q1.Service(leg.id,"1","10",(leg.id,),"allowed",True) for leg in (a,b)}
        params = q1.Parameters()
        nominal = q1.Timetable({"a":a,"b":b},services,params)
        execution = q2.Execution({"b":(1600,1640)},{"a":"vessel_outage"},{},[],set())
        table = q2.executable_table(nominal,execution,params)
        group = q1.Cohort(1,"1","10",1450,"car",2,3,booking="a",reference=("a",))
        profiles = {v:{"vessel_name":v,"vesselwatch_max_passengers":40,"vesselwatch_max_vehicles":30}
                    for v in ("33","38")}
        sim = q2.Replay(table,[group],profiles,params,nominal,q2.Scenario("test","T"),[(1440,table)],set()).run()
        self.assertEqual(sim.counts["completed","cars"],3)
        self.assertEqual(sim.window_departures[0]["new_reserved_vehicles"],0)

    def test_recovery_needs_full_duration_and_a_service_opportunity(self):
        all_clear = [True]*q2.END
        self.assertEqual(q2.freeze_bin(all_clear,[],q2.END-120),"")
        self.assertEqual(q2.freeze_bin(all_clear,[q2.END-30],q2.END-30),"")
        self.assertEqual(q2.freeze_bin(all_clear,[q2.END-30],q2.END-60),q2.END-60)

    def test_shapley_closure_with_a_double_outage_interaction(self):
        from itertools import combinations
        sets = [frozenset(s) for k in range(5) for s in combinations(q2.FACTORS,k)]
        values = {s:3*len(s)+8*({"T","Y"}<=s) for s in sets}
        self.assertEqual(q2.shapley(values),{"T":7,"Y":7,"B":3,"C":3})


if __name__ == "__main__":
    unittest.main()
