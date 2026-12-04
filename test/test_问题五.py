import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import 问题五 as q5


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.key = "18","car"
        self.cell = 2,"18","1","walk"
        self.base = {"wait":100_000,"groups":{self.key:1000},"demand":{self.key:20},
                     "cells":{self.cell},"missed":100}

    def test_small_community_can_fail_even_if_network_passes(self):
        change = {**self.base,"wait":100_301,"groups":{self.key:1301}}
        self.assertEqual(q5.guard(change,self.base,q5.Config()),"group_wait:18:car")
        self.assertEqual(q5.guard(change,self.base,q5.Config(group_guard=None)),"")
        self.assertEqual(q5.guard(change,self.base,q5.Config(net_guard=0)),"network_wait")

    def test_low_baseline_absolute_allowance_and_coverage(self):
        base = {**self.base,"groups":{self.key:0}}
        self.assertEqual(q5.guard({**base,"groups":{self.key:300}},base,q5.Config()),"")
        self.assertEqual(q5.guard({**base,"groups":{self.key:301}},base,q5.Config()),"group_wait:18:car")
        self.assertEqual(q5.guard({**base,"cells":set()},base,q5.Config()),"protected_halfday")

    def test_quote_gate_counts_only_paired_time_difference(self):
        baseline = {"g1":360,"g2":600}
        candidate = {"g1":60,"g2":120}
        money = q5.quote_record([(baseline,candidate)],80,best_alternative=20)
        self.assertEqual(money,{"v1":100,"v2":160,"nb1":20,"nb2":80,"switching":140})

    def test_same_observations_until_notice(self):
        case=q5.Scenario("base")
        other=replace(case,name="changed",repair=(30,36),rate=50,closed=False)
        self.assertEqual(
            {k:v for k,v in q5.information_events(case).items() if k<2160},
            {k:v for k,v in q5.information_events(other).items() if k<2160},
        )


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = q5.Network()

    def test_scenario_never_changes_common_warmup_or_first_observation(self):
        profile,_ = self.net.actual_demand(q5.Scenario("baseline"))
        changed,_ = self.net.actual_demand(q5.Scenario("different",shape="tidal",rate=50,peak="wide"))
        self.assertEqual([g for g in profile if g.entry<=q5.START],
                         [g for g in changed if g.entry<=q5.START])

    def test_fork_conserves_state_and_does_not_mutate_live_queue(self):
        sim=q5.Replay(self.net,q5.q1.Parameters())
        stream=q5.Stream(self.net.profile("baseline"))
        stream.deliver(sim,q5.START)
        live_state = dict(sim.counts),self.net.normal.timings.copy()
        clone = sim.copy_visible()
        self.assertEqual(clone.counts,sim.counts)
        self.assertFalse(any(item[3]=="entry" for item in clone.events))
        clone.run_until(q5.START+25)
        self.assertEqual((dict(sim.counts),self.net.normal.timings),live_state)

    def test_initial_safety_schedule_preserves_executed_departures(self):
        info=q5.Information(q5.START,("outage",),(2880,2880),(False,False))
        intent=q5.Intent("initial",self.net.raw)
        plan=self.net.physical(intent,None,info)
        self.assertIsNotNone(plan)
        for ended, original in zip(plan.paths,self.net.raw):
            self.assertEqual([x for x in ended if x.dep<q5.START],[x for x in original if x.dep<q5.START])
            if ended[0].ship in q5.SHIPS:
                self.assertFalse(any(q5.START<=x.dep<2880 for x in ended))


if __name__=="__main__":
    unittest.main()
