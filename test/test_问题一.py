import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from 问题一 import (
    Cohort, Leg, Parameters, Service, Simulation, Timetable, aggregate_run,
    delay_graph, propagate, reference_wait_minutes,
)


def profile(passengers, vehicles):
    return {"A":{"vessel_name":"A","vesselwatch_max_passengers":str(passengers),
                 "vesselwatch_max_vehicles":str(vehicles)}}


class FerryRules(unittest.TestCase):
    def test_whole_car_party_is_retained(self):
        leg = Leg("one","A","1","13",100,140)
        service = Service("one","1","13",("one",),"allowed",False)
        car = Cohort(1,"1","13",30,"car",3,1)
        walk = Cohort(2,"1","13",30,"walk",1,1)
        p=Parameters()
        run=Simulation(Timetable({"one":leg},{"one":service},p),[car,walk],profile(2,1),p).run()
        result,*_=aggregate_run(run,"test")
        self.assertEqual(result[0]["completed_people"],1)
        self.assertEqual(result[0]["waiting_vehicles"],1)
        self.assertEqual(run.window_departures[0]["pax_people"],3)
        self.assertEqual(len(run.violations),0)

    def test_tie_only_affects_shared_passenger_capacity(self):
        leg = Leg("one","A","1","13",100,140)
        service = Service("one","1","13",("one",),"allowed",False)
        groups = [Cohort(1,"1","13",30,"car",2,1),Cohort(2,"1","13",30,"walk",1,1)]
        p=Parameters()
        def run(config):
            return Simulation(Timetable({"one":leg},{"one":service},config),groups,profile(2,1),config).run().metrics("test")
        self.assertEqual(run(p)[1]["completed_people"],1)
        self.assertEqual(run(replace(p,cars_first=True))[2]["completed_vehicles"],1)

    def test_through_vehicle_never_uses_a_second_boarding(self):
        first, second = Leg("a","A","10","13",100,130),Leg("b","A","13","1",150,180)
        services = {"s":Service("s","10","1",("a","b"),"allowed",False),
                    "b":Service("b","13","1",("b",),"allowed",False)}
        parties=[Cohort(1,"10","1",30,"car",2,1),Cohort(2,"13","1",110,"car",1,1)]
        p=Parameters()
        run=Simulation(Timetable({"a":first,"b":second},services,p),parties,profile(3,1),p).run()
        result,*_=aggregate_run(run,"test")
        self.assertEqual(result[0]["completed_people"],2)
        self.assertEqual(run.window_departures[1]["net_vehicle"],0)
        self.assertEqual(run.window_departures[1]["continuing_vehicles"],1)
        self.assertEqual(run.window_departures[1]["vehicle_vehicles"],1)

    def test_cross_ship_passenger_connection_does_not_delay_the_next_vessel(self):
        a,b,c=Leg("a","A","1","13",20,60),Leg("b","A","13","15",70,95),Leg("c","B","13","10",80,120)
        graph=delay_graph({leg.id:leg for leg in (a,b,c)},{"A":[a,b],"B":[c]})
        zero=propagate(graph)
        delayed=propagate(graph,("a","dep"),15)
        self.assertEqual(delayed["b","dep"]-zero["b","dep"],5)
        self.assertEqual(delayed["c","dep"],zero["c","dep"])
        self.assertTrue(zero["a","arr"]+10 <= 75 < delayed["a","arr"]+10)

    def test_reference_wait_clips_each_queue_and_excludes_transfer_movement(self):
        a = Leg("a","A","1","13",20,60)
        b = Leg("b","B","13","10",100,120)
        table = Timetable({"a":a,"b":b}, {
            "a":Service("a","1","13",("a",),"allowed",False),
            "b":Service("b","13","10",("b",),"allowed",False),
        }, Parameters())
        group = Cohort(1,"1","10",-15,"walk",1,1,reference=("a","b"))
        self.assertEqual(reference_wait_minutes(group,table,0,90),40)
        self.assertEqual(reference_wait_minutes(group,table,0,120),50)
        self.assertIsNone(reference_wait_minutes(replace(group,reference=()),table,0,90))


if __name__ == "__main__":
    unittest.main()
