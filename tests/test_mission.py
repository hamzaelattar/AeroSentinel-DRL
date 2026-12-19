import tempfile
import unittest
from math import sqrt
from pathlib import Path

import networkx as nx
import yaml

from environment.battery import Battery
from environment.city_generator import generate_city
from mission.charging_station import ChargingStation
from mission.mission_manager import MissionManager, MissionState
from mission.safety_manager import SafetyManager
from planning.patrol_planner import plan_patrol


A, B, C, D = (0, 0), (10, 0), (10, 10), (0, 10)
SQUARE_ROUTE = (A, B, C, D, A)


def square_graph():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(A, B, 10), (B, C, 10), (C, D, 10), (D, A, 10)])
    return graph


class BatteryTests(unittest.TestCase):
    def test_consumption_range_and_charging_units(self):
        battery = Battery(capacity_wh=10, energy_per_meter=0.2)
        self.assertEqual(battery.remaining_range, 50)
        self.assertTrue(battery.consume(15))
        self.assertAlmostEqual(battery.remaining_energy, 7)
        self.assertAlmostEqual(battery.remaining_range, 35)

        station = ChargingStation(A, altitude_m=5, power_w=360)
        self.assertAlmostEqual(station.charge(battery, 10), 1)
        self.assertEqual(battery.remaining_energy, 8)
        self.assertAlmostEqual(station.charge(battery, 100), 2)
        self.assertTrue(battery.is_full)
        self.assertFalse(battery.consume(100))
        self.assertEqual(battery.remaining_energy, 0)
        self.assertEqual(battery.remaining_range, 0)

    def test_invalid_values_and_zero_charge(self):
        with self.assertRaises(ValueError):
            Battery(10, 0)
        with self.assertRaises(ValueError):
            Battery(10, 1, initial_energy_wh=12)
        battery = Battery(10, 1, initial_energy_wh=0)
        self.assertEqual(battery.remaining_range, 0)
        with self.assertRaises(ValueError):
            battery.consume(-1)


class SafetyTests(unittest.TestCase):
    def test_dijkstra_distance_from_inside_a_street(self):
        graph = square_graph()
        isolated = (8, 1)
        graph.add_node(isolated)
        safety = SafetyManager(graph, (isolated, C, D), altitude_m=5, max_spacing_m=10, reserve_wh=2)
        plan = safety.plan_return((8, 2, 7), (A, B))

        self.assertEqual(plan.station_node, C)
        self.assertAlmostEqual(plan.distance_m, 12 + sqrt(8))
        self.assertEqual(plan.waypoints, ((8, 0, 5), (10, 0, 5), (10, 10, 5)))
        battery = Battery(20, 1)
        self.assertTrue(safety.can_reach(battery, plan.distance_m))
        self.assertFalse(safety.can_continue(battery, 4, plan.distance_m))


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.graph = square_graph()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config_path = Path(self.directory.name) / "drone.yaml"
        self.settings = {
            "battery": {"capacity_wh": 60, "energy_per_meter": 1},
            "mission": {
                "reserve_wh": 2, "patrol_altitude_m": 5, "waypoint_spacing_m": 10,
                "arrival_tolerance_m": 0.1, "charging_power_w": 3600,
            },
        }

    def make_mission(self, battery=None, stations=(A,)):
        self.config_path.write_text(yaml.safe_dump(self.settings), encoding="utf-8")
        return MissionManager(self.graph, SQUARE_ROUTE, stations, battery=battery, config_path=self.config_path)

    def arrive(self, mission, state, seconds=0):
        self.assertIsNotNone(mission.target)
        self.assertEqual(mission.update(mission.target, elapsed_seconds=seconds), state)

    def test_full_state_cycle_preserves_patrol_progress(self):
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=30))
        self.assertEqual(mission.state, MissionState.PATROL)
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.assertEqual(mission.covered_edges, {frozenset((A, B))})
        self.assertEqual(mission.coverage, 0.25)
        saved = (mission.patrol_edge_index, mission.patrol_waypoint_index, mission.patrol_target)
        self.assertEqual(mission.charging_station.node, A)
        self.assertEqual(mission.battery.remaining_energy, 20)

        self.arrive(mission, MissionState.CHARGING, seconds=100)
        self.assertEqual(mission.battery.remaining_energy, 10)
        self.arrive(mission, MissionState.CHARGING, seconds=5)
        self.assertEqual(mission.battery.remaining_energy, 15)
        self.arrive(mission, MissionState.RESUME_PATROL, seconds=100)

        self.assertTrue(mission.battery.is_full)
        self.assertEqual(mission.target, (*B, 5))
        self.arrive(mission, MissionState.PATROL)
        self.assertEqual((mission.patrol_edge_index, mission.patrol_waypoint_index, mission.patrol_target), saved)
        self.assertEqual(mission.covered_edges, {frozenset((A, B))})
        self.arrive(mission, MissionState.PATROL)
        self.assertEqual(mission.coverage, 0.5)

    def test_return_mid_street_and_resume_last_confirmed_waypoint(self):
        self.settings["mission"]["waypoint_spacing_m"] = 5
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=15))
        self.assertEqual(mission.target, (5, 0, 5))
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.assertEqual(mission.coverage, 0)
        self.assertEqual(mission.patrol_checkpoint, (5, 0, 5))
        self.assertEqual(mission.patrol_target, (10, 0, 5))
        self.arrive(mission, MissionState.CHARGING)
        self.arrive(mission, MissionState.RESUME_PATROL, seconds=100)
        self.arrive(mission, MissionState.PATROL)
        self.assertEqual(mission.target, (10, 0, 5))
        self.arrive(mission, MissionState.PATROL)
        self.assertEqual(mission.coverage, 0.25)

    def test_emergency_when_no_station_is_reachable(self):
        isolated = (30, 30)
        self.graph.add_node(isolated)
        mission = self.make_mission(stations=(isolated,))
        self.assertEqual(mission.state, MissionState.EMERGENCY)
        self.assertIsNotNone(mission.emergency_reason)
        self.assertIsNone(mission.target)
        self.assertEqual(mission.update(mission.position, 100), MissionState.EMERGENCY)

    def test_emergency_when_remaining_energy_cannot_reach_a_station(self):
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=3), stations=(C,))
        self.assertEqual(mission.state, MissionState.EMERGENCY)

    def test_emergency_after_unexpected_extra_travel_on_return(self):
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=30))
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.assertEqual(mission.update((*C, 5)), MissionState.EMERGENCY)

    def test_emergency_when_full_charge_cannot_safely_resume(self):
        mission = self.make_mission(Battery(32, 1))
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.arrive(mission, MissionState.CHARGING)
        self.arrive(mission, MissionState.EMERGENCY, seconds=100)
        self.assertEqual(mission.coverage, 0.25)

    def test_emergency_if_drone_leaves_station_while_charging(self):
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=30))
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.arrive(mission, MissionState.CHARGING)
        self.assertEqual(mission.update((2, 0, 5), 10), MissionState.EMERGENCY)

    def test_resume_can_return_again_if_energy_is_unexpectedly_low(self):
        mission = self.make_mission(Battery(60, 1, initial_energy_wh=30))
        self.arrive(mission, MissionState.RETURN_TO_CHARGE)
        self.arrive(mission, MissionState.CHARGING)
        self.arrive(mission, MissionState.RESUME_PATROL, seconds=100)
        mission.battery.consume(50)
        self.assertEqual(mission.update(mission.position), MissionState.RETURN_TO_CHARGE)
        self.assertEqual(mission.coverage, 0.25)

    def test_city_patrol_completes_and_recharges_with_default_config(self):
        city = generate_city(seed=42)
        graph = city["graph"]
        start = min(graph.nodes)
        route = plan_patrol(graph, start)
        mission = MissionManager(graph, route, (start, max(graph.nodes)))
        seen = {mission.state}
        for _ in range(1500):
            if mission.completed_patrols:
                break
            self.assertNotEqual(mission.state, MissionState.EMERGENCY, mission.emergency_reason)
            seconds = 3600 if mission.state == MissionState.CHARGING else 0
            seen.add(mission.update(mission.target, seconds))
        self.assertEqual(mission.completed_patrols, 1)
        self.assertEqual(mission.coverage, 1)
        self.assertEqual(seen, {
            MissionState.PATROL, MissionState.RETURN_TO_CHARGE, MissionState.CHARGING, MissionState.RESUME_PATROL,
        })


if __name__ == "__main__":
    unittest.main()
