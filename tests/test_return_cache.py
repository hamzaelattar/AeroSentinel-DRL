import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import yaml

from mission.mission_manager import MissionManager, MissionState
from mission.safety_manager import SafetyManager
from planning.recharge_planner import plan_recharge
from planning.waypoint_manager import route_to_waypoints


A, B, C, ISOLATED = (0, 0), (10, 0), (10, 10), (30, 30)


class ReturnCacheTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.Graph()
        self.graph.add_weighted_edges_from([(A, B, 10), (B, C, 10)])
        self.graph.add_node(ISOLATED)

    def test_cached_routes_keep_current_position_and_station_selection(self):
        cached = SafetyManager(self.graph, (A, C), 5, 4, 2, static_streets=True)
        reference = SafetyManager(self.graph, (A, C), 5, 4, 2)
        for stations in (None, (C,), (ISOLATED,), (), (C, A), (A,)):
            for position in ((0, 0, 5), (8, 2, 7), (10, 0, 5), (10, 8, 5)):
                expected = reference.plan_return(position, station_nodes=stations)
                self.assertEqual(cached.plan_return(position, station_nodes=stations), expected)
                self.assertEqual(
                    cached.return_distance(position, station_nodes=stations),
                    None if expected is None else expected.distance_m,
                )

    def test_default_honours_weight_and_connectivity_changes(self):
        safety = SafetyManager(self.graph, (C,), 5, 4, 2)
        position = (8, 0, 5)
        self.assertEqual(safety.return_distance(position, (A, B)), 12)
        self.graph[B][C]["weight"] = 20
        self.assertEqual(safety.return_distance(position, (A, B)), 22)
        self.graph.remove_edge(B, C)
        self.assertIsNone(safety.plan_return(position, (A, B)))

    def test_patrol_reuses_endpoint_routes_until_return(self):
        settings = {
            "battery": {"capacity_wh": 25, "initial_energy_wh": 15, "energy_per_meter": 1},
            "mission": {
                "static_streets": True, "reserve_wh": 2, "patrol_altitude_m": 5,
                "waypoint_spacing_m": 5, "arrival_tolerance_m": 0.1, "charging_power_w": 3600,
            },
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("mission.safety_manager.plan_recharge", wraps=plan_recharge) as search,
            patch("mission.safety_manager.route_to_waypoints", wraps=route_to_waypoints) as convert,
        ):
            path = Path(directory) / "drone.yaml"
            path.write_text(yaml.safe_dump(settings), encoding="utf-8")
            mission = MissionManager(self.graph, (A, B, A), (A,), config_path=path)
            for x in range(1, 5):
                self.assertEqual(mission.update((x, 0, 5)), MissionState.PATROL)
            convert.assert_not_called()
            self.assertEqual(mission.update((5, 0, 5)), MissionState.RETURN_TO_CHARGE)
            self.assertEqual(mission.target, (0, 0, 5))
            self.assertEqual(search.call_count, 2)
            convert.assert_called_once()
