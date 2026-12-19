import unittest
from collections import Counter
from itertools import pairwise
from math import dist

import networkx as nx

from environment.city_generator import generate_city
from planning.patrol_planner import plan_patrol
from planning.recharge_planner import plan_recharge
from planning.street_graph import route_cost
from planning.waypoint_manager import route_to_waypoints


class PatrolPlannerTests(unittest.TestCase):
    def test_patrol_covers_every_street_without_modifying_the_city_graph(self):
        for seed in (0, 17, 42, 97):
            with self.subTest(seed=seed):
                city = generate_city(seed=seed)
                graph = city["graph"]
                original = graph.copy()
                start = next(iter(graph))
                route = plan_patrol(graph, start)

                self.assertEqual(route[0], start)
                self.assertEqual(route[-1], start)
                self.assertEqual({frozenset(edge) for edge in pairwise(route)},
                                 {frozenset(edge) for edge in graph.edges})
                self.assertTrue(nx.utils.graphs_equal(graph, original))

                waypoints = route_to_waypoints(route, altitude=12, max_spacing=8)
                self.assertEqual(waypoints[0], waypoints[-1])
                self.assertTrue(all(city["road_mask"][int(y), int(x)] for x, y, _ in waypoints))

    def test_patrol_repeats_the_cheapest_weighted_path(self):
        graph = nx.Graph()
        graph.add_weighted_edges_from([
            ("a", "b", 10), ("a", "c", 1), ("c", "b", 1), ("a", "d", 3), ("d", "b", 3),
        ])
        route = plan_patrol(graph, "a")
        traversals = Counter(frozenset(edge) for edge in pairwise(route))

        self.assertEqual(route_cost(graph, route), 20)
        self.assertEqual(traversals[frozenset(("a", "b"))], 1)
        self.assertEqual(traversals[frozenset(("a", "c"))], 2)
        self.assertEqual(traversals[frozenset(("c", "b"))], 2)

    def test_patrol_uses_minimum_weight_pairing_for_four_odd_nodes(self):
        graph = nx.Graph()
        graph.add_weighted_edges_from([
            ("a", "b", 1), ("b", "c", 1), ("c", "d", 1), ("d", "a", 1),
            ("a", "c", 8), ("b", "d", 8),
        ])
        self.assertEqual(route_cost(graph, plan_patrol(graph, "c")), 22)

    def test_eulerian_streets_do_not_need_repeated_traversals(self):
        graph = nx.cycle_graph(4)
        nx.set_edge_attributes(graph, 1, "weight")
        route = plan_patrol(graph, 2)
        self.assertEqual(route_cost(graph, route), 4)
        self.assertEqual(route[0], route[-1])


class RechargePlannerTests(unittest.TestCase):
    def test_dijkstra_selects_the_cheapest_reachable_station(self):
        graph = nx.Graph()
        graph.add_weighted_edges_from([
            ("start", "next", 2), ("next", "station_a", 3), ("start", "station_b", 10),
        ])
        graph.add_node("isolated_station")
        route = plan_recharge(graph, "start", ("isolated_station", "station_a", "station_b"))

        self.assertEqual(route, ("start", "next", "station_a"))
        self.assertEqual(route_cost(graph, route), 5)
        self.assertEqual(plan_recharge(graph, "station_a", ("station_a",)), ("station_a",))
        with self.assertRaises(nx.NetworkXNoPath):
            plan_recharge(graph, "start", ("isolated_station",))


class WaypointTests(unittest.TestCase):
    def test_waypoints_space_long_legs_without_cutting_intersection_turns(self):
        route = ((2, 3), (14, 3), (14, 7))
        waypoints = route_to_waypoints(route, altitude=10, max_spacing=5)

        self.assertEqual(waypoints, ((2, 3, 10), (6, 3, 10), (10, 3, 10), (14, 3, 10), (14, 7, 10)))
        self.assertTrue(all(dist(a, b) <= 5 for a, b in pairwise(waypoints)))
        self.assertEqual(route_to_waypoints(route, altitude=10), tuple((*node, 10) for node in route))
        with self.assertRaises(ValueError):
            route_to_waypoints(route, altitude=10, max_spacing=0)
