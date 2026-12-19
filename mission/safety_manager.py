from dataclasses import dataclass
from math import dist, isfinite

import networkx as nx

from planning.recharge_planner import plan_recharge
from planning.street_graph import route_cost
from planning.waypoint_manager import route_to_waypoints


@dataclass(frozen=True)
class ReturnPlan:
    station_node: tuple
    distance_m: float
    waypoints: tuple


class SafetyManager:
    """Estimate return energy from intersections or positions along streets."""

    def __init__(self, graph, station_nodes, altitude_m, max_spacing_m, reserve_wh):
        if not isfinite(reserve_wh) or reserve_wh < 0:
            raise ValueError("Energy reserve must be finite and nonnegative.")
        self.graph = graph
        self.station_nodes = tuple(station_nodes)
        self.altitude_m = altitude_m
        self.max_spacing_m = max_spacing_m
        self.reserve_wh = reserve_wh

    def _projection(self, position, street):
        start, end = street
        dx, dy = end[0] - start[0], end[1] - start[1]
        fraction = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / (dx * dx + dy * dy)
        fraction = max(0.0, min(1.0, fraction))
        projection = (start[0] + fraction * dx, start[1] + fraction * dy)
        return projection, fraction

    def plan_return(self, position, street=None, station_nodes=None):
        """Plan via either endpoint of a street, including the cost of joining its centreline."""
        stations = self.station_nodes if station_nodes is None else tuple(station_nodes)
        if not stations:
            return None
        if street is None:
            # Used during detours, when there is no active patrol street.
            street = min(self.graph.edges, key=lambda edge: dist(position[:2], self._projection(position, edge)[0]))

        projection, fraction = self._projection(position, street)
        entry_distance = dist(position, (*projection, self.altitude_m))
        start, end = street
        weight = self.graph[start][end]["weight"]
        best = None

        for node, street_distance in ((start, fraction * weight), (end, (1 - fraction) * weight)):
            try:
                path = plan_recharge(self.graph, node, stations)
            except nx.NetworkXNoPath:
                continue

            distance = entry_distance + street_distance + route_cost(self.graph, path)
            if best is None or distance < best.distance_m:
                if projection != path[0]:
                    path = (projection, *path)
                waypoints = route_to_waypoints(path, self.altitude_m, self.max_spacing_m)
                best = ReturnPlan(path[-1], distance, waypoints)

        return best

    def can_reach(self, battery, distance_m):
        return battery.has_energy(battery.energy_required(distance_m))

    def can_continue(self, battery, forward_distance_m, return_distance_m):
        required = battery.energy_required(forward_distance_m + return_distance_m) + self.reserve_wh
        return battery.has_energy(required)
