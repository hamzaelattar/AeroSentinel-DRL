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

    def __init__(self, graph, station_nodes, altitude_m, max_spacing_m, reserve_wh, *, static_streets=False):
        if not isfinite(reserve_wh) or reserve_wh < 0:
            raise ValueError("Energy reserve must be finite and nonnegative.")
        self.graph = graph
        self.station_nodes = tuple(station_nodes)
        self.altitude_m = altitude_m
        self.max_spacing_m = max_spacing_m
        self.reserve_wh = reserve_wh
        # Opt in only for missions with fixed graph topology and edge weights.
        self._routes = {} if static_streets else None

    def _projection(self, position, street):
        start, end = street
        dx, dy = end[0] - start[0], end[1] - start[1]
        fraction = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / (dx * dx + dy * dy)
        fraction = max(0.0, min(1.0, fraction))
        projection = (start[0] + fraction * dx, start[1] + fraction * dy)
        return projection, fraction

    def _route_from(self, node, stations):
        key = (node, stations)
        if self._routes is not None and key in self._routes:
            return self._routes[key]

        try:
            path = plan_recharge(self.graph, node, stations)
            route = (path, route_cost(self.graph, path))
        except nx.NetworkXNoPath:
            route = None
        if self._routes is not None:
            self._routes[key] = route
        return route

    def _best_route(self, position, street, station_nodes):
        # Only the endpoint routes are fixed. Recompute the approach from the drone.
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
            route = self._route_from(node, stations)
            if route is None:
                continue

            path, cost = route
            distance = entry_distance + street_distance + cost
            if best is None or distance < best[0]:
                best = (distance, projection, path)

        return best

    def return_distance(self, position, street=None, station_nodes=None):
        """Check energy needs without constructing waypoints on every physics step."""
        best = self._best_route(position, street, station_nodes)
        return None if best is None else best[0]

    def plan_return(self, position, street=None, station_nodes=None):
        """Plan via either endpoint of a street, including the cost of joining its centreline."""
        best = self._best_route(position, street, station_nodes)
        if best is None:
            return None
        distance, projection, path = best
        if projection != path[0]:
            path = (projection, *path)
        waypoints = route_to_waypoints(path, self.altitude_m, self.max_spacing_m)
        return ReturnPlan(path[-1], distance, waypoints)

    def can_reach(self, battery, distance_m):
        return battery.has_energy(battery.energy_required(distance_m))

    def can_continue(self, battery, forward_distance_m, return_distance_m):
        required = battery.energy_required(forward_distance_m + return_distance_m) + self.reserve_wh
        return battery.has_energy(required)
