from enum import Enum
from itertools import pairwise
from math import dist, isfinite
from pathlib import Path

import yaml

from environment.battery import Battery
from mission.charging_station import ChargingStation
from mission.safety_manager import SafetyManager
from planning.waypoint_manager import route_to_waypoints


class MissionState(str, Enum):
    PATROL = "PATROL"
    RETURN_TO_CHARGE = "RETURN_TO_CHARGE"
    CHARGING = "CHARGING"
    RESUME_PATROL = "RESUME_PATROL"
    EMERGENCY = "EMERGENCY"


class MissionManager:
    """Manage battery and navigation targets independently of the flight controller."""

    def __init__(self, graph, patrol_route, station_nodes, battery=None, config_path=None):
        if config_path is None:
            config_path = Path(__file__).resolve().parents[1] / "configs" / "drone.yaml"
        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        settings = config["mission"]

        self.graph = graph
        self.patrol_route = tuple(patrol_route)
        if len(self.patrol_route) < 2 or self.patrol_route[0] != self.patrol_route[-1]:
            raise ValueError("The patrol route must be a closed circuit.")
        for start, end in pairwise(self.patrol_route):
            if start == end or not graph.has_edge(start, end):
                raise ValueError("The patrol route must follow nonzero street edges.")

        self.battery = Battery(**config["battery"]) if battery is None else battery
        altitude = settings["patrol_altitude_m"]
        spacing = settings["waypoint_spacing_m"]
        self.arrival_tolerance = settings["arrival_tolerance_m"]
        self.policy_altitude = config.get("flight", {}).get("policy_altitude", False)
        if not isfinite(self.arrival_tolerance) or self.arrival_tolerance <= 0:
            raise ValueError("Arrival tolerance must be finite and positive.")

        self.stations = {
            node: ChargingStation(node, altitude, settings["charging_power_w"])
            for node in station_nodes
        }
        if any(node not in graph for node in self.stations):
            raise ValueError("Every charging station must be a graph intersection.")

        self.safety = SafetyManager(
            graph, self.stations, altitude, spacing, settings["reserve_wh"],
            static_streets=settings.get("static_streets", False),
        )
        self._patrol_legs = tuple(
            route_to_waypoints((start, end), altitude, spacing)
            for start, end in pairwise(self.patrol_route)
        )
        self.start_position = self._patrol_legs[0][0]
        self.position = self.start_position
        self.state = MissionState.PATROL
        self.emergency_reason = None

        self.patrol_edge_index = 0
        self.patrol_waypoint_index = 1
        self.covered_edges = set()
        self.completed_patrols = 0

        self._station = None
        self._transit_waypoints = ()
        self._transit_index = 0
        self._resume_patrol_distance = 0.0
        self._authorize_patrol()

    @property
    def coverage(self):
        """Fraction of the original street graph covered during patrol."""
        return len(self.covered_edges) / self.graph.number_of_edges()

    @property
    def current_street(self):
        index = self.patrol_edge_index
        return self.patrol_route[index], self.patrol_route[index + 1]

    @property
    def patrol_target(self):
        return self._patrol_legs[self.patrol_edge_index][self.patrol_waypoint_index]

    @property
    def patrol_checkpoint(self):
        """Last confirmed point on the interrupted patrol leg."""
        return self._patrol_legs[self.patrol_edge_index][self.patrol_waypoint_index - 1]

    @property
    def target(self):
        """Current 3D navigation target, or None when the mission is in emergency."""
        if self.state == MissionState.PATROL:
            return self.patrol_target
        if self.state in (MissionState.RETURN_TO_CHARGE, MissionState.RESUME_PATROL):
            return self._transit_waypoints[self._transit_index]
        if self.state == MissionState.CHARGING:
            return self._station.position
        return None

    @property
    def charging_station(self):
        return self._station

    def patrol_distance(self):
        # Only patrol waypoints allow overflight. Docking and transit stay fully 3D.
        if self.policy_altitude:
            return dist(self.position[:2], self.patrol_target[:2])
        return dist(self.position, self.patrol_target)

    def _arrived(self, waypoint):
        return dist(self.position, waypoint) <= self.arrival_tolerance

    def _emergency(self, reason):
        self.emergency_reason = reason
        self.state = MissionState.EMERGENCY

    def _advance_patrol(self):
        self.patrol_waypoint_index += 1
        if self.patrol_waypoint_index == len(self._patrol_legs[self.patrol_edge_index]):
            self.covered_edges.add(frozenset(self.current_street))
            self.patrol_edge_index += 1
            self.patrol_waypoint_index = 1
            if self.patrol_edge_index == len(self._patrol_legs):
                self.completed_patrols += 1
                self.patrol_edge_index = 0

    def _set_transit(self, state, waypoints):
        self._transit_waypoints = tuple(waypoints)
        self._transit_index = 0
        while self._transit_index < len(self._transit_waypoints) - 1 and self._arrived(self._transit_waypoints[self._transit_index]):
            self._transit_index += 1
        self.state = state

    def _begin_return(self, plan):
        if plan is None or not self.safety.can_reach(self.battery, plan.distance_m):
            self._emergency("No charging station can be reached with the remaining energy.")
            return
        self._station = self.stations[plan.station_node]
        self._set_transit(MissionState.RETURN_TO_CHARGE, plan.waypoints)

    def _authorize_patrol(self):
        return_now = self.safety.return_distance(self.position, self.current_street)
        if return_now is None or not self.safety.can_reach(self.battery, return_now):
            self._emergency("No charging station can be reached with the remaining energy.")
            return

        return_after = self.safety.return_distance(self.patrol_target, self.current_street)
        if return_after is None or not self.safety.can_continue(
            self.battery, dist(self.position, self.patrol_target), return_after,
        ):
            self._begin_return(self.safety.plan_return(self.position, self.current_street))

    def _begin_resume(self):
        # Fly back to the last confirmed patrol waypoint via the existing street graph.
        checkpoint_to_station = self.safety.plan_return(
            self.patrol_checkpoint, self.current_street, (self._station.node,),
        )
        return_after = self.safety.plan_return(self.patrol_target, self.current_street)
        if checkpoint_to_station is None or return_after is None:
            self._emergency("The interrupted patrol can no longer be reached safely.")
            return

        self._resume_patrol_distance = dist(self.patrol_checkpoint, self.patrol_target) + return_after.distance_m
        resume_distance = dist(self.position, self._station.position) + checkpoint_to_station.distance_m
        if not self.safety.can_continue(self.battery, resume_distance, self._resume_patrol_distance):
            self._emergency("A full battery cannot safely resume the interrupted patrol.")
            return

        self._set_transit(MissionState.RESUME_PATROL, reversed(checkpoint_to_station.waypoints))

    def _remaining_transit_distance(self):
        pending = self._transit_waypoints[self._transit_index:]
        return dist(self.position, pending[0]) + sum(dist(a, b) for a, b in pairwise(pending))

    def _update_transit(self):
        if self._arrived(self.target):
            self._transit_index += 1
            if self._transit_index == len(self._transit_waypoints):
                if self.state == MissionState.RETURN_TO_CHARGE:
                    self.state = MissionState.CHARGING
                else:
                    self.state = MissionState.PATROL
                    self._station = None
                    self._authorize_patrol()
                return

        remaining = self._remaining_transit_distance()
        if self.state == MissionState.RETURN_TO_CHARGE:
            if not self.safety.can_reach(self.battery, remaining):
                self._begin_return(self.safety.plan_return(self.position))
        elif not self.safety.can_continue(self.battery, remaining, self._resume_patrol_distance):
            # Additional travel during the detour can consume the reserved energy.
            self._begin_return(self.safety.plan_return(self.position))

    def update(self, position, elapsed_seconds=0.0):
        """Process measured 3D motion or elapsed charging time, then update the target."""
        position = tuple(position)
        if len(position) != 3 or not all(isfinite(value) for value in position):
            raise ValueError("Position must contain three finite coordinates.")
        if not isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Elapsed time must be finite and nonnegative.")

        if self.state == MissionState.EMERGENCY:
            return self.state

        travelled = dist(self.position, position)
        self.position = position
        if self.state == MissionState.CHARGING:
            if not self._arrived(self._station.position):
                self._emergency("The drone moved away from the charging station.")
            else:
                self._station.charge(self.battery, elapsed_seconds)
                if self.battery.is_full:
                    self._begin_resume()
            return self.state

        if not self.battery.consume(travelled):
            self._emergency("Battery energy was exhausted during flight.")
        elif self.state == MissionState.PATROL:
            if self.patrol_distance() <= self.arrival_tolerance:
                self._advance_patrol()
            self._authorize_patrol()
        else:
            self._update_transit()
        return self.state
