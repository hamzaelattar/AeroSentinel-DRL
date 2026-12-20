from dataclasses import dataclass
from math import atan2, isfinite, radians

import networkx as nx
import numpy as np
import yaml

from environment.battery import Battery
from environment.city_generator import generate_city
from environment.drone_env import DroneEnv
from environment.obstacles import ObstacleField
from mission.mission_manager import MissionManager
from planning.patrol_planner import plan_patrol


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    regular_city: bool
    buildings: bool
    route: str
    max_episode_steps: int
    battery_capacity_wh: float | None
    static_obstacles: int = 0
    dynamic_obstacles: int = 0
    lidar_noise_std_m: float = 0.0
    short_route_m: float | None = None
    obstacle_period_s: float | None = None
    reference_speed_m_s: float | None = None
    variation: dict | None = None
    trajectories: tuple = ()

    def __post_init__(self):
        if self.trajectories and (not self.variation or set(self.trajectories) - ObstacleField.TRAJECTORIES):
            raise ValueError("3D trajectories require variation settings and valid motion names.")
        if self.reference_speed_m_s is not None and not 0 < self.reference_speed_m_s < float("inf"):
            raise ValueError("Invalid stage reference speed.")
        if self.variation is not None:
            variation = self.variation
            for key in ("radius_m", "height_above_route_m"):
                low, high = variation[key]
                if not 0 < low <= high < float("inf"):
                    raise ValueError(f"Invalid range for {key}.")
            if not 0 <= variation["clear_probability"] <= 1 or not 0 <= variation["yaw_jitter_deg"] <= 180:
                raise ValueError("Invalid clear street probability or yaw variation.")
            offsets = variation["validation_offsets"]
            if (not 0 <= variation["max_lateral_m"] < float("inf") or not offsets
                    or any(not -1 <= value <= 1 for value in offsets)):
                raise ValueError("Invalid lateral offset settings.")
        if self.short_route_m is not None and (self.route != "edge" or not isfinite(self.short_route_m) or self.short_route_m <= 0):
            raise ValueError("Short routes require a positive length and an edge route.")
        if self.obstacle_period_s is not None and (not isfinite(self.obstacle_period_s) or self.obstacle_period_s <= 0):
            raise ValueError("Obstacle motion period must be positive.")
        if self.route not in ("edge", "block", "city"):
            raise ValueError("Curriculum route must be edge, block or city.")
        if self.max_episode_steps <= 0 or min(self.static_obstacles, self.dynamic_obstacles) < 0:
            raise ValueError("Curriculum duration and obstacle counts must be valid.")
        if not isfinite(self.lidar_noise_std_m) or self.lidar_noise_std_m < 0:
            raise ValueError("LiDAR noise must be finite and nonnegative.")


def load_curriculum(path):
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return parse_curriculum(config)


def parse_curriculum(config):
    stages = [CurriculumStage(**stage) for stage in config["stages"]]
    if not stages or len({stage.name for stage in stages}) != len(stages):
        raise ValueError("Configure uniquely named curriculum stages.")
    obstacles = config["obstacles"]
    if (not all(isfinite(value) and value > 0 for value in obstacles.values())):
        raise ValueError("Obstacle geometry and motion parameters must be positive.")
    return stages, obstacles, config["regular_street_width_m"]


def training_distribution(stages, mix):
    """Return the episode probabilities for the unlocked stages, in curriculum order."""
    current = mix["current_probability"]
    if not 0 < current < 1:
        raise ValueError("current_probability must be between zero and one.")
    if len(stages) == 1:
        return np.ones(1)
    weights = np.array([mix["previous_weights"].get(stage.name, 0) for stage in stages[:-1]], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Provide a positive weight for each previous stage.")
    return np.append((1 - current) * weights / weights.sum(), current)


class CurriculumDroneEnv(DroneEnv):
    """Reuse DroneEnv while varying the task, obstacles and sensor noise."""

    def __init__(self, stage, obstacle_settings, regular_street_width_m, episode_step_cap=None,
                 training_stages=None, mix=None, validation=False, **kwargs):
        super().__init__(**kwargs)
        self.validation = validation
        self._next_seed = None
        self._default_speed = self.reference_speed
        self.regular_street_width_m = regular_street_width_m
        self._base_obstacles = dict(obstacle_settings)
        self._episode_step_cap = episode_step_cap
        self._training_stages = training_stages
        self._probabilities = training_distribution(training_stages, mix) if mix is not None else None
        self._set_stage(stage)
        self.obstacles = None
        with open(self.drone_config_path, encoding="utf-8") as file:
            self.drone_settings = yaml.safe_load(file)

    def _set_stage(self, stage):
        self.stage = stage
        self.reference_speed = stage.reference_speed_m_s or self._default_speed
        self.obstacle_settings = self._base_obstacles.copy()
        if stage.obstacle_period_s is not None:
            self.obstacle_settings["period_s"] = stage.obstacle_period_s
        self.max_episode_steps = stage.max_episode_steps
        if self._episode_step_cap is not None:
            self.max_episode_steps = min(self.max_episode_steps, self._episode_step_cap)

    def reset(self, *, seed=None, options=None):
        # Make each validation episode independently replayable, even with LiDAR noise.
        if self.validation and self.stage.variation:
            if seed is None:
                seed = self._next_seed
            if seed is not None:
                self._next_seed = int(seed) + 1
        return super().reset(seed=seed, options=options)

    def _initial_yaw(self):
        if not self.stage.variation:
            return super()._initial_yaw()
        (x, y), (tx, ty) = self.mission.current_street
        jitter = radians(self.stage.variation["yaw_jitter_deg"])
        return atan2(ty - y, tx - x) + self.np_random.uniform(-jitter, jitter)

    def _create_city(self):
        # DroneEnv.reset has seeded the RNG. Select once, before constructing the mission.
        if self._probabilities is not None and len(self._training_stages) > 1:
            index = self.np_random.choice(len(self._training_stages), p=self._probabilities)
            self._set_stage(self._training_stages[index])
        if self.stage.regular_city:
            with open(self.city_config_path, encoding="utf-8") as file:
                config = yaml.safe_load(file)
            config["streets"]["position_jitter"] = 0
            if not self.stage.variation:
                config["streets"].update(min_width=self.regular_street_width_m, max_width=self.regular_street_width_m)
            city = generate_city(seed=self.city_seed if self.stage.variation else config["seed"], config=config)
        else:
            city = super()._create_city()
        if not self.stage.buildings:
            city["buildings"] = []
            city["height_map"].fill(0)
        return city

    def _create_mission(self):
        if self.stage.route == "city" and self.stage.battery_capacity_wh is None:
            if not self.stage.variation:
                return super()._create_mission()
            graph = self.city["graph"]
            stations = self._station_nodes(self.city)
            start = stations[int(self.np_random.integers(len(stations)))]
            return MissionManager(graph, plan_patrol(graph, start), stations, config_path=self.drone_config_path)

        x_index = (len(self.city["x_streets"]) - 2) // 2
        y_index = (len(self.city["y_streets"]) - 2) // 2
        if self.stage.variation and self.stage.route == "block":
            x_index = int(self.np_random.integers(len(self.city["x_streets"]) - 1))
            y_index = int(self.np_random.integers(len(self.city["y_streets"]) - 1))
        xs = [street[0] for street in self.city["x_streets"][x_index:x_index + 2]]
        ys = [street[0] for street in self.city["y_streets"][y_index:y_index + 2]]
        nodes = [(x, y) for x in xs for y in (ys if self.stage.route == "block" else ys[:1])]
        graph = self.city["graph"] if self.stage.route == "city" else self.city["graph"].subgraph(nodes)
        stations = self._station_nodes(self.city) if self.stage.route == "city" else (min(graph.nodes),)
        if self.stage.variation and self.stage.route == "block":
            stations = (nodes[int(self.np_random.integers(len(nodes)))],)
        if self.stage.short_route_m is not None:
            # A short training segment lies on an existing street; vary direction and starting intersection.
            edges = list(self.city["graph"].edges(data=True))
            start, end, attributes = edges[int(self.np_random.integers(len(edges)))]
            if self.np_random.integers(2):
                start, end = end, start
            length = min(self.stage.short_route_m, attributes["weight"])
            goal = tuple(np.asarray(start) + (np.asarray(end) - start) * length / attributes["weight"])
            graph = nx.Graph()
            graph.add_edge(start, goal, **{**attributes, "weight": length})
            stations = (start,)
        route = plan_patrol(graph, stations[0])
        battery = None
        if self.stage.battery_capacity_wh is not None:
            battery = Battery(self.stage.battery_capacity_wh, self.drone_settings["battery"]["energy_per_meter"])
        return MissionManager(graph, route, stations, battery=battery, config_path=self.drone_config_path)

    def _reset_world_features(self):
        self.obstacles = ObstacleField(self.simulation.client_id)
        mission = self.drone_settings["mission"]
        variation = self.stage.variation
        offset = None
        if variation:
            if not self.validation and self.np_random.random() < variation["clear_probability"]:
                return
            if self.validation:
                offsets = variation["validation_offsets"]
                offset = offsets[self.city_seed % len(offsets)]
        self.obstacles.populate(
            self.mission.graph, mission["patrol_altitude_m"], mission["waypoint_spacing_m"],
            self.stage.static_obstacles, self.stage.dynamic_obstacles, self.obstacle_settings, self.np_random,
            variation=variation, first_offset=offset, clearance=self.drone.radius + mission["arrival_tolerance_m"],
            trajectories=self.stage.trajectories, reference_speed=self.reference_speed,
        )

    def _advance_world_features(self):
        self.obstacles.update((self.physics_steps + 1) * self.physics_timestep)

    def _observe(self, readings=None):
        if readings is None:
            readings = self.lidar.scan()
        if self.stage.lidar_noise_std_m:
            noise = self.np_random.normal(0, self.stage.lidar_noise_std_m, size=readings.shape)
            readings = np.clip(readings + noise, 0, self.lidar.max_range)
        return super()._observe(readings)

    def _collision_kind(self, contacts):
        bodies = {contact[2] for contact in contacts}
        if bodies.intersection(obstacle.body_id for obstacle in self.obstacles.moving):
            return "dynamic_obstacle"
        if bodies.intersection(self.obstacles.static_ids):
            return "static_obstacle"
        return super()._collision_kind(contacts)

    def _info(self, reason=None, components=None):
        info = super()._info(reason, components)
        info["curriculum_stage"] = self.stage.name
        info["obstacle_count"] = len(self.obstacles.static_ids) + len(self.obstacles.moving)
        return info
