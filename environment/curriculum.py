from dataclasses import dataclass
from math import isfinite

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

    def __post_init__(self):
        if self.short_route_m is not None and (self.route != "edge" or not isfinite(self.short_route_m) or self.short_route_m <= 0):
            raise ValueError("Short routes require a positive length and an edge route.")
        if self.route not in ("edge", "block", "city"):
            raise ValueError("Curriculum route must be edge, block or city.")
        if self.max_episode_steps <= 0 or min(self.static_obstacles, self.dynamic_obstacles) < 0:
            raise ValueError("Curriculum duration and obstacle counts must be valid.")
        if not isfinite(self.lidar_noise_std_m) or self.lidar_noise_std_m < 0:
            raise ValueError("LiDAR noise must be finite and nonnegative.")


def load_curriculum(path):
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    stages = [CurriculumStage(**stage) for stage in config["stages"]]
    if len(stages) != 6 or len({stage.name for stage in stages}) != len(stages):
        raise ValueError("Configure six uniquely named curriculum stages.")
    obstacles = config["obstacles"]
    if (not all(isfinite(value) and value > 0 for value in obstacles.values())):
        raise ValueError("Obstacle geometry and motion parameters must be positive.")
    return stages, obstacles, config["regular_street_width_m"]


class CurriculumDroneEnv(DroneEnv):
    """Reuse DroneEnv while varying the task, obstacles and sensor noise."""

    def __init__(self, stage, obstacle_settings, regular_street_width_m, episode_step_cap=None, **kwargs):
        super().__init__(**kwargs)
        self.stage = stage
        self.obstacle_settings = obstacle_settings
        self.regular_street_width_m = regular_street_width_m
        self.max_episode_steps = stage.max_episode_steps
        if episode_step_cap is not None:
            self.max_episode_steps = min(self.max_episode_steps, episode_step_cap)
        self.obstacles = None
        with open(self.drone_config_path, encoding="utf-8") as file:
            self.drone_settings = yaml.safe_load(file)

    def _create_city(self):
        if self.stage.regular_city:
            with open(self.city_config_path, encoding="utf-8") as file:
                config = yaml.safe_load(file)
            config["streets"].update(position_jitter=0, min_width=self.regular_street_width_m,
                                     max_width=self.regular_street_width_m)
            city = generate_city(seed=config["seed"], config=config)
        else:
            city = super()._create_city()
        if not self.stage.buildings:
            city["buildings"] = []
            city["height_map"].fill(0)
        return city

    def _create_mission(self):
        if self.stage.route == "city" and self.stage.battery_capacity_wh is None:
            return super()._create_mission()

        x_index = (len(self.city["x_streets"]) - 2) // 2
        y_index = (len(self.city["y_streets"]) - 2) // 2
        xs = [street[0] for street in self.city["x_streets"][x_index:x_index + 2]]
        ys = [street[0] for street in self.city["y_streets"][y_index:y_index + 2]]
        nodes = [(x, y) for x in xs for y in (ys if self.stage.route == "block" else ys[:1])]
        graph = self.city["graph"] if self.stage.route == "city" else self.city["graph"].subgraph(nodes)
        stations = self._station_nodes(self.city) if self.stage.route == "city" else (min(graph.nodes),)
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
        self.obstacles.populate(
            self.mission.graph, mission["patrol_altitude_m"], mission["waypoint_spacing_m"],
            self.stage.static_obstacles, self.stage.dynamic_obstacles, self.obstacle_settings, self.np_random,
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

    def _info(self, reason=None, components=None):
        info = super()._info(reason, components)
        info["curriculum_stage"] = self.stage.name
        return info
