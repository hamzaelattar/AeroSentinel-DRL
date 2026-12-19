import unittest
from math import pi

import numpy as np
import pybullet as p

from environment.city_generator import generate_city
from environment.drone import Drone
from environment.observations import OBSERVATION_SIZE, UNREACHABLE_STATION, ObservationBuilder
from environment.sensors import Lidar3D
from environment.simulation import CitySimulation
from mission.mission_manager import MissionManager
from planning.patrol_planner import plan_patrol


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.builder = ObservationBuilder.from_config()

    def test_observation_shape_order_and_numeric_normalization(self):
        lidar = np.linspace(0, 30, 98)
        observation = self.builder.build(
            position=(100, 50, 25), velocity=(1.5, -3, 0.75), yaw=pi / 2,
            waypoint=(104, 48, 30), lidar_distances=lidar,
            remaining_range_m=500, station_distance_m=250,
        )

        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(observation.dtype, np.float32)
        np.testing.assert_allclose(observation[:3], (0.5, 0.25, 0.5))
        np.testing.assert_allclose(observation[3:6], (-1, -0.5, 0.5))
        self.assertAlmostEqual(observation[6], 0.5)
        np.testing.assert_allclose(observation[7:10], (-0.2, -0.4, 0.5))
        np.testing.assert_allclose(observation[10:108], lidar / 30)
        np.testing.assert_allclose(observation[108:], (0.5, 0.25))
        self.assertTrue(np.isfinite(observation).all())

    def test_unreachable_station_and_invalid_lidar_are_finite_and_bounded(self):
        lidar = np.full(98, 15.0)
        lidar[:5] = (np.nan, np.inf, -np.inf, 90, -2)
        for distance in (None, np.inf, -np.inf, np.nan, -1):
            with self.subTest(distance=distance):
                observation = self.builder.build(
                    (-10, 500, 80), (-10, 10, 6), 3 * pi / 2, None,
                    lidar, 2000, distance,
                )
                self.assertTrue(np.isfinite(observation).all())
                self.assertTrue(np.all((-1 <= observation) & (observation <= 1)))
                np.testing.assert_allclose(observation[:3], (0, 1, 1))
                np.testing.assert_allclose(observation[3:6], (-1, -1, 1))
                self.assertAlmostEqual(observation[6], -0.5)
                np.testing.assert_array_equal(observation[7:10], 0)
                np.testing.assert_array_equal(observation[10:15], (0, 1, 0, 1, 0))
                self.assertEqual(observation[108], 1)
                self.assertEqual(observation[109], UNREACHABLE_STATION)

        observation = self.builder.build((0, 0, 0), (0, 0, 0), 0, None, lidar, 0, 4000)
        self.assertEqual(observation[109], 1)

    def test_invalid_shapes_and_nonfinite_state_are_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.build((1, 2), (0, 0, 0), 0, None, np.zeros(98), 200, 100)
        with self.assertRaises(ValueError):
            self.builder.build((1, 2, 3), (0, 0, 0), 0, None, np.zeros(97), 200, 100)
        with self.assertRaises(ValueError):
            self.builder.build((1, 2, np.nan), (0, 0, 0), 0, None, np.zeros(98), 200, 100)

    def test_observation_reads_the_existing_simulation_and_mission(self):
        city = generate_city(seed=42)
        graph = city["graph"]
        start = min(graph.nodes)
        mission = MissionManager(graph, plan_patrol(graph, start), (start, max(graph.nodes)))
        with CitySimulation(city) as simulation:
            drone = Drone(simulation.client_id, mission.start_position, yaw=pi / 2)
            lidar = Lidar3D(drone)
            p.resetBaseVelocity(drone.body_id, linearVelocity=(2.5, 0, -1.5), physicsClientId=simulation.client_id)
            observation = self.builder.observe(drone, lidar, mission)

        np.testing.assert_allclose(observation[:3], np.asarray(mission.start_position) / (200, 200, 50))
        np.testing.assert_allclose(observation[3:6], (0, -2.5 / 3, -1), atol=1e-6)
        self.assertAlmostEqual(observation[6], 0.5)
        np.testing.assert_allclose(observation[7:10],
                                   (np.array(((0, 1, 0), (-1, 0, 0), (0, 0, 1))) @ (np.asarray(mission.target) - mission.start_position)) / 10, atol=1e-6)
        self.assertAlmostEqual(observation[107], 5 / 30)
        self.assertEqual(observation[108], 1)
        self.assertEqual(observation[109], 0)
        self.assertEqual(observation.shape, (110,))

    def test_mission_without_a_reachable_station_has_a_finite_observation(self):
        city = generate_city(seed=42)
        graph = city["graph"]
        start = min(graph.nodes)
        mission = MissionManager(graph, plan_patrol(graph, start), ())
        with CitySimulation(city) as simulation:
            drone = Drone(simulation.client_id, mission.start_position)
            observation = self.builder.observe(drone, Lidar3D(drone), mission)

        self.assertIsNone(mission.target)
        np.testing.assert_array_equal(observation[7:10], 0)
        self.assertEqual(observation[109], UNREACHABLE_STATION)
        self.assertTrue(np.isfinite(observation).all())
