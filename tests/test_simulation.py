import unittest

import numpy as np
import pybullet as p

from environment.city_generator import generate_city
from environment.simulation import CitySimulation, _surface_rectangles


def _footprint(centres, xmin, ymin, xmax, ymax):
    columns = (centres >= xmin) & (centres < xmax)
    rows = (centres >= ymin) & (centres < ymax)
    return np.ix_(rows, columns)


class CitySimulationTests(unittest.TestCase):
    def test_surface_geometry_matches_the_road_mask(self):
        for seed in (0, 42, 97):
            with self.subTest(seed=seed):
                city = generate_city(seed=seed)
                ground, roads = _surface_rectangles(city)
                centres = np.arange(city["size"]) + 0.5
                coverage = np.zeros_like(city["height_map"])
                road_mask = np.zeros_like(city["road_mask"])
                for rectangle in ground + roads:
                    coverage[_footprint(centres, *rectangle)] += 1
                for rectangle in roads:
                    road_mask[_footprint(centres, *rectangle)] = True

                self.assertTrue(np.all(coverage == 1))
                np.testing.assert_array_equal(road_mask, city["road_mask"])

    def test_static_building_shapes_match_the_height_map(self):
        city = generate_city()
        centres = np.arange(city["size"]) + 0.5
        heights = np.zeros_like(city["height_map"])
        with CitySimulation(city) as simulation:
            client = simulation.client_id
            self.assertEqual(p.getConnectionInfo(client)["connectionMethod"], p.DIRECT)
            self.assertEqual(p.getNumBodies(client), len(city["buildings"]) + 2)
            for building, body in zip(city["buildings"], simulation.building_ids, strict=True):
                collision, = p.getCollisionShapeData(body, -1, physicsClientId=client)
                visual, = p.getVisualShapeData(body, physicsClientId=client)
                self.assertEqual(collision[2], p.GEOM_BOX)
                self.assertEqual(visual[2], p.GEOM_BOX)
                expected = (building["width"], building["length"], building["height"])
                self.assertEqual(collision[3], expected)
                self.assertEqual(visual[3], expected)
                self.assertEqual(p.getDynamicsInfo(body, -1, physicsClientId=client)[0], 0)

                (x, y, z), rotation = p.getBasePositionAndOrientation(body, physicsClientId=client)
                width, length, height = collision[3]
                self.assertEqual((x, y, z), (building["x"], building["y"], height / 2))
                self.assertEqual(rotation, (0, 0, 0, 1))
                heights[_footprint(centres, x - width / 2, y - length / 2,
                                   x + width / 2, y + length / 2)] = z + height / 2

                hit, = p.rayTest((x, y, 40), (x, y, -1), physicsClientId=client)
                self.assertEqual(hit[0], body)
                self.assertAlmostEqual(hit[3][2], building["height"])

        np.testing.assert_array_equal(heights, city["height_map"])

    def test_ground_covers_streets_and_the_city_bounds(self):
        city = generate_city()
        with CitySimulation(city) as simulation:
            client = simulation.client_id
            for body in (simulation.ground_id, simulation.road_id):
                visual, = p.getVisualShapeData(body, physicsClientId=client)
                self.assertEqual(visual[2], p.GEOM_MESH)

            x, y = next(iter(city["graph"]))
            for px, py in ((x, y), (0.5, 0.5), (199.5, 199.5)):
                hit, = p.rayTest((px, py, 5), (px, py, -1), physicsClientId=client)
                self.assertEqual(hit[0], simulation.ground_id)
                self.assertAlmostEqual(hit[3][2], 0)
            outside, = p.rayTest((200.5, y, 5), (200.5, y, -1), physicsClientId=client)
            self.assertEqual(outside[0], -1)

        self.assertFalse(p.isConnected(client))
