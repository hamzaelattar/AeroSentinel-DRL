import unittest

import networkx as nx
import numpy as np

from environment.city_generator import generate_city


class CityGeneratorTests(unittest.TestCase):
    def test_default_map_and_building_geometry(self):
        city = generate_city()
        height_map = city["height_map"]
        road_mask = city["road_mask"]

        self.assertEqual(city["size"], 200)
        self.assertEqual(height_map.shape, (200, 200))
        self.assertEqual(road_mask.shape, height_map.shape)
        self.assertEqual(road_mask.dtype, np.dtype(bool))
        self.assertEqual(len(city["buildings"]), 16)

        centres = np.arange(200) + 0.5
        expected_heights = np.zeros_like(height_map)
        for building in city["buildings"]:
            half_width = building["width"] / 2
            half_length = building["length"] / 2
            x = building["x"]
            y = building["y"]
            self.assertGreater(half_width, 0)
            self.assertGreater(half_length, 0)
            self.assertTrue(5 <= building["height"] <= 30)
            columns = (centres >= x - half_width) & (centres < x + half_width)
            rows = (centres >= y - half_length) & (centres < y + half_length)
            expected_heights[np.ix_(rows, columns)] = building["height"]

        np.testing.assert_array_equal(height_map, expected_heights)

    def test_streets_and_buildings_across_seeds(self):
        for seed in range(32):
            with self.subTest(seed=seed):
                city = generate_city(seed=seed)
                graph = city["graph"]
                mask = city["road_mask"]
                self.assertFalse(np.any((city["height_map"] > 0) & mask))
                self.assertTrue(nx.is_connected(graph))

                for axis in ("x", "y"):
                    for centre, width in city[f"{axis}_streets"]:
                        self.assertTrue(6 <= width <= 15)
                        for building in city["buildings"]:
                            depth = building["width" if axis == "x" else "length"]
                            # Real footprints must also clear street bands between cells.
                            self.assertGreaterEqual(abs(building[axis] - centre), (depth + width) / 2)

                self.assertEqual(graph.number_of_nodes(), 25)
                self.assertEqual(graph.number_of_edges(), 40)
                for (x1, y1), (x2, y2), edge in graph.edges(data=True):
                    self.assertTrue(x1 == x2 or y1 == y2)
                    self.assertEqual(edge["weight"], abs(x2 - x1) + abs(y2 - y1))
                    widths = dict(city["x_streets"] if x1 == x2 else city["y_streets"])
                    self.assertEqual(edge["width"], widths[x1 if x1 == x2 else y1])
                    rows = slice(min(y1, y2), max(y1, y2) + 1)
                    columns = slice(min(x1, x2), max(x1, x2) + 1)
                    self.assertTrue(mask[rows, columns].all())

    def test_seed_reproduces_a_city(self):
        first = generate_city()
        same = generate_city(seed=42)
        different = generate_city(seed=43)

        for raster in ("height_map", "road_mask"):
            np.testing.assert_array_equal(first[raster], same[raster])
        self.assertEqual(first["buildings"], same["buildings"])
        self.assertTrue(nx.utils.graphs_equal(first["graph"], same["graph"]))
        self.assertNotEqual(
            [centre for centre, _ in first["x_streets"]],
            [centre for centre, _ in different["x_streets"]],
        )
