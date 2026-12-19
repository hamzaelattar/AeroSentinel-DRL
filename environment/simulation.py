import argparse
from itertools import pairwise
from time import sleep

import pybullet as p

from environment.city_generator import generate_city


def _surface_rectangles(city):
    """Partition the city surface at the exact edges of its streets."""
    size = city["size"]

    def street_edges(streets):
        edges = [0]
        for centre, width in streets:
            edges.extend((centre - width / 2, centre + width / 2))
        return [*edges, size]

    x_edges = street_edges(city["x_streets"])
    y_edges = street_edges(city["y_streets"])
    ground = []
    roads = []
    for col, (xmin, xmax) in enumerate(pairwise(x_edges)):
        for row, (ymin, ymax) in enumerate(pairwise(y_edges)):
            if xmin == xmax or ymin == ymax:
                continue
            # Odd intervals span a street's width. Streets stop at the outer crossings.
            inside_grid = 0 < col < len(x_edges) - 2 and 0 < row < len(y_edges) - 2
            surface = roads if inside_grid and (col % 2 or row % 2) else ground
            surface.append((xmin, ymin, xmax, ymax))
    return ground, roads


def _surface_visual(rectangles, color, client_id):
    vertices = []
    indices = []
    for xmin, ymin, xmax, ymax in rectangles:
        first = len(vertices)
        vertices.extend(((xmin, ymin, 0), (xmax, ymin, 0), (xmax, ymax, 0), (xmin, ymax, 0)))
        indices.extend((first, first + 1, first + 2, first, first + 2, first + 3))
    if not vertices:
        return -1
    return p.createVisualShape(
        p.GEOM_MESH, vertices=vertices, indices=indices, rgbaColor=color, physicsClientId=client_id
    )


class CitySimulation:
    """Own a PyBullet client containing the static city returned by generate_city."""

    def __init__(self, city, mode="DIRECT"):
        modes = {"DIRECT": p.DIRECT, "GUI": p.GUI}
        if mode not in modes:
            raise ValueError("Simulation mode must be 'DIRECT' or 'GUI'.")

        self.client_id = p.connect(modes[mode])
        if self.client_id < 0:
            raise RuntimeError(f"Could not connect to PyBullet in {mode} mode.")

        try:
            p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
            self.ground_id, self.road_id = self._add_surface(city)
            self.building_ids = [self._add_building(building) for building in city["buildings"]]
            if mode == "GUI":
                size = city["size"]
                p.resetDebugVisualizerCamera(
                    cameraDistance=1.45 * size, cameraYaw=35, cameraPitch=-55,
                    cameraTargetPosition=(size / 2, size / 2, 0), physicsClientId=self.client_id,
                )
        except BaseException:
            self.close()
            raise

    def _add_surface(self, city):
        ground, roads = _surface_rectangles(city)
        client = self.client_id
        ground_visual = _surface_visual(ground, (0.55, 0.59, 0.47, 1), client)
        road_visual = _surface_visual(roads, (0.24, 0.26, 0.29, 1), client)

        # The ground and streets share one collider with its top face at z = 0.
        # Their coplanar visuals meet along edges, without overlapping surfaces.
        half_size = city["size"] / 2
        floor = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=(half_size, half_size, 0.5),
            collisionFramePosition=(half_size, half_size, -0.5), physicsClientId=client,
        )
        ground_id = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=floor, baseVisualShapeIndex=ground_visual,
            physicsClientId=client,
        )
        road_id = p.createMultiBody(baseMass=0, baseVisualShapeIndex=road_visual, physicsClientId=client)
        return ground_id, road_id

    def _add_building(self, building):
        client = self.client_id
        half_height = building["height"] / 2
        half_extents = (building["width"] / 2, building["length"] / 2, half_height)
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client)
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents, rgbaColor=(0.73, 0.76, 0.81, 1), physicsClientId=client
        )
        return p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
            basePosition=(building["x"], building["y"], half_height), physicsClientId=client,
        )

    def close(self):
        if self.client_id is not None:
            if p.isConnected(physicsClientId=self.client_id):
                p.disconnect(physicsClientId=self.client_id)
            self.client_id = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="Load the procedural city into PyBullet.")
    parser.add_argument("--mode", choices=("GUI", "DIRECT"), default="GUI")
    parser.add_argument("--seed", type=int, help="Override the seed in configs/city.yaml.")
    args = parser.parse_args()

    city = generate_city(seed=args.seed)
    with CitySimulation(city, mode=args.mode) as simulation:
        print(f"{args.mode}: loaded {len(simulation.building_ids)} static buildings.", flush=True)
        if args.mode == "GUI":
            try:
                while p.isConnected(physicsClientId=simulation.client_id):
                    sleep(0.05)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
