from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import yaml


# Read the city parameters from configs/city.yaml
ROOT = Path(__file__).resolve().parent.parent


def generate_city(seed=None, config_path=None, config=None):
    """Generate a seeded city with rasters indexed by [y, x] and geometry in metres."""
    if config is None:
        if config_path is None:
            config_path = ROOT / "configs" / "city.yaml"
        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

    size = config["world"]["size"]
    resolution = config["world"]["resolution"]
    street_config = config["streets"]
    building_config = config["buildings"]
    if size <= 0 or resolution <= 0:
        raise ValueError("World size and resolution must be positive.")

    cells = round(size / resolution)
    if cells < 1 or not isclose(cells * resolution, size):
        raise ValueError("World size must be divisible by the cell resolution.")

    positions = street_config["positions"]
    jitter = street_config["position_jitter"]
    min_width = street_config["min_width"]
    max_width = street_config["max_width"]
    min_height = building_config["min_height"]
    max_height = building_config["max_height"]
    setback = building_config["setback"]
    if len(positions) < 2 or jitter < 0 or not 0 < min_width <= max_width:
        raise ValueError("Configure at least two street positions, a nonnegative jitter and valid widths.")
    if setback < 0 or not 0 < min_height <= max_height:
        raise ValueError("Configure positive building heights and a nonnegative setback.")

    if seed is None:
        seed = config["seed"]
    rng = np.random.default_rng(seed)

    coords = (np.arange(cells) + 0.5) * resolution
    # Rasterise each footprint by testing cell centres against its bounds.
    def cell_mask(start, end):
        return (coords >= start) & (coords < end)

    height_map = np.zeros((cells, cells))
    road_mask = np.zeros((cells, cells), dtype=bool)
    buildings = []
    graph = nx.Graph()

    # 1. Randomize the position and width of each street.
    def make_streets():
        streets = []
        for center in positions:
            position = center + int(rng.integers(-jitter, jitter + 1))
            width = int(rng.integers(min_width, max_width + 1))
            if position - width / 2 < 0 or position + width / 2 > size:
                raise ValueError("A sampled street extends beyond the city bounds.")
            streets.append((position, width))
        return sorted(streets)

    x_streets = make_streets()
    y_streets = make_streets()

    # 2. Extend roads to the outside edges of the first and last crossings.
    def road_span(axis):
        first, first_width = axis[0]
        last, last_width = axis[-1]
        return cell_mask(first - first_width / 2, last + last_width / 2)

    x_span = road_span(x_streets)
    y_span = road_span(y_streets)
    for x, width in x_streets:
        road_mask[np.ix_(y_span, cell_mask(x - width / 2, x + width / 2))] = True

    for y, width in y_streets:
        road_mask[np.ix_(cell_mask(y - width / 2, y + width / 2), x_span)] = True

    # 3. Place a building between each pair of neighboring streets.
    for (left, left_width), (right, right_width) in zip(x_streets, x_streets[1:]):
        for (bottom, bottom_width), (top, top_width) in zip(y_streets, y_streets[1:]):
            xmin = left + left_width / 2 + setback
            xmax = right - right_width / 2 - setback
            ymin = bottom + bottom_width / 2 + setback
            ymax = top - top_width / 2 - setback

            if xmin >= xmax or ymin >= ymax:
                raise ValueError("Not enough space between streets for a building.")

            height = int(rng.integers(min_height, max_height + 1))

            height_map[np.ix_(cell_mask(ymin, ymax), cell_mask(xmin, xmax))] = height

            buildings.append({
                "id": len(buildings),
                "x": (xmin + xmax) / 2,
                "y": (ymin + ymax) / 2,
                "width": xmax - xmin,
                "length": ymax - ymin,
                "height": height,
            })

    # 4. Create street intersections and connect neighboring nodes.
    for i, (x, x_width) in enumerate(x_streets):
        for j, (y, y_width) in enumerate(y_streets):
            graph.add_node((x, y))

            if i < len(x_streets) - 1:
                next_x = x_streets[i + 1][0]
                graph.add_edge((x, y), (next_x, y),
                               weight=next_x - x, width=y_width)

            if j < len(y_streets) - 1:
                next_y = y_streets[j + 1][0]
                graph.add_edge((x, y), (x, next_y),
                               weight=next_y - y, width=x_width)

    if np.any((height_map > 0) & road_mask):
        raise ValueError("A building overlaps a street.")

    return {
        "size": size,
        "height_map": height_map,
        "road_mask": road_mask,
        "buildings": buildings,
        "graph": graph,
        "x_streets": x_streets,
        "y_streets": y_streets,
    }


def visualize_city(city, show=True, output_path=None):
    """Save the elevation and street network side by side, and optionally display them."""
    size = city["size"]
    extent = [0, size, 0, size]
    graph = city["graph"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    image = axes[0].imshow(city["height_map"], origin="lower",
                           extent=extent, cmap="viridis", interpolation="nearest")
    axes[0].set_title("2.5D Height Map")
    fig.colorbar(image, ax=axes[0], label="Height (m)")

    axes[1].imshow(city["road_mask"], origin="lower",
                   extent=extent, cmap="Greys", alpha=0.4, interpolation="nearest")
    nx.draw_networkx(graph, pos={node: node for node in graph.nodes},
                     ax=axes[1], node_size=25, node_color="red",
                     edge_color="blue", with_labels=False)
    axes[1].set_title("Street Network Graph")

    for ax in axes:
        ax.set(xlim=(0, size), ylim=(0, size), xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    axes[1].tick_params(bottom=True, left=True, labelbottom=True, labelleft=True)

    if output_path is None:
        output_path = ROOT / "results" / "city_map.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    print("Image saved to:", output_path)

    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    city = generate_city()

    print("Map shape:", city["height_map"].shape)
    print("Buildings:", len(city["buildings"]))
    print("Nodes:", city["graph"].number_of_nodes())
    print("Edges:", city["graph"].number_of_edges())

    visualize_city(city)
