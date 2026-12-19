import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path

import networkx as nx

from planning.street_graph import route_cost, validate_street_graph


def plan_patrol(graph, start):
    """Return a minimum-cost closed walk covering all streets, starting at start."""
    validate_street_graph(graph)
    if start not in graph:
        raise nx.NodeNotFound(f"Patrol start {start!r} is not an intersection.")
    if not graph.number_of_edges() or not nx.is_connected(graph):
        raise ValueError("Patrol planning requires a connected graph with at least one street.")

    odd = [node for node, degree in graph.degree if degree % 2]
    if not odd:
        return (start, *(end for _, end in nx.eulerian_circuit(graph, source=start)))

    # Pair odd intersections using their shortest street routes as matching costs.
    matching = nx.Graph()
    for index, node in enumerate(odd[:-1]):
        distances, paths = nx.single_source_dijkstra(graph, node, weight="weight")
        for other in odd[index + 1:]:
            matching.add_edge(node, other, weight=distances[other], path=paths[other])

    # Only the Eulerian circuit needs parallel edges. Keep the city's graph intact.
    augmented = nx.MultiGraph()
    augmented.add_edges_from(graph.edges)
    for left, right in nx.min_weight_matching(matching, weight="weight"):
        augmented.add_edges_from(pairwise(matching[left][right]["path"]))

    return (start, *(end for _, end in nx.eulerian_circuit(augmented, source=start)))


def visualize_patrol(city, route, output_path=None, show=False):
    """Draw one closed patrol with arrows and mark the streets visited more than once."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    graph = city["graph"]
    legs = tuple(pairwise(route))
    counts = Counter(frozenset(leg) for leg in legs)
    if not legs or legs[0][0] != legs[-1][1] or counts.keys() != {frozenset(edge) for edge in graph.edges}:
        raise ValueError("The patrol must be closed and cover every street in the city.")

    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "results" / "patrol_route.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    size = city["size"]
    extent = (0, size, 0, size)
    single_color = "#176aa5"
    repeat_color = "#b44917"
    start_color = "#26333b"
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    try:
        ax.imshow(city["road_mask"], origin="lower", extent=extent, interpolation="nearest",
                  cmap=ListedColormap(["#f8f7f3", "#dce1e4"]))
        heights = np.ma.masked_equal(city["height_map"], 0)
        ax.imshow(heights, origin="lower", extent=extent, interpolation="nearest",
                  cmap="Greys", vmin=0, vmax=2 * city["height_map"].max(), alpha=0.65)

        for first, second in graph.edges:
            color = single_color if counts[frozenset((first, second))] == 1 else repeat_color
            ax.plot((first[0], second[0]), (first[1], second[1]), color=color, linewidth=2)

        for (x1, y1), (x2, y2) in dict.fromkeys(legs):
            color = single_color if counts[frozenset(((x1, y1), (x2, y2)))] == 1 else repeat_color
            dx, dy = x2 - x1, y2 - y1
            ax.annotate("", xy=(x1 + 0.48 * dx, y1 + 0.48 * dy),
                        xytext=(x1 + 0.30 * dx, y1 + 0.30 * dy),
                        arrowprops={"arrowstyle": "-|>", "color": color, "mutation_scale": 13})

        ax.scatter(*legs[0][0], color=start_color, edgecolors="white", s=72, zorder=5)
        ax.set(xlim=(0, size), ylim=(0, size), aspect="equal", xlabel="X (m)", ylabel="Y (m)")
        ax.set_title("Circuit de patrouille")
        ax.legend(handles=[
            Line2D([], [], color=single_color, label="Un passage"),
            Line2D([], [], color=repeat_color, label="Plusieurs passages"),
            Line2D([], [], marker="o", linestyle="none", color=start_color, label="Départ et arrivée"),
        ], loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
        fig.savefig(output_path, dpi=220)
        if show:
            plt.show()
    finally:
        plt.close(fig)


def main():
    from environment.city_generator import generate_city

    parser = argparse.ArgumentParser(description="Plan and plot a closed street patrol.")
    parser.add_argument("--seed", type=int, help="Override the seed in configs/city.yaml.")
    parser.add_argument("--show", action="store_true", help="Open the patrol figure after saving it.")
    args = parser.parse_args()

    city = generate_city(seed=args.seed)
    graph = city["graph"]
    route = plan_patrol(graph, next(iter(graph)))
    visualize_patrol(city, route, show=args.show)
    print(f"Coverage: 100% ({graph.number_of_edges()} streets). Length: {route_cost(graph, route):g} m.")


if __name__ == "__main__":
    main()
