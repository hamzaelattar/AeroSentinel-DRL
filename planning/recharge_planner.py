import networkx as nx

from planning.street_graph import validate_street_graph


def plan_recharge(graph, start, stations):
    """Return the shortest street route from start to any reachable station."""
    validate_street_graph(graph)
    if start not in graph:
        raise nx.NodeNotFound(f"Recharge start {start!r} is not an intersection.")

    stations = tuple(stations)
    if not stations:
        raise ValueError("At least one charging station is required.")
    for station in stations:
        if station not in graph:
            raise nx.NodeNotFound(f"Charging station {station!r} is not an intersection.")

    # The graph is undirected, so one search from all stations gives the best return route.
    _, path = nx.multi_source_dijkstra(graph, stations, target=start, weight="weight")
    return tuple(reversed(path))
