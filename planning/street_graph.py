from itertools import pairwise
from math import isfinite
from numbers import Real


def validate_street_graph(graph):
    """Validate the existing city's graph without copying or modifying it."""
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("The street graph must be simple and undirected.")

    for start, end, attributes in graph.edges(data=True):
        weight = attributes.get("weight")
        if not isinstance(weight, Real) or not isfinite(weight) or weight < 0:
            raise ValueError(f"Street {start!r} to {end!r} needs a finite, nonnegative weight.")


def route_cost(graph, route):
    """Sum the weight of every street traversal, including repeated streets."""
    return sum(graph[start][end]["weight"] for start, end in pairwise(route))
