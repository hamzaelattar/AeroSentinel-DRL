from itertools import pairwise
from math import ceil, hypot, isfinite


def route_to_waypoints(route, altitude, max_spacing=None):
    """Lift a route of (x, y) intersections to 3D, optionally limiting leg length in metres."""
    if not isfinite(altitude) or altitude <= 0:
        raise ValueError("Waypoint altitude must be finite and positive.")
    if max_spacing is not None and (not isfinite(max_spacing) or max_spacing <= 0):
        raise ValueError("Waypoint spacing must be finite and positive.")

    route = tuple(route)
    if not route:
        return ()

    x, y = route[0]
    waypoints = [(x, y, altitude)]
    for (x1, y1), (x2, y2) in pairwise(route):
        if max_spacing is not None:
            dx, dy = x2 - x1, y2 - y1
            sections = ceil(hypot(dx, dy) / max_spacing)
            for index in range(1, sections):
                fraction = index / sections
                waypoints.append((x1 + dx * fraction, y1 + dy * fraction, altitude))
        waypoints.append((x2, y2, altitude))
    return tuple(waypoints)
