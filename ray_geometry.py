"""Pixel path lengths for straight rays on a rectangular grid."""

import numpy as np


def trace_ray(start, end, x_edges, y_edges):
    """Return segment lengths in row-major (y, x) pixel order.

    Edges are strictly increasing. Rays on an interior edge belong to the
    lower-index pixel, and rays along an outer edge belong to the adjacent
    interior pixel. Segments outside the grid contribute no length.
    """
    # Use the same arithmetic and edge assignments in either direction.
    start, end = sorted((tuple(start), tuple(end)))
    x0, y0 = start
    dx, dy = np.subtract(end, start, dtype=float)
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    row = np.zeros(nx * ny)
    if dx == 0 and dy == 0:
        return row

    intersections = [[0.0, 1.0]]
    for edges, origin, direction in ((x_edges, x0, dx), (y_edges, y0, dy)):
        if direction != 0:
            t = (np.asarray(edges) - origin) / direction
            intersections.append(t[(0 < t) & (t < 1)])

    t = np.unique(np.concatenate(intersections))
    mid = (t[:-1] + t[1:]) / 2
    x, y = x0 + mid * dx, y0 + mid * dy
    inside = (
        (x_edges[0] <= x) & (x <= x_edges[-1])
        & (y_edges[0] <= y) & (y <= y_edges[-1])
    )
    ix = np.maximum(np.searchsorted(x_edges, x[inside], side="left") - 1, 0)
    iy = np.maximum(np.searchsorted(y_edges, y[inside], side="left") - 1, 0)
    lengths = np.diff(t)[inside] * np.hypot(dx, dy)
    np.add.at(row, iy * nx + ix, lengths)
    return row
