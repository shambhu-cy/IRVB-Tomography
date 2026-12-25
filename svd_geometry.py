"""Sampled ray geometry used by the SVD notebook examples."""

import numpy as np
from scipy.sparse import csr_matrix


def sampled_geometry_matrix(rays, n, samples):
    """Return one sampled path-length row per ray on the original square grid."""
    t = np.linspace(0, 1, samples)
    row = np.zeros(n * n)
    indices, values, offsets = [], [], [0]
    for (x0, y0), (x1, y1) in rays:
        dx, dy = x1 - x0, y1 - y0
        x_ray, y_ray = x0 + t * dx, y0 + t * dy
        ix = np.clip((((x_ray + 25) / 50) * (n - 1)).astype(int), 0, n - 1)
        iy = np.clip((((y_ray + 25) / 50) * (n - 1)).astype(int), 0, n - 1)
        ds = np.sqrt(dx**2 + dy**2) / samples
        np.add.at(row, iy * n + ix, ds)
        pixels = np.flatnonzero(row)
        indices.append(pixels)
        values.append(row[pixels])
        offsets.append(offsets[-1] + pixels.size)
        row[pixels] = 0

    if not offsets[-1]:
        return csr_matrix((len(rays), n * n))
    return csr_matrix(
        (np.concatenate(values), np.concatenate(indices), offsets),
        shape=(len(rays), n * n),
    )
