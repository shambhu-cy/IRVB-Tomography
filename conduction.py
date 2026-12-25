"""Unscaled finite-difference conduction brackets on interior camera pixels."""


def conduction_bracket_5(arr):
    """Return the five-point negative Laplacian bracket."""
    center = arr[1:-1, 1:-1]
    axial = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    return 4 * center - axial


def conduction_bracket_9(arr):
    """Return the nine-point negative Laplacian bracket."""
    center = arr[1:-1, 1:-1]
    axial = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    diagonal = arr[:-2, :-2] + arr[:-2, 2:] + arr[2:, :-2] + arr[2:, 2:]
    return (1 / 6) * (20 * center - 4 * axial - diagonal)
