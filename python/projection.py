"""Project the chunk vectors onto two NumPy PCA axes and scale them to [0, 1]."""

import json

import numpy as np


def project(vectors):
    count, dim = vectors.shape
    if not count:
        return {}
    centered = np.asarray(vectors, dtype=np.float64) - vectors.mean(axis=0, dtype=np.float64)
    axes = min(2, count, dim)
    if count < dim:
        _, _, components = np.linalg.svd(centered, full_matrices=False)
        basis = components[:axes].T
    else:
        _, components = np.linalg.eigh(centered.T @ centered)
        basis = components[:, -axes:][:, ::-1]
    # Fix the arbitrary sign of each PCA axis for a stable drawing.
    dominant = basis[np.abs(basis).argmax(axis=0), np.arange(axes)]
    scores = centered @ (basis * np.where(dominant < 0, -1, 1))
    points = np.full((count, 2), 0.5)
    for axis in range(axes):
        column = scores[:, axis]
        span = np.ptp(column)
        if span > np.finfo(scores.dtype).eps * max(1, np.abs(column).max()) * max(count, dim):
            points[:, axis] = (column - column.min()) / span
    return {str(i): row for i, row in enumerate(points.tolist())}


def write_projection(path, vectors):
    path.write_text(json.dumps(project(vectors), separators=(",", ":")) + "\n", encoding="utf-8")


def load_projection(path, vectors):
    if not path.exists():
        return project(vectors)
    points = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(points, dict) or points.keys() != {str(i) for i in range(len(vectors))}:
        raise ValueError("Projection IDs do not match the vectors")
    for row in points.values():
        if not isinstance(row, list) or len(row) != 2 or any(
            not isinstance(value, (float, int)) or not 0 <= value <= 1 for value in row
        ):
            raise ValueError("Projection coordinates must be in [0, 1]")
    return points
