"""Small subset of the GROND scan transforms used in this experiment."""

import math

import gemmi
import numpy as np


def cell_from_real_matrix(real_matrix: np.ndarray) -> gemmi.UnitCell:
    """Return the gemmi UnitCell whose a, b and c vectors (Å) are the columns of ``real_matrix``."""

    real = np.asarray(real_matrix, dtype=float)
    a_vec, b_vec, c_vec = real[:, 0], real[:, 1], real[:, 2]

    def length(v):
        """Return the Euclidean length of a vector as a float."""

        return float(np.linalg.norm(v))

    def angle(u, v):
        """Return the angle between two vectors in degrees, with the cosine clipped to [-1, 1]."""

        denom = max(length(u) * length(v), 1e-30)
        cosang = float(np.dot(u, v) / denom)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))

    return gemmi.UnitCell(
        length(a_vec),
        length(b_vec),
        length(c_vec),
        angle(b_vec, c_vec),
        angle(a_vec, c_vec),
        angle(a_vec, b_vec),
    )


def _unit_axis(axis: np.ndarray) -> np.ndarray:
    """Normalize a finite axis without overflow or underflow in its squared norm."""

    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) or not np.any(axis):
        raise ValueError("rotation axis must be a finite nonzero 3-vector")
    axis = axis / np.max(np.abs(axis))
    return axis / np.linalg.norm(axis)


def rotation_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Return the right-handed Rodrigues rotation; angle in degrees and axis normalised here."""

    axis = _unit_axis(axis)
    if not math.isfinite(float(angle_deg)):
        raise ValueError("rotation angle must be finite")
    theta = np.radians(float(angle_deg))
    c, s = np.cos(theta), np.sin(theta)
    kx = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + s * kx + (1.0 - c) * (kx @ kx)
