"""Thickness integration for the initial Born factors and Bloch probes."""

import math
import numpy as np


def _gamma_moments(a, b, k: float, theta: float):
    """Integral of p and of t*p over [a, b] for a gamma(k, theta) density (vectorised)."""
    from scipy.special import gammainc

    fa, fb = gammainc(k, np.maximum(a, 0.0) / theta), gammainc(k, np.maximum(b, 0.0) / theta)
    ga, gb = gammainc(k + 1.0, np.maximum(a, 0.0) / theta), gammainc(k + 1.0, np.maximum(b, 0.0) / theta)
    return fb - fa, k * theta * (gb - ga)


def _hat_weights_from_moments(t: np.ndarray, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
    """w_j = int p(t) phi_j(t) dt from per-cell integrals of p (m0) and t*p (m1); phi_j are the hat functions."""
    dt = t[1:] - t[:-1]
    right = (t[1:] * m0 - m1) / dt  # contribution to the left node of each cell
    left = (m1 - t[:-1] * m0) / dt  # contribution to the right node of each cell
    w = np.zeros(len(t), dtype=float)
    w[:-1] += right
    w[1:] += left
    return w


def uniform_grid_phase_factors(
    lam, t0: float, dt: float, n: int, *, inverse: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Within-block and block-offset phases for t=t0+(b*B+r)*dt, with B near sqrt(n).

    Shapes are (profiles, beams, B) and (profiles, blocks, beams). Their product represents the original
    exponential exactly to rounding; no interpolation, binning or change of thickness weights is involved.
    """

    lam = np.atleast_2d(np.asarray(lam, dtype=float))
    n = int(n)
    if n < 1:
        raise ValueError("uniform-grid amplitudes need at least one node")
    sign = -1.0 if inverse else 1.0
    block = max(1, math.isqrt(n))
    n_blocks = -(-n // block)
    within = float(t0) + float(dt) * np.arange(block, dtype=float)
    offsets = float(dt) * float(block) * np.arange(n_blocks, dtype=float)
    E = np.exp((sign * 2j * np.pi) * lam[:, :, None] * within[None, None, :])  # (P, N, B)
    shift = np.exp((sign * 2j * np.pi) * lam[:, None, :] * offsets[None, :, None])  # (P, nb, N)
    return E, shift


def uniform_grid_amplitudes(
    lam, coupling, t0: float, dt: float, n: int, *, inverse: bool = False
) -> np.ndarray:
    """sum_j c_j exp(2*pi*i*s*lam_j*(t0+m*dt)), shape (profiles, n); s=-1 for the inverse hand.

    Factor the phases into about sqrt(n) blocks. One matrix product per profile replaces beams*n complex
    exponentials, while preserving the same finite-grid sum to rounding.
    """

    lam = np.atleast_2d(np.asarray(lam, dtype=float))
    c = np.atleast_2d(np.asarray(coupling, dtype=np.complex128))
    if lam.shape != c.shape:
        raise ValueError("uniform-grid amplitudes need eigenvalues and couplings of one shape")
    within, shift = uniform_grid_phase_factors(lam, t0, dt, n, inverse=inverse)
    amplitude = np.matmul(shift * c[:, None, :], within)
    return amplitude.reshape(lam.shape[0], shift.shape[1] * within.shape[2])[:, : int(n)]


def weighted_span(t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The contiguous run of grid nodes from the first to the last non-zero weight, and their weights.

    Zero weights inside the run are kept, so a run cut from a uniform grid stays uniform. A run of one node (one
    thickness on a grid node) gets its next neighbour, or its previous one at the end of the grid, at weight 0, since a
    uniform grid needs two nodes. A zero weight adds exactly 0 to a weighted sum of finite values, so the average over
    the run is the average over the non-zero nodes alone.
    """
    nonzero = np.flatnonzero(np.asarray(w) > 0.0)
    if nonzero.size == 0:
        raise ValueError("thickness weights have no non-zero node")
    lo, hi = int(nonzero[0]), int(nonzero[-1])
    if lo == hi:
        if hi + 1 < len(t):
            hi += 1
        elif lo > 0:
            lo -= 1
    return t[lo : hi + 1], w[lo : hi + 1]


def born_grid():
    """The initial Born scale uses Gamma(mean=1500 Å, shape=2) on 100–10000 Å.
    The subsequent fit in bloch/calibrate.py estimates a distribution for each sweep.
    """
    t = 100.0 + 10.0 * np.arange(991, dtype=float)
    m0, m1 = _gamma_moments(t[:-1], t[1:], 2.0, 750.0)
    w = np.maximum(_hat_weights_from_moments(t, m0, m1), 0.0)
    return weighted_span(t, w / float(np.sum(w)))
