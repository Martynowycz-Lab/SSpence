"""Small deterministic geometry, content-hash and eigensolver helpers shared by the row engine."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import gemmi
import numpy as np
from scipy.linalg import eigh as _eigh
from scipy.linalg import eigh_tridiagonal, lapack


def sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MiB chunks."""

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hermitian_eigh(H):
    """Eigenvalues and eigenvectors of a Hermitian Bloch matrix.

    A centrosymmetric model with its inversion centre at the origin (SHELX LATT > 0) has real potential coefficients,
    so its elastic Bloch matrix is real symmetric. When the imaginary part is below the floating-point resolution of
    the matrix, the real symmetric solver returns the same spectrum about twice as fast. The eigenvectors keep the
    matrix's complex type, so callers see no difference.
    """

    H = np.asarray(H)
    if np.iscomplexobj(H) and H.size:
        real = H.real
        if np.max(np.abs(H.imag)) <= 8.0 * np.finfo(real.dtype).eps * np.max(np.abs(real)):
            vals, vecs = _eigh(np.ascontiguousarray(real))
            return vals, vecs.astype(H.dtype)
    return _eigh(H)


def target_coupling_eigh(H):
    """(eigenvalues, V[1, j] conj(V[0, j])) of a Hermitian Bloch matrix: the direct-to-target coupling only.

    The amplitude of beam 1 from beam 0 needs the eigenvalues and the first two rows of the eigenvector matrix, not
    all of it. For a double-precision matrix this reduces to tridiagonal form (?hetrd / ?sytrd), solves the real
    tridiagonal problem (MRRR) and back-transforms only row 1 (row 0 of the Householder product is e0), as the shared
    grid does for its targets: ~30% less time than a full eigh at N = 64-200, intensities equal to 1e-12 relative.
    Single-precision matrices, N < 3 and any LAPACK failure take the full solver (hermitian_eigh).
    """

    H = np.asarray(H)
    n = H.shape[0] if H.ndim == 2 else 0
    if n >= 3 and H.dtype in (np.complex128, np.float64) and np.all(np.isfinite(H)):
        A = H
        if np.iscomplexobj(H) and np.max(np.abs(H.imag)) <= 8.0 * np.finfo(np.float64).eps * np.max(
            np.abs(H.real)
        ):
            A = H.real  # real symmetric, as hermitian_eigh's fast path
        complex_matrix = np.iscomplexobj(A)
        reduce, apply, trans = ("zhetrd", "zunmqr", "C") if complex_matrix else ("dsytrd", "dormqr", "T")
        try:
            lwork = max(1, int(np.real(getattr(lapack, reduce + "_lwork")(n, lower=1)[0])))
            a, d, e, tau, info = getattr(lapack, reduce)(np.array(A, order="F"), lower=1, lwork=lwork)
            if info == 0:
                lam, Z = eigh_tridiagonal(d, e, lapack_driver="stemr")
                unit = np.zeros((n - 1, 1), dtype=a.dtype, order="F")
                unit[0, 0] = 1.0
                q, _work, info = getattr(lapack, apply)(
                    "L", trans, a[1:, : n - 1], tau[: n - 1], unit, lwork=max(1, n)
                )
                if info == 0:
                    row1 = np.zeros(n, dtype=np.complex128)
                    row1[1:] = np.conj(q[:, 0])
                    return np.asarray(lam, dtype=float), (row1 @ Z) * Z[0, :]
        except (np.linalg.LinAlgError, ValueError):
            pass
    vals, vecs = hermitian_eigh(H)
    return vals, vecs[1, :] * np.conj(vecs[0, :])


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


def parse_hkl_transform(spec: str | None) -> tuple[np.ndarray, str]:
    """Parse a signed axis permutation mapping XDS HKLs into model HKLs.

    The returned matrix T uses column-vector convention:
    h_model = T @ h_xds.  For row arrays this is hkl_model = hkl_xds @ T.T.
    """
    from sspence._grond.hkl_transform import parse_hkl_transform_info

    info = parse_hkl_transform_info(spec)
    return np.asarray(info.matrix, dtype=int), info.canonical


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


def _rotation_matrix_axis_angle(axis, angle_deg):
    """Compatibility entry point for geometry paths using the same Rodrigues rotation."""

    return rotation_matrix(axis, angle_deg)
