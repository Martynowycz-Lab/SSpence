"""Compare the frozen maps. No coordinate file, masks or inversion."""

import sys
from pathlib import Path

import gemmi
import numpy as np


def origins(sg, h, z):
    """Allow t exactly when (R-I)t is a lattice translation for each rotation."""
    from scipy.linalg import qr
    from scipy.optimize import minimize

    ops = gemmi.SpaceGroup(str(sg)).operations()
    d = gemmi.Op.DEN
    mat = np.array([np.array(op.rot) // d - np.eye(3, dtype=int) for op in ops.sym_ops])
    a = mat.reshape(-1, 3)
    rank = np.linalg.matrix_rank(a)
    pivot = qr(a, pivoting=True, mode="economic")[2]
    fixed, free = pivot[:rank], pivot[rank:]
    basis = np.eye(3)[:, free]
    basis[fixed] = np.linalg.lstsq(a[:, fixed], -a[:, free], rcond=None)[0]
    basis = np.rint(basis).astype(int)
    assert not (a @ basis).any()
    grid = np.zeros((d**rank, 3), int)
    if rank:
        grid[:, fixed] = np.indices((d,) * rank).reshape(rank, -1).T
    code = np.array([d * d, d, 1])
    for r in mat[1:]:
        grid = grid[np.isin((grid @ r.T % d) @ code, np.array(ops.cen_ops) @ code)]
    grid = grid / d
    if rank == 3:
        return grid[(np.exp(2j * np.pi * grid @ h.T) @ z).real.argmax()]

    # FFT on the continuous directions, followed by a local sub-grid fit.
    k = h @ basis
    size = np.minimum(128 if rank == 0 else 2048, np.maximum(32, 4 * abs(k).max(0) + 1))
    best = -np.inf
    for offset in grid:
        q = z * np.exp(2j * np.pi * (h @ offset))
        f = np.zeros(tuple(size), complex)
        np.add.at(f, tuple((k % size).T), q)
        j = np.argmax(np.fft.ifftn(f).real)
        start = np.array(np.unravel_index(j, f.shape)) / size

        def loss(t):
            w = q * np.exp(2j * np.pi * (k @ t))
            return -w.real.sum(), 2 * np.pi * (w.imag @ k)

        result = minimize(loss, start, jac=True)
        if -result.fun > best:
            best, shift = -result.fun, offset + basis @ result.x
    return shift


def cc(x, y):
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm <= 0:
        raise ValueError("Undefined correlation")
    return float(np.vdot(y, x).real / norm)


def compare(first, second, arm):
    a, b = [dict(np.load(Path(x) / (arm + ".npz"), allow_pickle=False)) for x in (first, second)]
    sg = str(a["space_group"])
    if str(b["space_group"]) != sg or not np.allclose(a["cell"], b["cell"], rtol=1e-4):
        raise ValueError("Need the same cell, symmetry and indexing setting")
    lookup = {tuple(h): i for i, h in enumerate(b["hkl"])}
    ind = np.array([lookup.get(tuple(h), -1) for h in a["hkl"]])
    keep = ind >= 0
    h = a["hkl"][keep]
    if len(h) == 0:
        raise ValueError("No common coefficients")
    # Protein map CC counts the equivalent coefficients in P1. The peptide
    # experiment gave each common ASU index the same weight.
    weight = 1.0
    if gemmi.SpaceGroup(sg).number == 4:
        ops = gemmi.SpaceGroup(sg).operations()
        h32 = h.astype("i4")
        weight = np.sqrt(len(ops) * (2 - ops.centric_flag_array(h32)) / ops.epsilon_factor_array(h32))

    def field(z):
        return z["amplitude"] * np.exp(-1j * z["phi"])

    u = field(a)[keep] * weight
    v = field(b)[ind[keep]] * weight
    coarse = gemmi.UnitCell(*a["cell"]).calculate_d_array(h.astype("i4")) >= 3.0
    out = {}
    for name, align, test in [
        ("all", np.ones(len(h), bool), np.ones(len(h), bool)),
        ("finer than 3 A", coarse, ~coarse),
    ]:
        if not align.any() or not test.any():
            continue
        offset = origins(sg, h, v * u.conj() * align)
        x = v * np.exp(2j * np.pi * h @ offset)
        out[name] = (int(test.sum()), cc(u[test], x[test]))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python halves.py FIRST_OUTPUT SECOND_OUTPUT")
    for arm in ("measured", "shuffle"):
        for label, (n, r) in compare(*sys.argv[1:], arm).items():
            print(f"{arm} {label}: {n} common coefficients, CC = {r:.6f}")
