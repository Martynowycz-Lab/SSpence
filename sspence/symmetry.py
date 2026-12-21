"""Space-group bookkeeping for phases, from the group's operators only (no model).

Phase convention of the engine: V(q) = static-matrix coefficient with H_ij = V(h_i - h_j), and V(q) ~ conj F(q) with
F(h) = sum_j f_j exp(2 pi i h.x_j). For a symmetry operator x' = R x + t: F(hR) = F(h) exp(-2 pi i h.t), so with
x[a] = arg V(a) on an asymmetric-unit reflection a and q = s (a R_j), s = +-1 (Friedel):

    arg V(q) = s x[a] + shift,   shift = s * 2 pi a.t_j

Centric a (a R_j = -a for some j): x[a] = -pi a.t_j mod pi, i.e. two allowed values. A reflection with a R_j = a and
a.t_j not an integer is a systematic absence. The asymmetric unit is the lexicographically largest equivalent.
"""

from __future__ import annotations

import gemmi
import numpy as np


class SymMap:
    def __init__(self, space_group: str):
        self.sg = gemmi.SpaceGroup(space_group)
        ops = self.sg.operations()
        self.rot = np.array(
            [np.array(op.rot, dtype=float) / gemmi.Op.DEN for op in ops.sym_ops]
        )  # (n, 3, 3)
        self.tran = np.array([np.array(op.tran, dtype=float) / gemmi.Op.DEN for op in ops.sym_ops])  # (n, 3)
        self.cen = np.array([np.array(c, dtype=float) / gemmi.Op.DEN for c in ops.cen_ops])
        self.n_ops = len(self.rot)

    def equivalents(self, hkl):
        """(n_ops, N, 3) h R_j for row vectors h."""
        hkl = np.asarray(hkl, dtype=float).reshape(-1, 3)
        return np.rint(np.einsum("ni,jik->jnk", hkl, self.rot)).astype(np.int64)

    def map(self, hkl):
        """For signed hkl (N, 3): asu (N, 3), sigma (N,), shift (N,) with arg V(q) = sigma x[asu] + shift, and flags
        centric (N,), base (N,) (allowed x: base, base + pi), absent (N,), epsilon (N,)."""
        q = np.asarray(hkl, dtype=np.int64).reshape(-1, 3)
        eq = self.equivalents(q)  # q R_j
        cand = np.concatenate([eq, -eq], axis=0)  # (2n, N, 3): +-(q R_j)
        key = (cand[..., 0] * 4096 + cand[..., 1]) * 4096 + cand[..., 2]
        best = np.argmax(key, axis=0)
        n = np.arange(len(q))
        asu = cand[best, n]
        # recover (j, s) with q = s (asu R_j): search the operators on the asu side
        eqa = self.equivalents(asu)  # asu R_j
        ht = asu @ self.tran.T  # (N, n_ops) a.t_j
        sigma = np.zeros(len(q), dtype=np.int64)
        shift = np.zeros(len(q))
        for j in range(self.n_ops):
            for s in (1, -1):
                hit = (sigma == 0) & np.all(s * eqa[j] == q, axis=1)
                sigma[hit] = s
                shift[hit] = s * 2.0 * np.pi * ht[hit, j]
        assert np.all(sigma != 0)
        centric = np.zeros(len(q), bool)
        base = np.zeros(len(q))
        absent = np.zeros(len(q), bool)
        eps = np.zeros(len(q), dtype=np.int64)
        for j in range(self.n_ops):
            same = np.all(eqa[j] == asu, axis=1)
            eps += same
            frac = ht[:, j] - np.rint(ht[:, j])
            absent |= same & (np.abs(frac) > 1e-6)
            neg = np.all(eqa[j] == -asu, axis=1) & ~centric
            centric |= neg
            base[neg] = np.mod(-np.pi * ht[neg, j], np.pi)
        if len(self.cen) > 1:  # lattice centring absences
            hc = q @ self.cen.T
            absent |= np.any(np.abs(hc - np.rint(hc)) > 1e-6, axis=1)
        return {
            "asu": asu,
            "sigma": sigma,
            "shift": np.mod(shift + np.pi, 2 * np.pi) - np.pi,
            "centric": centric,
            "base": base,
            "absent": absent,
            "epsilon": eps * len(self.cen),
        }


def canon_key(asu):
    asu = np.asarray(asu, dtype=np.int64)
    return (asu[..., 0] * 4096 + asu[..., 1]) * 4096 + asu[..., 2]
