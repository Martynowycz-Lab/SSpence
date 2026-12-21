"""Precompute three-beam paths from the angular integration used in crambin."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.stats import gamma

from .build import library
from .symmetry import SymMap, canon_key
from .transforms import rotation_matrix


@lru_cache(None)
def kernel(mean):
    """Fourier transform of the normalized 100 Å thickness bins."""
    w = np.diff(gamma.cdf(np.arange(50.0, 8051.0, 100.0), a=2.0, scale=mean / 2))
    f = np.zeros(32768)
    f[1:81] = w / w.sum()
    return np.ascontiguousarray(np.fft.ifft(f) * len(f))


def transverse(d):
    beam = d.s0.copy()
    beam /= np.linalg.norm(beam)
    scan = d.axis.copy()
    scan -= np.dot(scan, beam) * beam
    if np.linalg.norm(scan) < 1e-12:
        raise ValueError("Spindle parallel to beam")
    along = scan / np.linalg.norm(scan)
    axis = np.cross(beam, along)
    axis /= np.linalg.norm(axis)
    # Retain the original 3-node comparison grid in the union. Its extra nodes have zero weight.
    x = np.linspace(-3.0, 3.0, 15)
    u = np.unique(np.r_[x, np.polynomial.hermite.hermgauss(3)[0] * np.sqrt(2.0)])
    weights = np.zeros(len(u))
    v = np.exp(-0.5 * x**2)
    weights[np.searchsorted(u, x)] = v / v.sum()
    rotations = np.array(
        [rotation_matrix(axis, float(t * d.mosaic)) @ rotation_matrix(along, 0.0) for t in u]
    )
    return rotations, weights


def excitation(d, h, omega):
    theta = np.radians(float(omega))
    R = d.axis_eye + np.sin(theta) * d.axis_cross + (1.0 - np.cos(theta)) * d.axis_cross2
    transform = d.setting_rotation @ R @ d.fixed_rotation @ d.A_for_omega(omega)
    g = (transform @ np.asarray(h, dtype=float).T).T
    return (d.k**2 - np.sum((d.s0 + g) ** 2, axis=1)) / (2 * d.k)


class CrossingError(Exception):
    """A target has no usable local excitation-error crossing."""


def fixed_crossing(d, h, omega, goal):
    """Follow a shallow but monotonic Ewald crossing in at most eight local steps."""
    if d.A_at_scan_points is not None:
        raise CrossingError
    import math

    g = d.fixed_rotation @ d.A @ h.astype(float)
    beam = d.setting_rotation.T @ d.s0
    parallel = d.axis * float(d.axis @ g)
    cosine = float(beam @ (g - parallel))
    sine = float(beam @ np.cross(d.axis, g))
    radius = math.hypot(cosine, sine)
    if radius <= 1.0e-15:
        raise CrossingError
    phase = math.atan2(sine, cosine)
    osc = abs(d.oscillation_range)
    bound = max(2 * osc, min(2.0, 10 * osc))
    s0 = float(excitation(d, h[None, :], omega)[0])
    curr = omega
    for step in range(1, 9):
        v = s0 + (goal - s0) * (step / 8)
        ratio = (-float(d.k) * v - 0.5 * float(g @ g) - float(beam @ parallel)) / radius
        if abs(ratio) > 1 + 1.0e-12:
            raise CrossingError
        offset = math.acos(max(-1.0, min(1.0, ratio)))
        candidates = [
            math.degrees(b + 2 * math.pi * round((math.radians(curr) - b) / (2 * math.pi)))
            for b in (phase - offset, phase + offset)
        ]
        nxt = min(candidates, key=lambda val: abs(val - curr))
        if (
            abs(nxt - curr) > bound + 1e-10
            or math.sin(math.radians(nxt) - phase) * math.sin(math.radians(omega) - phase) <= 0
        ):
            raise CrossingError
        curr = nxt
    return curr


def integrate(d, r, h, corr, weights):
    """Re-solve the angle at each mosaic orientation. Preserve the target profile."""
    om = d.omega_from_z(d.zcal[r])
    t = h[1]
    cen = excitation(d, t[None, :], om)[0]
    target = cen + np.linspace(-0.002, 0.002, 36)

    def mat(omega):
        rad = np.radians(omega)
        R = (
            d.axis_eye
            + np.sin(rad)[:, None, None] * d.axis_cross
            + (1.0 - np.cos(rad))[:, None, None] * d.axis_cross2
        )
        return d.setting_rotation @ R @ d.fixed_rotation @ d.A_for_omegas(omega)

    def sg(omega, cor):
        g = mat(omega) @ np.asarray(t, dtype=float).reshape(3, 1)
        if cor is not None:
            g = cor @ g
        return (d.k**2 - np.sum((d.s0 + g[:, :, 0]) ** 2, axis=1)) / (2 * d.k)

    def solve(omega, cor, goals):
        active = np.arange(len(omega))
        der = np.zeros_like(omega)
        for it in range(12):
            xx = omega[active]
            cc = cor[active] if cor is not None else None
            delta = sg(xx, cc) - goals[active]
            slope = (sg(xx + 0.0001, cc) - sg(xx - 0.0001, cc)) / 0.0002
            if not np.all(abs(slope) > 1e-12):
                raise CrossingError
            move = delta / slope
            der[active] = slope
            omega[active] -= move
            active = active[abs(move) >= 1.0e-10]
            if not len(active):
                break
        return omega, der

    x, _ = solve(np.full(len(target), om, dtype=float), None, target)
    if np.max(abs(x - om)) > 10 or np.max(abs(sg(x, None) - target)) > 1e-7:
        x = np.array([fixed_crossing(d, t, om, v) for v in target])
    C = np.repeat(corr, len(target), axis=0)
    goals = np.tile(target, len(corr))
    # On shallow crossings individual mosaic nodes can miss their target after 12 steps.
    # The paper calculation checks the final excitation range only.
    xv, der = solve(np.tile(x, len(corr)), C, goals)
    g = C @ (mat(xv) @ np.asarray(h, dtype=float).T)
    ex = (d.k**2 - np.sum((d.s0[:, None] + g) ** 2, axis=1)) / (2 * d.k)
    if not np.isfinite(ex).all() or np.max(abs(ex[:, 1])) > 0.01:
        raise CrossingError
    profile = 1.0 / abs(der).reshape(len(corr), -1)
    profile *= len(target) / profile.sum(1)[:, None]
    return np.ascontiguousarray(ex), np.ascontiguousarray((profile * weights[:, None]).ravel())


@lru_cache(None)
def triple():
    f = library("triple").eval3
    f.argtypes = [ct.c_int] * 3 + [ct.c_double] + [ct.c_void_p] * 6
    f.restype = None
    return f


class Paths:
    """Pre-index all measured symmetry equivalents. The order matters for ties."""

    def __init__(self, table):
        sym = SymMap(str(table["space_group"]))
        self.table = table
        eq = sym.equivalents(table["hkl"]).reshape(-1, 3)
        q = np.unique(np.vstack((eq, -eq)), axis=0)
        m = sym.map(q)
        keys = canon_key(table["hkl"])
        lookup = {int(k): i for i, k in enumerate(keys)}
        self.q = q
        self.indices = np.array([lookup[int(v)] for v in canon_key(m["asu"])])
        self.sign = m["sigma"]
        self.shift = m["shift"]
        self.keys = canon_key(q)
        if not (np.diff(self.keys) > 0).all():
            raise ValueError("Miller index exceeds packed-key range")

    def sweep(self, d, rows, idx, thickness, cut):
        # The original potential lookup uses the cell at SHELX CELL precision.
        import gemmi

        cell = gemmi.UnitCell(*(round(v, 5 if k < 3 else 4) for k, v in enumerate(d.cell.parameters)))
        allq = self.q
        pool = np.flatnonzero(cell.calculate_d_array(allq.astype("i4")) >= cut - 1e-12)
        # Match GROND's rounded Compton wavelength here. The original two-beam
        # expression uses the extra digits in Sweep.coeff.
        ug = float(np.sqrt(1.0 + (0.024263102 / d.wavelength) ** 2)) / (np.pi * d.cell.volume)
        mag = self.table["fe"] * (ug / (2 * d.k))
        power = (self.table["fe"][self.indices] * ug) ** 2
        corr, weights = transverse(d)
        fun = triple()
        f = kernel(thickness)

        @lru_cache(128)
        def nearby(bucket):
            err = excitation(d, allq[pool], bucket * 0.2)
            return pool[abs(err) < 0.0125]

        records = []
        skipped = []
        for j, r in zip(rows, idx):
            target = d.hkl[r]
            om = d.omega_from_z(d.zcal[r])
            ids = nearby(round(om / 0.2))
            error = abs(excitation(d, allq[ids], om))
            good = np.flatnonzero((error <= 0.01) & np.any(allq[ids] != target, axis=1))
            rank = power[ids] / (error + 1.0e-5)
            first = ids[good[np.argsort(-rank[good], kind="stable")[:34]]]
            diff = target - allq[first]
            second = np.searchsorted(self.keys, canon_key(diff)).clip(max=len(allq) - 1)
            keep = np.all(allq[second] == diff, axis=1)
            first, second = first[keep], second[keep]
            if not len(first):
                continue
            final = np.searchsorted(self.keys, canon_key(target))
            h = np.vstack([[0, 0, 0], target, allq[first]])
            try:
                ex, w = integrate(d, r, h, corr, weights)
            except CrossingError:
                skipped.append(int(j))
                continue
            lookup = np.column_stack([first, second, np.full(len(first), final)])
            u = self.indices[lookup]
            signs = self.sign[lookup] * [1, 1, -1]
            shift = self.shift[first] + self.shift[second] - self.shift[final]
            a, b = mag[u[:, 0]], mag[u[:, 1]]
            c = np.zeros(len(first), complex)
            fun(len(ex), 1, len(c), mag[u[0, 2]], *[v.ctypes.data for v in (a, b, ex, w, f, c)])
            if not np.isfinite(c).all():
                raise ArithmeticError(f"Invalid diffraction response in {d.name} row {r}")
            records.append(
                (
                    np.full(len(c), j, "i4"),
                    u.astype("i4"),
                    signs.astype("i1"),
                    shift.astype("f4"),
                    c.astype("c8"),
                )
            )
        return records, skipped
