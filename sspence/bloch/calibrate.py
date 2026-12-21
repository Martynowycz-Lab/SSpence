"""Fit scan thickness distributions and smooth scales to random-phase intensities.

This is the calibration used by the many-beam series. Only the resulting
baseline and linear response enter the first-harmonic phase search.
"""

import json

import numpy as np
from scipy.stats import gamma

from sspence.baseline import fit_frame_scales, scale_nodes

MEANS = np.round(200.0 * 1.12 ** np.arange(31)).astype(float)
EDGES = np.arange(50.0, 8051.0, 100.0)


def distribution(pair):
    j, k = pair
    mean = MEANS[j]
    if k < 4:
        shape = 2.0**k
        cdf = gamma.cdf(EDGES, a=shape, scale=mean / shape)
    else:
        width = 0.5 if k == 4 else 1.0
        lo, hi = mean * (1 - width), mean * (1 + width)
        cdf = np.clip((EDGES - lo) / (hi - lo), 0, 1)
    w = np.diff(cdf)
    return w / w.sum()


def group_sum(rows, values, n):
    return np.bincount(rows, values.real, n) + 1j * np.bincount(rows, values.imag, n)


class Calibrate:
    def __init__(self, z):
        meta = json.loads(str(z["meta"]))
        self.names = meta["scans"]
        self.z = z
        self.scan = z["scan"]
        self.row = z["e_row"]
        self.orb = z["orb"]
        self.y = z["y"].astype(float)
        sig = z["sig"].astype(float)
        self.w0 = 1.0 / (sig**2 + (0.10 * np.maximum(self.y, sig)) ** 2)
        self.free = np.random.default_rng([20261118, 41]).random(len(self.y)) < 0.1
        n = len(self.names)
        self.ns = n
        self.nu = len(z["u_hkl"])
        self.rs = [slice(*np.searchsorted(self.scan, [i, i + 1])) for i in range(n)]
        self.es = [slice(*np.searchsorted(self.scan[self.row], [i, i + 1])) for i in range(n)]
        self.nodes = {i: scale_nodes(z["zcal"][self.rs[i]], meta["osc"][i]) for i in range(n)}
        # Recreate the two random probes and their inverses on the same phase convention.
        tests = z["u_phi_ref"][None, :] + z["deltas"]
        self.vk = np.empty((2 * len(tests), len(self.row)), np.complex64)
        for i, ph in enumerate(tests):
            arg = (z["e_s"].astype("i8") * ph[z["e_u"]]).sum(1) + z["e_const"].astype(float)
            self.vk[2 * i] = np.exp(1j * arg)
            self.vk[2 * i + 1] = np.exp(-1j * arg)

    def predict(self, i, dist):
        """Regress random-phase Bloch differences on the first and second harmonics."""
        z = self.z
        rs, es = self.rs[i], self.es[i]
        weights = distribution(dist).astype("f4")
        B = z["base"][rs] @ weights
        c = (z["e_c"][es] @ weights).astype(complex)
        rows = self.row[es] - rs.start
        v = np.stack([group_sum(rows, c * probe[es], len(B)) for probe in self.vk], axis=1)
        c2 = np.bincount(rows, abs(c) ** 2, len(B))
        reference = np.maximum(B.mean(1), 1.0e-30).astype(float)
        linear = v.real
        quad = abs(v) ** 2 - c2[:, None]
        square = (v**2).real

        def delta(x):
            return x[:, 1:] - x[:, :-1]

        den = reference[:, None]
        target = (delta(B.astype(float)) / den).ravel()
        design = np.stack(
            [
                (delta(linear) / den).ravel(),
                (delta(quad) / (4 * den * den)).ravel(),
                (delta(square) / (4 * den * den)).ravel(),
            ],
            axis=1,
        )
        g = np.linalg.lstsq(design, target, rcond=None)[0]
        g[0] = np.clip(g[0], 0.1, 1.5)
        base = np.mean(B - g[0] * linear - (g[1] * quad + g[2] * square) / (4 * reference)[:, None], axis=1)
        return np.maximum(base, 0.05 * reference), c, g[0]

    def total(self):
        pt = np.sqrt(self.w) * self.scale / self.norm
        p = pt * self.base
        self.num = np.bincount(self.orb, self.yt * p, self.nu)
        self.den = np.bincount(self.orb, p**2, self.nu)
        self.factor = np.maximum(self.num, 0) / np.maximum(self.den, 1.0e-300)
        self.q = self.yy - float(np.sum(np.maximum(self.num, 0) ** 2 / np.maximum(self.den, 1.0e-300)))
        return self.q

    def refit(self):
        pred = np.maximum(self.factor[self.orb] * self.base, 0.0)
        self.scale = fit_frame_scales(self.y, self.w, pred, self.scan, self.z["zcal"], self.nodes)
        self.scale /= np.exp(np.mean(np.log(self.scale)))
        self.total()

    def sweep(self, i, first):
        """Try the full thickness grid, then only neighbors of the chosen mean."""
        rs = self.rs[i]
        j, k = self.dist[i]
        if first:
            choices = [(jj, kk) for jj in range(0, len(MEANS), 2) for kk in range(6)]
        else:
            choices = [(jj, k) for jj in (j - 2, j - 1, j + 1, j + 2) if 0 <= jj < len(MEANS)] + [
                (j, kk) for kk in range(6) if kk != k
            ]
        start = self.scale[rs].copy()
        keep = (self.q, (j, k), self.base[rs].copy(), start)
        for dist in choices:
            base, _, _ = self.predict(i, dist)
            self.base[rs] = base
            self.scale[rs] = start
            q = np.sqrt(self.w[rs]) / self.norm * start * self.factor[self.orb[rs]] * base
            nu = float(np.sum(self.yt[rs] * q) / max(np.sum(q * q), 1.0e-300))
            if nu > 0:
                self.scale[rs] *= nu
            if self.total() < keep[0]:
                keep = (self.q, dist, base, self.scale[rs].copy())
        _, self.dist[i], self.base[rs], self.scale[rs] = keep
        self.total()

    def fit(self):
        self.w = self.w0.copy()
        self.w[self.free] = 0.0
        self.norm = float(np.sqrt(np.mean((np.sqrt(self.w) * self.y) ** 2)))
        self.yt = np.sqrt(self.w) * self.y / self.norm
        self.yy = float(np.sum(self.yt**2))
        self.base = np.empty_like(self.y)
        self.scale = np.ones_like(self.y)
        self.dist = [(12, 1)] * self.ns
        for i, rs in enumerate(self.rs):
            self.base[rs] = self.predict(i, self.dist[i])[0]
        self.total()
        self.refit()
        for step in range(4):
            for i in range(self.ns):
                self.sweep(i, step == 0)
            self.refit()

    def run(self):
        self.fit()
        # Relative error by amplitude sextile and third of a scan.
        f = self.z["u_fe"][self.orb]
        limits = np.quantile(f, np.linspace(0, 1, 7))
        x = np.searchsorted(limits[1:-1], f, side="right")
        u = np.zeros(len(f))
        for rs in self.rs:
            z = self.z["zcal"][rs]
            u[rs] = (z - z.min()) / max(np.ptp(z), 1.0e-9)
        cls = x * 3 + np.minimum((3 * u).astype(int), 2)
        work = self.w > 0
        res = self.yt - self.factor[self.orb] * (np.sqrt(self.w) * self.scale / self.norm) * self.base
        cnt = np.bincount(cls[work], minlength=int(cls.max() + 1))
        dof = work.sum() - len(np.unique(self.orb[work]))
        v = np.bincount(cls[work], res[work] ** 2, len(cnt)) / np.maximum(cnt, 1) * (work.sum() / dof)
        rel = v / np.average(v, weights=np.maximum(cnt, 1.0e-9))
        if np.any(rel[cls] <= 0):
            raise ValueError("Too few rows for empirical calibration")
        self.w0 = self.w0 / rel[cls]
        self.fit()
        gain = []
        c = []
        for i, dist in enumerate(self.dist):
            _, amps, k = self.predict(i, dist)
            c.append(k * amps)
            gain.append(k)
        return self.base, self.scale, self.w0, self.free, np.array(gain), np.concatenate(c)
