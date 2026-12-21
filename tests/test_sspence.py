"""Small offline checks, including the repeated-index term and the sign of the MTZ."""

import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np

from sspence.anneal import field, score
from sspence.geometry import kernel, triple
from sspence.response import initial, permuted, shuffle
from sspence.run import check_arrays, solve


def synthetic():
    """Closed (h,0,0) triangles, including h+h=2h. No diffraction files needed."""
    n = 12
    a = dict(
        hkl=np.column_stack((np.arange(1, n + 1), np.zeros((n, 2), int))).astype("i4"),
        space_group="P 1",
        cell=[24, 10, 10, 90, 90, 90],
        fe=np.ones(n),
        order=np.arange(n),
        centric=np.zeros(n, bool),
        cbase=np.zeros(n),
    )
    h = np.array([(i - 1, j - 1, i + j - 1) for i in range(1, n) for j in range(i, n + 1 - i)], "i4")

    def terms(seed):
        rng = np.random.default_rng(seed)
        return dict(
            h=h.copy(),
            p=np.tile(np.array([1, 1, -1], "i4"), (len(h), 1)),
            c=rng.normal(size=len(h)) + 1j * rng.normal(size=len(h)),
            cen=a["centric"].astype("u1"),
            base=a["cbase"],
        )

    return a, terms


class Regression(unittest.TestCase):
    def test_score_and_export(self):
        a, load = synthetic()
        b = [dict(block=str(i), weight=i, start=10, count=4, shuffle=bool(i)) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test"
            solve(a, b, load, out, 2)
            for j, arm in enumerate(["measured", "shuffle"]):
                t = load(b[j]["weight"])
                z = np.load(out / (arm + ".npz"))
                best = score(t, z["phi"])
                qs = np.loadtxt(out / f"scores_{j + 1:02d}.csv", delimiter=",", skiprows=1)
                self.assertAlmostEqual(best, qs[:, 1].max(), places=6)
                m = gemmi.read_mtz_file(str(out / (arm + ".mtz")))
                self.assertEqual(m.nreflections, len(a["fe"]))
                grid = gemmi.read_ccp4_map(str(out / (arm + ".map"))).grid
                self.assertGreater(np.asarray(grid).std(), 0.0)
                self.assertTrue(np.isfinite(np.asarray(grid)).all())

    def test_harmonics(self):
        a, load = synthetic()
        t = load(0)
        check_arrays(a, t)
        p = initial(a, 92)
        A = field(t, p)
        q0 = score(t, p)
        self.assertTrue(np.any(np.abs(A["second"]) > 0))
        for j in np.flatnonzero(~a["centric"]):
            candidate = p.copy()
            candidate[j] += 0.42
            u, v = np.exp(1j * p[j]), np.exp(1j * candidate[j])
            dq = (A["first"][j] * (v - u) + A["second"][j] * (v * v - u * u)).real
            self.assertAlmostEqual(score(t, candidate) - q0, dq, places=8)
        t["h"][0, 0] = len(p)
        with self.assertRaises(ValueError):
            check_arrays(a, t)

    def test_shuffle(self):
        # Two different geometries are allowed to have different error scales.
        n = 24
        a = dict(
            y=np.arange(n, dtype=float),
            w_all=np.linspace(0.3, 1.0, n),
            free=np.arange(n) % 4 == 0,
            orb=np.arange(n) // 12,
            base=np.ones(n),
            scale=np.ones(n),
            fe=np.ones(2),
        )
        ix = shuffle(a, 7, 1)
        self.assertTrue((ix != np.arange(n)).any())
        for key in ("orb", "free"):
            np.testing.assert_array_equal(a[key][ix], a[key])
        q = permuted(a, ix)
        np.testing.assert_array_equal(a["y"], np.arange(n))
        self.assertFalse(np.array_equal(q["y"], a["y"]))

    def test_three_beam(self):
        # Independent 3x3 diagonalization at four settings, averaged over the same bins.
        a, b, c = 0.0011, 0.0007, 0.00043
        ex = np.array([[0.0, 0.0001, -0.00065]])
        f = kernel(630.0)
        vals = [np.array([x]) for x in (b, c)]
        y = np.zeros(1, complex)
        w = np.ones(1)
        triple()(1, 1, 1, a, *[x.ctypes.data for x in [*vals, ex, w, f, y]])

        def direct(theta):
            m = np.diag(ex[0].astype(complex))
            m[0, 1] = m[1, 0] = a
            m[0, 2] = m[2, 0] = b
            m[1, 2] = c * np.exp(1j * theta)
            m[2, 1] = m[1, 2].conjugate()
            lam, v = np.linalg.eigh(m)
            amp = v[1] * v[0].conj()
            gap = lam[:, None] - lam[None, :]
            k = np.fft.fft(f).real[1:81] / len(f)
            avg = np.exp(2j * np.pi * gap[:, :, None] * np.arange(100.0, 8100.0, 100.0)) @ k
            return (amp[:, None] * amp.conj()[None, :] * avg * np.sinc(100 * gap)).sum().real

        j = [direct(i * np.pi / 2) for i in range(4)]
        self.assertLess(abs(y[0] - 0.5 * (j[0] - j[2] - 1j * (j[1] - j[3]))), 1.0e-9)

    def test_projection(self):
        """Compare the fast score multiplier with explicit inverse covariance."""
        from sspence.response import derivatives, weights

        rng = np.random.default_rng(113)
        n = 48
        a = dict(
            y=rng.random(n),
            sig=rng.uniform(0.1, 0.2, n),
            w_all=np.ones(n),
            orb=np.arange(n) % 4,
            free=np.arange(n) % 9 == 0,
            fe=np.ones(4),
            scan=np.arange(n) // 6,
            crystal=np.arange(n) // 12,
            base=rng.uniform(0.4, 0.9, n),
            scale=rng.uniform(0.5, 1.25, n),
            d=np.full(n, 1.4),
            cc2=np.full(n, 0.1),
        )
        fj, w, mu = derivatives(a)
        m = weights(a)[2]
        keep = ~a["free"]
        q0 = (w @ (a["y"] - mu) ** 2) / (keep.sum() - 4)
        b = a["base"] * a["scale"]
        for family in range(4):
            k = np.flatnonzero((a["orb"] == family) & keep)
            cr = a["crystal"][k]
            cov = np.diag(1 / w[k]) + 0.24**2 * np.outer(mu[k], mu[k]) * (cr[:, None] == cr)
            P = np.linalg.inv(cov)
            h = P @ b[k]
            R = P - np.outer(h, h) / (b[k] @ h)
            np.testing.assert_allclose(R @ b[k], 0, atol=1e-12)
            np.testing.assert_allclose(
                fj[k], m[k] * a["scale"][k] * (R @ (a["y"][k] - mu[k])) / q0, atol=1e-12
            )
        self.assertTrue((fj[a["free"]] == 0).all())

    def test_invalid_phase_sign(self):
        a, load = synthetic()
        t = load(0)
        t["p"][0, 0] = 0
        with self.assertRaises(ValueError):
            check_arrays(a, t)
