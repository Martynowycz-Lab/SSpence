"""Compare the symmetry reduction with direct Fourier sums and the native score."""

import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np

from sspence import anneal, maps, response
from sspence.inputs import common_cell, contents
from sspence.symmetry import SymMap


class SymmetryTests(unittest.TestCase):
    def test_three_equal_phases(self):
        # In P3, h, g-h and -g can all be related by 120-degree rotations.
        m = SymMap("P3").map([[1, 0, 0], [-1, 1, 0], [0, 1, 0]])
        self.assertEqual(len(np.unique(m["asu"], axis=0)), 1)
        np.testing.assert_array_equal(m["sigma"] * [1, 1, -1], [1, 1, 1])
        for sign in (-1, 1):
            for centric in (0, 1):
                t = dict(
                    h=np.zeros((1, 3), "i4"),
                    p=np.full((1, 3), sign, "i4"),
                    cen=np.array([centric], "u1"),
                    base=np.array([np.pi / 4]),
                    c=np.array([2 + 3j]),
                )
                p0 = t["base"].copy()
                p, tr, _ = anneal.solve(t, p0, [0.0], 13)
                expect = abs((t["c"][0] * np.exp(sign * 3j * p0[0])).real) if centric else np.sqrt(13)
                self.assertAlmostEqual(tr[-1], expect)
                w = anneal.field(t, p0)
                self.assertAlmostEqual(w["third"][0], 2 + 3j * sign)
                self.assertAlmostEqual(w["confidence"][0], expect if centric else 0.0)

    def test_composition(self):
        atoms, factors = contents("C6H12N3O3Cl", 4)
        self.assertEqual(atoms, {"C": 24, "H": 48, "N": 12, "O": 12, "Cl": 4})
        self.assertEqual(len(factors["Cl"]), 9)
        with self.assertRaises(ValueError):
            contents("C6H9N3O2.HCl", 4)

    def test_groups(self):
        groups = list(gemmi.spacegroup_table())
        self.assertEqual({g.number for g in groups}, set(range(1, 231)))
        with tempfile.TemporaryDirectory() as tmp:
            for sg in groups:
                with self.subTest(group=sg.xhm()):
                    check_setting(sg, Path(tmp) / "test")


def check_setting(sg, target):
    r = np.random.default_rng(451)
    sy = SymMap(sg.xhm())
    ops = sg.operations()
    q = np.indices((7, 7, 7)).reshape(3, -1).T.astype("i4") - 3
    q = q[q.any(1)]
    m = sy.map(q)
    np.testing.assert_array_equal(m["absent"], ops.systematic_absences(q))
    np.testing.assert_array_equal(m["centric"], ops.centric_flag_array(q))
    np.testing.assert_array_equal(m["epsilon"], ops.epsilon_factor_array(q))
    q = q[~m["absent"]]
    m = sy.map(q)
    h, idx, ir = np.unique(m["asu"], axis=0, return_index=True, return_inverse=True)
    ir = ir.ravel()
    # One generic orbit gives exact structure factors for checking translations and signs.
    sites = np.array([op.apply_to_xyz([0.11192, 0.21873, 0.37711]) for op in ops])

    def potential(v):
        return np.exp(-2j * np.pi * (v @ sites.T)).sum(1)

    v = potential(h)
    pred = np.where(m["sigma"] > 0, v[ir], v[ir].conj()) * np.exp(1j * m["shift"])
    np.testing.assert_allclose(potential(q), pred, atol=1e-10)
    cen, base = m["centric"][idx], m["base"][idx]
    np.testing.assert_allclose((v * np.exp(-1j * base)).imag[cen], 0, atol=1e-10)
    # Sample actual closed reciprocal triangles. Compare contracted Q to the unreduced sum.
    lookup = {tuple(x): j for j, x in enumerate(q)}
    edges = []
    for i, j in r.integers(len(q), size=(1024, 2)):
        k = lookup.get(tuple(q[i] + q[j]))
        if k is not None:
            edges.append((i, j, k))
        if len(edges) == 48:
            break
    e = np.array(edges)
    a = dict(
        hkl=h,
        centric=cen,
        cbase=base,
        e_u=ir[e],
        e_s=m["sigma"][e] * [1, 1, -1],
        e_const=m["shift"][e] @ [1, 1, -1],
        C=r.normal(size=len(e)) + 1j * r.normal(size=len(e)),
    )
    t = response.build(a)
    p, tr, _ = anneal.solve(t, response.initial(a, 11), [0.8, 0.2, 0.0, 0.0], 119)
    direct = (a["C"] * np.exp(1j * ((a["e_s"] * p[a["e_u"]]).sum(1) + a["e_const"]))).real.sum()
    np.testing.assert_allclose(tr[-1], direct, atol=1e-10)
    np.testing.assert_allclose(np.sin(p[cen] - base[cen]), 0, atol=1e-12)
    cell = common_cell([[12, 13, 15, 88, 94, 97]], sy)
    data = dict(hkl=h, fe=np.ones(len(h)), cell=cell, space_group=sg.xhm(), centric=cen)
    maps.export(target, data, p, np.ones(len(h), bool), np.ones(len(h)))
    mtz = gemmi.read_mtz_file(str(target.with_suffix(".mtz")))
    assert mtz.spacegroup.operations() == ops, (sg.xhm(), mtz.spacegroup.xhm())
    grid = gemmi.read_ccp4_map(str(target.with_suffix(".map"))).grid
    # Recover coefficients independently from the actual full-cell CCP4 values.
    back = np.fft.ifftn(np.asarray(grid)) * grid.unit_cell.volume
    np.testing.assert_allclose(back[tuple(q.T)], np.exp(-1j * (m["sigma"] * p[ir] + m["shift"])), atol=5e-6)
