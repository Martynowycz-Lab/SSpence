"""Signed observations, random-phase Bloch backgrounds and three-beam path responses.

The potential table contains measured amplitudes and reproducible random phases
under space-group symmetry. Each response retains 80 thickness bins, 100 Å wide.
"""

from __future__ import annotations

import multiprocessing as mp
from contextlib import nullcontext


import time
from pathlib import Path

import numpy as np

from sspence._grond.bloch.config import Config
from sspence._grond.bloch.errors import LocalSgCrossingError
from sspence._grond.bloch.numerics import target_coupling_eigh
from sspence._grond.bloch.thickness import uniform_grid_amplitudes
from sspence._grond.engine.bloch_engine import XDSBlochPort
from sspence._grond.io.xds import XDSData

NB, DB = 80, 100.0  # thickness bins: [50 + 100 k, 150 + 100 k) A, centres 100 .. 8000 A
TC = DB * (np.arange(NB) + 1.0)
FINE = 10  # fine nodes per bin for the Bloch responses
_G = {}


class Serial:
    def map(self, fn, values, chunksize):
        return list(map(fn, values))


def worker_pool(n):
    return nullcontext(Serial()) if n == 1 else mp.get_context("fork").Pool(n)


class TablePort(XDSBlochPort):
    """XDSBlochPort whose F_e is a table (set TablePort.TAB = (lims, cube) before constructing)."""

    TAB = None

    def _lookup(self, hkls):
        lims, cube = TablePort.TAB
        hkls = np.asarray(hkls, dtype=int).reshape(-1, 3)
        idx = hkls + np.array(lims)
        ok = np.all((idx >= 0) & (idx <= 2 * np.array(lims)), axis=1)
        out = np.zeros(len(hkls), dtype=np.complex128)
        out[ok] = cube[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out

    def fe_cube(self, lims):
        if tuple(lims) == tuple(self.TAB[0]):
            return self.TAB[1]
        lims = tuple(int(n) for n in lims)
        h, k, ell = np.meshgrid(*[np.arange(-n, n + 1) for n in lims], indexing="ij")
        self.ug_build = {"builder": "table"}
        return self._lookup(np.stack([h.ravel(), k.ravel(), ell.ravel()], axis=1)).reshape(h.shape)

    def fe_array(self, hkls):
        return self._lookup(hkls)

    def build_pool(self):
        """Top-up pool without the reflections whose table amplitude is zero (not measured): they couple to nothing."""
        pool, ug = super().build_pool()
        keep = np.abs(ug) > 0
        return pool[keep], ug[keep]


def make_config(data, opts):
    sigma = float(opts.get("mosaicity_sigma_deg", 0.1))
    return Config(
        n_basis=int(opts.get("n_basis", 110)),
        n_points=int(opts.get("n_points", 60)),
        sg_window_mode=opts.get("sg_window_mode", "dials_bbox"),
        mosaicity_mode=opts.get("mosaicity_mode", "transverse_target") if sigma > 0 else "none",
        mosaicity_sigma_deg=sigma,
        mosaicity_points=int(opts.get("mosaicity_points", 3)) if sigma > 0 else 1,
        mosaic_rule=opts.get("mosaic_rule", "gauss_hermite"),
        topup_d_min=float(opts.get("topup_d_min", 0.8)),
        frame_offset=float(opts.get("frame_offset", 0.0)),
    )


def _plan(row):
    port = _G["port"]
    try:
        static, exc, w, hk, deltas = port.row_prediction_plan(int(row))
    except LocalSgCrossingError as e:
        return (int(row), type(e).__name__)
    born1 = float(np.sum(w * np.array([port.born_thickness_average(1.0, float(d)) for d in deltas])))
    return int(row), static, exc, w, np.asarray(hk, dtype=np.int16), born1


def _resp(task):
    name, pos = task
    lims, cube = _G["cubes"][name]
    _row, static, exc, w, hk, _b = _G["plans"][pos]
    hk = hk.astype(int)
    diffs = hk[None, :, :] - hk[:, None, :]
    fac = cube[diffs[..., 0] + lims[0], diffs[..., 1] + lims[1], diffs[..., 2] + lims[2]]
    hs = (static * fac).astype(static.dtype)
    n = len(hs)
    lam = np.empty((len(exc), n))
    cpl = np.empty((len(exc), n), dtype=np.complex128)
    di = np.diag_indices(n)
    for p in range(len(exc)):
        h = hs.copy()
        h[di] += exc[p].astype(h.real.dtype)
        lam[p], cpl[p] = target_coupling_eigh(h)
    t0, dt, nt = TC[0] - DB / 2 + DB / FINE / 2, DB / FINE, NB * FINE
    out = []
    for inv in (False, True):
        fine = w @ (np.abs(uniform_grid_amplitudes(lam, cpl, t0, dt, nt, inverse=inv)) ** 2)
        out.append(fine.reshape(NB, FINE).mean(1).astype(np.float32))
    return pos, out[0], out[1]


def _design(pos):
    """Thickness-resolved first-harmonic response of the 3-beam systems (0, h, g) for the beams g listed in keep."""
    _row, static, exc, w, hk, _b = _G["plans"][pos]
    keep = _G["keep"][pos]
    if not len(keep):
        return np.zeros((0, NB), dtype=np.complex64)
    s = static.astype(np.complex128)
    exc = exc.astype(float)
    m10, mj0, m1j = abs(s[1, 0]), np.abs(s[keep, 0]), np.abs(s[1, keep])
    P, J = exc.shape[0], len(keep)
    res = []
    for theta in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        h = np.zeros((P, J, 3, 3), dtype=np.complex128)
        h[:, :, 0, 0] = exc[:, 0][:, None]
        h[:, :, 1, 1] = exc[:, 1][:, None]
        h[:, :, 2, 2] = exc[:, keep]
        h[:, :, 1, 0] = h[:, :, 0, 1] = m10
        h[:, :, 2, 0] = h[:, :, 0, 2] = mj0[None, :]
        h[:, :, 1, 2] = m1j[None, :] * np.exp(1j * theta)
        h[:, :, 2, 1] = np.conj(h[:, :, 1, 2])
        lam, v = np.linalg.eigh(h)
        c = v[:, :, 1, :] * np.conj(v[:, :, 0, :])
        inten = np.repeat(np.sum(np.abs(c) ** 2, axis=-1)[:, :, None], NB, axis=2)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            x = (lam[:, :, a] - lam[:, :, b])[:, :, None]
            inten += 2.0 * np.real(
                (c[:, :, a] * np.conj(c[:, :, b]))[:, :, None]
                * np.exp(2j * np.pi * x * TC)
                * np.sinc(x * DB)
            )
        res.append(np.einsum("p,pjt->jt", w, inten))
    return (((res[0] - res[2]) - 1j * (res[1] - res[3])) / 2).astype(np.complex64)


def select_rows(data, d_min, min_peak, symmap):
    hkl = np.asarray(data.hkl, dtype=int)
    d = np.array([data.cell.calculate_d(list(map(int, h))) if any(h) else np.inf for h in hkl])
    absent = symmap.sg.operations().systematic_absences(hkl.astype("i4"))
    ok = (d >= d_min) & np.isfinite(d) & (np.asarray(data.sigma) > 0) & np.isfinite(data.iobs) & ~absent
    if min_peak > 0:
        ok &= np.asarray(data.peak) >= min_peak
    return np.where(ok)[0], d


def table_cube(lims, hkl_asu, fe_abs, phi_asu, symmap):
    """Dense cube of the engine's F_e on |h|,|k|,|l| <= lims for phases phi = arg V on the asu; zero where not listed."""
    from sspence.symmetry import canon_key

    shape = tuple(2 * n + 1 for n in lims)
    val, src, sign = np.zeros(shape, complex), np.zeros(shape, int), np.ones(shape, int)
    eq = symmap.equivalents(hkl_asu).reshape(-1, 3)
    q = np.unique(np.vstack((eq, -eq)), axis=0)
    q = q[(abs(q) <= np.asarray(lims)).all(1)]
    m = symmap.map(q)
    keys = canon_key(hkl_asu)
    order = np.argsort(keys)
    j = order[np.searchsorted(keys[order], canon_key(m["asu"]))]
    assert np.array_equal(hkl_asu[j], m["asu"])
    idx = tuple((q + lims).T)
    src[idx], sign[idx] = j, m["sigma"]
    val[idx] = fe_abs[j] * np.exp(-1j * (m["sigma"] * phi_asu[j] + m["shift"]))
    return val, (val != 0, src, sign)


def process_scan(scan, spec, symmap, out_dir, workers, table=None, n_sets=2, seed=0, log=print):
    """Stage 'geom' (table None): rows + unit Born factors. Stage 'full': random-phase responses and 3-beam responses.

    table = dict(hkl (n, 3) asu, fe (n,) absolute |F_e| in A, phi_ref (n,)). Writes OUT/geom_<scan>.npz or
    OUT/scan_<scan>.npz (never overwrites)."""
    stage = "geom" if table is None else "scan"
    out = Path(out_dir) / f"{stage}_{scan['name']}.npz"
    if out.exists():
        return out
    t_start = time.time()
    data = XDSData(Path(scan["hkl"]), hkl_transform=scan.get("transform", "identity"))
    cfg = make_config(data, spec.get("engine", {}))
    cell = (data.cell.a, data.cell.b, data.cell.c, data.cell.alpha, data.cell.beta, data.cell.gamma)
    lims = tuple(int(v) for v in data.cell.get_hkl_limits(float(cfg.ug_d_min)))
    idx, d = select_rows(data, float(spec["d_min"]), float(spec.get("min_peak", 90.0)), symmap)
    if "cell" in spec:
        # Apply the common-cell gate before the Born merge, as in the peptide series.
        import gemmi

        common = gemmi.UnitCell(*spec["cell"])
        idx = idx[common.calculate_d_array(data.hkl[idx].astype("i4")) >= float(spec["d_min"]) - 1e-8]
    if table is not None and "amplitude_sweeps" in spec:
        from sspence.symmetry import canon_key

        available = np.isin(canon_key(symmap.map(data.hkl[idx])["asu"]), canon_key(table["hkl"]))
        if not available.all():
            np.savetxt(
                out.with_suffix(".unsupported.txt"),
                idx[~available],
                fmt="%d",
                header="zero-based row absent from the initial amplitude table",
            )
            idx = idx[available]
    hkl_rows = np.asarray(data.hkl, dtype=int)[idx]
    if table is None:
        cube = np.ones(tuple(2 * n + 1 for n in lims), dtype=np.complex128)  # geometry only
    else:
        cube, (hit, src, sig) = table_cube(lims, table["hkl"], table["fe"], table["phi_ref"], symmap)
    TablePort.TAB = (lims, cube)
    port = TablePort(data, cfg)
    _G.update(port=port)

    with worker_pool(workers) as pool:
        plans = pool.map(_plan, [int(i) for i in idx], chunksize=8)
    bad = [p for p in plans if len(p) == 2]
    if bad:
        np.savetxt(
            out.with_suffix(".excluded.txt"),
            [r[0] for r in bad],
            fmt="%d",
            header="zero-based input row, no local crossing",
        )
        good = np.array([len(p) != 2 for p in plans])
        idx, hkl_rows = idx[good], hkl_rows[good]
        plans = [p for p in plans if len(p) != 2]
        log(f"  {scan['name']}: {len(bad)} rows dropped, no row plan ({sorted(set(b[1] for b in bad))})")
    if not len(idx):
        raise ValueError(f"No usable rows in {scan['name']}")
    _G.update(plans=plans)
    nb = np.array([len(p[1]) for p in plans])
    born1 = np.array([p[5] for p in plans])
    common = dict(
        idx=idx,
        hkl=hkl_rows,
        y=np.asarray(data.iobs)[idx],
        sig=np.asarray(data.sigma)[idx],
        zcal=np.asarray(data.zcal)[idx],
        d=d[idx],
        born1=born1,
        basis=nb,
        cell=np.array(cell),
        wavelength=float(data.wavelength),
        osc=float(data.oscillation_range),
        ug_scale=float(port.ug_scale()),
        h10_per_fe=np.array([abs(p[1][1, 0]) for p in plans]) if table is None else 0.0,
    )
    if table is None:
        np.savez(out, **common)
        log(
            f"geom {scan['name']}: {len(idx)} rows, basis median {np.median(nb):.0f}, {time.time() - t_start:.0f}s"
        )
        return out
    # Each probe adds independent random offsets to the random phase table.
    asu_info = symmap.map(table["hkl"])
    rng = np.random.default_rng([20261118, 77, seed])
    cubes, deltas = {}, []
    for k in range(n_sets):
        delta = rng.uniform(0, 2 * np.pi, len(table["hkl"]))
        delta[asu_info["centric"]] = np.pi * rng.integers(0, 2, int(asu_info["centric"].sum()))
        deltas.append(delta)
        fac = np.ones(cube.shape, dtype=np.complex64)
        # ig_predict convention: static[i, j] = V(h_i - h_j) is multiplied by fac(h_j - h_i), so fac(g) = exp(-i sigma(g) delta)
        fac[hit] = np.exp(-1j * sig[hit] * delta[src[hit]])
        cubes[k] = (lims, fac)
    _G.update(cubes=cubes)
    base = np.zeros((2 * n_sets, len(idx), NB), dtype=np.float32)
    with worker_pool(workers) as pool:
        for k in range(n_sets):
            res = pool.map(_resp, [(k, i) for i in range(len(idx))], chunksize=4)
            base[2 * k] = np.array([r[1] for r in res])
            base[2 * k + 1] = np.array([r[2] for r in res])
    # three-beam responses for the beams whose own reflection and the difference to the target are in the table
    measured = set(map(tuple, symmap.map(table["hkl"])["asu"]))
    keep, e_pos, e_g = [], [], []
    for i, p in enumerate(plans):
        hk = p[4].astype(int)
        g = hk[2:]
        a1, a2 = symmap.map(g)["asu"], symmap.map(hk[1][None, :] - g)["asu"]
        ok = (
            np.array([tuple(x) in measured and tuple(y) in measured for x, y in zip(a1, a2)], dtype=bool)
            if len(g)
            else np.zeros(0, bool)
        )
        ok &= (np.abs(p[1][2:, 0]) > 0) & (np.abs(p[1][1, 2:]) > 0)
        keep.append(np.where(ok)[0] + 2)
        e_pos.append(np.full(int(ok.sum()), i, dtype=np.int32))
        e_g.append(g[ok].astype(np.int16))
    _G.update(keep=keep)
    with worker_pool(workers) as pool:
        des = pool.map(_design, range(len(idx)), chunksize=4)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        **common,
        base=base,
        deltas=np.array(deltas),
        e_pos=np.concatenate(e_pos),
        e_g=np.concatenate(e_g),
        e_c=np.concatenate(des),
        h10=np.array([abs(p[1][1, 0]) for p in plans]),
    )
    tmp.rename(out)
    log(
        f"scan {scan['name']}: {len(idx)} rows, {sum(len(k) for k in keep)} responses, {n_sets} sets, {time.time() - t_start:.0f}s"
    )
    _G.clear()
    return out
