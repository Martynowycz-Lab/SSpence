"""Recalculate the interference for the fitted nuisance parameters on the 15-node grid."""

import functools
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

from sspence.geometry import triple
from sspence.response import validate
from sspence.symmetry import canon_key

from . import bloch_rows as B
from .calibrate import MEANS, Calibrate, distribution
from .collect_rows import Symmetry


@functools.lru_cache(32)
def compact(lims):
    eq = sy.equivalents(table["hkl"]).reshape(-1, 3)
    T = np.unique(np.concatenate([eq, -eq]), axis=0)
    T = T[(abs(T) <= np.array(lims)).all(1)]
    lims = np.maximum(1, np.max(abs(T), 0))
    cube = np.zeros(tuple(2 * lims + 1), complex)
    src, sign, off = look(T)
    assert min(src) >= 0
    cube[tuple((T + lims).T)] = table["fe"][src] * np.exp(-1j * (sign * table["phi_ref"][src] + off))
    return tuple(lims), cube


@functools.lru_cache(8)
def port(i):
    sc = spec["scans"][i]
    opts = {**spec["engine"], **sc["engine"]}
    sig = opts["mosaicity_sigma_deg"]
    old = opts["n_basis"]
    opts["n_basis"] = max(old, 36)
    d = B.XDSData(Path(sc["hkl"]), hkl_transform=sc.get("transform", "identity"))
    cfg = B.make_config(d, opts)
    lims = tuple(int(v) for v in d.cell.get_hkl_limits(float(cfg.ug_d_min)))
    lims, cube = compact(tuple(lims))
    B.TablePort.TAB = (lims, cube)
    p = B.TablePort(d, cfg)
    assert getattr(p, "geometry_path", None) is None
    sets = {}
    for mode, n in [("g", 3), ("u", 15)]:
        if mode == "u":
            x = np.linspace(-3.0, 3.0, n)
            v = np.exp(-0.5 * x**2)
        else:
            x, v = hermgauss(n)
            x = x * np.sqrt(2.0)
        sets[mode + str(n)] = (x, v / v.sum())
    nodes = np.unique(np.concatenate([u[0] for u in sets.values()]))
    coeff = np.zeros((len(sets), len(nodes)))
    for j, (x, v) in enumerate(sets.values()):
        coeff[j, np.searchsorted(nodes, x)] = v
    corr = np.array([p.mosaic_orientation_correction(0.0, float(t * sig)) for t in nodes])
    return p, nodes, coeff, corr


def geom(p, r, h, nodes, coeff, corr):
    d = p.data
    om = p.omega_from_z(d.zcal[r])
    t = h[1]
    cen = float(p.sg_for_hkls(t[None, :], om)[0])
    width, _ = p.row_sg_window(r, t, om)
    requested, wt0, meta = p.row_profile_sg_points(r, t, width)
    target = cen + requested

    # GROND's per-scan orientation matrices are evaluated for each root separately.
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
            assert np.all(abs(slope) > 1e-12)
            move = delta / slope
            der[active] = slope
            omega[active] -= move
            active = active[abs(move) >= 1.0e-10]
            if not len(active):
                break
        return omega, der

    x, _ = solve(np.full(len(target), om, dtype=float), None, target)
    if np.max(abs(x - om)) > 10 or np.max(abs(sg(x, None) - target)) > 1e-7:
        x = np.array([p.solve_sg_profile_target(r, t, om, v, meta) for v in target])
    C = np.repeat(corr, len(target), axis=0)
    goals = np.tile(target, len(corr))
    # The paper grid uses the last angular iterate even for a shallow crossing.
    xv, der = solve(np.tile(x, len(corr)), C, goals)
    g = C @ (mat(xv) @ np.asarray(h, dtype=float).T)
    ex = (d.k**2 - np.sum((d.s0[:, None] + g) ** 2, axis=1)) / (2 * d.k)
    wc = wt0[None, :] / abs(der).reshape(len(corr), -1)
    wc *= np.sum(wt0) / wc.sum(1)[:, None] * p.window_integral_factor(width)
    ww = (wc[None, :, :] * coeff[:, :, None]).reshape(len(coeff), -1)
    return np.ascontiguousarray(ex), np.ascontiguousarray(ww)


@functools.lru_cache(64)
def kern(raw):
    v = np.frombuffer(raw, dtype="f8")
    n = 32768
    f = np.zeros(n)
    f[1:81] = v
    return np.ascontiguousarray(np.fft.ifft(f) * n)


def look(g):
    q = sy.map(g)
    k = canon_key(q["asu"])
    i = ordr[np.searchsorted(keys[ordr], k).clip(max=len(keys) - 1)]
    return np.where(keys[i] == k, i, -1), q["sigma"], q["shift"]


def calc(idx):
    """Return the integrated, gain-scaled U15 harmonic for every supported path."""
    i, r = indices[idx]
    p, nodes, weight, corr = port(i)
    t = np.array(p.data.hkl[r])
    om = p.omega_from_z(p.data.zcal[r])
    basis = p.select_basis(t, om, row_idx=r)
    a = basis[2:]
    oa, sa, ca = look(a)
    ob, sb, cb = look(t - a)
    ot, st, ct0 = look(t[None, :])
    keep = (oa >= 0) & (ob >= 0)
    g = np.flatnonzero(keep) + 2
    h = basis[np.r_[0, 1, g]]
    ne = len(g)
    mat = p.hamiltonian_static_part(h)
    a0 = abs(mat[1, 0])
    a1 = np.ascontiguousarray(abs(mat[2:, 0]), dtype=float)
    a2 = np.ascontiguousarray(abs(mat[1, 2:]), dtype=float)
    assert (a1 > 0).all() and (a2 > 0).all()
    ex, w = geom(p, r, h, nodes, weight, corr)
    dft = kern(wt[idx].tobytes())
    out = np.zeros((len(weight), ne), dtype=np.complex128)
    triple()(len(ex), len(weight), ne, a0, *[v.ctypes.data for v in (a1, a2, ex, w, dft, out)])
    assert np.isfinite(out).all()
    out *= gain[idx]
    u = np.column_stack((oa[keep], ob[keep], np.full(ne, ot[0])))
    signs = np.column_stack((sa[keep], sb[keep], np.full(ne, -st[0])))
    const = ca[keep] + cb[keep] - ct0[0]

    return u, signs, const, out[1], np.full(len(u), idx, "i4")


def prepare(config, root):
    global spec, sy, table, keys, ordr, indices, gain, wt
    port.cache_clear()
    compact.cache_clear()
    kern.cache_clear()
    spec = config
    sy = Symmetry(spec["space_group"])
    table = dict(np.load(root / "amplitudes.npz"))
    keys = canon_key(table["hkl"])
    ordr = np.argsort(keys)
    raw = dict(np.load(root / "problem.npz"))
    fit = Calibrate(raw)
    base, scale, w, free, g, c = fit.run()
    # Preserve the float32 thickness bins of the original stage before the complex128 transform.
    weights = np.stack([distribution(x) for x in fit.dist]).astype("f4").astype(float)
    scan = raw["scan"]
    # Save the fitted nuisance quantities. The 80 weights describe the finite support.
    with (root / "calibration.tsv").open("w") as fp:
        print(
            "sweep",
            "n_used",
            "nominal_mean_A",
            "binned_mean_A",
            "distribution",
            "gain",
            sep="\t",
            file=fp,
        )
        for i, (j, k) in enumerate(fit.dist):
            code = f"gamma_shape_{2**k}" if k < 4 else ("uniform_50pct" if k == 4 else "uniform_100pct")
            print(
                fit.names[i],
                int((scan == i).sum()),
                MEANS[j],
                weights[i] @ B.TC,
                code,
                g[i],
                sep="\t",
                file=fp,
            )
    gain = g[scan]
    wt = weights[scan]
    # Use the original calibration grid to estimate the modulation variance.
    cc2 = np.bincount(raw["e_row"], np.abs(c) ** 2, minlength=len(base))
    indices = []
    for i, sc in enumerate(spec["scans"]):
        ids = np.load(root / ("scan_" + sc["name"] + ".npz"))["idx"]
        indices.extend((i, int(r)) for r in ids)
    if len(indices) != len(scan):
        raise ValueError("Inconsistent scan order")
    second_grid = spec.get("reintegrate_paths", True)
    if second_grid:
        u, s, const, C, e = [np.concatenate(p) for p in zip(*(calc(i) for i in range(len(indices))))]
    else:
        u, s, const, C, e = raw["e_u"], raw["e_s"], raw["e_const"], c, raw["e_row"]
    m = json.loads(str(raw["meta"]))
    a = dict(
        w_all=w,
        y=raw["y"].astype(float),
        free=free,
        hkl=raw["u_hkl"].astype("i8"),
        d=raw["d"],
        sig=raw["sig"].astype(float),
        scan=scan,
        orb=raw["orb"],
        centric=raw["u_centric"],
        cbase=raw["u_base"],
        fe=raw["u_fe"],
        e_row=e,
        e_u=u.astype("i4"),
        e_s=s.astype("i1"),
        e_const=const.astype("f4" if second_grid else "f8"),
        d_u=raw["u_d"],
        eps=raw["u_eps"],
        C=C,
        cc2=cc2,
        h2=np.zeros(len(scan)),
        h3=np.zeros(len(scan)),
        scale=scale,
        base=base,
        names=np.array(m["scans"]),
        crystal=np.unique(m["crystals"], return_inverse=True)[1][scan],
        cell=table["cell"],
        space_group=spec["space_group"],
    )
    validate(a)
    return a
