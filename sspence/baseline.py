"""Amplitude and baseline fits for the analytic crambin calculation."""

import gemmi
import numpy as np

from .symmetry import SymMap, canon_key


def hat_basis(z, nodes):
    """Piecewise-linear basis (n, K) on the node positions."""
    z = np.clip(z, nodes[0], nodes[-1])
    j = np.clip(np.searchsorted(nodes, z, side="right") - 1, 0, len(nodes) - 2)
    f = (z - nodes[j]) / (nodes[j + 1] - nodes[j])
    out = np.zeros((len(z), len(nodes)))
    out[np.arange(len(z)), j] = 1 - f
    out[np.arange(len(z)), j + 1] = f
    return out


def scale_nodes(z, deg_per_frame, step_deg=8.0):
    span = (z.max() - z.min()) * abs(deg_per_frame)
    k = int(max(3, round(span / step_deg) + 1))
    return np.linspace(z.min(), z.max(), k)


def fit_frame_scales(y, w, pred, scan, z, nodes, lam=0.3):
    """Per scan a smooth positive scale s(z) minimising sum w (y - s pred)^2 + lam * (second differences)^2."""
    s = np.ones(len(y))
    for c, nd in nodes.items():
        m = scan == c
        if not m.any():
            continue
        B = hat_basis(z[m], nd) * pred[m][:, None]
        A = B.T @ (w[m][:, None] * B)
        D = np.diff(np.eye(len(nd)), n=2, axis=0)
        A += lam * np.trace(A) / len(nd) * (D.T @ D) + 1e-9 * np.trace(A) * np.eye(len(nd))
        coef = np.linalg.solve(A, B.T @ (w[m] * y[m]))
        s[m] = np.maximum(hat_basis(z[m], nd) @ coef, 0.05 * np.median(np.abs(coef)) + 1e-30)
    return s


def orbit_amplitudes(y, w, p, orb, n):
    num = np.bincount(orb, w * y * p, n)
    den = np.bincount(orb, w * p * p, n)
    return np.maximum(num, 0) / np.maximum(den, 1e-300), num, den


def kinematic_merge(y, sig, g, scan, z, orb, n_orb, nodes, f=0.1, n_iter=10):
    """y ~ s_scan(z) g m_orbit by alternating least squares; returns scales s (mean 1) and m, its sigma."""
    s = np.ones(len(y))
    w = 1.0 / (sig**2 + (f * np.maximum(y, sig)) ** 2)
    for _ in range(n_iter):
        m, _n, _d = orbit_amplitudes(y, w, s * g, orb, n_orb)
        s = fit_frame_scales(y, w, g * m[orb], scan, z, nodes)
        s /= np.exp(np.mean(np.log(s)))
    m, _n, den = orbit_amplitudes(y, w, s * g, orb, n_orb)
    return s, m, 1.0 / np.sqrt(np.maximum(den, 1e-300)), w


def form_factor(sfac, s2):
    return sfac[-1] + sum(a * np.exp(-b * s2) for a, b in zip(sfac[::2], sfac[1::2]))


def wilson_scale(m, eps, d, composition, sfac, n_shells=8):
    """Scale kappa and B with <m / eps>_shell = kappa * sum_j n_j f_j(s)^2 exp(-2 B s^2); returns |F_e| = sqrt(m / kappa)."""
    s2 = 0.25 / d**2
    order = np.argsort(s2)
    xs, ys = [], []
    for chunk in np.array_split(order, max(3, min(n_shells, len(m) // 25))):
        sig2 = sum(n * form_factor(sfac[el], s2[chunk]) ** 2 for el, n in composition.items()).mean()
        mean = np.mean(m[chunk] / eps[chunk])
        if mean > 0:
            xs.append(s2[chunk].mean())
            ys.append(np.log(mean / sig2))
    slope, icpt = np.polyfit(xs, ys, 1)
    kappa, b = float(np.exp(icpt)), float(-slope / 2)
    if b < 0:
        # dynamical scattering flattens the intensity distribution and can make the fitted B negative, which pushes the
        # extrapolated scale down and the amplitudes up (x1.5 on tyrosine). B >= 0 is physics: refit the scale with B = 0.
        kappa, b = float(np.exp(np.mean(ys))), 0.0
    return np.sqrt(np.maximum(m, 0) / kappa), kappa, b


def stabilize(a, sym, spec):
    h = a["hkl"]
    d = a["d"]
    m = a["m"]
    se = a["m_sigma"]
    eps = sym.map(h)["epsilon"].astype(float)
    tau = np.zeros_like(m)
    for band in np.array_split(np.argsort(0.25 / d**2), max(1, min(16, len(d) // 50))):
        # Use the better measured half to estimate local scale. No observed I/sig cut.
        trusted = band[se[band] / eps[band] <= np.median(se[band] / eps[band])]
        tau[band] = np.median(m[trusted] / eps[trusted]) / np.log(2) * eps[band]
    w = 1 / (1 + (se / np.maximum(tau, 1.0e-50)) ** 2)
    z = m * w + (1 - w) * tau
    F, k, b = wilson_scale(z, eps, d, spec["composition"], spec["sfac"])
    return dict(fe=F, rel=w, tau=tau, adjusted=z, newk=k, newB=b)


def calibrate(scans, s):
    """Fit the measured magnitudes and gamma-averaged extinction before phasing."""
    sy = SymMap(s["space_group"])
    cut = s["d_min"]
    cell = gemmi.UnitCell(*s["cell"])
    h = []
    y = []
    sig = []
    z = []
    obs = []
    ids = []
    scan = []
    scale = []
    vol = []
    for i, t in enumerate(scans):
        d = t.cell.calculate_d_array(t.hkl.astype("i4"))
        accept = (
            np.isfinite(t.iobs)
            & np.isfinite(t.sigma)
            & (t.sigma > 0)
            & (t.peak >= 90)
            & (d >= cut)
            & ~sy.sg.operations().systematic_absences(t.hkl.astype("i4"))
            & np.any(t.hkl != 0, axis=1)
        )
        sel = np.flatnonzero(accept)
        sel = sel[cell.calculate_d_array(t.hkl[sel].astype("i4")) >= cut - 1.0e-8]
        if len(sel) < 8:
            raise ValueError(f"Fewer than 8 retained rows in {t.name}")
        h.append(t.hkl[sel])
        obs.append(d[sel])
        ids.append(sel)
        y.append(t.iobs[sel])
        sig.append(t.sigma[sel])
        z.append(t.zcal[sel])
        scan.append(np.full(len(sel), i, dtype="i4"))
        vol.append(t.cell.volume)
        scale.append(float(t.oscillation_range))
    h, d, y, sig, z, ids, scan = map(np.concatenate, [h, obs, y, sig, z, ids, scan])
    M = sy.map(h)
    K, inverse = np.unique(canon_key(M["asu"]), return_inverse=True)
    o = inverse.ravel()
    u = M["asu"][np.unique(o, return_index=True)[1]]
    w = sy.map(u)
    n = len(u)
    assert not w["absent"].any()
    du = cell.calculate_d_array(u.astype("i4"))
    eps = w["epsilon"]
    # Excluded from the phase score only. Amplitude estimation uses all observations.
    free = np.zeros(len(y), bool)
    rng = np.random.default_rng(8450717)
    for i, osc in enumerate(scale):
        j = np.where(scan == i)[0]
        free[rng.choice(j, round(0.1 * len(j)), replace=False)] = True
    nodes = {j: scale_nodes(z[scan == j], osc) for j, osc in enumerate(scale)}
    # Debye-Waller damped, composition-scaled measured magnitudes. No initial phases used.
    mag = np.array(vol)[scan] ** -2
    mag /= np.mean(mag)
    ls, m, se, wt = kinematic_merge(y, sig, mag, scan, z, o, n, nodes, f=0.1)
    # Floor the merged intensity before taking its square root. Keep negative observations.
    m = np.maximum(m, 0.3 * se)
    a = dict(hkl=u, m=m, m_sigma=se, d=du)
    amp = stabilize(a, sy, s)
    f = amp["fe"]
    assert (f > 0).all()
    # Reciprocal scale for electron scattering calculated by GROND with the same F_e convention.
    coeff = [t.coeff for t in scans]
    H = f[o] * np.asarray(coeff)[scan]
    # Fixed reference width. Profile sum over 36 points, exact characteristic function of Gamma(shape=2).
    sv = np.linspace(-0.002, 0.002, 36)
    # Effective thicknesses in Å for the two-beam approximation. Fits can reach either bound.
    mus = np.array([250.0, 400.0, 630.0, 1000.0, 1580.0, 2500.0, 3970.0])
    uv = np.geomspace(0.000000001, 0.012, 3000)
    delta = np.sqrt(sv[None, :] ** 2 + 4 * uv[:, None] ** 2)
    bas = np.array(
        [
            np.sum(
                2 * uv[:, None] ** 2 / delta**2 * (1 - (1 - 1j * np.pi * mu * delta) ** (-2)).real,
                1,
            )
            for mu in mus
        ]
    )
    assert H.max() <= max(uv)
    pred = np.stack([np.interp(H, uv, g) for g in bas])
    pred /= np.asarray(mus)[:, None]
    # Same-family multiplicative nuisance, smooth rotation scale. Regularize very thin or very thick isolated fits.
    ns = len(scans)
    grid = np.full(ns, 3, int)
    take = np.arange(len(y))
    mask = ~free
    weights = wt * mask
    factor = ls.copy() * np.median(y[y > 0]) / np.median(pred[3])
    for it in range(9):
        A0 = pred[grid[scan], take]
        mu = A0 * factor
        a0, _, _ = orbit_amplitudes(y, weights, mu, o, n)
        mu = A0 * factor * a0[o]
        weights = mask / (sig**2 + (0.18 * abs(mu)) ** 2 + 0.08 * (y - mu) ** 2)
        # Refit one positive scale for each thickness proposal, evaluating the same observed families.
        costs = []
        ys = weights * y
        for j in range(len(mus)):
            p = pred[j] * a0[o] * factor
            num = np.bincount(scan, ys * p, minlength=ns)
            den = np.bincount(scan, weights * p * p, minlength=ns).clip(min=1.0e-60)
            costs.append(-(np.maximum(num, 0) ** 2) / den + 3.0 * (np.log(mus[j] / 1000.0) / 0.78) ** 2)
        grid = np.argmin(np.stack(costs), axis=0)
        factor = fit_frame_scales(y, weights, pred[grid[scan], take] * a0[o], scan, z, nodes)
    base = pred[grid[scan], take] * mus[grid[scan]]
    factor = factor / mus[grid[scan]]
    assert (factor > 0).all() and np.isfinite(factor).all()
    crystals = {label: i for i, label in enumerate(dict.fromkeys(t.crystal for t in scans))}
    table = dict(
        hkl=u,
        cell=np.array(cell.parameters),
        space_group=s["space_group"],
        fe=f,
        centric=w["centric"],
        cbase=w["base"],
        eps=eps,
        d_u=du,
        y=y,
        sig=sig,
        w_all=wt,
        scan=scan,
        orb=o,
        crystal=np.array([crystals[t.crystal] for t in scans], dtype="i4")[scan],
        names=np.array([t.name for t in scans]),
        free=free,
        d=d,
        scale=factor,
        base=base,
    )
    return table, ids, mus[grid]
