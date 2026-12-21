"""Response construction for measured-only GROND tables. All angles in radians."""

import gemmi
import numpy as np


def sumg(g, x, n):
    return np.bincount(g, weights=x, minlength=n)


def fit(o, x, y, w, n):
    return (sumg(o, x * y * w, n) / sumg(o, x * x * w, n).clip(min=1.0e-50)).clip(min=0.0)


def initial(a, seed):
    rng = np.random.default_rng([561479, seed])
    phi = rng.uniform(-np.pi, np.pi, len(a["hkl"]))
    c = a["centric"]
    phi[c] = a["cbase"][c] + np.pi * rng.integers(0, 2, int(c.sum()))
    return phi


def weights(a):
    """Fit nonnegative family factors on work rows with empirical variance inflation."""
    y = a["y"]
    sg = a["sig"]
    w = a["w_all"]
    o = a["orb"]
    n = len(a["fe"])
    ok = ~a["free"]
    s = a["scan"]
    b = a["base"] * a["scale"]
    # Outcome noise in intensity units, with a floor on expected fractional error.
    # Learn the excess variance per scan, reciprocal range and expected I/sigma class on work only.
    mu = fit(o, b, y, w * ok, n)[o] * b
    v = sg**2 + (0.14 * mu) ** 2
    for i in range(3):
        den = sg**2 + (0.14 * mu) ** 2
        q = (y - mu) ** 2 / den
        zone = np.digitize(a["d"], [0.85, 1.2, 1.8])
        strength = np.digitize(mu / sg, [1, 3, 8, 20])
        label = s * 20 + zone * 5 + strength

        def pool(c, z):
            value = sumg(c[ok], q[ok].clip(max=25), int(c.max() + 1))
            count = np.bincount(c[ok], minlength=int(c.max() + 1))
            return (value[c] + 24 * z) / (count[c] + 24)

        mult = pool(label, pool(strength * 4 + zone, 1.0)).clip(0.25, 12)
        v = den * mult
        # Reduce leverage of a pass that departs substantially from the intensity model.
        robust = 1.0 / (1.0 + (y - mu) ** 2 / (6 * v))
        m = fit(o, b, y, ok * robust / v, n)[o]
        mu = m * b
    # A path with a large predicted typical modulation gets less leverage. No fitted phases.
    var = 0.5 * a["cc2"] * (m * a["scale"]) ** 2
    sigma2 = v + 0.30 * var
    prec = 1.0 / (sigma2 + (y - mu) ** 2 / 8.0)
    m = fit(o, b, y, prec * ok, n)[o]
    return prec, m * b, m


def derivatives(a):
    """Derivative of a profiled residual model at zero phase response, optionally with random family-by-crystal intercepts."""
    w, mu, m = weights(a)
    w = w * (~a["free"])
    o = a["orb"]
    n = len(a["fe"])
    b = a["base"] * a["scale"]
    e = a["y"] - mu
    # Profile out the unknown reflection scale after the crystal correction.
    q0 = sum(w * e**2) / max(sum(w > 0) - n, 1)
    x = a["crystal"]
    grp = o * (x.max() + 1) + x
    ng = grp.max() + 1
    # Woodbury update for a multiplicative random effect on each (reflection,crystal)
    tau = 0.24
    den = 1.0 / tau**2 + sumg(grp, w * mu * mu, ng)

    def apply(z):
        return w * (z - mu * (sumg(grp, w * mu * z, ng) / den)[grp])

    h = apply(b)
    g = apply(e)
    g -= h * (sumg(o, b * g, n) / sumg(o, b * h, n).clip(min=1.0e-40))[o]
    return g * m * a["scale"] / q0, w, mu


def validate(a):
    n = len(a["hkl"])
    u = a["e_u"]
    e = a["e_row"]
    r = len(a["y"])
    gemmi.SpaceGroup(str(a["space_group"]))
    if a["hkl"].shape != (n, 3) or a["hkl"].dtype.kind not in "iu":
        raise ValueError("Require hkl triplets")
    if a["centric"].dtype != np.bool_ or not np.isfinite(a["cell"]).all():
        raise ValueError("Invalid centric mask or unit cell")
    if a["scan"].dtype.kind not in "iu" or min(a["scan"]) < 0 or len(a["names"]) <= max(a["scan"]):
        raise ValueError("Invalid scan labels")
    if a["crystal"].dtype.kind not in "iu" or min(a["crystal"]) < 0 or max(a["crystal"]) >= len(a["names"]):
        raise ValueError("Invalid crystal labels")
    if len(np.unique(a["hkl"], axis=0)) != n or n < 12 or not len(e):
        raise ValueError("Need unique and supported measured Miller indices")
    for key in (
        "w_all",
        "y",
        "sig",
        "base",
        "scale",
        "d",
        "scan",
        "crystal",
        "orb",
        "h2",
        "h3",
        "cc2",
        "free",
    ):
        if a[key].shape != (r,) or not np.isfinite(a[key]).all():
            raise ValueError(key)
    for key in ("fe", "centric", "cbase"):
        if a[key].shape != (n,) or not np.isfinite(a[key]).all():
            raise ValueError(key)
    if u.shape != (len(e), 3) or a["e_s"].shape != u.shape or not (abs(a["e_s"]) == 1).all():
        raise ValueError("coupling indices")
    if not np.issubdtype(u.dtype, np.integer) or u.min() < 0 or u.max() >= n or e.min() < 0 or e.max() >= r:
        raise ValueError("index range")
    if a["orb"].min() < 0 or a["orb"].max() >= n or not (a["orb"][e] == u[:, 2]).all():
        raise ValueError("row label mismatch")
    if a["free"].dtype != np.bool_ or not a["free"].any() or a["free"].all():
        raise ValueError("Expected work and reserved rows")
    for key in ("C", "e_const"):
        if a[key].shape != (len(e),) or not np.isfinite(a[key]).all():
            raise ValueError(key)
    for key in ("base", "sig", "scale", "fe"):
        if np.min(a[key]) <= 0:
            raise ValueError(key + " must be positive")
    if np.any(a["w_all"] < 0):
        raise ValueError("negative precisions")


def info_power(a):
    """Expected path power after leverage correction. Cap summed power per row."""
    w = a["w_all"] * (~a["free"])
    o = a["orb"]
    r = a["e_row"]
    b = a["base"] * a["scale"]
    n = len(a["fe"])
    v = fit(o, b, a["y"], w, n)
    leverage = w * b * b / sumg(o, w * b * b, n)[o].clip(min=1.0e-60)
    z = 0.5 * abs(a["C"]) ** 2 * (w * (a["scale"] * v[o]) ** 2 * (1 - leverage).clip(min=0))[r]
    if sum(w > 0) <= n:
        raise ValueError("Not enough redundant observations")
    unit = (w * (a["y"] - v[o] * b) ** 2).sum() / (sum(w > 0) - n)
    if unit <= 0:
        raise ValueError("No residual dispersion")
    return z * np.minimum(1.0 / unit, 2.0 / sumg(r, z, len(w))[r].clip(min=1.0e-30))


def pruning(h, v, n):
    """Peel the least supported node. The last survivors are phased first."""
    z = v.copy()
    q = len(v)
    h = np.sort(h, axis=1)
    w = np.unique(h.astype("i8").ravel() * (q + 1) + np.repeat(np.arange(q, dtype="i8"), 3))
    ix = w // (q + 1)
    ei = w % (q + 1)
    ptr = np.searchsorted(ix, np.arange(n + 1))
    power = sumg(ix, z[ei], n)
    initial = power.copy()
    active = z > 0
    seq = np.empty(n, int)
    val = np.zeros(n)
    for step in range(n):
        node = power.argmin()
        seq[step] = node
        val[step] = power[node]
        edges = ei[ptr[node] : ptr[node + 1]]
        edges = edges[active[edges]]
        active[edges] = False
        if len(edges):
            delta = h[edges]
            f = np.ones(delta.shape, bool)
            f[:, 1:] = delta[:, 1:] != delta[:, :-1]
            power -= sumg(delta[f], np.broadcast_to(z[edges, None], delta.shape)[f], n)
        power[node] = np.inf
    shell = np.zeros(n)
    shell[seq] = np.sqrt(np.maximum.accumulate(np.maximum(0, val)))
    return seq[::-1], shell, np.sqrt(initial), val[::-1]


def build(a):
    """Collapse equal phase characters and their conjugates to one complex coefficient each."""
    x = a["e_u"]
    s = a["e_s"].astype(np.int32)
    # Preserve the paper's contiguous, real-probe gather before complex multiplication.
    ix = np.arange(len(x))
    shift = np.exp(1j * a["e_const"][ix])
    C = a["C"][ix] * shift
    # Center each centric unknown on its allowed offset. Its two signs share the same variable.
    cent = a["centric"][x]
    q = cent & (s < 0)
    centering = np.exp(-2j * (q * a["cbase"][x]).sum(1))
    C *= centering
    s[q] = 1
    ixorder = np.argsort(x * 4 + s, axis=1)
    x = np.take_along_axis(x, ixorder, 1)
    s = np.take_along_axis(s, ixorder, 1)
    c = a["centric"][x]
    first = np.argmax(~c, axis=1)
    inv = s[np.arange(len(x)), first] < 0
    # Conjugate the whole coupling, then restore positive signs on centric arguments.
    C[inv] = C[inv].conj() * np.exp(-2j * (c[inv] * a["cbase"][x[inv]]).sum(1))
    s[inv] = np.where(c[inv], 1, -s[inv])
    n = len(a["hkl"])
    code = ((x[:, 0] * n + x[:, 1]) * n + x[:, 2]) * 8 + ((s > 0) @ np.array([1, 2, 4]))
    _, ii, jj = np.unique(code, return_index=True, return_inverse=True)
    jj = jj.ravel()
    z = sumg(jj, C.real, len(ii)) + 1j * sumg(jj, C.imag, len(ii))
    t = dict(
        h=np.ascontiguousarray(x[ii], np.int32),
        p=np.ascontiguousarray(s[ii], np.int32),
        c=np.ascontiguousarray(z, np.complex128),
        cen=np.ascontiguousarray(a["centric"], np.uint8),
        base=np.ascontiguousarray(a["cbase"], np.float64),
    )
    return t


def shuffle(a, seed, group):
    # Preserve observation class and reflection mean. Recompute robust weights. Keep the original ranking.
    labels = 2 * a["orb"] + a["free"]
    order = np.argsort(labels, kind="stable")
    idx = np.arange(len(order))
    rng = np.random.default_rng([seed, group])
    for part in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(part) > 1:
            idx[part] = rng.permutation(part)
    return idx


def permuted(a, ix):
    """Move standardized deviations between conditions within one reflection family."""
    w = a["w_all"]
    o = a["orb"]
    b = a["base"] * a["scale"]
    x = fit(o, b, a["y"], w * (~a["free"]), len(a["fe"]))[o] * b
    if not np.array_equal(np.sort(ix), np.arange(len(w))) or any(
        not np.array_equal(a[k][ix], a[k]) for k in ["orb", "free"]
    ):
        raise ValueError("Invalid within-family permutation")
    e = (a["y"] - x) * np.sqrt(w)
    return dict(a, y=x + e[ix] / np.sqrt(w))


def convert(tables, perms=None, cell=None):
    """Combine measured angles only, keeping independent intensity and response fits."""
    sg = str(tables[0]["space_group"])
    if cell is None:
        cell = tables[0]["cell"]
    cell = np.array(cell, float)
    seen = set()
    for a in tables:
        if str(a["space_group"]) != sg or not np.allclose(a["cell"], cell, rtol=0.06):
            raise ValueError("Incompatible symmetry or cells")
        ids = {str(s).split("_")[0] for s in a["names"]}
        if seen & ids:
            raise ValueError("Shared crystal between input sets")
        seen.update(ids)
    h, index = np.unique(np.vstack([a["hkl"] for a in tables]), axis=0, return_inverse=True)
    index = index.ravel()
    ii = np.split(index, np.cumsum([len(a["fe"]) for a in tables])[:-1])
    n = len(h)
    data = dict(
        hkl=h,
        fe=sumg(index, np.hstack([a["fe"] for a in tables]), n) / np.bincount(index),
        cell=cell,
        space_group=sg,
        d=gemmi.UnitCell(*cell).calculate_d_array(h.astype("i4")),
    )
    for k in ["centric", "cbase"]:
        b = np.zeros(n, tables[0][k].dtype)
        for a, r in zip(tables, ii):
            b[r] = a[k]
        if any(not np.allclose(b[r], a[k]) for a, r in zip(tables, ii)):
            raise ValueError("Mismatched allowed phase offsets")
        data[k] = b
    if perms is None:
        work = tables
    else:
        assert len(tables) == len(perms)
        work = [permuted(a, p) for a, p in zip(tables, perms)]
    e = np.vstack([r[a["e_u"]] for a, r in zip(tables, ii)]).astype("i8")
    power = np.hstack([info_power(a) for a in tables])
    data["order"] = pruning(e, power, n)[0]
    C = []
    test = initial(data, 136)
    direct = 0.0
    for a, r in zip(work, ii):
        v = a["C"] * derivatives(a)[0][a["e_row"]]
        direct += np.sum((v * np.exp(1j * ((test[r[a["e_u"]]] * a["e_s"]).sum(1) + a["e_const"]))).real)
        C.append(v)
    x = dict(data, e_u=e, e_row=np.arange(len(e)), C=np.hstack(C))
    for k in ("e_s", "e_const"):
        x[k] = np.concatenate([a[k] for a in tables])
    t = build(x)
    summed = np.sum((t["c"] * np.exp(1j * (test[t["h"]] * t["p"]).sum(1))).real)
    if abs(summed - direct) > 1e-6 or not np.isfinite(summed):
        raise ArithmeticError("Uncompressed and compact score disagree")
    return data, t
