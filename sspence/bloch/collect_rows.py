"""GROND adapter for the paper's thickness-resolved Bloch background."""

import json

import numpy as np

from sspence import baseline as L
from sspence.symmetry import SymMap, canon_key

from . import bloch_rows as probe
from .bloch_rows import DB, NB

Symmetry = SymMap


def stage_merge(run, spec, symmap, f_rel):
    out = run / "amplitudes.npz"
    if out.exists():
        return dict(np.load(out))
    widths = []
    ys, sg, g, sc, zc, hk, dd = [], [], [], [], [], [], []
    for si, s in enumerate(spec["scans"]):
        z = np.load(run / f"geom_{s['name']}.npz")
        ys.append(z["y"])
        sg.append(z["sig"])
        g.append(z["born1"])
        sc.append(np.full(len(z["y"]), si))
        zc.append(z["zcal"])
        hk.append(z["hkl"])
        dd.append(z["d"])
        osc = float(z["osc"])
        widths.append(osc)
        cell = z["cell"]
    y, sig, g, scan, zc, hkl, d = (np.concatenate(v) for v in (ys, sg, g, sc, zc, hk, dd))
    m = symmap.map(hkl)
    keys, orb = np.unique(canon_key(m["asu"]), return_inverse=True)
    first = np.unique(orb, return_index=True)[1]
    asu = m["asu"][first]
    # Earlier paper runs used the last sweep's oscillation width for the common knot spacing.
    if not spec.get("per_scan_width", False):
        widths = [osc] * len(widths)
    nodes = {c: L.scale_nodes(zc[scan == c], width) for c, width in enumerate(widths)}
    s, mm, msig, w = L.kinematic_merge(y, sig, g, scan, zc, orb, len(asu), nodes, f=f_rel)
    info = symmap.map(asu)
    d_u = np.array([np.mean(d[orb == i]) for i in range(len(asu))])
    mm = np.maximum(mm, 0.3 * msig)
    fe, kappa, bw = L.wilson_scale(mm, info["epsilon"], d_u, spec["composition"], spec["sfac"])
    rng = np.random.default_rng([20261118, 3])
    # phi_ref is a random origin for the Bloch probes. No coordinates enter here.
    phi_ref = rng.uniform(-np.pi, np.pi, len(asu))
    cen = info["centric"]
    phi_ref[cen] = info["base"][cen] + np.pi * rng.integers(0, 2, int(cen.sum()))
    a = dict(hkl=asu, m=mm, m_sigma=msig, d=d_u)
    if spec.get("shrink", True):
        fe = L.stabilize(a, symmap, spec)["fe"]
    np.savez(out, hkl=asu, fe=fe, phi_ref=phi_ref, d=d_u, cell=cell)
    return dict(np.load(out))


def assemble(scan_files, spec, symmap, table, out):
    """One problem file from the per-scan engine outputs: rows, unknowns (measured asu reflections), entries."""
    u_hkl = np.asarray(table["hkl"], dtype=np.int64)
    info_u = symmap.map(u_hkl)
    keys = canon_key(u_hkl)
    order = np.argsort(keys)

    def lookup(q):
        m = symmap.map(q)
        k = canon_key(m["asu"])
        j = np.clip(np.searchsorted(keys[order], k), 0, len(keys) - 1)
        ok = keys[order][j] == k
        return np.where(ok, order[j], -1), m["sigma"], m["shift"]

    rows = {k: [] for k in ("y", "sig", "zcal", "scan", "orb", "born1", "base", "hkl", "d", "h10")}
    ent = {k: [] for k in ("row", "u", "s", "const", "c")}
    off, names, crystals, osc, deltas = 0, [], [], [], None
    for si, sc in enumerate(spec["scans"]):
        z = np.load(scan_files[sc["name"]])
        n = len(z["y"])
        u_h, s_h, c_h = lookup(z["hkl"])
        assert np.all(u_h >= 0)
        for k, v in (
            ("y", z["y"]),
            ("sig", z["sig"]),
            ("zcal", z["zcal"]),
            ("scan", np.full(n, si)),
            ("orb", u_h),
            ("born1", z["born1"]),
            ("base", np.transpose(z["base"], (1, 0, 2))),
            ("hkl", z["hkl"]),
            ("d", z["d"]),
            ("h10", z["h10"]),
        ):
            rows[k].append(v)
        pos, g = z["e_pos"].astype(np.int64), z["e_g"].astype(np.int64)
        h = z["hkl"][pos].astype(np.int64)
        u_g, s_g, c_g = lookup(g)
        u_hg, s_hg, c_hg = lookup(h - g)
        ok = (u_g >= 0) & (u_hg >= 0)
        ent["row"].append(pos[ok] + off)
        ent["u"].append(np.stack([u_g, u_hg, u_h[pos]], axis=1)[ok])
        ent["s"].append(np.stack([s_g, s_hg, -s_h[pos]], axis=1)[ok])
        ent["const"].append((c_g + c_hg - c_h[pos])[ok])
        ent["c"].append(z["e_c"][ok])
        names.append(sc["name"])
        crystals.append(sc.get("crystal", sc["name"]))
        osc.append(float(z["osc"]))
        deltas = z["deltas"] if deltas is None else deltas
        assert np.allclose(deltas, z["deltas"])
        off += n
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    meta = {
        "scans": names,
        "crystals": crystals,
        "osc": osc,
        "space_group": spec["space_group"],
        "n_rows": int(off),
        "n_unknowns": int(len(u_hkl)),
        "nb": NB,
        "db": DB,
    }
    np.savez(
        out,
        meta=json.dumps(meta),
        **cat,
        u_hkl=u_hkl.astype(np.int32),
        u_centric=info_u["centric"],
        u_base=info_u["base"],
        u_eps=info_u["epsilon"],
        u_fe=table["fe"],
        u_phi_ref=table["phi_ref"],
        u_d=table["d"],
        deltas=deltas,
        e_row=np.concatenate(ent["row"]).astype(np.int32),
        e_u=np.concatenate(ent["u"]).astype(np.int32),
        e_s=np.concatenate(ent["s"]).astype(np.int8),
        e_const=np.concatenate(ent["const"]).astype(np.float32),
        e_c=np.concatenate(ent["c"]),
    )
    return meta


def one(args):
    sc, spec, dest, table, inner = args
    sym = Symmetry(spec["space_group"])
    options = {**spec["engine"], **sc["engine"]}
    settings = dict(spec, engine=options, d_min=sc.get("d_min", spec["d_min"]))
    return probe.process_scan(sc, settings, sym, dest, inner, table=table, n_sets=2)


def stage(spec, dest, jobs):
    from concurrent.futures import ProcessPoolExecutor

    sym = Symmetry(spec["space_group"])
    table = None
    dest.mkdir(exist_ok=True, parents=True)
    import sys

    # Some early collections held the amplitude table fixed while adding later tilts.
    first = spec["scans"][: spec.get("amplitude_sweeps")]
    if not first:
        raise ValueError("No sweeps for the amplitude merge")
    outer = min(len(spec["scans"]), jobs)
    inner = jobs // outer if sys.platform == "linux" else 1
    with ProcessPoolExecutor(outer) as pool:
        for pass_no in [0, 1]:
            scans = spec["scans"] if pass_no else first
            list(pool.map(one, [(sc, spec, dest, table, inner) for sc in scans]))
            if not pass_no:
                table = stage_merge(dest, dict(spec, scans=first), sym, 0.10)
    assemble(
        {sc["name"]: dest / ("scan_" + sc["name"] + ".npz") for sc in spec["scans"]},
        spec,
        sym,
        table,
        dest / "problem.npz",
    )
    return table
