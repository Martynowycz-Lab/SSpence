"""Build the score from indexed sweeps using the model-free crambin protocol."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .baseline import calibrate
from .geometry import Paths, triple
from .response import convert, shuffle, validate
from .run import subset
from .scans import Sweep


def _init(table):
    global paths
    paths = Paths(table)


def _calculate(args):
    return paths.sweep(*args)


def angular_response(a, scans, indices, thickness, cut, jobs):
    """Treat sweeps independently, then concatenate them in input order."""

    def tasks():
        for i, d in enumerate(scans):
            rows = np.flatnonzero(a["scan"] == i)
            yield d, rows, indices[rows], thickness[i], cut

    triple()
    if jobs == 1:
        _init(a)
        results = list(map(_calculate, tasks()))
    else:
        context = multiprocessing.get_context(
            "fork"
            if "fork" in multiprocessing.get_all_start_methods() and sys.platform == "linux"
            else "spawn"
        )
        with ProcessPoolExecutor(jobs, mp_context=context, initializer=_init, initargs=(a,)) as pool:
            results = list(pool.map(_calculate, tasks()))
    records = [r for data, _ in results for r in data]
    if not records:
        raise ValueError("No supported three-beam paths")
    bad = [j for _, skip in results for j in skip]
    active = np.ones(len(a["y"]), bool)
    for j in bad:
        i = a["scan"][j]
        print(
            "No local crossing:",
            scans[i].name,
            scans[i].hkl[indices[j]].tolist(),
            "source row",
            int(indices[j]),
        )
    active[bad] = False
    for k in ["y", "sig", "w_all", "scan", "orb", "crystal", "free", "d", "scale", "base"]:
        a[k] = a[k][active]
    x = dict(zip(["e_row", "e_u", "e_s", "e_const", "C"], [np.concatenate(v) for v in zip(*records)]))
    x["e_row"] = (np.cumsum(active) - 1)[x["e_row"]]
    used = np.bincount(a["orb"], minlength=len(a["hkl"])) > 0
    keep = used[x["e_u"]].all(1)
    remap = np.cumsum(used) - 1
    for k in ["hkl", "fe", "centric", "cbase", "eps", "d_u"]:
        a[k] = a[k][used]
    a["orb"] = remap[a["orb"]]
    for k, v in x.items():
        a[k] = v[keep]
    a["e_u"] = remap[a["e_u"]].astype("i4")
    a["C"] = a["C"].astype(complex)
    a["cc2"] = np.bincount(a["e_row"], abs(a["C"]) ** 2, minlength=len(a["y"]))
    a["h2"] = np.zeros(len(a["y"]))
    a["h3"] = np.zeros(len(a["y"]))
    validate(a)
    return a


def build(spec, root, jobs):
    scans = [Sweep(root / r["file"], r) for r in spec["sweeps"]]
    if len({d.name for d in scans}) != len(scans):
        raise ValueError("Duplicate sweep name")
    a, index, th = calibrate(scans, spec)
    print(len(scans), "sweeps,", len(a["y"]), "observations,", len(a["hkl"]), "families", flush=True)
    print("Effective thicknesses in Å:", th.tolist(), flush=True)
    return angular_response(a, scans, index, th, spec["d_min"], jobs)


def prepare(path, jobs):
    spec = json.loads(path.read_text())
    tables = [build(spec, path.parent, jobs)]
    if spec["starts"] < 1:
        raise ValueError("Need a positive search budget")
    cell = spec.get("cell")
    n = spec.get("terms", 0)
    data, t = subset(*convert(tables, cell=cell), n)
    runs = [
        dict(block="b0_s0", weight=0, start=spec["seed"], count=spec["starts"], shuffle=False),
        dict(block="b0_s1", weight=1, start=spec["seed"], count=spec["starts"], shuffle=True),
    ]

    def load(rep):
        if rep == 0:
            return t
        perm = [shuffle(a, 170001818 + i, rep) for i, a in enumerate(tables)]
        _, null = subset(*convert(tables, perm, cell), n)
        return null

    return data, spec.get("runs", runs), load
