"""Run the phase search and keep the highest diffraction score in each arm."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import anneal, maps


def check_arrays(a, t):
    """Check the numeric boundary before passing contiguous buffers to C++."""
    n = len(a["fe"])
    h, p, c = t["h"], t["p"], t["c"]
    if h.shape != (len(c), 3) or h.shape != p.shape or c.ndim != 1 or not len(c):
        raise ValueError("Empty or malformed path array")
    if h.min() < 0 or h.max() >= n or not (abs(p) == 1).all():
        raise ValueError("Path index or sign out of range")
    if sorted(a["order"]) != list(range(n)) or a["hkl"].shape != (n, 3) or a["fe"].shape != (n,):
        raise ValueError("Inconsistent coefficient list")
    if a["centric"].dtype != np.bool_ or a["centric"].shape != (n,) or a["cbase"].shape != (n,):
        raise ValueError("Invalid symmetry constraints")
    for k, dt in [
        ("c", "complex128"),
        ("p", "int32"),
        ("h", "int32"),
        ("cen", "uint8"),
        ("base", "float64"),
    ]:
        v = t[k]
        if v.dtype != np.dtype(dt) or not v.flags.c_contiguous or not np.isfinite(v).all():
            raise ValueError("Invalid native array: " + k)
    if not (np.array_equal(t["cen"], a["centric"]) and np.array_equal(t["base"], a["cbase"])):
        raise ValueError("Conflicting symmetry constraints")


def subset(a, t, n):
    """Limit the unknowns to the n most strongly connected before annealing."""
    if not n or n == len(a["fe"]):
        return a, t
    if not 3 <= n <= len(a["fe"]):
        raise ValueError("Invalid core size")
    keep = a["order"][:n]
    inverse = np.full(len(a["fe"]), -1, dtype="i4")
    inverse[keep] = np.arange(n)
    sub = {k: (v[keep] if k in ("hkl", "fe", "centric", "cbase", "d") else v) for k, v in a.items()}
    sub["order"] = np.arange(n)
    h = inverse[t["h"]]
    use = (h >= 0).all(1)
    return sub, dict(h=h[use], p=t["p"][use], c=t["c"][use], cen=t["cen"][keep], base=t["base"][keep])


def solve(a, blocks, terms, out, jobs):
    """Select one largest final score per arm. Record all scores and the seeds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    best = {}
    prev = None
    for block in blocks:
        key = block["weight"]
        if key != prev:
            t = terms(key)
            check_arrays(a, t)
            prev = key
        seeds = block["start"] + np.arange(block["count"])
        trials = anneal.search(a, t, seeds, jobs)
        j = int(np.argmax(trials["Q"]))
        q = float(trials["Q"][j])
        phi = trials["trials"][j]
        if not np.isclose(anneal.score(t, phi), q, rtol=1.0e-9, atol=1.0e-6):
            raise ArithmeticError("Independent score disagrees")
        arm = "shuffle" if block["shuffle"] else "measured"
        row = dict(
            block=block["block"],
            arm=arm,
            index=j,
            seed=int(seeds[j]),
            score=q,
            phase_sha256=hashlib.sha256(phi.tobytes()).hexdigest(),
        )
        records.append(row)
        print(block["block"], arm, "max Q =", q, "at seed", seeds[j], flush=True)
        np.savetxt(
            out / f"scores_{len(records):02d}.csv",
            np.rec.fromarrays([seeds, trials["Q"]]),
            fmt="%d,%.17g",
            header="seed,Q",
            comments="",
        )
        if arm not in best or q > best[arm][0]:
            conf = anneal.field(t, phi)["confidence"]
            best[arm] = (q, row, phi.copy(), trials["core"], conf)
    for arm, (_, row, phi, mask, conf) in best.items():
        np.savez_compressed(
            out / (arm + ".npz"),
            hkl=a["hkl"],
            amplitude=a["fe"],
            phi=phi,
            core=mask,
            confidence=conf,
            cell=a["cell"],
            space_group=a["space_group"],
        )
        maps.export(out / arm, a, phi, mask, conf)
    result = dict(runs=records, selected={arm: v[1]["block"] for arm, v in best.items()})
    (out / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
