"""Build unmerged Bloch response tables, then run the same standalone search."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sspence.response import convert, shuffle
from sspence.run import solve

from .angular import prepare
from .collect_rows import stage


def calculate(folder, spec, dest, jobs):
    if spec.get("legacy_ranking"):
        raise ValueError("Legacy fixed-rank experiments require the archived 0.3.0 solver")
    if len({sc["name"] for sc in spec["scans"]}) != len(spec["scans"]):
        raise ValueError("Repeated sweep name")
    for item in spec["scans"]:
        if Path(item["name"]).name != item["name"]:
            raise ValueError("Invalid scan name")
        item["hkl"] = str(folder / item["hkl"])
    stage(spec, dest, jobs)
    table = prepare(spec, dest)
    np.savez_compressed(dest / "response.npz", **table)
    return table


def run(tables, config, dest, jobs):
    a, measured = convert(tables, cell=config["cell"])

    def terms(key):
        if not key:
            return measured
        perms = [shuffle(t, config["shuffle_seed"] + i, int(key)) for i, t in enumerate(tables)]
        return convert(tables, perms, config["cell"])[1]

    blocks = config.get("runs") or [
        dict(
            block=f"b0_s{i}",
            weight=i,
            start=config["seed"],
            count=config["starts"],
            shuffle=bool(i),
        )
        for i in (0, 1)
    ]
    return solve(a, blocks, terms, dest, jobs)


def calculate_all(path, out, jobs):
    config = json.loads(path.read_text())
    sources = [path.parent / name for name in config["collections"]]
    specs = [json.loads(s.read_text()) for s in sources]
    n = [len(s["scans"]) for s in specs]
    if not n or not min(n):
        raise ValueError("Empty sweep collection")
    print("Many-beam background, sweeps per collection", n, flush=True)
    # Allocate per sweep where possible. Each collection is calibrated independently.
    with ProcessPoolExecutor(min(jobs, len(n))) as pool:
        futures = [
            pool.submit(calculate, src.parent, spec, out / str(i), max(1, jobs * n[i] // sum(n)))
            for i, (src, spec) in enumerate(zip(sources, specs))
        ]
        tables = [f.result() for f in futures]
    print("Rows entering search", [len(t["y"]) for t in tables], flush=True)
    return run(tables, config, out / "result", jobs)
