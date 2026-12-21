"""Sspence (pronounced “suspense”) phases already indexed rotation sweeps."""

import argparse
import json
import os
from pathlib import Path


def main():
    # Set BLAS limits before importing NumPy. Parallelism is across sweeps and starts.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    from .experiment import prepare
    from .inputs import experiment
    from .run import solve

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="DIALS .expt files, XDS INTEGRATE.HKL files, or experiment.json OUTPUT",
    )
    p.add_argument("--space-group", help="assigned group in the indexing setting, e.g. P43212")
    p.add_argument("--formula", help="one formula unit, e.g. C72H85N19O18S5")
    p.add_argument("--z", type=int, help="formula units in the full unit cell")
    p.add_argument("--resolution", type=float, help="cut before merging, in angstroms")
    p.add_argument(
        "--crystals", type=Path, help="text file with one crystal ID per sweep for repeated passes"
    )
    p.add_argument("--mosaic", type=float, help="override mosaic sigma in degrees")
    p.add_argument("--starts", type=int, default=192, help="starts per arm for new sweeps")
    p.add_argument("--out", type=Path, default=Path("sspence_out"))
    p.add_argument(
        "--two-beam", action="store_true", help="use the analytic crambin background for new sweeps"
    )
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if min(a.jobs, a.starts) < 1:
        p.error("Need positive jobs and starts")
    src, out = a.files[0], a.out
    new = src.suffix.lower() in (".expt", ".hkl")
    if new:
        if any(f.suffix.lower() not in (".expt", ".hkl") for f in a.files):
            p.error("Pass only .expt paths for DIALS. Each .refl is found automatically.")
        if not (a.space_group and a.formula and a.z and (a.resolution or 0) > 0):
            p.error("Sweeps need --space-group, --formula, --z and --resolution")
    elif len(a.files) == 2:
        out = a.files[1]
    elif len(a.files) > 2:
        p.error("Expected .expt or .HKL sweeps")
    if out.exists():
        p.error("Use a new output directory")
    if not new and (
        a.two_beam or a.space_group or a.formula or a.resolution or a.z or a.crystals or a.mosaic
    ):
        p.error("A saved experiment fixes the input settings")
    if new:
        src = experiment(a, out)
        if a.two_beam:
            out = out / "result"
    if not src.is_file():
        p.error("Expected indexed sweeps or an experiment JSON file")
    if "collections" in json.loads(src.read_text()):
        from .bloch.prepare import calculate_all

        calculate_all(src, out, a.jobs)
        return
    solve(*prepare(src, a.jobs), out, a.jobs)


if __name__ == "__main__":
    main()
