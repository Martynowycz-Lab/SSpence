"""Make a replayable experiment from already indexed rotation sweeps."""

import json
import re

import gemmi
import numpy as np

from .scans import read_header
from .symmetry import SymMap
from .transforms import cell_from_real_matrix

# The numerical convention of the paper. Other neutral elements use Gemmi's C4322.
PAPER = {
    "C": [0.136, 0.373, 0.548, 3.281, 1.227, 13.046, 0.597, 41.02, 0],
    "H": [0.037, 0.561, 0.127, 3.791, 0.236, 13.556, 0.129, 37.723, 0],
    "N": [0.137, 0.329, 0.534, 2.673, 1.086, 10.316, 0.455, 32.763, 0],
    "O": [0.143, 0.305, 0.51, 2.268, 0.937, 8.262, 0.392, 25.665, 0],
    "Cl": [0.3398, 0.3379, 0.8908, 2.619, 2.3878, 11.0684, 1.2376, 33.5378, 0],
    "S": [0.348, 0.365, 0.916, 2.891, 2.507, 13.052, 1.388, 40.185, 0],
}


def contents(formula, z):
    parts = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    if not parts or "".join(e + n for e, n in parts) != formula or z < 1:
        raise ValueError("Use a flat formula such as C6H9N3O2 and a positive Z")
    atoms, factors = {}, {}
    for e, n in parts:
        el = gemmi.Element(e)
        if not el.atomic_number or not el.c4322 or int(n or 1) < 1:
            raise ValueError(f"Check atom count or electron scattering factors for {e}")
        atoms[e] = atoms.get(e, 0) + z * int(n or 1)
        v = el.c4322.get_coefs()
        factors[e] = PAPER.get(e, [x for pair in zip(v[:5], v[5:]) for x in pair] + [0])
    return atoms, factors


def common_cell(cells, sym):
    # Project the median cell metric onto the supplied group, retaining individual sweep geometry.
    a = np.asarray(gemmi.UnitCell(*np.median(cells, axis=0)).orth.mat)
    g = np.mean([r.T @ a.T @ a @ r for r in sym.rot], axis=0)
    return cell_from_real_matrix(np.linalg.cholesky(g).T).parameters


def experiment(args, root):
    sym = SymMap(args.space_group)
    atoms, factors = contents(args.formula, args.z)
    ids = args.crystals.read_text().split() if args.crystals else range(len(args.files))
    if len(ids) != len(args.files) or len(set(p.resolve() for p in args.files)) < len(ids):
        raise ValueError("Supply each sweep once and one crystal ID per sweep")
    root.mkdir(parents=True)
    cells, sweeps, scans = [], [], []
    for j, (path, label) in enumerate(zip(args.files, ids)):
        name = f"s{j:04d}"
        f = path.resolve()
        if f.suffix.lower() == ".expt":
            from .dials import export

            export(f, f.with_suffix(".refl"), root / name)
            f = root / name / "INTEGRATE.HKL"
        header = read_header(f)
        profile = json.loads(header.get("DIALS_PROFILE_PARAMETERS_JSON", "{}"))
        width = (
            args.mosaic
            if args.mosaic is not None
            else header.get("REFLECTING_RANGE_E.S.D.", profile.get("sigma_m"))
        )
        if width is None or not np.isfinite(float(width)) or float(width) <= 0:
            raise ValueError(f"{path} needs a positive mosaic sigma, supply --mosaic in degrees")
        cells.append([float(v) for v in header["UNIT_CELL_CONSTANTS"].split()])
        row = dict(
            name=name,
            crystal=str(label),
            file=str(f.relative_to(root) if path.suffix.lower() == ".expt" else f),
            source=str(path.resolve()),
        )
        row["mosaic_deg"] = float(width)
        sweeps.append(row)
        window = "dials_bbox" if header.get("DIALS_BBOX_Z_RANGE_AS_ALF0_BET0") == "TRUE" else "fixed"
        scans.append(
            dict(
                name=name,
                crystal=str(label),
                hkl=row["file"],
                source=row["source"],
                engine=dict(mosaicity_sigma_deg=float(width), sg_window_mode=window),
            )
        )
    spec = dict(
        space_group=sym.sg.xhm(),
        cell=common_cell(cells, sym),
        d_min=args.resolution,
        composition=atoms,
        sfac=factors,
        sweeps=sweeps,
        seed=512312000,
        starts=args.starts,
    )
    if not args.two_beam:
        spec.pop("sweeps")
        engine = dict(
            n_basis=36,
            n_points=36,
            topup_d_min=args.resolution,
            mosaicity_points=15,
            mosaic_rule="uniform",
            mosaicity_mode="transverse_target",
        )
        spec.update(engine=engine, scans=scans, per_scan_width=True, reintegrate_paths=False, min_peak=90)
        (root / "collection.json").write_text(json.dumps(spec, indent=2) + "\n")
        spec = dict(
            collections=["collection.json"],
            cell=spec["cell"],
            seed=spec["seed"],
            starts=args.starts,
            shuffle_seed=170001818,
        )
    file = root / "experiment.json"
    file.write_text(json.dumps(spec, indent=2) + "\n")
    return file
