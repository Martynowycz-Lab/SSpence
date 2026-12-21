"""Standalone import of one DIALS integrated sum table (adapted from GROND)."""

import json
import math
from collections import defaultdict
from pathlib import Path

import msgpack
import numpy as np

# dials.array_family.flex.reflection_table.flags; a flag is set when all its bits are set
FLAGS = {
    "dont_integrate": 1 << 7,
    "integrated_sum": 1 << 8,
    "integrated_prf": 1 << 9,
    "overloaded": 1 << 10,
    "in_powder_ring": 1 << 13,
    "foreground_includes_bad_pixels": 1 << 14,
    "background_includes_bad_pixels": 1 << 15,
    "includes_bad_pixels": 0xC000,
    "bad_shoebox": 0xFC00,
    "failed_during_background_modelling": 1 << 18,
    "failed_during_summation": 1 << 19,
    "outlier_in_scaling": 1 << 23,
    "excluded_for_scaling": 1 << 24,
    "bad_for_scaling": 0x1C00000,
    "scaled": 1 << 26,
}
COLUMN_TYPES = {
    "double": ("<f8", ()),
    "int": ("<i4", ()),
    "std::size_t": ("<u8", ()),
    "bool": ("?", ()),
    "vec2<double>": ("<f8", (2,)),
    "vec3<double>": ("<f8", (3,)),
    "mat3<double>": ("<f8", (9,)),
    "int6": ("<i4", (6,)),
    "cctbx::miller::index<>": ("<i4", (3,)),
}
# The class names of the profile models that DIALS reads back (dials.extensions)
PI_180 = math.atan(1.0) / 45.0  # scitbx constants::pi_180; dxtbx keeps scan angles in radians


def read_reflections(path: Path) -> tuple[int, dict[str, np.ndarray], set[str]]:
    """Row count, numeric columns and all column names of a DIALS reflection file (shoeboxes are not read)."""

    try:
        table = msgpack.unpackb(Path(path).read_bytes(), raw=False, strict_map_key=False)
    except (msgpack.ExtraData, msgpack.FormatError, msgpack.StackError, ValueError) as exc:
        raise ValueError(f"{path} is not a DIALS reflection file (DIALS 2.0 or later)") from exc
    if not (isinstance(table, list) and len(table) == 3 and table[0] == "dials::af::reflection_table"):
        raise ValueError(f"{path} is not a DIALS reflection file (DIALS 2.0 or later)")
    nrows = int(table[2]["nrows"])
    columns = {}
    for name, (type_name, (rows, blob)) in table[2]["data"].items():
        if type_name in COLUMN_TYPES:
            dtype, shape = COLUMN_TYPES[type_name]
            columns[name] = np.frombuffer(blob, dtype=dtype).reshape((int(rows),) + shape)
    return nrows, columns, set(table[2]["data"])


def _oscillation(scan: dict) -> list[float]:
    """(start, width) in degrees, as dxtbx ``Scan.get_oscillation()`` gives it."""

    if "oscillation" in scan:  # files from before the scan properties table
        return [float(v) for v in scan["oscillation"]]
    starts = [float(v) * PI_180 for v in scan["properties"]["oscillation"]]
    if len(starts) > 1:
        return [starts[0] / PI_180, (starts[1] - starts[0]) / PI_180]
    return [starts[0] / PI_180, float(scan["properties"]["oscillation_width"][0]) * PI_180 / PI_180]


def _unit_cell(a: list[float], b: list[float], c: list[float]) -> list[float]:
    """Cell parameters from the real-space axes, with the arithmetic of dxtbx ``Crystal.set_unit_cell``."""

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def length(u):
        return math.sqrt(dot(u, u))

    def angle(u, v):
        return math.acos(dot(u, v) / (length(u) * length(v))) / PI_180

    return [length(a), length(b), length(c), angle(b, c), angle(c, a), angle(a, b)]


def _goniometer_frame(g):
    """DIALS lists multi-axis stages from the sample outwards, as in dxtbx."""
    from .transforms import rotation_matrix

    if "axes" not in g:
        return (
            [float(v) for v in g["rotation_axis"]],
            np.asarray(g.get("fixed_rotation", np.eye(3)), float).ravel(),
            np.asarray(g.get("setting_rotation", np.eye(3)), float).ravel(),
        )
    axes, angles, j = g["axes"], g["angles"], int(g["scan_axis"])
    if len(axes) != len(angles) or not 0 <= j < len(axes):
        raise ValueError("Expected one angle per axis and a valid scan axis")
    fixed, setting = np.eye(3), np.eye(3)
    for i in range(j):
        fixed = rotation_matrix(axes[i], angles[i]) @ fixed
    for i in range(j + 1, len(axes)):
        setting = rotation_matrix(axes[i], angles[i]) @ setting
    datum = np.asarray(axes[j], float)
    if not np.linalg.norm(datum) > 0:
        raise ValueError("Invalid scan axis")
    return (datum / np.linalg.norm(datum)).tolist(), fixed.ravel(), setting.ravel()


def read_dials(refl: Path, expt: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Read one integrated.refl/integrated.expt pair into (arrays, metadata) for the DIALS bridge.

    Missing observed centroids (xyzobs.px.value) are replaced by the calculated ones (xyzcal.px). Several
    experiments or a scan-varying goniometer setting rotation stop the conversion.
    """

    nrows, cols, names = read_reflections(refl)
    if "miller_index" not in cols:
        raise ValueError(f"{refl} has no miller_index column. Give integrated.refl or scaled.refl.")
    experiments = json.loads(Path(expt).read_text())
    count = len(experiments.get("experiment", []))
    if count != 1:
        raise ValueError(
            f"Sspence expects one experiment per dataset; {expt} has {count}. "
            "Split multi-experiment DIALS outputs into one file pair per experiment first."
        )
    exp = experiments["experiment"][0]

    def model(kind):
        index = exp.get(kind)
        return experiments[kind][index] if index is not None and experiments.get(kind) else None

    def column(name, default, dtype=float, shape=()):
        if name in cols:
            return cols[name].astype(dtype)
        return np.full((nrows,) + shape, default, dtype=dtype)

    flags = cols.get("flags", np.zeros(nrows, dtype=np.uint64))
    xyzcal = column("xyzcal.px", np.nan, shape=(3,))
    xyzobs = column("xyzobs.px.value", np.nan, shape=(3,))
    missing = ~np.all(np.isfinite(xyzobs), axis=1)
    xyzobs[missing] = xyzcal[missing]
    arrays = {
        "hkl": cols["miller_index"].astype(np.int32),
        "i_sum": column("intensity.sum.value", np.nan),
        "var_sum": column("intensity.sum.variance", np.nan),
        "inverse_scale_factor": column("inverse_scale_factor", np.nan),
        "inverse_scale_factor_variance": column("inverse_scale_factor_variance", np.nan),
        "lp": column("lp", 1.0),
        "qe": column("qe", 1.0) if "qe" in cols else column("dqe", 1.0),
        "partiality": column("partiality", 1.0),
        "bbox": column("bbox", -1, np.int32, (6,)),
        "xyzcal": xyzcal,
        "xyzobs": xyzobs,
        "panel": column("panel", 0, np.int32),
        "id": column("id", 0, np.int32),
    }
    if (
        "partial_id" in cols
    ):  # pieces of one reflection that dials.integrate split at a job boundary (dials_pieces.py)
        arrays["partial_id"] = cols["partial_id"].astype(np.int64)
    for name in (
        "integrated_sum",
        "integrated_prf",
        "dont_integrate",
        "overloaded",
        "in_powder_ring",
        "excluded_for_scaling",
        "bad_for_scaling",
        "outlier_in_scaling",
        "scaled",
        "background_includes_bad_pixels",
        "foreground_includes_bad_pixels",
        "includes_bad_pixels",
        "bad_shoebox",
        "failed_during_background_modelling",
        "failed_during_summation",
    ):
        bits = np.uint64(FLAGS[name])
        arrays[name] = (flags & bits) == bits

    crystal, beam, goniometer, scan = (
        model("crystal"),
        model("beam"),
        model("goniometer"),
        model("scan"),
    )
    if crystal is None or beam is None:
        raise ValueError(f"{expt} has no crystal or beam model. Give integrated.expt or scaled.expt.")
    axes = [crystal[f"real_space_{axis}"] for axis in "abc"]
    a_static = np.linalg.inv(np.asarray(axes, dtype=float))
    a_scan_points = [
        np.asarray(a, float).reshape(3, 3).tolist() for a in crystal.get("A_at_scan_points", [])
    ]
    if not a_scan_points:
        a_scan_points = [a_static.tolist()]
    direction = [float(v) for v in beam["direction"]]
    norm = math.sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
    direction = [v / norm for v in direction]
    wavelength = float(beam["wavelength"])
    identity = np.eye(3).ravel()
    if goniometer is None:
        datum = axis = [1.0, 0.0, 0.0]
        fixed = setting = identity
        setting_points = 0
    else:
        datum, fixed, setting = _goniometer_frame(goniometer)
        axis = [
            float(setting[3 * i] * datum[0] + setting[3 * i + 1] * datum[1] + setting[3 * i + 2] * datum[2])
            for i in range(3)
        ]
        setting_points = len(goniometer.get("setting_rotation_at_scan_points") or [])
    if setting_points:
        raise ValueError(
            "Sspence does not support scan-varying goniometer setting rotations; "
            f"the experiment has {setting_points} setting-rotation scan points. "
            "Export a static setting rotation or split the experiment before conversion."
        )
    valid_ranges = None
    if scan is not None:
        image_range = [int(v) for v in scan["image_range"]]
        array_range = [image_range[0] - 1, image_range[1]]
        oscillation = _oscillation(scan)
        # dials exclude_images / exclude_images_multiple leave gaps here (keyed by experiment identifier)
        recorded = scan.get("valid_image_ranges") or {}
        ranges = recorded.get(str(exp.get("identifier", "") or "")) if isinstance(recorded, dict) else None
        if ranges:
            valid_ranges = [[int(a), int(b)] for a, b in ranges]
    else:
        image_range, array_range, oscillation = [1, nrows], [0, nrows], [0.0, 1.0]
    meta = {
        "sigma_m": (model("profile") or {}).get("sigma_m"),
        "source_refl": str(refl),
        "source_expt": str(expt),
        "row_count": nrows,
        "experiment_count": 1,
        "experiment_identifier": str(exp.get("identifier", "") or ""),
        "unit_cell": _unit_cell(*axes),
        "A_static": a_static.tolist(),
        "A_scan_points": a_scan_points,
        "num_scan_points": len(a_scan_points),
        "beam": {
            "wavelength_A": wavelength,
            "s0": [-v / wavelength for v in direction],
            "sample_to_source_direction": direction,
        },
        "goniometer": {
            "rotation_axis": axis,
            "rotation_axis_datum": datum,
            "fixed_rotation": np.reshape(fixed, (3, 3)).tolist(),
            "setting_rotation": np.reshape(setting, (3, 3)).tolist(),
            "setting_rotation_scan_points": setting_points,
        },
        "scan": {
            "image_range": image_range,
            "array_range": array_range,
            "oscillation": oscillation,
            **({"valid_image_ranges": valid_ranges} if valid_ranges else {}),
        },
    }
    return arrays, meta


EXCLUDED_IMAGE_FLAGS = (
    "foreground_includes_bad_pixels",
    "background_includes_bad_pixels",
    "includes_bad_pixels",
    "bad_shoebox",
    "failed_during_summation",
)

_BAD_FOR_PIECE = (
    "dont_integrate",
    "overloaded",
    "in_powder_ring",
    "failed_during_background_modelling",
    *EXCLUDED_IMAGE_FLAGS,
)


def sum_split_pieces(arrays):
    """Reunite good summation pieces at job boundaries before filtering on PEAK."""
    if "partial_id" not in arrays:
        return arrays
    intensity = arrays["i_sum"]
    variance = arrays["var_sum"]
    good = arrays["integrated_sum"] & np.isfinite(intensity) & np.isfinite(variance) & (variance > 0)
    for flag in _BAD_FOR_PIECE:
        good &= ~arrays[flag]
    groups = defaultdict(list)
    for j in np.flatnonzero(good):
        groups[(arrays["id"][j], arrays["partial_id"][j])].append(j)
    keep = np.ones(len(intensity), bool)
    for group in groups.values():
        if len(group) == 1:
            continue
        ix = sorted(group, key=lambda j: (arrays["bbox"][j, 4], j))
        j = ix[0]
        if not np.all(arrays["hkl"][ix] == arrays["hkl"][j]):
            raise ValueError("Ambiguous partial_id")
        b = arrays["bbox"][ix]
        arrays["bbox"][j, ::2] = b[:, ::2].min(0)
        arrays["bbox"][j, 1::2] = b[:, 1::2].max(0)
        w = np.clip(intensity[ix], 0, None)
        if w.sum() > 0:
            arrays["xyzobs"][j] = (arrays["xyzobs"][ix] * w[:, None]).sum(0) / w.sum()
        for name in ["i_sum", "var_sum", "partiality"]:
            arrays[name][j] = arrays[name][ix].sum()
        keep[ix[1:]] = False
    return {k: v[keep] for k, v in arrays.items()}


def export(expt, refl, out, *, sigma_scale=1.0):
    """Write the unmerged columns consumed by Sweep, without requiring a DIALS install."""
    if not np.isfinite(sigma_scale) or sigma_scale <= 0:
        raise ValueError("Expected a positive sigma multiplier")
    a, m = read_dials(Path(refl), Path(expt))
    a = sum_split_pieces(a)
    scan = m["scan"]
    first, last = scan["array_range"]
    if scan.get("valid_image_ranges", [scan["image_range"]]) != [scan["image_range"]]:
        raise ValueError("Split excluded image ranges before import")
    points = np.array(m["A_scan_points"])
    if len(points) not in (1, last - first + 1):
        raise ValueError("Need the scan-point matrices corresponding to this sweep")
    ok = a["integrated_sum"].copy()
    for flag in _BAD_FOR_PIECE:
        ok &= ~a[flag]
    # The XDS PEAK column stores 100 times partiality for these DIALS observations.
    partial = a["partiality"]
    with np.errstate(invalid="ignore", divide="ignore"):
        correction = a["lp"] / a["qe"]
        factor = correction / np.maximum(partial, 1.0e-6)
        y = a["i_sum"] * factor
        sig = np.sqrt(np.maximum(a["var_sum"], 0)) * abs(factor) * sigma_scale
    ok &= (sig > 0) & (partial >= 1e-6) & (correction > 0) & (a["lp"] > 0) & (a["qe"] > 0)
    ok &= np.isfinite(np.c_[a["xyzcal"], a["xyzobs"], y, sig, correction, partial]).all(1)
    z0, z1 = a["bbox"][:, 4:6].T
    n = len(y)
    records = np.c_[
        a["hkl"],
        y,
        sig,
        a["xyzcal"],
        correction,
        np.clip(partial * 100, 0, 999),
        np.full(n, 100),
        z1 - z0,
        a["xyzobs"],
        z0,
        z1,
        np.zeros((n, 3)),
        a["panel"],
    ][ok]
    if not len(records):
        raise ValueError("No valid integrated rows")
    gon = m["goniometer"]
    beam = m["beam"]

    def vector(v):
        return " ".join(f"{x:.10g}" for x in np.ravel(v))

    direction = np.array(beam["s0"])
    header = dict(
        OUTPUT_FILE="INTEGRATE.HKL",
        GROND_SOURCE="DIALS",
        DIALS_SIGMA_MULTIPLIER=sigma_scale,
        GROND_ZCAL_CONVENTION="scan_start",
        DIALS_A_AT_SCAN_POINTS_FILE="orientations.txt",
        DIALS_BBOX_Z_RANGE_AS_ALF0_BET0="TRUE",
        DIALS_ROTATION_AXIS_DATUM=vector(gon["rotation_axis_datum"]),
        DIALS_FIXED_ROTATION=vector(gon["fixed_rotation"]),
        DIALS_SETTING_ROTATION=vector(gon["setting_rotation"]),
        ROTATION_AXIS=vector(gon["rotation_axis"]),
        INCIDENT_BEAM_DIRECTION=vector(direction / np.linalg.norm(direction)),
        STARTING_FRAME=first,
        STARTING_ANGLE=f"{scan['oscillation'][0]:.12g}",
        OSCILLATION_RANGE=f"{scan['oscillation'][1]:.12g}",
        UNIT_CELL_CONSTANTS=vector(m["unit_cell"]),
        NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD=21,
    )
    if m["sigma_m"] is not None:
        header["REFLECTING_RANGE_E.S.D."] = float(np.median(m["sigma_m"]))
    header["X-RAY_WAVELENGTH"] = f"{beam['wavelength_A']:.12g}"
    for k, v in zip("ABC", np.linalg.inv(m["A_static"])):
        header[f"UNIT_CELL_{k}-AXIS"] = vector(v)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    np.savetxt(out / "orientations.txt", points.reshape(-1, 9), fmt="%.12e")
    fmt = ["%d"] * 3 + ["%.8e"] * 2 + ["%.5f"] * 3 + ["%.8e"] + ["%.5f"] * 11 + ["%d"]
    np.savetxt(
        out / "INTEGRATE.HKL",
        records,
        fmt=fmt,
        header="\n".join(f"{k}= {v}" for k, v in header.items()) + "\nEND_OF_HEADER",
        comments="!",
    )
    print(len(records), "summation rows")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        raise SystemExit("python -m sspence.dials integrated.expt integrated.refl NEW_FOLDER")
    export(*sys.argv[1:])
