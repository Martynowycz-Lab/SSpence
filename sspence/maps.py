"""MTZ and CCP4 map export. The internal potential uses the conjugate sign."""

import gemmi
import numpy as np


def write_mtz(path, h, cell, sg, columns):
    f = gemmi.Mtz(with_base=True)
    f.spacegroup = gemmi.SpaceGroup(str(sg))
    f.set_cell_for_all(gemmi.UnitCell(*cell))
    f.add_dataset("Experimental")
    v = [h]
    for key, z in columns.items():
        f.add_column("F" + key, "F")
        f.add_column("PH" + key, "P")
        v.extend([abs(z), np.angle(z, deg=True)])
    f.set_data(np.column_stack(v).astype("f4"))
    f.ensure_asu()
    f.update_reso()
    f.write_to_file(str(path))
    q = gemmi.read_mtz_file(str(path))
    if not np.isfinite(q.array).all() or q.nreflections != len(h):
        raise ArithmeticError("MTZ serialization")
    # Some Gemmi versions omit the origin suffix in the 80-byte MTZ SYMINF record.
    # Retain the exact setting already used by the SYMM records and the data.
    sg = f.spacegroup
    if q.spacegroup != sg:
        with open(path, "r+b") as stream:
            pos = stream.read().rindex(b"SYMINF ")
            stream.seek(pos)
            line = stream.read(80).split(b"'")
            line[1] = sg.xhm().encode("ascii")
            stream.seek(pos)
            record = b"'".join(line).rstrip().ljust(80)
            if len(record) != 80:
                raise ValueError("Invalid MTZ symmetry header")
            stream.write(record)
        q = gemmi.read_mtz_file(str(path))
        if q.spacegroup != sg:
            raise ArithmeticError("MTZ space-group setting changed on export")
    out = q.array[:, :3].astype("i4")
    # Equivalent-index changes require translational phase offsets and sometimes conjugation.
    s = np.zeros(len(h))
    shift = np.zeros(len(h))
    for o in q.spacegroup.operations():
        for k in (1, -1):
            a = (s == 0) & np.all(out == k * (h @ np.array(o.rot) // o.DEN), axis=1)
            s[a] = k
            shift[a] = 2 * np.pi * h[a] @ np.array(o.tran) / o.DEN
    if (s == 0).any() or len(np.unique(out, axis=0)) != len(out):
        raise ValueError("MTZ missing or duplicate ASU indices")
    for key, z in columns.items():
        w = q.column_with_label("F" + key).array * np.exp(
            1j * np.deg2rad(q.column_with_label("PH" + key).array.astype(float))
        )
        if np.max(abs(w - abs(z) * np.exp(1j * s * (np.angle(z) - shift)))) > 2.0e-5 * max(abs(z)):
            raise ArithmeticError("Phase convention error on export")


def export(out, data, phase, mask, strength):
    """Raw, response-ranked and display-weighted coefficients of one solution."""
    from scipy.special import i0e, i1e

    z = data["fe"] * np.exp(-1j * phase)
    # Estimated from split thiostrepton maps. Only FTAPER uses this scale, after trial selection.
    k = 0.14407868583680133 * strength
    taper = np.where(data["centric"], np.tanh(k), i1e(k) / i0e(k))
    write_mtz(
        out.with_suffix(".mtz"),
        data["hkl"],
        data["cell"],
        data["space_group"],
        {"ALL": z, "CORE": z * mask, "TAPER": z * taper},
    )
    mtz = gemmi.read_mtz_file(str(out.with_suffix(".mtz")))
    density = gemmi.Ccp4Map()
    density.grid = mtz.transform_f_phi_to_map("FALL", "PHALL", sample_rate=4.0)
    # Settings without a CCP4 number need a full-cell P1 grid. The MTZ retains the setting.
    if not mtz.spacegroup.ccp4:
        density.grid.spacegroup = gemmi.SpaceGroup("P 1")
    density.update_ccp4_header()
    density.write_ccp4_map(str(out.with_suffix(".map")))
