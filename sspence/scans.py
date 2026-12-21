"""Read already indexed XDS INTEGRATE.HKL or the corresponding DIALS rotation geometry."""

import math

import numpy as np

from .transforms import cell_from_real_matrix


def read_header(path):
    header = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("!"):
                break
            key, _, value = line[1:].partition("=")
            header[key.strip()] = value.strip()
    return header


class Sweep:
    def __init__(self, path, meta):
        self.name = meta["name"]
        self.crystal = meta["crystal"]
        header = read_header(path)
        if int(header.get("NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD", 21)) != 21:
            raise ValueError("Expected unmerged INTEGRATE.HKL with 21 columns")
        data = np.loadtxt(path, comments="!", ndmin=2)
        if data.shape[1] != 21 or not np.all(data[:, :3] == np.rint(data[:, :3])):
            raise ValueError("Expected integer indices and 21 INTEGRATE columns")
        self.hkl = data[:, :3].astype(int)
        self.iobs, self.sigma, self.zcal, self.peak = data[:, [3, 4, 7, 9]].T
        self.frame_width = (
            data[:, 16] - data[:, 15] if header.get("DIALS_BBOX_Z_RANGE_AS_ALF0_BET0") == "TRUE" else None
        )

        def vec(key):
            return np.array(header[key].split(), float)

        def matrix(key):
            return vec(key).reshape(3, 3) if key in header else np.eye(3)

        axes = np.stack([vec(f"UNIT_CELL_{c}-AXIS") for c in "ABC"], axis=1)
        self.cell = cell_from_real_matrix(axes)
        self.A = np.linalg.inv(axes).T
        self.wavelength = float(header["X-RAY_WAVELENGTH"])
        self.k = 1.0 / self.wavelength
        self.coeff = (
            float(np.sqrt(1 + (0.0242631023867 / self.wavelength) ** 2))
            / (np.pi * self.cell.volume)
            / (2 * self.k)
        )
        self.starting_angle = float(header["STARTING_ANGLE"])
        self.oscillation_range = float(header["OSCILLATION_RANGE"])
        if not self.oscillation_range:
            raise ValueError("Zero oscillation range")
        # The GROND DIALS bridge uses array coordinates. XDS image n starts at n-1.
        self.zcal_angle_origin = float(header["STARTING_FRAME"])
        if (
            header.get("GROND_ZCAL_CONVENTION", "scan_start" if header.get("GROND_SOURCE") else "xds")
            == "xds"
        ):
            self.zcal_angle_origin -= 1.0
        beam = vec("INCIDENT_BEAM_DIRECTION")
        self.s0 = self.k * beam / np.linalg.norm(beam)
        axis = vec("DIALS_ROTATION_AXIS_DATUM" if "DIALS_ROTATION_AXIS_DATUM" in header else "ROTATION_AXIS")
        self.axis = axis / np.linalg.norm(axis)
        x, y, z = self.axis
        self.axis_cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        self.axis_cross2 = self.axis_cross @ self.axis_cross
        self.axis_eye = np.eye(3)
        self.fixed_rotation = matrix("DIALS_FIXED_ROTATION")
        self.setting_rotation = matrix("DIALS_SETTING_ROTATION")
        points = header.get("DIALS_A_AT_SCAN_POINTS_FILE")
        self.A_at_scan_points = np.loadtxt(path.parent / points).reshape(-1, 3, 3) if points else None
        self.mosaic = float(meta.get("mosaic_deg", header.get("REFLECTING_RANGE_E.S.D.", "nan")))
        if not np.isfinite(self.mosaic) or self.mosaic <= 0:
            raise ValueError("Specify mosaic_deg in degrees")

    def omega_from_z(self, z):
        """Return the rotation angle (degrees) at fractional frame ``z`` (ZCAL/ZOBS units) in this file's convention."""

        return self.starting_angle + (float(z) - self.zcal_angle_origin) * self.oscillation_range

    def z_from_omega(self, omega):
        """Return the fractional frame number at rotation angle ``omega`` (degrees); the inverse of ``omega_from_z``."""

        return self.zcal_angle_origin + (float(omega) - self.starting_angle) / self.oscillation_range

    def A_for_omega(self, omega):
        """Return the orientation matrix A at ``omega``, interpolating linearly between scan-
        point matrices when present.
        """

        if self.A_at_scan_points is None:
            return self.A
        # Scan point i sits at the spindle angle STARTING_ANGLE + i * OSCILLATION_RANGE.
        scan_index = self.z_from_omega(omega) - self.zcal_angle_origin
        if scan_index <= 0:
            return self.A_at_scan_points[0]
        if scan_index >= len(self.A_at_scan_points) - 1:
            return self.A_at_scan_points[-1]
        lo = int(math.floor(scan_index))
        frac = float(scan_index) - lo
        return (1.0 - frac) * self.A_at_scan_points[lo] + frac * self.A_at_scan_points[lo + 1]

    def A_for_omegas(self, omegas):
        """A_for_omega at every angle of ``omegas``, stacked (m, 3, 3), with the same arithmetic per angle."""

        omegas = np.asarray(omegas, dtype=float)
        if self.A_at_scan_points is None:
            return np.broadcast_to(self.A, (len(omegas), 3, 3))
        points = np.asarray(self.A_at_scan_points)
        scan_index = (
            self.zcal_angle_origin + (omegas - self.starting_angle) / self.oscillation_range
        ) - self.zcal_angle_origin
        lo = np.clip(np.floor(scan_index).astype(int), 0, max(len(points) - 2, 0))
        frac = scan_index - lo
        A = (1.0 - frac)[:, None, None] * points[lo] + frac[:, None, None] * points[
            np.minimum(lo + 1, len(points) - 1)
        ]
        A = np.where((scan_index <= 0)[:, None, None], points[0], A)
        return np.where((scan_index >= len(points) - 1)[:, None, None], points[-1], A)
