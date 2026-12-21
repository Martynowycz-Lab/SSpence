"""Construct exact signed-row plans."""

from __future__ import annotations

import numpy as np


class RowPlanMixin:
    def row_prediction_plan(self, row_idx):
        """Build one row's Bloch matrices and metadata before eigensolver evaluation."""

        hkl = self.data.hkl[row_idx]
        zcal = self.data.zcal[row_idx]
        omega_center = self.omega_from_z(zcal)
        center_sg = float(self.sg_for_hkls(np.asarray([hkl], dtype=int), omega_center)[0])
        sg_window_i, _ = self.row_sg_window(row_idx, hkl, omega_center)
        solved_omegas, mosaic_tilts, profile_weights, *_ = self.row_profile_orientation_points(
            row_idx, hkl, omega_center, center_sg, sg_window_i
        )
        basis = self.select_basis(hkl, omega_center, row_idx=row_idx)
        if not np.array_equal(basis[0], np.asarray([0, 0, 0], dtype=int)) or not np.array_equal(
            basis[1], np.asarray(hkl, dtype=int)
        ):
            raise RuntimeError(
                "Frozen kernel basis contract violated: basis must start with direct beam then exact signed target hkl."
            )
        H_dyn_static = self.hamiltonian_static_part(basis)
        sg_profiles = np.empty((len(solved_omegas), len(basis)), dtype=H_dyn_static.real.dtype)
        born_deltas = []
        for profile_index, (omega, (along_deg, transverse_deg)) in enumerate(
            zip(solved_omegas, mosaic_tilts, strict=True)
        ):
            sg_basis = self.sg_for_hkls_at_orientation(basis, omega, along_deg, transverse_deg)
            sg_profiles[profile_index] = sg_basis
            delta = float(np.real(sg_basis[1] - sg_basis[0]))
            born_deltas.append(delta)
        return H_dyn_static, sg_profiles, np.asarray(profile_weights, float), basis, born_deltas
