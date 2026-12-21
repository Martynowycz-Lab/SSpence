"""Rocking quadrature and incoherent mosaic-orientation distributions.

Weights retain the existing summed and relative angular-Jacobian convention.
They are not silently promoted to absolute detector exposure weights."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.hermite import hermgauss


def transverse_mosaic_rule(n, rule):
    """Tilt nodes (in units of sqrt(2) sigma) and raw weights of the transverse mosaic average.

    Gauss-Hermite by default. The experiment override mosaic_rule = "uniform" spaces n tilts evenly over +-3 sigma
    with Gaussian weights instead: a trapezoid rule that resolves orientation structure finer than the Gauss-Hermite
    node spacing (the default 3 nodes put 2/3 of the weight on the centre tilt).
    """

    if rule == "uniform":
        x = np.linspace(-3.0 / math.sqrt(2.0), 3.0 / math.sqrt(2.0), n)
        return x, np.exp(-(x**2))
    return hermgauss(n)


class ProfileMixin:
    def row_sg_window(self, row_idx, hkl, omega_bragg):
        """Return an auditable per-row target-Sg window.

        The default is the audited fixed window.  The DIALS-bbox mode takes the
        width from the reflection's recorded z-range, not from fitted scale
        parameters.  It alters which part of the synthetic rocking curve is averaged.
        """
        mode = str(self.cfg.sg_window_mode or "fixed").lower()
        base = float(self.cfg.sg_window)
        deriv_deg = abs(float(self.sg_derivative_per_deg(hkl, omega_bragg)))
        deriv_frame = deriv_deg * abs(float(self.data.oscillation_range))
        half_frames = float(self.cfg.sg_window_frame_floor)

        if mode == "fixed":
            raw = base
            half_frames_used = float("nan")
            source = "global"
        elif mode == "dials_bbox":
            # Only GROND's DIALS bridge stores the reflection-table bbox z-range in ALF0/BET0.  In an XDS
            # INTEGRATE.HKL those columns are incident-beam angles, so a width derived from them is meaningless.
            header = getattr(self.data, "header", {}) or {}
            if str(header.get("DIALS_BBOX_Z_RANGE_AS_ALF0_BET0", "")).strip().upper() != "TRUE":
                raise ValueError(
                    "sg_window_mode=dials_bbox requires reflection rows whose header declares "
                    "DIALS_BBOX_Z_RANGE_AS_ALF0_BET0=TRUE (GROND DIALS bridge); use sg_window_mode=fixed otherwise"
                )
            z0 = float(self.data.alf0[row_idx])
            z1 = float(self.data.bet0[row_idx])
            if np.isfinite(z0) and np.isfinite(z1) and z1 > z0:
                half_frames_used = max(half_frames, 0.5 * (z1 - z0))
                source = "2*abs(dSg/dframe)*max(frame_floor,0.5*(DIALS bbox z1-z0))"
            else:
                half_frames_used = half_frames
                source = "2*abs(dSg/dframe)*frame_floor; DIALS bbox z-range unavailable"
            raw = 2.0 * deriv_frame * half_frames_used
        else:
            raise ValueError(f"unknown sg_window_mode={self.cfg.sg_window_mode!r}")

        scaled = float(raw) * float(self.cfg.sg_window_scale)
        clipped = float(np.clip(scaled, float(self.cfg.sg_window_min), float(self.cfg.sg_window_max)))
        return clipped, {
            "sg_window_mode": mode,
            "sg_window_raw_inv_A": float(raw),
            "sg_window_source": source,
            "sg_dSg_domega_inv_A_per_deg": float(deriv_deg),
            "sg_dSg_dframe_inv_A": float(deriv_frame),
            "sg_window_half_frames": float(half_frames_used),
            "sg_window_clipped": bool(clipped != scaled),
        }

    def row_profile_sg_points(self, row_idx, hkl, sg_window_i):
        """Uniform excitation-error samples around the measured crossing."""
        n = self.cfg.n_points
        half = 0.5 * float(sg_window_i)
        base = np.linspace(-half, half, n) if n > 1 else np.array([0.0])
        return base, np.ones(n), {}

    def row_mosaicity_angle_points(self):
        """Return a normalized projected angular mosaic distribution.

        These offsets are applied directly to the crystal rotation angle after
        each base target-Sg point has been solved.  Unlike the legacy Sg-jitter
        proxy, every finite angular sample is geometrically defined and no
        additional Ewald-root search is required.
        """

        mode = str(getattr(self.cfg, "mosaicity_mode", "none") or "none").lower()
        sigma = float(getattr(self.cfg, "mosaicity_sigma_deg", 0.0))
        if mode == "none" or sigma <= 0.0:
            return (
                np.asarray([0.0], dtype=float),
                np.asarray([1.0], dtype=float),
                {
                    "mosaicity_mode": "none" if sigma <= 0.0 else mode,
                    "mosaicity_sigma_deg": 0.0 if sigma <= 0.0 else sigma,
                    "mosaicity_kernel_points": 1,
                    "mosaicity_offset_abs_p95_deg": 0.0,
                },
            )
        if mode != "gaussian_omega":
            raise ValueError(f"unknown mosaicity_mode={mode!r}")
        n = max(1, int(getattr(self.cfg, "mosaicity_points", 3)))
        if n == 1:
            offsets = np.asarray([0.0], dtype=float)
            weights = np.asarray([1.0], dtype=float)
        else:
            nodes, raw_weights = hermgauss(n)
            offsets = math.sqrt(2.0) * sigma * np.asarray(nodes, dtype=float)
            weights = np.asarray(raw_weights, dtype=float) / math.sqrt(math.pi)
            weights /= max(float(np.sum(weights)), 1e-30)
        return (
            offsets,
            weights,
            {
                "mosaicity_mode": mode,
                "mosaicity_sigma_deg": sigma,
                "mosaicity_kernel_points": int(len(offsets)),
                "mosaicity_offset_abs_p95_deg": float(np.quantile(np.abs(offsets), 0.95)),
            },
        )

    def window_integral_factor(self, sg_window_i):
        """Width of this row's Sg window relative to the configured base window (1 for fixed windows)."""
        if str(getattr(self.cfg, "sg_window_mode", "fixed") or "fixed").lower() == "fixed":
            return 1.0
        return float(sg_window_i) / max(float(getattr(self.cfg, "sg_window", sg_window_i)), 1e-30)

    def row_transverse_target_points(self, row_idx, hkl, omega_center, center_sg, sg_window_i):
        """Re-centred transverse mosaic spread (``mosaicity_mode="transverse_target"``).

        Each mosaic block is tilted about the axis perpendicular to both the beam and the rotation axis.
        A tilt about the rotation axis is an exact scan-angle shift and a tilt about the beam leaves every
        excitation error unchanged, so for a full-reflection (target-Sg) row only this transverse tilt
        carries physics. For every block the scan angle is re-solved so that the target samples exactly
        the untilted row's excitation errors; only the other beams' excitation errors change. Block
        intensities are averaged incoherently with normalized quadrature weights, and the target's
        two-beam (Born) intensity is identical for every tilt.
        """

        sigma = float(getattr(self.cfg, "mosaicity_sigma_deg", 0.0))
        requested, base_weights, jitter_meta = self.row_profile_sg_points(row_idx, hkl, sg_window_i)
        physical_targets = float(center_sg) + np.asarray(requested, dtype=float)
        hkl_arr = np.asarray([hkl], dtype=int)
        base_omegas = [
            float(self.solve_sg_profile_target(row_idx, hkl, omega_center, t, jitter_meta))
            for t in physical_targets
        ]
        n = max(1, int(getattr(self.cfg, "mosaicity_points", 3)))
        if sigma <= 0.0 or n == 1:
            tilts, tilt_weights = np.asarray([0.0]), np.asarray([1.0])
        else:
            nodes, raw = transverse_mosaic_rule(n, self.cfg.mosaic_rule)
            tilts = math.sqrt(2.0) * sigma * np.asarray(nodes, dtype=float)
            tilt_weights = np.asarray(raw, dtype=float) / max(float(np.sum(raw)), 1e-30)
        step = 1e-4

        def sg_at(angles, tau):
            """S_g of the target at ``angles`` and tilt ``tau``: one batched evaluation, or point by point on a path."""
            if getattr(self, "geometry_path", None) is None:
                return self.sg_for_hkl_at_omegas(hkl, angles, tau)
            return np.asarray(
                [float(self.sg_for_hkls_at_orientation(hkl_arr, a, 0.0, tau)[0]) for a in angles]
            )

        omegas, orient, weights, residuals = [], [], [], []
        original_sum = float(np.sum(base_weights))
        for tau, w_tau in zip(tilts, tilt_weights, strict=True):
            # Newton on S_g(omega) = target for every profile point at once: each point keeps its own iterate, last
            # derivative and stopping step (|delta| < 1e-10, at most 12 steps), exactly as one point at a time.
            solved = np.asarray(base_omegas, dtype=float).copy()
            deriv = np.zeros(len(solved))
            active = np.ones(len(solved), dtype=bool)
            for _ in range(12):
                idx = np.flatnonzero(active)
                if not len(idx):
                    break
                omega = solved[idx]
                value = sg_at(omega, tau)
                slope = (sg_at(omega + step, tau) - sg_at(omega - step, tau)) / (2.0 * step)
                if not np.all(np.isfinite(slope)) or np.any(np.abs(slope) <= 1e-12):
                    raise ValueError(f"transverse_target: vanishing dSg/domega for row {row_idx}")
                delta = (value - physical_targets[idx]) / slope
                solved[idx] = omega - delta
                deriv[idx] = slope
                active[idx] = ~(np.abs(delta) < 1e-10)
            residuals.extend((sg_at(solved, tau) - physical_targets).tolist())
            jac = 1.0 / np.maximum(np.abs(deriv), 1e-12)
            wt = np.asarray(base_weights, dtype=float) * jac
            wt *= original_sum / max(float(np.sum(wt)), 1e-30) * self.window_integral_factor(sg_window_i)
            solved = solved.tolist()
            omegas.extend(solved)
            orient.extend([(0.0, float(tau))] * len(solved))
            weights.extend((w_tau * wt).tolist())
        jitter_meta = dict(jitter_meta)
        jitter_meta.update(
            {
                "sg_profile_coordinate": "target_sg",
                "sg_profile_angle_jacobian": True,
                "sg_profile_weight_sum": float(np.sum(weights)),
                "sg_profile_points_total": int(len(weights)),
            }
        )
        mosaicity_meta = {
            "mosaicity_mode": "transverse_target",
            "mosaicity_sigma_deg": sigma,
            "mosaicity_kernel_points": int(len(tilts)),
            "mosaicity_max_target_sg_residual": float(np.max(np.abs(residuals))) if residuals else 0.0,
        }
        return (
            np.asarray(omegas, dtype=float),
            np.asarray(orient, dtype=float),
            np.asarray(weights, dtype=float),
            np.asarray(residuals, dtype=float),
            jitter_meta,
            mosaicity_meta,
        )

    def row_profile_orientation_points(self, row_idx, hkl, omega_center, center_sg, sg_window_i):
        """Return explicit scan angles and two-axis mosaic orientations (untilted outside transverse_target)."""

        if str(getattr(self.cfg, "mosaicity_mode", "none") or "none").lower() == "transverse_target":
            return self.row_transverse_target_points(row_idx, hkl, omega_center, center_sg, sg_window_i)
        omegas, weights, sg_resid, profile_meta, mosaicity_meta = self.row_profile_omega_points(
            row_idx, hkl, omega_center, center_sg, sg_window_i
        )
        return (
            omegas,
            np.zeros((len(omegas), 2), dtype=float),
            weights,
            sg_resid,
            profile_meta,
            mosaicity_meta,
        )

    def row_profile_omega_points(self, row_idx, hkl, omega_center, center_sg, sg_window_i):
        """Build solved target-Sg profile angles convolved with direct angular mosaicity."""

        requested, base_weights, jitter_meta = self.row_profile_sg_points(row_idx, hkl, sg_window_i)
        physical_targets = float(center_sg) + np.asarray(requested, dtype=float)
        base_omegas = []
        root_residuals = []
        for target_sg in physical_targets:
            omega = self.solve_sg_profile_target(
                row_idx,
                hkl,
                omega_center,
                target_sg,
                jitter_meta,
            )
            base_omegas.append(float(omega))
            solved = float(self.sg_for_hkls(np.asarray([hkl], dtype=int), omega)[0])
            root_residuals.append(solved - float(target_sg))

        base_weights = np.asarray(base_weights, dtype=float)
        jacobian = 1.0 / np.maximum(
            np.abs([self.sg_derivative_per_deg(hkl, omega) for omega in base_omegas]),
            1e-12,
        )
        original_weight_sum = float(np.sum(base_weights))
        base_weights *= jacobian
        base_weights *= original_weight_sum / max(float(np.sum(base_weights)), 1e-30)
        # The observation integrates I over the row's Sg window. With a per-row (adaptive) window the
        # renormalised sum is a window mean, so restore the integral by the width relative to the base window
        # (identity for sg_window_mode="fixed", where every row uses the base width).
        base_weights *= self.window_integral_factor(sg_window_i)
        angular_offsets, angular_weights, mosaicity_meta = self.row_mosaicity_angle_points()
        sample_omegas = (
            np.asarray(base_omegas, dtype=float)[:, None] + np.asarray(angular_offsets, dtype=float)[None, :]
        ).reshape(-1)
        profile_weights = (
            base_weights[:, None] * np.asarray(angular_weights, dtype=float)[None, :]
        ).reshape(-1)
        jitter_meta.update(
            {
                "sg_profile_coordinate": "target_sg",
                "sg_profile_angle_jacobian": True,
                "sg_profile_jacobian_ratio": float(np.max(jacobian) / max(np.min(jacobian), 1e-30)),
                "sg_profile_weight_sum": float(np.sum(profile_weights)),
                "sg_profile_points_total": int(len(profile_weights)),
            }
        )
        return (
            np.asarray(sample_omegas, dtype=float),
            np.asarray(profile_weights, dtype=float),
            np.asarray(root_residuals, dtype=float),
            jitter_meta,
            mosaicity_meta,
        )
