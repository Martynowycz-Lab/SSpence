"""Measured coefficient lookup and thickness distribution."""

import math
import numpy as np
from .cache import dense_ug_memory_plan, enforce_dense_ug_memory_limit, validate_ug_cube
from .model import inv_d2_from_hkl_array


class PotentialMixin:
    def build_ug_cube(self):
        plan = dense_ug_memory_plan(self.h_lim, self.k_lim, self.l_lim)
        self.ug_allocation_status = enforce_dense_ug_memory_limit(plan, operation="build")
        cube = self.ug_scale() * self.fe_cube((int(self.h_lim), int(self.k_lim), int(self.l_lim)))
        return validate_ug_cube(cube, tuple(int(value) for value in plan["shape"]))

    def ug_scale(self) -> float:
        """gamma / (pi V) (Å⁻³), with V the cell volume in Å³: U_g = ug_scale() * F_e(g), F_e in Å."""
        return float(self.gamma) / (math.pi * self.data.cell.volume)

    def calculate_ug_array(self, hkls):
        """Evaluate each distinct integer HKL once, restoring the requested shape and order.

        A dense Hamiltonian repeats many pair differences. This is an exact
        lookup within one call; no coefficients persist across model changes.
        """

        hkls = np.asarray(hkls, dtype=int)
        shape = hkls.shape[:-1]
        flat = hkls.reshape(-1, 3)
        if not len(flat):
            return np.empty(shape, dtype=np.complex128)
        unique_hkls, inverse = np.unique(flat, axis=0, return_inverse=True)
        values = self.ug_scale() * self.fe_array(unique_hkls)
        return np.asarray(values, dtype=np.complex128)[inverse.reshape(-1)].reshape(shape)

    def ug_array(self, hkls):
        """Return U_g for HKLs along the last axis of ``hkls``: cube values where covered, else computed directly."""
        hkls = np.asarray(hkls, dtype=int)
        if self.ug_cube is None:
            return self.calculate_ug_array(hkls)
        shape = hkls.shape[:-1]
        flat = hkls.reshape(-1, 3)
        i = flat[:, 0] + self.h_lim
        j = flat[:, 1] + self.k_lim
        m = flat[:, 2] + self.l_lim
        ok = (
            (i >= 0)
            & (j >= 0)
            & (m >= 0)
            & (i <= 2 * self.h_lim)
            & (j <= 2 * self.k_lim)
            & (m <= 2 * self.l_lim)
        )
        out = np.empty(len(flat), dtype=np.complex128)
        out[ok] = self.ug_cube[i[ok], j[ok], m[ok]]
        # The cache boundary is a storage limit. It must not zero a real coupling.
        if np.any(~ok):
            out[~ok] = self.calculate_ug_array(flat[~ok])
        return out.reshape(shape)

    def build_pool(self):
        """Return the top-up beam pool: every nonzero HKL with d >= topup_d_min (Å) and its complex128 U_g."""
        h_lim, k_lim, l_lim = self.data.cell.get_hkl_limits(float(self.cfg.topup_d_min))
        k_grid, l_grid = np.meshgrid(
            np.arange(-k_lim, k_lim + 1, dtype=int),
            np.arange(-l_lim, l_lim + 1, dtype=int),
            indexing="ij",
        )
        hkls = []
        uvals = []
        inv_d2_limit = 1.0 / (float(self.cfg.topup_d_min) ** 2)
        for h in range(-h_lim, h_lim + 1):
            h_grid = np.full_like(k_grid, h)
            inv_d2 = inv_d2_from_hkl_array(h_grid, k_grid, l_grid, self.data.cell.parameters)
            keep = (inv_d2 > 0.0) & (inv_d2 <= inv_d2_limit * (1.0 + 1e-12))
            if not np.any(keep):
                continue
            block = np.column_stack((h_grid[keep], k_grid[keep], l_grid[keep])).astype(int)
            hkls.append(block)
            uvals.append(np.asarray(self.ug_array(block), dtype=np.complex128))
        if not hkls:
            return np.zeros((0, 3), dtype=int), np.zeros(0, dtype=np.complex128)
        pool, ug = np.concatenate(hkls, axis=0), np.concatenate(uvals)
        return pool, ug

    def born_thickness_average(self, h10_born, delta):
        """Thickness-averaged Born row term (2*pi)^2 |H10|^2 t^2 sinc^2(delta*t) for one profile point."""
        sinc = np.sinc(delta * self.thick)
        born_t = (2.0 * math.pi) ** 2 * (abs(h10_born) ** 2) * (self.thick**2) * (sinc**2)
        return float(np.sum(self.thick_w * born_t))
