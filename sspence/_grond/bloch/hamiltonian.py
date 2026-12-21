"""Elastic propagation uses exp(2πi H t). Only the diagonal varies across a rocking curve."""

import numpy as np


class HamiltonianMixin:
    def hamiltonian_static_part(self, basis):
        # U(h_j - h_i) is paired with exp(-i phi) in the Fourier table.
        diffs = basis[None, :, :] - basis[:, None, :]
        u = self.ug_array(diffs)
        np.fill_diagonal(u, 0j)
        # Keep the original precision before diagonalization.
        H = np.zeros(u.shape, dtype=np.complex64)
        H += u.astype(H.dtype, copy=False) / (2.0 * self.data.k)
        return H
