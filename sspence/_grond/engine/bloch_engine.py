"""Signed rotation geometry and the table-only Bloch state used by Sspence."""

from ..bloch.thickness import born_grid
from ..bloch.basis import BasisMixin
from ..bloch.geometry import GeometryMixin
from ..bloch.profiles import ProfileMixin
from ..bloch.potential import PotentialMixin
from ..bloch.row_plans import RowPlanMixin
from ..bloch.hamiltonian import HamiltonianMixin
from ..bloch.model import relativistic_gamma_from_wavelength


class XDSBlochPort(PotentialMixin, GeometryMixin, ProfileMixin, BasisMixin, HamiltonianMixin, RowPlanMixin):
    def __init__(self, data, cfg):
        self.data = data
        self.cfg = cfg
        self.geometry_path = None
        self.gamma = relativistic_gamma_from_wavelength(data.wavelength)
        self.h_lim, self.k_lim, self.l_lim = data.cell.get_hkl_limits(float(cfg.ug_d_min))
        self.ug_storage_mode = "dense"
        self.ug_cube = self.build_ug_cube()
        self.pool_hkl, self.pool_ug = self.build_pool()
        self.thick, self.thick_w = born_grid()
