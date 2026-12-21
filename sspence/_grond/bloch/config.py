"""Only the rotation and beam settings used by the Sspence calculation."""

import math
from dataclasses import dataclass
from .constants import DEFAULT_MAX_SUPPORT_SG


@dataclass
class Config:
    n_basis: int
    n_points: int
    sg_window_mode: str
    mosaicity_mode: str
    mosaicity_sigma_deg: float
    mosaicity_points: int
    mosaic_rule: str
    topup_d_min: float
    frame_offset: float
    # Excitation errors are in inverse Å. The potential may include differences
    # between two beams, so its lookup grid extends beyond the beam cutoff.
    sg_window = 0.01
    sg_window_min = 0.003
    sg_window_max = 0.03
    sg_window_scale = 1.0
    sg_window_frame_floor = 0.5
    max_support_sg = DEFAULT_MAX_SUPPORT_SG
    ug_d_min = 0.30

    def __post_init__(self):
        if self.n_basis < 2 or min(self.n_points, self.mosaicity_points) < 1:
            raise ValueError("Need direct and target beams and at least one sample per axis")
        if not math.isfinite(self.topup_d_min) or self.topup_d_min <= 0:
            raise ValueError("Beam cutoff must be finite and positive")
        if not math.isfinite(self.frame_offset) or not 0 <= self.mosaicity_sigma_deg <= 0.5:
            raise ValueError("Need a finite frame offset and mosaic sigma in [0, 0.5] degrees")
        if self.sg_window_mode not in {"fixed", "dials_bbox"}:
            raise ValueError("Unknown excitation window")
        if self.mosaicity_mode not in {"none", "gaussian_omega", "transverse_target"}:
            raise ValueError("Unknown mosaicity mode")
        if self.mosaic_rule not in {"gauss_hermite", "uniform"}:
            raise ValueError("Unknown mosaic quadrature")
