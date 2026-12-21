"""Reciprocal metric and relativistic conversion. No atomic model."""

import math
import gemmi
from .constants import ELECTRON_COMPTON_WAVELENGTH_A


def inv_d2_from_hkl_array(h, k, ell, cell_tuple):
    """Return 1/d^2 (Å⁻²) of Miller indices from the reciprocal metric of a cell; h, k and ell may be arrays."""

    uc = gemmi.UnitCell(*[float(v) for v in cell_tuple[:6]])
    rec = uc.reciprocal()
    ast, bst, cst = float(rec.a), float(rec.b), float(rec.c)
    alst, best, gast = (math.radians(float(v)) for v in (rec.alpha, rec.beta, rec.gamma))
    return (
        (h * ast) ** 2
        + (k * bst) ** 2
        + (ell * cst) ** 2
        + 2.0 * h * k * ast * bst * math.cos(gast)
        + 2.0 * h * ell * ast * cst * math.cos(best)
        + 2.0 * k * ell * bst * cst * math.cos(alst)
    )


def relativistic_gamma_from_wavelength(wavelength_A: float) -> float:
    """Return the electron Lorentz factor implied by its de Broglie wavelength."""

    wavelength_A = float(wavelength_A)
    if not math.isfinite(wavelength_A) or wavelength_A <= 0.0:
        raise ValueError("electron wavelength must be finite and positive")
    return math.sqrt(1.0 + (ELECTRON_COMPTON_WAVELENGTH_A / wavelength_A) ** 2)
