"""Density of states: the plain Gaussian-broadened DoS and the matrix-element-weighted DoS."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .kspace import band_energies, k_grid


__all__ = ['gaussian_dos', 'DensityOfStates', 'compute_density_of_states', 'weighted_dos']


def gaussian_dos(levels, axis, sigma, weights=None):
    """Sum of unit-area Gaussians (standard deviation sigma) centred on `levels` (optionally with `weights`), evaluated on the uniform `axis` (same units).

    Method: every level is spread linearly over its two nearest grid points, the histogram is smoothed with a Gaussian of width
    sqrt(sigma^2 - step^2/6) (which removes the variance added by the linear spreading), and cropped to the axis. This is accurate to O((step/sigma)^4); sigma must exceed step/sqrt(6).
    NOTE: levels up to 6 sigma OUTSIDE the axis still contribute their Gaussian tails, so a spectrum cut at a cutoff has no artificial edge there."""

    axis = np.asarray(axis, float); step = axis[1] - axis[0]
    if sigma <= step / np.sqrt(6): raise ValueError('the axis spacing is too coarse for this broadening: need sigma > step / sqrt(6)')

    levels = np.asarray(levels, float).ravel(); w = np.ones_like(levels) if weights is None else np.asarray(weights, float).ravel()
    pad = int(np.ceil(6 * sigma / step)); n = len(axis)
    x = (levels - axis[0]) / step + pad    # position on the padded grid, in units of the step
    ok = (x >= 0) & (x < n + 2 * pad - 1) # only keep levels that fall within the padded grid
    i = np.floor(x[ok]).astype(int); f = x[ok] - i # integer and fractional parts of the positions on the padded grid
    hist = np.bincount(i, w[ok] * (1 - f), minlength=n + 2 * pad) + np.bincount(i + 1, w[ok] * f, minlength=n + 2 * pad) # linear spreading of each level over its two nearest grid points
    sm = gaussian_filter1d(hist, np.sqrt(sigma**2 - step**2 / 6) / step, mode='constant', truncate=6.0)
    return sm[pad:pad + n] / step

# ---- density of states and heat capacity --------------------------------------------------------------------------------------------
# Container: grid, band energies on the grid, energy axis, smoothed DoS and the Gaussian width used
@dataclass
class DensityOfStates:
    k_grid: np.ndarray            # (n_k, 3) wave vectors in 1/Angstrom
    band_energies: np.ndarray     # (n_k, n_bands) hbar*omega on that grid, K
    energy_axis: np.ndarray       # (n_energies,) K
    dos: np.ndarray               # (n_energies,) states per K per cell; integrates to n_bands
    broadening: float             # Gaussian width, K

# Compute the density of states from a magnon model and a uniform k grid
def compute_density_of_states(magnon_model, cell_width, points_per_axis=12, n_energies=600, energy_padding=(0.9, 1.05), broadening_fraction=0.01):
    """DOS (states per K per cell) from a uniform k grid; every (k, band) energy is smeared with a normalised Gaussian (gaussian_dos).
    The energy axis is (energy_padding[0] * lowest band, energy_padding[1] * highest band); the Gaussian width is broadening_fraction * bandwidth."""
    kg = k_grid(cell_width, points_per_axis)
    be = band_energies(magnon_model, kg)                               # also confirms H(k) > 0 over the whole zone
    lowest, highest = be.min(), be.max()
    energy_axis = np.linspace(energy_padding[0] * lowest, energy_padding[1] * highest, n_energies)
    width = broadening_fraction * (highest - lowest)
    return DensityOfStates(kg, be, energy_axis, gaussian_dos(be.ravel(), energy_axis, width) / len(kg), width)

# ---- Weighted density of states -----------------------------------------------------------------------------------------------
# rho_V: the plain DoS with each state weighted by its coupling. Integrates to lambda; the plain DoS integrates to 32
def weighted_dos(point, energy_axis_GHz, sigma_GHz=1.0): # point: SidebandPoint containing nu_GHz and weight arrays for each class
    """rho_V(Omega) per excited class and the plain DoS rho_DoS(Omega) on the same axis.
    rho_V: (n_R, n_E), integrates to lambda; rho_DoS: (n_E,), integrates to Z (same convention as _gaussian_dos / n_k).
    The matrix-element weight is W(Omega) = rho_V / rho_DoS (up to the common 1/(h Omega)^2 convention)."""
    n_k = point.nu_GHz.shape[0]; nu = point.nu_GHz.ravel()
    rho_dos = gaussian_dos(nu, energy_axis_GHz, sigma_GHz) / n_k  # plain DoS, integrates to Z
    # each delta function carries |V|^2/(hbar w)^2; integrates to lambda
    rho_V = np.array([gaussian_dos(nu, energy_axis_GHz, sigma_GHz, weights=point.weight[i].ravel()) / n_k for i in range(len(point.classes))])
    return rho_V, rho_dos
