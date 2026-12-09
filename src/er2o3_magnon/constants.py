"""Physical constants and unit conversions.

Distances are in Angstrom, energies in kelvin and magnetic fields in tesla (the constants themselves are SI).
Multiply an energy in kelvin by ENERGY_UNIT_FROM_KELVIN[unit] to express it in K, meV or GHz."""

import numpy as np


__all__ = ['trapezoid', 'mu_0', 'mu_B', 'k_B', 'H_PLANCK', 'GHZ_PER_K', 'DD_PREFACTOR', 'UEV_TO_K', 'ENERGY_UNIT_FROM_KELVIN']


trapezoid = getattr(np, 'trapezoid', None) or np.trapz      # NumPy 2 renamed trapz to trapezoid

# Units: distances in Angstrom, energies in kelvin, magnetic fields in tesla (the constants below are in SI).

# Physical constants (SI)
mu_0 = 4 * np.pi * 1e-7        # vacuum permeability, T m / A

mu_B = 9.274009994e-24         # Bohr magneton, J / T

k_B = 1.380649e-23             # Boltzmann constant, J / K

H_PLANCK = 6.62607015e-34      # Planck constant, J s

GHZ_PER_K = k_B / H_PLANCK * 1e-9      # 1 K <-> 20.8366 GHz: energies are stored in K and plotted in GHz

_PERM_T = np.eye(9)[[0, 3, 6, 1, 4, 7, 2, 5, 8]]    # vec(X) -> vec(X^T) for row-major vectorisation of 3x3 matrices

DD_PREFACTOR = mu_0 * mu_B**2 / (4 * np.pi * k_B) * 1e30   # mu_0 mu_B^2 / (4 pi k_B) in K Angstrom^3 (positive sign = physical dipolar energy)

UEV_TO_K = 1.602176634e-25 / k_B                           # 1 micro-eV in K

# Multiply an energy in kelvin by these factors to express it in other units.
ENERGY_UNIT_FROM_KELVIN = {'K': 1.0, 'meV': 1e3 * k_B / 1.602176634e-19, 'GHz': GHZ_PER_K}
