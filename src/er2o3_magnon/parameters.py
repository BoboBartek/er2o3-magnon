"""Interaction and model parameters of Er2O3: bare exchange J_0, Lande factor, exchange cutoff and shell edges, pseudospin length,
and the demagnetising tensor of the static dipolar sum."""

import numpy as np


__all__ = ['J_0', 'G_L', 'R_EX', 'SHELL_EDGES', 'S0', 'SPHERE_DEMAG', 'R_ENV', 'R_INT_CUT']


J_0 = 1.442e-25            # bare exchange J_o between the total-angular-momentum operators of neighbouring ions (0.9 micro-eV), J

G_L = 6 / 5                # Lande g factor of the 4I15/2 multiplet; J -> (g / g_L) S inside a Kramers doublet, so the pseudospin exchange is J_o g_i^T g_j / g_L^2

R_EX = 5.45                # exchange cutoff, Angstrom: the three neighbour shells at ~3.5, 4.0 and 5.3 A (6 + 6 + 6 neighbours)

SHELL_EDGES = (3.75, 4.5)  # boundaries (Angstrom) between those shells (shell index 0, 1, 2), used by BondSymmetry.shell to number the neighbour shells

S0 = 0.5                   # pseudospin length of a Kramers doublet

# NOTE: demagnetising tensor of the STATIC dipolar sum. 1/3 (a sphere) keeps the Ewald result consistent with the spherical-cutoff energy used for the ground state
SPHERE_DEMAG = np.eye(3) / 3          # demagnetising tensor of the static (k = 0) dipolar sum: sphere, consistent with the spherical-cutoff energy

# Radii (Angstrom) of the dipolar sums used by prepare_model: the cluster of cells around the unit cell (R_ENV) and the cutoff of every
# pair sum (R_INT_CUT); prepare_model asserts R_ENV >= R_INT_CUT + the largest atom distance from the cell origin
R_ENV = 130.0
R_INT_CUT = 100.0
