"""Classical energy of the macrospin model: Zeeman term, effective fields and net moment."""

import numpy as np
from .constants import k_B, mu_B
from .parameters import S0


__all__ = ['set_field', 'cell_energy', 'energy_components', 'local_field', 'net_moment']


# Energy, effective field and net moment. All routines act on UNIT SPINS s of shape (N_classes, 3); the physical spin is S0 * s.
def set_field(params, B_tesla):
    """Store the applied field B (tesla, a 3-vector) and the Zeeman vector h with E_Z = S0 h.s (h in K per unit spin): E_Z = -mu_B sum_A B^T g_A S_A.
    NOTE: this MUTATES `params` (the energy, the local fields and the magnon model all read B_field and h_zeeman from it), so call it before
    using a new field; the sweeps restore the original field when they finish."""
    params['B_field'] = np.asarray(B_tesla, dtype=float)
    params['h_zeeman'] = (-mu_B / k_B * np.einsum('a,Aab->Ab', params['B_field'], params['metadata']['class_g'])).ravel()
    return params

def cell_energy(params, s):
    """Energy per cubic cell in kelvin, E = S0^2 s^T K s + S0 h.s, for unit spins s (N_classes, 3). K_total = K_dipole + K_exchange."""
    v = np.asarray(s).ravel()
    return S0**2 * v @ params['K_total'] @ v + S0 * params['h_zeeman'] @ v

def energy_components(params, s):
    """The dipolar, exchange and Zeeman contributions to cell_energy (K)."""
    v = np.asarray(s).ravel()
    return {'dipole': S0**2 * v @ params['K_dipole'] @ v, 'exchange': S0**2 * v @ params['K_exchange'] @ v, 'zeeman': S0 * params['h_zeeman'] @ v}

def local_field(params, s):
    """h = -dE/ds (K per unit spin), shape (N_classes, 3). Its component along the spin, h_A = s_A . h_A, is the local field in the magnon matrix; at a
    stationary state every h_A is parallel to s_A. The corresponding field in tesla is (k_B / mu_B) h."""
    v = np.asarray(s).ravel()
    return -(S0 * (params['K_total'] + params['K_total'].T) @ v + params['h_zeeman']).reshape(-1, 3)

def net_moment(params, s):
    """Net magnetic moment per cell, sum_A g_A S_A (mu_B), up to the sign convention of g."""
    return S0 * np.einsum('aij,aj->i', params['metadata']['class_g'], np.asarray(s))
