"""Ground-state search: local minimiser, body-centring ties and multi-start search."""

import numpy as np
from scipy.optimize import minimize
from .parameters import S0
from .energy import cell_energy


__all__ = ['energy_and_gradient', 'relax_spins', 'body_centred_partners', 'body_centred_tie', 'find_ground_states', 'find_ground_state']


# Constrained local minimiser. Unit spins s have shape (N_classes, 3).
def energy_and_gradient(v_flat, params, tie=None):
    """E (K) and its gradient with respect to UNNORMALISED vectors v_A, with s_A = v_A / |v_A|: no constraint is needed in the optimiser.
    tie: optional (N_classes,) integer array mapping every class to one of the n_free free spins; classes with the same index are forced parallel
    (e.g. body-centre partners), so the optimiser works with n_free vectors only."""
    v = v_flat.reshape(-1, 3); norm = np.linalg.norm(v, axis=1, keepdims=True); u = v / norm      # free unit spins, shape (16, 3) when body-centre constraint is applied, (32, 3) when tie is None
    s = (u if tie is None else u[tie]).ravel() # map free spins to all classes according to tie
    E = cell_energy(params, s)
    g = (S0**2 * (params['K_total'] + params['K_total'].T) @ s + S0 * params['h_zeeman']).reshape(-1, 3)      # dE/ds per class, shape (N_classes, 3)
    if tie is not None: # via chain rule, the gradient with respect to the free spins is the sum of the gradients of all tied classes
        g_free = np.zeros_like(u); np.add.at(g_free, tie, g); g = g_free          
    # d(v/|v|)/dv = (1 - u u^T)/|v|: Jacobian of the normalization mapping
    return E, ((g - np.sum(g * u, axis=1, keepdims=True) * u) / norm).ravel() # gradient has shape (N_free * 3)

def _lbfgs(params, v0, tie=None):
    return minimize(energy_and_gradient, v0.ravel(), args=(params, tie), jac=True, method='L-BFGS-B',
                    options={'maxiter': 20000, 'gtol': 1e-12, 'ftol': 1e-16})

def relax_spins(params, s):
    """Local minimisation from the unit spins s (analytic gradient, L-BFGS); returns the relaxed (N_classes, 3) unit spins."""
    v = _lbfgs(params, np.asarray(s, float)).x.reshape(-1, 3)
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def body_centred_partners(meta, cell_width, tol=1e-4):
    """partner[c] = class reached from class c by the body-centring translation (L/2, L/2, L/2); Ia-3 is body centred, so every class has one."""
    frac = (meta['class_pos'] / cell_width) % 1.0
    partner = -np.ones(len(frac), int)
    for i, f in enumerate(frac):
        d = (frac - (f + 0.5) % 1.0 + 0.5) % 1.0 - 0.5            # minimum-image difference to f + (1/2, 1/2, 1/2)
        hit = np.where(np.all(np.abs(d) < tol, axis=1))[0]
        if len(hit): partner[i] = hit[0]
    if np.any(partner < 0): raise ValueError('some class has no body-centre partner: check cell_width and the class positions')
    return partner

def body_centred_tie(meta, cell_width):
    """tie[c] = index of the free spin that class c follows when body-centre partners are forced parallel (16 free spins for 32 classes)."""
    partner = body_centred_partners(meta, cell_width)
    free = [i for i in range(len(partner)) if i <= partner[i]]       # one representative per partner pair
    tie = np.zeros(len(partner), int)
    for k, i in enumerate(free): tie[i] = tie[partner[i]] = k # assignment of each class to its free-spin representative (k: 0..N_free-1, N_free = N_cls/2)
    return tie

def find_ground_states(params, constraint='free', n_starts=60, seed=0, energy_window=1e-6):
    """Multi-start local minimisation from random initial directions. constraint='free': all 32 spins independent. constraint='body_centred':
    body-centre partners are forced parallel (the I-centring of Ia-3 is kept, as observed), leaving 16 free spins.
    Returns a list of (energy, (N_classes, 3) unit spins) for the starts within energy_window (K) of the lowest, lowest first.

    NOTE: this is a LOCAL search from many random starts, so n_starts must be large enough for the lowest minimum to be found; the energy
    landscape has many equal-energy minima (related by symmetry and time reversal), which all appear in the returned list."""

    if constraint not in ('free', 'body_centred'): raise ValueError("constraint must be 'free' or 'body_centred'")
    tie = None if constraint == 'free' else body_centred_tie(params['metadata'], params['cell_width'])
    n_free = params['metadata']['num_classes'] if tie is None else int(tie.max()) + 1
    rng = np.random.default_rng(seed); found = []
    for _ in range(n_starts):
        u = _lbfgs(params, rng.normal(size=3 * n_free), tie).x.reshape(-1, 3)      # Gaussian start vectors = uniformly random directions
        u = u / np.linalg.norm(u, axis=1, keepdims=True); s = u if tie is None else u[tie]
        found.append((cell_energy(params, s), s))
    found.sort(key=lambda t: t[0]) # sort by energy, lowest first
    return [f for f in found if f[0] - found[0][0] <= energy_window] # only keep states within the energy window of the lowest found

def find_ground_state(params, constraint='free', n_starts=60, seed=0):
    """Lowest state found by find_ground_states: returns (energy in K, (N_classes, 3) unit spins)."""
    return find_ground_states(params, constraint, n_starts, seed)[0]
