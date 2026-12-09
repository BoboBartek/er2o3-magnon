"""The experimentally observed magnetic structure (Moon et al. 1968), constructed from the space group."""

import numpy as np
from .crystal import C2_axes, C3i_axes, num_c3i
from .parameters import S0
from .symmetry import space_group_ops
from .energy import cell_energy, local_field
from .groundstate import body_centred_partners
from .fieldfollow import FrozenLSWT


__all__ = ['local_symmetry_axes', 'moon_spins', 'ground_state_symmetry_report', 'moon_state']


# Local symmetry data of the classes: used to impose and to test the experimentally observed magnetic structure.
def local_symmetry_axes(meta):
    """(N_classes, 3) unit vector of each class's local symmetry axis: the <111> axis of a C3i ion, the twofold axis of a C2 ion."""
    site = meta['class_site']; axes = np.zeros((len(site), 3))
    for c, s in enumerate(site):
        axes[c] = (np.array(C3i_axes[s - 1], float) / np.sqrt(3) if s <= num_c3i
                   else np.eye(3)['xyz'.index(C2_axes[s - num_c3i - 1])])
    return axes

def moon_spins(meta, cell_width, c2_sign=1, ops=None):
    """The experimentally observed structure (Moon et al. 1968): every pseudospin along its local axis (C3i <111>, C2 twofold axis) and the
    configuration invariant under all operations of Ia-3, with pseudospins transforming as axial vectors, s -> det(R) R s. It is built from one
    C3i and one C2 seed and propagated with the space-group operations; c2_sign = +-1 is the relative sign of the two sublattices (the only
    freedom left). Returns (N_classes, 3) unit vectors."""
    ops = space_group_ops(meta, cell_width) if ops is None else ops
    axes = local_symmetry_axes(meta); site = meta['class_site']

    # NOTE: selecting c2_sign = +/-1 determines relative 'orientation' of C2 sublattice with respect to C3i sublattice; moon_state will select the lower-energy config
    # NOTE: are in principle four configs (+, +), (+, -), (-, +), (-, -), but (1) only relative sign matters at B = 0 (time-reversal symm.), (2) reversed config at B = original config at -B (why field sweep covers wedge + negatives)
    seeds = ((int(np.where(site <= num_c3i)[0][0]), 1), (int(np.where(site > num_c3i)[0][0]), c2_sign)) # seeds: first C3i class w/ +1, first C2 class w/ c2_sign
    S = {}
    for seed, sgn in seeds: 
        # NOTE: one seed per type suffices; 8 C3i classes form one orbit under Ia-3, and so do 24 C2 classes
        for R, t, perm in ops: # perm is the permutation of classes induced by the symmetry operation
            v = np.linalg.det(R) * R @ (sgn * axes[seed]) # map to remaining C3i/C2 spins via the symmetry operation to maintain invariance
            if perm[seed] in S and not np.allclose(S[perm[seed]], v): raise ValueError('the seed spins do not give an invariant structure')
            S[perm[seed]] = v
    return np.array([S[c] for c in range(meta['num_classes'])]) 

def ground_state_symmetry_report(spins, params, verbose=True):
    """Compare a state with the observed structure: (i) body-centre partners parallel, (ii) every pseudospin / moment along its local axis.
    Returns per-class angles to the local axis (degrees), moment sizes, and the cosine between the moments of body-centre partners."""
    meta = params['metadata']; axes = local_symmetry_axes(meta); s = np.asarray(spins)
    mu = np.einsum('aij,aj->ai', meta['class_g'], S0 * s)                 # magnetic moment (mu_B), up to the sign convention of g
    ang = lambda u, v: np.degrees(np.arccos(np.clip(np.abs(np.sum(u * v, 1)) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), 0, 1)))
    partner = body_centred_partners(meta, params['cell_width'])
    cos_partner = np.sum(mu * mu[partner], 1) / np.linalg.norm(mu, axis=1) / np.linalg.norm(mu[partner], axis=1)
    rep = dict(spin_axis_deg=ang(s, axes), moment_axis_deg=ang(mu, axes), moment_size=np.linalg.norm(mu, axis=1), partner=partner, partner_cos=cos_partner)
    if verbose:
        c3i = meta['class_site'] <= num_c3i
        for name, sel in (('C3i', c3i), ('C2 ', ~c3i)):
            print(f"{name}: |mu| = {rep['moment_size'][sel].min():.2f}..{rep['moment_size'][sel].max():.2f} mu_B | "
                  f"angle(moment, axis) up to {rep['moment_axis_deg'][sel].max():.1f} deg | angle(pseudospin, axis) up to {rep['spin_axis_deg'][sel].max():.1f} deg")
        print(f"body-centre partners: cos(moment, partner moment) = {cos_partner.min():+.3f} .. {cos_partner.max():+.3f}  (+1: parallel, as observed; -1: antiparallel)")
    return rep

# Build both relative-C2-sign versions of Moon's structure, keep the stable ones, return the lower in energy
def moon_state(params, crystal_params, lswt=None, verbose=True):
    """Moon's structure at the field stored in params (normally B = 0): both relative C2 signs are built, the stable ones kept, the lower in energy returned
    as (spins, report). Raises ValueError if neither sign is a stable minimum (Moon's structure is not a local minimum of this Hamiltonian)."""
    L = crystal_params['cell_width']; lswt = FrozenLSWT(params, crystal_params, 2) if lswt is None else lswt 
    cands = []
    for sgn in (1, -1):
        s = moon_spins(params['metadata'], L, sgn); h = local_field(params, s)
        torque = np.degrees(np.arccos(np.clip(np.sum(s * h, 1) / np.linalg.norm(h, axis=1), -1, 1))).max()  # Moon's structure is stationary only if every spin is parallel to its local field
        cands.append(dict(c2_sign=sgn, spins=s, E=cell_energy(params, s), stable=lswt.stable(params, s), max_torque_deg=torque))
    ok = [c for c in cands if c['stable']]
    if verbose:
        for c in cands: print(f"Moon structure, C2 sign {c['c2_sign']:+d}: E = {c['E']:.4f} K/cell, max angle(spin, local field) = {c['max_torque_deg']:.1e} deg, stable = {c['stable']}")
    if not ok: raise ValueError('Moon structure is not a stable minimum of this Hamiltonian (try another exchange)')
    best = min(ok, key=lambda c: c['E']); return best['spins'], best
