"""Symmetry-allowed tensor exchange: specifications, bond lists, the exchange coupling matrix and the exchange parameter vector."""

import numpy as np
from .crystal import get_optimization_metadata
from .parameters import G_L, R_EX
from .symmetry import bond_symmetry
from .dipolar import flatten_coupling


__all__ = ['exchange_tensor_bonds', 'tensor_exchange_coupling', 'isotropic_spec', 'spec_from', 'exchange_tag', 'exchange_bond_table',
           'exchange_symmetry', 'exchange_parameter_keys', 'spec_from_vector', 'vector_from_spec']


def exchange_tensor_bonds(metadata, cell_width, spec, R_ex=R_EX):
    # return bond list with exchange tensors for each bond
    """Bond list in format with the J-space tensors: {'A', 'B', 'delta', 'X' (n, 3, 3) K, 'J' (n,) isotropic part tr(X)/3 (K), 'cls'}."""
    # NOTE: isotropic part J is stored so code designed for isotropic interactions can easily access it, is not needed once this code is removed
    bs = bond_symmetry(metadata, cell_width, R_ex); X = bs.bond_tensors(spec) # cache BondSymmetry object and get bond exchange tensors ('spec' specifies the exchange parameters for each class)
    return {'A': bs.A, 'B': bs.B, 'delta': bs.D, 'X': X, 'J': np.trace(X, axis1=1, axis2=2) / 3, 'cls': bs.cls}

def tensor_exchange_coupling(metadata, bonds, g_L=None):
    # 'bonds' is the bond list returned by exchange_tensor_bonds, containing 'A', 'B', 'X', etc.
    """K_ex (3N x 3N) with E_ex = S0^2 s^T K_ex s = (S0^2 / 2) sum_b s_A^T (g_A^T X_b g_B / g_L^2) s_B, from a bond list with 'X'."""
    g_L = G_L if g_L is None else g_L; g = metadata['class_g']; Z = metadata['num_classes']
    T = np.einsum('nki,nkl,nlj->nij', g[bonds['A']], bonds['X'], g[bonds['B']]) / g_L**2 # computes T_n = g_A^T X_n g_B / g_L^2 for each bond n
    K = np.zeros((Z, Z, 3, 3)); np.add.at(K, (bonds['A'], bonds['B']), 0.5 * T) # adds each bond n's T_n (weighted by 0.5) to appropriate class pair [bonds['A'][n], bonds['B'][n]]
    return flatten_coupling(K)

def isotropic_spec(crystal_params, J_ueV=(0.9, 0.9, 0.9)):
    # write original Heisenberg exchange model as a class-indexed spec
    """Spec of the isotropic (Heisenberg) model: every bond class gets iso = J of its pair type, J_ueV = (J_C2-C2, J_C2-C3i, J_C3i-C3i) in micro-eV, the same on
    all shells (J_0 = 0.9 micro-eV is the original model). The class numbers depend on crystal_params['R_ex']."""
    meta = get_optimization_metadata(crystal_params['equiv_classes'], crystal_params['g_vecs'])
    bs = bond_symmetry(meta, crystal_params['cell_width'], crystal_params.get('R_ex', R_EX))
    J = {'C2-C2': J_ueV[0], 'C2-C3i': J_ueV[1], 'C3i-C3i': J_ueV[2]}
    return {'classes': {c: dict(iso=J[bs.pair(c)]) for c in range(bs.ncls)}}

def spec_from(theta, dm=None):
    # build class-indexed spec from flat numbers, which is produced by the optimizer
    """Spec from per-class parameters: theta = {(class, 'iso' | 'pd'): value}, dm = {class: D vector} (micro-eV)."""
    cl = {}
    for (c, t), v in theta.items(): cl.setdefault(int(c), {})[t] = float(v)
    for c, v in (dm or {}).items(): cl.setdefault(int(c), {})['dm_vec'] = list(map(float, v))
    return {'classes': cl}

def exchange_tag(crystal_params):
    """Identifies the exchange of a crystal_params dict: the specification and the exchange cutoff (stored in model_params by prepare_model
    and checked by model_from_params, so the energy and the magnon model cannot silently use different exchange)."""
    spec = crystal_params.get('exchange')
    return repr(spec) + f"|R_ex={crystal_params.get('R_ex', R_EX)}"

def exchange_bond_table(crystal_params):
    # print the classes of the exchange bonds for the given crystal parameters
    """Print the symmetry classes of the exchange bonds for crystal_params['R_ex'] (the class numbers used in spec['classes'])."""
    meta = get_optimization_metadata(crystal_params['equiv_classes'], crystal_params['g_vecs'])
    bs = bond_symmetry(meta, crystal_params['cell_width'], crystal_params.get('R_ex', R_EX)); bs.table(); return bs

def exchange_symmetry(crystal_params):
    """The BondSymmetry of crystal_params (cached): classes, allowed tensors and their bases."""
    meta = get_optimization_metadata(crystal_params['equiv_classes'], crystal_params['g_vecs'])
    return bond_symmetry(meta, crystal_params['cell_width'], crystal_params.get('R_ex', R_EX))

def exchange_parameter_keys(bs):
    """Keys (class, k) of the full set of symmetry-allowed exchange parameters, n_s + n_a per class (59 for this structure), in the order of the vectors below."""
    return [(c, k) for c in range(bs.ncls) for k in range(len(bs.basis(c)))]

def spec_from_vector(x, bs):
    """Specification from the parameter vector x (micro-eV): class c gets the coefficients of x belonging to it along bs.basis(c)."""
    coef = {}
    for v, (c, k) in zip(x, exchange_parameter_keys(bs)): coef.setdefault(c, []).append(float(v))
    return {'classes': {c: {'basis': v} for c, v in coef.items()}}

def vector_from_spec(spec, bs):
    """Parameter vector (micro-eV) of any specification (iso, pd, dm, dm_vec or basis): the coefficients of its projected class tensors along bs.basis(c)."""
    return np.array([bs.basis(c)[k].ravel() @ bs.class_tensor(c, spec['classes'].get(c, {}), warn=False).ravel() for c, k in exchange_parameter_keys(bs)])
