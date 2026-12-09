"""Assembling the model: prepare_model builds the model parameters from the crystal parameters; default_crystal_params is the zero-field
isotropic-exchange Er2O3 model."""

import numpy as np
from .crystal import A_CELL, equivalence_classes, g_vec_Z1, get_optimization_metadata
from .parameters import R_ENV, R_EX, R_INT_CUT
from .exchange import exchange_tag, exchange_tensor_bonds, isotropic_spec, tensor_exchange_coupling
from .dipolar import build_cluster, dipole_coupling, precompute_interaction_tensors
from .energy import set_field


__all__ = ['prepare_model', 'with_tensor_exchange', 'default_crystal_params']


def prepare_model(crystal_params):
    """
    Builds everything the energy, field and magnon routines need and returns it as `model_params` (a dict).
    crystal_params keys: 'equiv_classes', 'g_vecs', 'cell_width', 'R_env' (cluster radius), 'R_int_cut' (dipolar cutoff, must satisfy
    R_env >= R_int_cut + the largest atom distance from the cell origin), 'B_field' (applied field, tesla, 3-vector);
    'R_ex' (exchange cutoff, Angstrom; default R_EX);
    'exchange': a specification of symmetry-allowed tensor exchange.
    NOTE: building the dipolar sums over the large sphere takes several seconds, so build once and change the field with set_field.
    """
    cp = crystal_params
    meta = get_optimization_metadata(cp['equiv_classes'], cp['g_vecs'])
    r_max_cell = np.linalg.norm(meta['all_pos'], axis=1).max()                 # every atom of the cell must see a complete sphere of radius R_int_cut
    assert cp['R_env'] >= cp['R_int_cut'] + r_max_cell, f'R_env must be >= R_int_cut + {r_max_cell:.2f} A'
    env_pos, env_cls = build_cluster(meta, cp['cell_width'], cp['R_env'])      # atoms around the cell: partners of the dipolar sums
    grid = precompute_interaction_tensors(meta, env_pos, env_cls, cp['R_int_cut'])
 
    K_ex = tensor_exchange_coupling(meta, exchange_tensor_bonds(meta, cp['cell_width'], cp['exchange'], cp.get('R_ex', R_EX)))
  
    model_params = {'metadata': meta, 'cell_width': cp['cell_width'], 'interaction_grid': grid,
                    'K_dipole': dipole_coupling(meta, grid), 'K_exchange': K_ex, 'exchange_tag': exchange_tag(cp)}
    model_params['K_total'] = model_params['K_dipole'] + model_params['K_exchange']    # one 3N x 3N quadratic form
    return set_field(model_params, cp['B_field'])

# for a symmetry-allowed tensor exchange spec. NOTE: copies are returned; the originals are untouched
def with_tensor_exchange(crystal_params, model_params, spec, R_ex=None):
    """Copies of crystal_params / model_params with the symmetry-allowed tensor exchange `spec` and everything else kept (dipolar sums,
    field): only K_exchange and K_total are recomputed (milliseconds once the bond symmetry is cached). The copies carry spec in crystal_params['exchange'],
    so model_from_params / build_exciton_model use the same tensors as the energy."""
    # the new specification replaces the exchange of crystal_params
    cp = dict(crystal_params); cp['exchange'] = spec
    if R_ex is not None: cp['R_ex'] = R_ex
    p = dict(model_params); meta = p['metadata']  # shallow copy
    # Exchange energy from the symmetry-projected bond tensors
    p['K_exchange'] = tensor_exchange_coupling(meta, exchange_tensor_bonds(meta, cp['cell_width'], spec, cp.get('R_ex', R_EX)))
    p['K_total'] = p['K_dipole'] + p['K_exchange']; p['exchange_tag'] = exchange_tag(cp)
    return cp, p


# One exchange variant: lowest state, Moon-like state, and the weighted sideband of each with scores

def default_crystal_params():
    """Zero-field Er2O3 model with uniform isotropic exchange (J_0 on every bond class within R_EX); all fields in tesla.
    The dict can be passed to prepare_model (about 5-10 s: it builds the dipolar sums, which are reused for every field) and edited
    (e.g. crystal_params['B_field'], crystal_params['exchange'] = spec) before use."""
    crystal_params = {'equiv_classes': equivalence_classes, 'g_vecs': g_vec_Z1, 'cell_width': A_CELL, 'R_env': R_ENV, 'R_int_cut': R_INT_CUT,
                      'R_ex': R_EX, 'B_field': np.zeros(3)}
    crystal_params['exchange'] = isotropic_spec(crystal_params)      # the isotropic model as a tensor specification (exchange_bond_table(crystal_params) lists the bond classes)
    return crystal_params
