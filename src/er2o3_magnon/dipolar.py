"""Dipolar coupling from real-space lattice sums over a spherical cluster of cells."""

from itertools import count
from itertools import product
import numpy as np
from .constants import DD_PREFACTOR


__all__ = ['neighbours_within', 'dipole_tensors', 'flatten_coupling', 'build_cluster', 'precompute_interaction_tensors', 'dipole_coupling']


def neighbours_within(env_pos, r0, R_max):
    """Separations r, squared distances d2 and selection mask of the env_pos sites within R_max of r0 (excluding r0)."""
    # Separation vectors from the reference atom r0 to every environment atom
    dr = env_pos - r0
    d2 = np.sum(dr**2, axis=1)
    # Keep neighbours inside the sphere, excluding the atom itself (d2 ~ 0)
    mask = (d2 <= R_max**2) & (d2 > 1e-9)
    return dr[mask], d2[mask], mask

def dipole_tensors(r, d2):
    """Dipole tensors I/r^3 - 3 r r^T / r^5 for separations r (n, 3) with squared lengths d2 (n,)."""
    # D(r) = (1 - 3 r_hat r_hat^T)/r^3 written as I/r^3 - 3 r r^T/r^5, one 3x3 tensor per neighbour
    return np.eye(3) / np.power(d2, 1.5)[:, None, None] - 3 * np.einsum('ni,nj->nij', r, r) / np.power(d2, 2.5)[:, None, None]

def flatten_coupling(K):
    """(N, N, 3, 3) class-pair tensor -> (3N, 3N) matrix acting on the flattened spin vector s = (S_1, ..., S_N)."""
    # K[A, B] is a 3x3 block coupling class A to class B
    n = K.shape[0]
    # Reorder (A, B, i, j) -> (A, i, B, j) and merge to a (3N, 3N) matrix so that s^T K s works with s = (S_1, ..., S_N) flattened
    return K.transpose(0, 2, 1, 3).reshape(3*n, 3*n)

# --- Cluster Environment For Dipole-Dipole Interactions ---
def build_cluster(metadata, cell_width, R_cutoff):
    """
    Builds the environment around the unit cell by translating it in cube-shells of unit cells and keeping every
    distinct atom within R_cutoff of the origin; stops at the first shell that adds no atom due to exceeding R_cutoff.
    Select R_cutoff > R_int_cut. Returns positions (N_env, 3) and class indices (N_env,), grouped by class.
    """
    # Positions and class indices of the atoms of the reference cube
    unit_pos, unit_cls = metadata['all_pos'], metadata['atom_class_map'] # positions and classes in the unit cell
    # visited prevents double counting of atoms that belong to several translated cubes (shared faces/edges)
    visited, env_pos, env_cls = set(), [], []
    # Add cubes in concentric shells (layer 0 = the cube itself, 1 = the 26 surrounding cubes, ...)
    for layer in count(): # continues expanding until interrupted by the break statement below
        # Remember how many atoms we had before this shell
        n_found = len(env_pos)
        for cell in product(range(-layer, layer + 1), repeat=3):
            # Only the surface of the current shell; inner cubes were handled in earlier layers
            if max(map(abs, cell)) != layer:
                continue  # consider adding only cells on the surface of the current shell
            # The reference cube shifted by this cell vector
            translated = unit_pos + cell_width * np.array(cell) # starting cell translated to current cell
            # Cutoff sphere around the ORIGIN of the reference cell (not around each atom)
            inside = np.linalg.norm(translated, axis=1) <= R_cutoff # apply cutoff to translated positions
            for pos, c in zip(translated[inside], unit_cls[inside]):
                pos = np.round(pos, 6) + 0.0  # round to avoid floating-point issues when checking for duplicates
                if tuple(pos) not in visited:  # boundary atoms are shared by neighbouring cells
                    visited.add(tuple(pos))
                    env_pos.append(pos)
                    env_cls.append(c)
        # A full shell added nothing: the sphere is complete, stop
        if len(env_pos) == n_found: 
            break
    # Group atoms by class (stable sort keeps relative order inside each class)
    order = np.argsort(env_cls, kind='stable') # sorts class indices in ascending order while preserving relative order of atoms in each class
    return np.array(env_pos)[order], np.array(env_cls)[order]

# --- Class-Pair Dipole-Dipole Tensors ---
def precompute_interaction_tensors(metadata, env_pos, env_cls, R_max):
    """
    G_AB = sum over unit-cell atoms i in A and environment atoms j in B with |r_ij| <= R_max of
    w_i (I/r^3 - 3 r r^T / r^5), shape (N_classes, N_classes, 3, 3), distances in Angstroms.

    Weighting Scheme: w_i = 1/(2 * class_size_i) accounts for (1) double counting of pairs, (2) multiplicity of
    atom i's class, which equals (assuming an ideal periodic lattice) the no. of cells the atom belongs to simultaneously.
    """
    # grid[A, B] will hold the 3x3 dipole sum between class A and class B
    num_cls = metadata['num_classes']
    # NOTE: the origin-centred cluster is only large enough if R_env >= R_max + (largest atom distance from the origin);
    # prepare_model asserts this
    grid = np.zeros((num_cls, num_cls, 3, 3))
    # Loop over every cube atom i: sum the dipole tensors to all environment atoms j within R_max
    for r_i, c_i in zip(metadata['all_pos'], metadata['atom_class_map']):
        r, d2, mask = neighbours_within(env_pos, r_i, R_max)
        # Accumulate into row c_i, column class(j). add.at (not +=) is required because several j share the same class index.
        # The weight 0.5/n_A removes the pair double counting (0.5) and the cube multiplicity (1/n_A)
        np.add.at(grid[c_i], env_cls[mask], 0.5 / metadata['class_size'][c_i] * dipole_tensors(r, d2))
    return grid

# --- Dipole-Dipole Coupling Matrix ---
def dipole_coupling(metadata, grid):
    """K_dd with E_dd = s^T K_dd s (K): E_dd = DD_PREFACTOR * sum_AB mu_A G_AB mu_B with mu_A = g_A S_A."""
    # (N, 3, 3) g tensor per class
    g = metadata['class_g']
    # K_dd = DD * g_A^T G_AB g_B, flattened to (3N, 3N) so that E_dd = S0^2 s^T K_dd s.
    # NOTE: the grid already contains the factor 1/2 for pairs, so each pair is counted once in the energy
    return flatten_coupling(DD_PREFACTOR * np.einsum('aki,abkl,blj->abij', g, grid, g)) # K = g.T * G * g
