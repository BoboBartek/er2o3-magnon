"""Exciton-magnon coupling: excited-ion model, static shift, forces on the spins and coupling amplitudes."""

from dataclasses import dataclass
import numpy as np
from .constants import k_B, mu_B
from .crystal import num_c3i, site_g_tensors
from .parameters import S0, SPHERE_DEMAG
from .lswt import model_from_params


__all__ = ['ExcitonModel', 'bare_coupling', 'build_exciton_model', 'excited_ion_static', 'neighbour_forces', 'coupling_amplitudes']


# ---- Excited-ion model: bare couplings, static shift and transverse forces -----------------------------------------------------
# Notation: K_ij = g_i^T W_ij g_j with the g-independent "bare" coupling
#     W_ij = X_ij / g_L^2 + dd * D_ij        (exchange tensor in J space, = J_ij * 1 for the scalar model, + dipolar; g-tensors applied outside),
# so exciting ion R (g_R: Z1 -> Y1) changes dK_Rj = dg_R^T W_Rj g_j, dg_R = g_Y1 - g_Z1, and
#     dE0  = S0^2 s_R^T sum_j dK_Rj s_j - S0 dzeta_R . s_R          (static shift of the exciton energy)
#     f_j  = S0 P_j^T dK_jR s_R   (j != R),   f_R = P_R^T ( S0 sum_j dK_Rj s_j - dzeta_R )        (transverse forces on the spins)
# with dzeta_R = (mu_B/k_B) dg_R^T B. All energies in K.

# Container for one ground state plus the extra data needed for an excited ion: Y1 g tensors, field, which classes can be excited (C3i), and the static coupling W0
@dataclass
class ExcitonModel:
    magnon: object                # MagnonModel of the Z1 ground state
    spins: np.ndarray             # (Z, 3) ground-state unit spins
    g_gnd: np.ndarray             # (Z, 3, 3) Z1 g-tensors
    g_exc: np.ndarray             # (Z, 3, 3) Y1 g-tensors (the g-tensor of a class when its ion is excited)
    B_T: np.ndarray               # (3,) applied field, tesla
    excited_classes: np.ndarray   # classes that carry the optical transition (C3i)
    W0: np.ndarray                # (Z, Z, 3, 3) static (k = 0) bare coupling, including the shape term

# W_AB(k): the g-independent coupling (exchange/g_L^2 + dipolar). The couplings of the magnons and of the excited ion are both built from it, so they cannot get out of sync
def bare_coupling(M, k, demag_N=SPHERE_DEMAG):
    """W_AB(k) = sum_R W(r_B + R - r_A) e^{i k.(r_B + R - r_A)}, shape (Z, Z, 3, 3), self term excluded. At exactly k = 0 the
    direction-dependent G = 0 dipolar term is replaced by 4 pi / V * N (N = demag_N)."""
    k = np.asarray(k, float)
    # Ewald dipolar tensor without the G = 0 term at k = 0
    D = M.ewald(k)  # Ewald D(k) without the G = 0 term at k = 0
    if not np.any(k) and demag_N is not None:
        D = D + 4 * np.pi / M.ewald.V * np.asarray(demag_N)[None, None]  # N = 1/3: D_sphere(0), matching the spherical-cutoff energy
    return M.exchange_k(k) / M.gL**2 + M.dd * D

# Ground-state magnons + Y1 tensors for the excited ion. NOTE: the field is read from params['B_field']
def build_exciton_model(spins, params, crystal_params, S0_=None, demag_N=SPHERE_DEMAG, eta=None):
    """ExcitonModel for the ground-state unit spins `spins` (Z, 3) of `params` (field taken from params['B_field'], tesla)."""
    S0_ = S0 if S0_ is None else S0_
    meta = params['metadata']; M = model_from_params(spins, params, crystal_params, S0=S0_, eta=eta)
    g_exc_sites = site_g_tensors('Y1')  # Y1 g-tensors (excited doublet) in the crystal frame, same local axes (assumed)
    # Y1 tensor of each class = Y1 tensor of its site
    g_exc = np.array([g_exc_sites[s - 1] for s in meta['class_site']])
    return ExcitonModel(M, np.asarray(spins, float), np.asarray(meta['class_g'], float), g_exc,
                        np.asarray(params['B_field'], float), np.where(meta['class_site'] <= num_c3i)[0],
                        bare_coupling(M, np.zeros(3), demag_N).real)

# k-independent part for an excited ion of class rho: the static energy shift dE0 and the transverse force on the ion itself
def excited_ion_static(X, rho):
    """Static shift dE0 (K) and transverse force f_R (2,) of the excited ion on class rho."""
    M, s = X.magnon, X.spins
    # Change of the g tensor on excitation (Y1 - Z1)
    dg = X.g_exc[rho] - X.g_gnd[rho]
    
    # 'Molecular field' sum_j W_Rj g_j s_j over all ions j
    mol = np.einsum('bij,bjk,bk->i', X.W0[rho], X.g_gnd, s)                  # sum_j W_Rj g_j s_j over all ions j != R
    # sum_j dK_Rj s_j with dK_Rj = dg^T W_Rj g_j
    dK_s = dg.T @ mol                                                         # sum_j dK_Rj s_j
    dzeta = mu_B / k_B * dg.T @ X.B_T
    dE0 = M.S0**2 * s[rho] @ dK_s - M.S0 * dzeta @ s[rho]  # the sign of dzeta follows the code's negative-g convention (absorbed into zeta)
    return dE0, M.P[rho].T @ (M.S0 * dK_s - dzeta)  # f_R = P_R^T (S0 sum_j dK_Rj s_j - dzeta_R)

# Lattice Fourier transform of the forces on all neighbours: F_A(k) = sum over ions j of class A of f_j exp(i k.(r_j - r_R))
def neighbour_forces(X, rho, Wk):
    """F_A(k) = sum_{j in class A, j != R} f_j e^{i k.(r_j - r_R)}, shape (Z, 2) complex."""
    M = X.magnon
    # dg s_R: the change of the excited ion's own moment direction
    v = (X.g_exc[rho] - X.g_gnd[rho]) @ X.spins[rho]                          # dg_R s_R
    u = np.einsum('aji,j->ai', Wk[rho], v)                                    # W_{R A}(k)^T dg_R s_R = W_{A R}(-k) dg_R s_R: the force on j needs W_{jR}
                                                                              # (equal for every bond, DM included, since X_reverse = X^T: )
    w = np.einsum('aji,aj->ai', X.g_gnd, u)                                   # g_A^T (.)
    # Project on each class's transverse frame: S0 P_A^T (...). NOTE: the force on the excited ion itself is added separately by the caller (it has phase 1)
    return M.S0 * np.einsum('aip,ai->ap', M.P, w)                             # S0 P_A^T (.)

# ---- Exciton-magnon coupling V_n(k) -------------------------------------------------------------------------------------------
# V_n(k) for every excited class and every magnon band at one k.
# NOTE: only |V|^2 is observable; the phase of V depends on the origin and on the eigenvector gauge
def coupling_amplitudes(X, k, classes=None, static=None):
    """hbar omega_n(k) (K, ascending) and V_n^{(R)}(k) (K) for each excited class R:
        V_n(k) = sqrt(S0/2) sum_j f_j . phi_jn(k) e^{i k.r_j},  phi = sqrt(2 hbar omega / S0) xi  (symplectic normalisation).
    Returns (w (Z,), V (n_classes, Z) complex). `static` = {class: (dE0, f_R)} avoids recomputing the k-independent part."""
    
    M = X.magnon; classes = X.excited_classes if classes is None else classes
    out = M.modes(k, vectors=True); w = out['w']  # xi normalised to xi^dagger H xi = 1
    # Quantum normalisation phi = sqrt(2 hbar omega/S0) xi, from the solver's energy-norm eigenvectors
    phi = np.sqrt(2 * w / M.S0)[None, :] * out['xi']                          # (2Z, Z)
    Wk = bare_coupling(M, k)  # W(k) with the same Ewald sum and shape convention as the magnons
    # V[i, n]: excited class i, band n
    V = np.empty((len(classes), M.Z), complex)
    for i, rho in enumerate(classes):
        F = neighbour_forces(X, rho, Wk)  # F_A(k): lattice Fourier sum of the forces on class A
        f_R = excited_ion_static(X, rho)[1] if static is None else static[rho][1]
        F[rho] += f_R                                                         # the excited ion itself (phase 1)
        V[i] = np.sqrt(M.S0 / 2) * (F.reshape(-1) @ phi)         
    return w, V
