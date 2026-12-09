"""Linear spin-wave theory: local frames, the stiffness matrix H(k) and the magnon eigenproblem."""

import numpy as np
from .constants import DD_PREFACTOR
from .parameters import G_L, R_EX, S0
from .exchange import exchange_tag, exchange_tensor_bonds
from .ewald import DipolarEwald
from .energy import local_field


__all__ = ['J2', 'solve_modes', 'local_frames', 'MagnonModel', 'model_from_params']


# --- Linear Spin Waves: Fast H(k) Assembly And Damped / Undamped Mode Solver ---
#   H_AB(k) = P_A^T [ J~_AB(k) 1 + dd_coeff g_A^T D_AB(k) g_B ] P_B + delta_AB (h_A / S0) 1_2
#   undamped : hbar w xi = i S0 J H xi
#   damped   : hbar w xi = i S0/(1+alpha^2) (J - alpha 1) H xi,  w = w' - i Gamma

# 2x2 symplectic block: the Poisson bracket {u, v} = S0 in each local frame
J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])

# NOTE: 'alpha' here is the dimensionless Gilbert damping (default 0 = undamped); do not confuse it with the C2 tilt angle `alpha` defined in the g-tensor cell
def solve_modes(H, S0, alpha=0.0, vectors=False):
    """
    Magnon energies (K) for one H(k). Uses the Cholesky similarity transform H = L L^dagger:
      L^dagger M L^-dagger = S0/(1+alpha^2) [ L^dagger (iJ) L  -  i alpha L^dagger L ]
    The first term is Hermitian and the second is -i times a positive-definite matrix, so for alpha > 0 every
    eigenvalue has Im < 0 (all modes decay); for alpha = 0 the matrix is Hermitian (eigvalsh, fast and exact).
    Returns dict: 'w' (Z,) real parts of the Re > 0 branches (sorted), 'Gamma' (Z,) decay rates (0 if alpha = 0),
    and optionally 'xi' (2Z, Z) right eigenvectors of the original problem.
    Raises LinAlgError if H is not positive definite (reference state is not a local minimum).
    """
    # n = 2Z, the number of transverse coordinates
    n = H.shape[0]
    Jm = np.kron(np.eye(n // 2), J2)  # J = 1_Z (x) J2, the precession matrix on the 2Z transverse coordinates
    L = np.linalg.cholesky(H)  # H = L L^dagger; exists iff H > 0 (reference state is a local minimum, ); else LinAlgError
    Kh = L.conj().T @ (1j * Jm) @ L  # K = L^dagger (iJ) L: Hermitian, similar to iJH, inertia (Z+, Z-) by Sylvester
    # Undamped branch: Hermitian eigenproblem, real eigenvalues guaranteed
    if alpha == 0.0:
        lam, y = np.linalg.eigh((Kh + Kh.conj().T) / 2)  # symmetrising only removes round-off; exact K is Hermitian
        # Restore the factor S0: hbar*omega = S0 * eigenvalue of K
        lam = S0 * lam
    # Damped branch: non-Hermitian matrix, complex eigenvalues lambda = hbar*(omega' - i*Gamma)
    else:
        A = S0 / (1 + alpha**2) * (Kh - 1j * alpha * (L.conj().T @ L))  # A = c (K - i alpha Q), Q = L^dagger L > 0: every eigenvalue has Im < 0
        lam, y = np.linalg.eig(A)  # non-Hermitian for alpha > 0: general eigensolver
    # NOTE: the 2Z eigenvalues come in a positive and a negative half (inertia argument). Sorting by real part and taking the upper half
    # selects the Z physical branches; the lower half are the mirror partners from -k and carry no new information
    pos = np.argsort(lam.real)[n // 2:]                 # the Z branches with Re(hbar w) > 0
    # w: energies in K (ascending); Gamma: decay rates (0 for alpha = 0)
    out = {'w': lam.real[pos], 'Gamma': -lam.imag[pos] if alpha else np.zeros(n // 2)}
    # Eigenvectors only on request (they cost a triangular solve per k)
    if vectors:
        out['xi'] = np.linalg.solve(L.conj().T, y[:, pos])   # back-transform: xi = L^-dagger y
    # NOTE: eigenvectors are normalised to xi^dagger H xi = 1 (energy norm), not to unit Euclidean length
    return out

# For every class: a right-handed orthonormal triad (e1, e2, e3) with e3 along the spin. The transverse axes (e1, e2) are the two coordinates of a spin-wave deviation
def local_frames(S):
    """Right-handed transverse frames P_A = (e1, e2), shape (Z, 3, 2), with e3 = S_A / |S_A|."""
    # P[A] = (e1 e2) as a 3x2 matrix: it projects a 3-vector onto the plane perpendicular to spin A
    P = np.zeros((len(S), 3, 2))
    # NOTE: only the DIRECTION of S matters here (the length S0 is divided out), and the frames depend on the state, so they must be rebuilt whenever the spins change
    for A, s in enumerate(S):
        # Longitudinal axis = spin direction
        e3 = s / np.linalg.norm(s)
        t = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])  # any reference vector not (nearly) parallel to e3; the spectrum does not depend on this choice
        # e1 = t x e3 normalised: perpendicular to the spin and to the reference vector
        e1 = np.cross(t, e3); e1 /= np.linalg.norm(e1)
        P[A] = np.column_stack([e1, np.cross(e3, e1)])  # e2 = e3 x e1, so (e1, e2, e3) is right-handed (required for the sign of the bracket)
    return P

class MagnonModel:
    """
    H(k) for a k = 0 ground state.
    S        : (Z, 3) ground-state class spins (length S0)
    g        : (Z, 3, 3) g-tensors;  h_A : (Z,) local field along each spin, in K (from local_field)
    bonds    : from exchange_tensor_bonds: 'A', 'B', 'delta' and the J-space exchange tensor 'X' (K) of every bond ; the pseudospin coupling is g_A^T X g_B / g_L^2.
    dd_coeff : dipolar prefactor in K Å^3 (= +DD_PREFACTOR for the physical energy)
    """
    # Everything that defines H(k) for ONE ground state: spins (frames), g tensors, local fields h_A, geometry, exchange bonds, dipolar prefactor
    def __init__(self, S, g, h_A, reps, L, bonds, dd_coeff, S0, eta=None, dipolar=None, g_L=None):
        # S0: spin length (1/2); Z: number of classes
        self.S0, self.Z = S0, len(S)
        self.P = local_frames(S)  # (Z, 3, 2) transverse frames of the ground state
        # dd is the dipolar prefactor in K A^3 (positive for the physical sign)
        self.g, self.h_A, self.bonds, self.dd = np.asarray(g), np.asarray(h_A), bonds, dd_coeff
        self.gL = G_L if g_L is None else g_L

        # The Ewald object is built once (a few seconds) and reused for every k; a custom callable D(k) may be injected instead
        self.ewald = DipolarEwald(reps, L, eta) if dipolar is None else dipolar   # any callable D(k) -> (Z, Z, 3, 3)
        self.Jmat = np.kron(np.eye(self.Z), J2)  # precession matrix J = 1_Z (x) J2 (kept for reference; solve_modes builds its own)

    # Fourier transform of the exchange bonds: X_AB(k) = sum over bonds A->B of X_b exp(i k.delta_b)
    def exchange_k(self, k):
        """X_AB(k) = sum_b X_b e^{i k.delta_b} over the bonds A -> B, (Z, Z, 3, 3), J space (K)."""
        # Complex because of the phases; Hermitian in the sense X_BA(k) = X_AB(k)^dagger
        Xk = np.zeros((self.Z, self.Z, 3, 3), complex)
        # X_AB(k) = sum_b X_b e^{i k.delta_b}; add.at accumulates bonds that share (A, B)
        np.add.at(Xk, (self.bonds['A'], self.bonds['B']), self.bonds['X'] * np.exp(1j * self.bonds['delta'] @ np.asarray(k, float))[:, None, None])
        return Xk

    # Frame-independent coupling K_AB(k); depends neither on the spins nor on the field, so it can be cached for field sweeps
    def K3(self, k, k_hat=None):
        """Frame-independent coupling K_AB(k) = g_A^T [X_AB(k) / g_L^2 + dd D_AB(k)] g_B, (Z, Z, 3, 3) (independent of the spins and the field)."""
        W = self.exchange_k(k) / self.gL**2 + self.dd * self.ewald(np.asarray(k, float), k_hat)  # bare coupling W_AB(k) (J space / g_L^2 + dipolar), g-independent
        return np.einsum('aki,abkl,blj->abij', self.g, W, self.g)  # K_AB(k) = g_A^T W_AB(k) g_B

    # Spin-wave stiffness matrix H(k), size 2Z x 2Z; this is what solve_modes diagonalises
    def H(self, k, k_hat=None):
        # Local copy of the class count
        # Local copy of the class count
        Z = self.Z
        H = np.einsum('aip,abij,bjq->apbq', self.P, self.K3(k, k_hat), self.P).reshape(2 * Z, 2 * Z)  # projected blocks P_A^T K_AB(k) P_B
        H[np.diag_indices(2 * Z)] += np.repeat(self.h_A / self.S0, 2)  # + delta_AB (h_A/S0) 1_2: curvature of the constraint |S| = S0
        return (H + H.conj().T) / 2                     # remove rounding asymmetry

    # Convenience wrapper: build H(k) and solve. NOTE: output energies are in KELVIN; multiply by GHZ_PER_K for GHz
    def modes(self, k, alpha=0.0, k_hat=None, vectors=False):
        return solve_modes(self.H(k, k_hat), self.S0, alpha, vectors)

def model_from_params(spins, params, crystal_params, S0=S0, eta=None):
    """
    Builds a MagnonModel from the model objects (energies in K). Pass the global S0 (= 1/2): the energy functions use it,
    and h_A (taken from them) is only consistent with the same spin length.
    spins: ground-state unit spins (Z, 3); params: model_params; crystal_params: needs 'cell_width' and 'exchange' (optional 'R_ex')
    (tensor exchange). The exchange of crystal_params must be the one params was built with (checked via params['exchange_tag']).
    h_A is taken from local_field, in K per unit spin.
    """
    # Bookkeeping from the energy model
    meta = params['metadata']
    reps = meta['class_pos']  # one representative position r_A per class (the Bloch phases use these)
    # Unit spin directions of the ground state
    S_hat = np.asarray(spins, float)
    # Effective field vector on each class (tesla), converted to kelvin by * mu_B/k_B
    h_vec = local_field(params, S_hat)          # B_eff (T) -> h = -dE/dS (K)
    # NOTE: only the component ALONG each spin enters H (the transverse component should vanish at a stationary state).
    # If the state is only approximately stationary the transverse part is silently ignored, so polish annealed states first
    h_A = np.sum(h_vec * S_hat, axis=1)                                    # field component along each spin
    # Physical spins of length S0
    S = S0 * S_hat
    L = crystal_params['cell_width']
    # Guard against building the magnon model with different exchange than the energy that produced the ground state
    tag = params.get('exchange_tag')
    if tag is not None and tag != exchange_tag(crystal_params):
        raise ValueError('model_params and crystal_params describe different exchange (rebuild with prepare_model, with_tensor_exchange)')

    bonds = exchange_tensor_bonds(meta, L, crystal_params['exchange'], crystal_params.get('R_ex', R_EX))  # tensor exchange: bond list carries X_b directly

    dd = DD_PREFACTOR  # +mu_0 mu_B^2/(4 pi k_B) (K A^3): the physical sign
    return MagnonModel(S, meta['class_g'], h_A, reps, L, bonds, dd, S0, eta)
