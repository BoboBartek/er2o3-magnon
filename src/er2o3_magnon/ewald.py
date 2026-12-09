"""The k-dependent dipolar tensor D_AB(k) by Ewald summation."""

import numpy as np
from scipy.special import erfc


__all__ = ['DipolarEwald']


class DipolarEwald:
    """
    D_AB(k) = sum'_R D(r_B + R - r_A) e^{i k.(r_B + R - r_A)},  D(x) = 1/x^3 - 3 x x^T / x^5  (Å^-3),
    by Ewald summation. Everything that does not depend on k (real-space vectors and screened tensors,
    reciprocal-lattice vectors and structure phases) is computed once; each call only applies phases.
    At exactly k = 0 the G = 0 term is direction dependent; pass k_hat to choose it (or use a tiny k).
    """
    def __init__(self, reps, L, eta=None, tol=1e-12):
        # reps: (Z, 3) class representative positions r_A inside the cell; L: cell edge; Z: number of classes
        self.reps, self.L, self.Z = np.asarray(reps, float), L, len(reps)
        # Cell volume
        self.V = L**3
        self.eta = eta = 0.25 if eta is None else eta   # Å^-1; result is independent of eta, this balances cost
        # with s^2 = -ln(tol): real-space terms decay as erfc(eta x) ~ e^{-(eta x)^2}, reciprocal as e^{-q^2/4eta^2}
        s = np.sqrt(-np.log(tol))                     # erfc(s) ~ exp(-s^2)
        # Real- and reciprocal-space cutoffs that balance the two sums for the requested tolerance
        R_cut, self.G_cut = s / eta, 2 * eta * s      # real- and reciprocal-space cutoffs

        # Real Space: All Vectors x = r_B + R - r_A With |x| < R_cut, Grouped Contiguously By Pair (A, B)
        # Number of cell shells needed in each direction
        n = int(np.ceil(R_cut / L)) + 1  # enough cell shells to contain every |x| < R_cut
        r = np.arange(-n, n + 1)
        # All lattice translations R in the cube of shells
        R = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T * L
        # Precompute, once, every real-space separation x = r_B + R - r_A and its screened tensor T(x), stacked pair by pair
        xs, tens, starts = [], [], []
        count = 0
        # Loop over all ordered class pairs (A, B)
        for A in range(self.Z):
            for B in range(self.Z):
                # Separation between class A in the home cell and class B in the cell shifted by R
                x = self.reps[B] + R - self.reps[A]
                d = np.linalg.norm(x, axis=1)
                # Drop the A = B, R = 0 term (a spin does not interact with itself) and everything beyond the cutoff
                m = (d > 1e-9) & (d < R_cut)
                x, d = x[m], d[m]
                # screened tensor T(x) = B(x) 1 - C(x) x x^T
                Bf = (erfc(eta * d) + 2 * eta * d / np.sqrt(np.pi) * np.exp(-eta**2 * d**2)) / d**3
                Cf = (3 * erfc(eta * d) + 2 * eta * d / np.sqrt(np.pi) * (3 + 2 * eta**2 * d**2)
                      * np.exp(-eta**2 * d**2)) / d**5
                starts.append(count); count += len(d)  # pair (A, B) occupies rows starts[AZ+B] .. of the stacked arrays (segmented sum in __call__)
                xs.append(x)
                tens.append(Bf[:, None, None] * np.eye(3) - Cf[:, None, None] * np.einsum('ni,nj->nij', x, x))
        # All separations stacked; self.starts[(A*Z + B)] marks where the block of pair (A, B) begins
        self.x = np.vstack(xs)                         # (N_vec, 3)
        self.T = np.vstack(tens).reshape(-1, 9)        # (N_vec, 9)
        self.starts = np.array(starts)

        # Reciprocal Space: G Vectors (Enlarged So That |k + G| < G_cut Is Covered For k In The Zone)
        # Range of integer indices needed so that |k + G| < G_cut for every k in the Brillouin zone
        m = int(np.ceil((self.G_cut + np.sqrt(3) * np.pi / L) / (2 * np.pi / L)))
        g = np.arange(-m, m + 1)
        G = np.array(np.meshgrid(g, g, g, indexing='ij')).reshape(3, -1).T * (2 * np.pi / L)
        # Keep a sphere (not a cube) of G vectors
        self.G = G[np.linalg.norm(G, axis=1) < self.G_cut + np.sqrt(3) * np.pi / L]   # sphere, not cube
        self.u = np.exp(1j * self.G @ self.reps.T)     # (N_G, Z), e^{i G.r_A}
        self.self_term = 4 * eta**3 / (3 * np.sqrt(np.pi)) * np.eye(3)  # removes the x = 0 self-interaction contained in the smooth part: lim -grad grad erf(eta x)/x

    # Returns D_AB(k) as a (Z, Z, 3, 3) complex array.
    # NOTE: k is the physical wave vector in 1/Angstrom; at exactly k = 0 the answer depends on the direction of approach, controlled by k_hat (see below)
    def __call__(self, k, k_hat=None):
        k = np.asarray(k, float)
        # Real-Space Part: Phases Times Precomputed Tensors, Summed Per Pair Segment
        w = np.exp(1j * self.x @ k)[:, None] * self.T  # only the phases depend on k; T_n were precomputed
        # Segmented sum: one 9-component tensor per (A, B) pair
        D = np.add.reduceat(w, self.starts, axis=0).reshape(self.Z, self.Z, 3, 3)  # sum each contiguous pair block -> D_real_AB(k)
        # Reciprocal-Space Part
        # Reciprocal-lattice sum: q = k + G for every stored G
        q = k + self.G
        q2 = np.einsum('gi,gi->g', q, q)
        keep = (q2 > 1e-24) & (q2 < self.G_cut**2)  # q = k + G = 0 is excluded: its limit is direction dependent
        # Restrict to the vectors that survive the cutoff and are not exactly zero
        qk, q2k, uk = q[keep], q2[keep], self.u[keep]
        wq = 4 * np.pi / self.V * np.exp(-q2k / (4 * self.eta**2)) / q2k  # 4 pi/V e^{-q^2/4 eta^2} / q^2: Fourier weight of the smooth (erf) part
        X = wq[:, None] * np.einsum('gi,gj->gij', qk, qk).reshape(-1, 9)   # (N_G, 9)
        # One (Z x Z) matrix product per tensor component: sum_G X_G u_GA conj(u_GB).
        # NOTE: D.reshape(Z, Z, 9) is a VIEW of D (D is contiguous), so the += below updates D in place; a copy would silently discard the result
        for c in range(9):                                                 # sum_G X_G u_GA conj(u_GB)
            D.reshape(self.Z, self.Z, 9)[:, :, c] += (uk.T * X[:, c]) @ uk.conj()
        if k_hat is not None and np.any(q2 <= 1e-24):     # exact k = 0: direction-dependent G = 0 term
            kh = np.asarray(k_hat, float) / np.linalg.norm(k_hat)
            D += 4 * np.pi / self.V * np.outer(kh, kh)[None, None]  # 4 pi/V k_hat k_hat^T: the non-analytic G = 0 term, i.e. demagnetising tensor N = k_hat k_hat^T
        # Subtract the self term only on the diagonal (A = B) blocks
        D -= np.eye(self.Z)[:, :, None, None] * self.self_term[None, None]
        # NOTE: result is complex Hermitian in the sense D_BA(k) = D_AB(k)^dagger and D(-k) = conj(D(k)); both are used by the magnon solver
        return D
