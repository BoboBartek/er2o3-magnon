"""Stability tests and quasi-static field following of a magnetic state."""

import numpy as np
from .constants import GHZ_PER_K
from .crystal import num_c3i
from .parameters import S0
from .energy import cell_energy, local_field, set_field
from .groundstate import body_centred_partners, relax_spins
from .lswt import J2, local_frames, model_from_params
from .kspace import GAMMA_OFFSET, k_grid


__all__ = ['FrozenLSWT', 'descend_spins', 'FieldFollower']


# ---- Moon's structure from the space group, and a cached-coupling LSWT for repeated stability tests ------------------------------------------

class FrozenLSWT:
    """MagnonModel.H(k) with the frame-independent couplings K3(k) (exchange + dipolar) computed once on fixed k-sets. K3 depends neither on the
    spins nor on the field, so a field sweep only re-applies the local frames and h_A (about 100 times faster than rebuilding the model).
    k_stab: three small-k directions and their negatives, [111] (the non-analytic k -> 0 limits) and the 3^3 Gamma-centred grid; k_dos: dos_k_grid."""
    def __init__(self, params, crystal_params, points_per_axis=6, eta=None):
        Z = params['metadata']['num_classes']; L = crystal_params['cell_width']
        self.M = model_from_params(np.tile([0.0, 0.0, 1.0], (Z, 1)), params, crystal_params, S0=S0, eta=eta)  # dummy spins: only the spin-independent K3(k) of this model is used
        self.Z, self.L, self.Jm = Z, L, np.kron(np.eye(Z), J2)
        zu = 2 * np.pi / L
        # k ~ 0 along +-x, +-y, +-z, [111] (the non-analytic limits) plus a coarse 3^3 grid
        self.k_stab = np.vstack([GAMMA_OFFSET * zu * np.vstack([np.eye(3), -np.eye(3), np.ones((1, 3)) / np.sqrt(3)]), k_grid(L, 3, 'gamma')])
        self.k_dos = k_grid(L, points_per_axis)
        self.K_stab = np.array([self.M.K3(k) for k in self.k_stab]); self.K_dos = np.array([self.M.K3(k) for k in self.k_dos])

    # Batched H(k) for all cached k at once: project the stored K3 on the frames of s and add the diagonal field term
    def H_stack(self, s, h_A, Ks):
        P = local_frames(s)
        H = np.einsum('aip,kabij,bjq->kapbq', P, Ks, P, optimize=True).reshape(len(Ks), 2 * self.Z, 2 * self.Z)
        H = H + np.diag(np.repeat(h_A / S0, 2))[None]  # same diagonal (h_A/S0) 1_2 as MagnonModel.H
        return 0.5 * (H + H.conj().transpose(0, 2, 1))

    # Band energies (K) on the cached grid; with vectors=True also the class weight of every mode
    def omega(self, s, h_A, Ks=None, vectors=False):
        """Positive magnon energies (K), (n_k, Z); with vectors=True also the weight of every class in every mode (n_k, Z classes, Z modes).
        Raises LinAlgError if some H(k) is not positive definite."""
        H = self.H_stack(s, h_A, self.K_dos if Ks is None else Ks); L_ = np.linalg.cholesky(H)
        Kh = L_.conj().transpose(0, 2, 1) @ ((1j * self.Jm) @ L_); Kh = 0.5 * (Kh + Kh.conj().transpose(0, 2, 1))
        if not vectors: return S0 * np.linalg.eigvalsh(Kh)[:, self.Z:]
        lam, y = np.linalg.eigh(Kh); xi = np.linalg.solve(L_.conj().transpose(0, 2, 1), y[:, :, self.Z:])  # xi = L^-dagger y for the Z positive branches
        return S0 * lam[:, self.Z:], np.abs(xi[:, 0::2])**2 + np.abs(xi[:, 1::2])**2  # class weight of each mode: |u|^2 + |v|^2 on each class (rows), per mode (columns)

    # A state is a local minimum if every spin lies along its field (h_A > 0) and H(k) > 0 on the test set.
    # NOTE: the test set is finite, so a soft mode between test points could be missed (the follower double-checks on the finer DoS grid)
    def stable(self, params, s):
        """True if s is a local minimum of the magnon problem: h_A > 0 on every class and H(k) positive definite on k_stab."""
        h = np.sum(s * local_field(params, s), 1)
        # h_A > 0 (spins along their fields) and H(k) > 0 on the test set
        return bool(np.all(h > 0) and np.linalg.eigvalsh(self.H_stack(s, h, self.K_stab))[:, 0].min() > 0)

# ---- Quasi-static field sweep: follow a state, relax at every step, jump only when it loses stability ---------------------------------------

def descend_spins(params, s, max_iter=20000, tol=1e-6, max_rot=0.05):
    # Differs from relax_spins: designed for quasi-static field sweeps, following a state downhill to the nearest local minimum, whereas relax_spins may perform a more global search for minima.
    """Gradient flow on the unit spheres (each spin rotates at most max_rot rad per step, step adapted so the energy always decreases) to the bottom of the
    current basin, then relax_spins. Lands in the nearest minimum downhill (a slow sweep at T = 0), not wherever a global search goes."""
    # Working copy, current energy, and the adaptive step size
    n = np.array(s, float); E = cell_energy(params, n); eta = None

    # Gradient flow with a per-step cap on the rotation (max_rot radians per spin)
    for _ in range(max_iter):
        b = local_field(params, n); t = b - np.sum(b * n, 1, keepdims=True) * n; tm = np.linalg.norm(t, axis=1).max()  # tangential (torque) part of the local field; zero at a stationary point

        # Converged: the largest torque is below tolerance
        if tm < tol: break

        # First step: the largest spin turns exactly max_rot
        eta = max_rot / tm if eta is None else eta
        trial = n + min(eta, max_rot / tm) * t; trial /= np.linalg.norm(trial, axis=1, keepdims=True); Et = cell_energy(params, trial)  # move along -grad E on each sphere (t = -P_tan dE/ds), then renormalise
        if Et < E: n, E, eta = trial, Et, eta * 1.3  # accept and grow the step; otherwise halve it (monotone descent)
        # Energy did not decrease: halve the step and retry (guarantees monotone descent)
        else: eta *= 0.5
        # Step has become negligible: stop
        if eta * tm < 1e-10: break
    # Finish with L-BFGS from the bottom of the basin
    return relax_spins(params, n)

# Normalise each row to unit length
def _normalise(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

# Quasi-static field sweeps of ONE state. At each small field step: relax, test stability, and jump only if the state became unstable
class FieldFollower:
    """Quasi-static field sweeps of one state. The field is stepped in increments <= dB_step (T);
    at every step the spins are relaxed from the previous step's state and tested with linear spin-wave theory (FrozenLSWT.stable). When the followed state
    is no longer stable it has to jump:
      jump='local'  (T = 0 sweep): leave along the softest k ~ 0 mode and flow downhill to the nearest minimum; if the soft mode is at k != 0 (the new state
                    would not fit in the cell: the kick fails), small random perturbations (0.02 rad) are tried instead, the nearest stable result kept.
      jump='global' (crude stand-in for thermally assisted switching): the lowest-energy stable state among random restarts (0.6 rad).
    A change of any spin by more than 15 deg within one stored field step is flagged as a transition."""
    def __init__(self, params, crystal_params, points_per_axis=6, lswt=None):
        # The follower mutates params (set_field) as it ramps the field
        self.params, self.cp = params, crystal_params
        self.lswt = FrozenLSWT(params, crystal_params, points_per_axis) if lswt is None else lswt
        # c3: mask of C3i classes; partner: body-centring partner of every class
        self.meta = params['metadata']; self.c3 = self.meta['class_site'] <= num_c3i
        self.partner = body_centred_partners(params['metadata'], crystal_params['cell_width'])

    # Local field along each spin at the current field
    def h_A(self, s): return np.sum(s * local_field(self.params, s), 1)
    # Local-minimum test (field along spin and H(k) > 0 on the test set)
    def stable(self, s): return self.lswt.stable(self.params, s)

    # Leave an unstable stationary state along its softest k ~ 0 mode and relax both ways; returns None if the soft mode is not at k ~ 0 (the new state would not fit in the cell)
    def kick(self, s, eps=0.2):
        """Leave an unstable stationary state along its softest k ~ 0 mode, relax both ways, keep the lower; None if the soft mode is not at k ~ 0."""
        # NOTE: unstable H(k) for k in k_stab must be k ~ 0 and not at 'finite' wavevector, the kick fails otherwise
        # NOTE: H(k) stable <--> all eigenvalues of H(k) are positive i.e. unstable <--> some w at some k ~ 0 --> 0 (crossing to a saddle point)

        H = self.lswt.H_stack(s, self.h_A(s), self.lswt.K_stab); lam, vec = np.linalg.eigh(H); ik = int(np.argmin(lam[:, 0]))  # compute Hessian across test k-set, find index of softest mode
        if np.linalg.norm(self.lswt.k_stab[ik]) > 1e-2 * 2 * np.pi / self.cp['cell_width']: return None # soft mode is not at k ~ 0: it cannot be represented in the cell
        xi = vec[ik, :, 0].real.reshape(-1, 2); xi /= np.abs(xi).max(); ds = np.einsum('aip,ap->ai', local_frames(s), xi)  # soft-mode transverse pattern -> 3D spin displacement P_A x_A
        return min((descend_spins(self.params, _normalise(s + sg * eps * ds)) for sg in (1, -1)), key=lambda c: cell_energy(self.params, c)) # keep the lower-energy relaxed state from kicked initial state

    # Relax; if unstable, jump. NOTE: the second return value is True if a local-mode kick did not resolve the instability (see the NOTE at the end of this method)
    def step(self, s, rng, jump='local', n_restarts=12):
        """Relax s at the current field; jump if it is no longer stable. Returns (spins, kick_failed flag)."""

        s = relax_spins(self.params, s) # relax the spins at the new field

        # Still a minimum: nothing more to do
        if self.stable(s): return s, False # retained a stable state, and no flag (false)

        # Unstable: leave along the softest mode (local) or restart randomly (global)
        n = self.kick(s) if jump == 'local' else None

        if n is not None and self.stable(n): return n, False # retained a stable state after a local jump, and no flag (false)

        # if relaxation and local jump failed
        sig, fn = (0.02, descend_spins) if jump == 'local' else (0.6, relax_spins) # perturbation size and relaxation function depending on jump type

        # Random perturbations of size sig relaxed to candidate minima
        cands = [fn(self.params, _normalise(s + rng.normal(0, sig, s.shape))) for _ in range(n_restarts)]

        # Keep only candidates that are genuine minima
        ok = [c for c in cands if self.stable(c)]

        if ok: s = min(ok, key=lambda c: cell_energy(self.params, c)) if jump == 'global' else min(ok, key=lambda c: np.abs(c - s).max()) # choose the candidate with lowest energy for global jumps, or closest to previous state for local jumps
        # NOTE: different output interpretations based on the mode, if this last line is reached.
        # jump = 'local': relaxed to unstable state, and a kick did not solve the instability (local perturbation was needed)
        # jump = 'global': relaxed to unstable state, and random restarts were needed to find a stable state
        return s, jump == 'local' 


    # Ramp the field through B_values along direction u. Returns arrays over fields: stability, lowest magnon, jumps, energy, magnetisation, ...
    def follow(self, u, B_values, s_start, dB_step=0.005, jump='local', n_restarts=12, seed=0, at_field=None, verbose=False):
        """Sweep the field along direction u through B_values (T, up or down) from s_start (the state at B_values[0]). After the state at each stored field
        is fixed, at_field(i, spins) is called with params at that field (used to attach the weighted sideband). Returns a dict of arrays over B_values:
        'stable', 'wmin_GHz' (lowest magnon on k_dos), 'transition', 'kick_failed', 'E' (K/cell), 'M_par' (mu_B per cell along B), 'centring_deg'
        (largest angle between body-centre partners), 'spins' (nB, N, 3) and 'extra' (the at_field results). Leaves params at the last field."""

        # Direction normalised; the state is carried from one field step to the next
        rng = np.random.default_rng(seed); u = np.asarray(u, float) / np.linalg.norm(u); s = np.array(s_start, float); nB = len(B_values)

        # Output arrays over the stored fields
        out = dict(stable=np.zeros(nB, bool), wmin_GHz=np.full(nB, np.nan), transition=np.zeros(nB, bool), kick_failed=np.zeros(nB, bool),
                   E=np.full(nB, np.nan), M_par=np.full(nB, np.nan), centring_deg=np.full(nB, np.nan), spins=np.zeros((nB,) + s.shape), extra=[None] * nB)
        
        # Field currently applied to params
        Bcur = B_values[0]
        
        # Walk through the stored fields in order
        for i, Bm in enumerate(B_values):
            n_sub = max(1, int(np.ceil(abs(Bm - Bcur) / dB_step)))  # sub-steps of at most dB_step between stored fields (quasi-static ramp)
            # Sub-steps between stored fields (the first point equals the current field, so it is skipped)
            for Bs in (np.linspace(Bcur, Bm, n_sub + 1)[1:] if Bm != Bcur else [Bm]):
                set_field(self.params, Bs * u); s_prev = s
                s, inc = self.step(s, rng, jump, n_restarts); out['kick_failed'][i] |= inc # if kick failed at ANY point along the sub-steps
                if np.degrees(np.arccos(np.clip(np.sum(s * s_prev, 1), -1, 1))).max() > 15: out['transition'][i] = True  # a spin rotated by > 15 deg in one sub-step: state jumped
            Bcur = Bm
            out['E'][i] = cell_energy(self.params, s); out['spins'][i] = s
            out['M_par'][i] = S0 * np.einsum('aij,aj->i', self.meta['class_g'], s) @ u  # net moment along the field (mu_B per cell)
            out['centring_deg'][i] = np.degrees(np.arccos(np.clip(np.sum(s * s[self.partner], 1), -1, 1))).max() # maximum angle between spins and their partners
            
            # Final stability check at the stored field
            out['stable'][i] = self.stable(s)
            if out['stable'][i]:
                try: out['wmin_GHz'][i] = self.lswt.omega(s, self.h_A(s)).min() * GHZ_PER_K # lowest magnon frequency in GHz
                except np.linalg.LinAlgError: out['stable'][i] = False          # soft mode between the k_stab points, seen on the finer k_dos grid
                
            # Callback hook: attach extra data (e.g. the sideband) to this field
            if out['stable'][i] and at_field is not None: out['extra'][i] = at_field(i, s)
            if verbose:
                print(f"   B = {Bm:5.3f} T  stable {out['stable'][i]!s:5}  lowest {out['wmin_GHz'][i]:6.1f} GHz  M = {out['M_par'][i]:6.2f} muB/cell  E = {out['E'][i]:8.4f} K  "
                      f"centring {out['centring_deg'][i]:5.1f} deg" + ('  <- state jumped' if out['transition'][i] else ''))
        return out
