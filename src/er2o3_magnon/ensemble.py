"""Exchange ensemble: search for symmetry-allowed exchange tensors compatible with the measurements, and the analysis of the viable members.

The method (the partner's construction, as described in the supplementary section):
  1. draw  : uniform coefficients in orthonormal bases of the symmetry-allowed symmetric and antisymmetric exchange tensors (draw_member);
  2. adjust: solve three adjusters so that the zero-field bands of Moon's structure hit the targets (adjust_member, band_measures);
  3. filter: C3i band position, mean-field ordering (mean_field_check) and ground-state test (solve_member);
  4. field  : follow Moon's structure in field and compare the onsets and the reorientation with the targets (field_predictions, score_targets);
  5. store  : every member that passes the zero-field conditions is kept (add_member, save_store); viable_members selects and de-duplicates;
  6. outputs: zero-field sideband and field sweep of every viable member (compute_viable_outputs), plots (plot_viable).

Everything that the original workflow kept in script-level variables is an attribute of ExchangeEnsemble. Targets and tolerances are in targets.py;
the method settings below can be overridden per instance, e.g. ExchangeEnsemble(search=dict(k_field=4, n_directions=48)).
"""

import os
import pickle
import time
from math import ceil

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from .absorption import compute_sideband_point, sideband_spectrum
from .constants import GHZ_PER_K
from .crystal import get_optimization_metadata, num_c3i
from .dipolar import flatten_coupling
from .dos import weighted_dos
from .energy import local_field, set_field
from .exchange import exchange_parameter_keys, spec_from_vector, vector_from_spec
from .exciton import build_exciton_model
from .experiment import MEASURED_SIDEBAND_WINDOW_GHZ, measured_sideband, sideband_metrics
from .fieldfollow import FieldFollower, FrozenLSWT
from .groundstate import find_ground_state
from .lswt import model_from_params
from .kspace import k_grid
from .model import default_crystal_params, prepare_model, with_tensor_exchange
from .moon import moon_spins, moon_state
from .parameters import R_EX, S0
from .powder import powder_dos
from .sweeps import field_directions, load_result, save_result, sweep_field
from .symmetry import bond_symmetry
from .targets import FIELD_TARGETS, ONSET_OFFSET, ZERO_FIELD


__all__ = ['ExchangeEnsemble', 'edge_onset']


PRIOR = dict(sym_near=2.0, sym_far=0.75,              # uniform coefficients in an orthonormal basis of the allowed symmetric tensors (micro-eV, half-widths)
             dm_near=2.0, dm_far=0.5,                 # ... and of the allowed antisymmetric (DM) tensors
             adj_factor_near=3.0, adj_factor_far=3.0, adj_factor_width=3.0)   # adjusters may reach this multiple of the half-width of the corresponding prior
NEAR, FAR = (1, 2, 6, 7), (0, 3, 4, 5)                # bond classes at 3.5-4.0 A and at 5.3 A (exchange_bond_table)
SEARCH = dict(band_grid='shifted', k_solve=4, k_field=6, k_lt=4, mf_k_tol=0.02, max_newton=8,       # 4^3 wavevectors at B = 0, 6^3 in field
              n_directions=192, B_max=0.8, dB=0.005, jump='local', rot_deg=15.0,                    # 192 -> 8 wedge directions x both signs = 16; 5 mT steps; > rot_deg = change of state
              n_starts_gs=100, tol_gs=0.01,                                                          # free multi-start search for the ground-state test (tol in K per cell)
              feasible_adjusters=True, n_adjust_tries=3,                                             # False / 1: one random adjuster pair and one width direction per draw
              early_field_reject=True, verbose_field=True)                                           # stop following a member once an onset target is missed
# fast test settings: n_directions=72 (3 wedge directions), dB=0.02, k_field=4

# ===== storage and post-processing of the viable members =====
STORE = dict(dir=os.path.join('outputs', 'er2o3_viable'), file='members.pkl',   # created when first written
             rule='selected',                         # 'selected': zero-field conditions AND field selection; 'zero_field': zero-field survivors only
             require_moon_lowest=True,                # the structure must also be the lowest state of the free multi-start search (the partner tested this afterwards)
             min_separation=0.25)                     # micro-eV (Frobenius norm of the tensor difference): closer members count as copies; 0 keeps all
SPECTRUM = dict(points_per_axis=8, sigma_GHz=1.0)     # zero-field sideband of every viable member
SWEEP = dict(B_max=1.0, B_step=0.05, n_directions=96, dB_step=0.01, jump='local', points_per_axis=6, cutoff_GHz=250.0, n_energies=1000, sigma_GHz=1.5)

ENERGY_AXIS_GHZ = np.linspace(0.0, 250.0, 2501)       # one-sided energy axis of the weighted DoS of the viable members
DETUNING_AXIS_GHZ = np.linspace(-30.0, 150.0, 1801)   # detuning axis of their zero-field sidebands


def _range_basis(Pm):
    U = np.linalg.svd(Pm)[0]; r = int(round(np.trace(Pm))); return U[:, :r].T                 # rows: orthonormal basis of the range of the projector


def edge_onset(axis, y, lo=40.0, hi=120.0):
    """Linear extrapolation of the steepest rise of the lowest edge (before the first crossing of half the maximum) back to zero weight, like the measured extraction."""
    sel = (axis >= lo) & (axis <= hi); a, yy = axis[sel], y[sel]; dy = np.gradient(yy, a)
    j = int(np.where(yy >= 0.5 * yy.max())[0][0]); i = int(np.argmax(dy[:j + 1])); return float(a[i] - yy[i] / dy[i])


class ExchangeEnsemble:
    """The exchange-ensemble workflow around one zero-field model (crystal_params / model_params; the default Er2O3 model if not given).
    Construction computes the parameter machinery (symmetry-allowed tensor bases, mean-field flip energies, adjuster directions) and loads the store of
    members from STORE['dir'] if it exists. `members` is the list of stored members (dicts), `stats` counts the outcomes of the draws.
    Keyword arguments zero_field, prior, search, store, spectrum, sweep update the defaults of the same name (dicts); field_targets, onset_offset, near and
    far replace theirs."""

    def __init__(self, crystal_params=None, model_params=None, zero_field=None, field_targets=None, onset_offset=None, prior=None, near=None, far=None,
                 search=None, store=None, spectrum=None, sweep=None, verbose=True):
        self.crystal_params = default_crystal_params() if crystal_params is None else crystal_params
        self.model_params = prepare_model(self.crystal_params) if model_params is None else model_params
        self.zero_field = {**ZERO_FIELD, **(zero_field or {})}
        self.field_targets = [dict(t) for t in (FIELD_TARGETS if field_targets is None else field_targets)]
        self.onset_offset = ONSET_OFFSET if onset_offset is None else onset_offset
        self.prior = {**PRIOR, **(prior or {})}
        self.near, self.far = tuple(NEAR if near is None else near), tuple(FAR if far is None else far)
        self.search, self.store = {**SEARCH, **(search or {})}, {**STORE, **(store or {})}
        self.spectrum, self.sweep = {**SPECTRUM, **(spectrum or {})}, {**SWEEP, **(sweep or {})}
        self.store_path = os.path.join(self.store['dir'], self.store['file'])

        # ---- full set of symmetry-allowed exchange parameters ----
        cp, mp = self.crystal_params, self.model_params
        self.L = cp['cell_width']
        self.bs = bond_symmetry(get_optimization_metadata(cp['equiv_classes'], cp['g_vecs']), cp['cell_width'], cp.get('R_ex', R_EX))
        self.keys = exchange_parameter_keys(self.bs); self.nx = len(self.keys)
        self.meta = mp['metadata']; self.c3 = self.meta['class_site'] <= num_c3i; self.Zc = self.meta['num_classes']
        self.s_ref = moon_spins(self.meta, self.L, 1)                              # mean-field flip energies do not depend on the C2 sign

        # ---- mean-field flip energies: exactly affine in x ----
        nx, bs = self.nx, self.bs
        self.flip0 = self.mf_flips(np.zeros(nx)); self.flip_coef = np.array([self.mf_flips(np.eye(nx)[k]) - self.flip0 for k in range(nx)])    # (nx, 2) GHz per micro-eV
        d_iso = {c: vector_from_spec({'classes': {c: {'iso': 1.0}}}, bs) for c in range(bs.ncls)}      # unit directions of the physical parameters
        d_pd = {c: vector_from_spec({'classes': {c: {'pd': 1.0}}}, bs) for c in range(bs.ncls)}
        self.dirs_all = {**{(c, 'iso'): d for c, d in d_iso.items()}, **{(c, 'pd'): d for c, d in d_pd.items()}}
        self.coef_dir = {k: d @ self.flip_coef for k, d in self.dirs_all.items()}
        self.adj3 = [k for k, v in self.coef_dir.items() if abs(v[0]) > 1.0]                                  # iso / pd terms on classes that involve C3i: move the C3i splitting
        self.adj2 = [k for k, v in self.coef_dir.items() if abs(v[0]) < 1e-6 and abs(v[1]) > 1.0]             # iso / pd terms on C2-C2 classes: act on C2 only

        # ---- orthonormal bases of the allowed symmetric and antisymmetric tensors of every class (P_c commutes with the transposition) ----
        Tm = np.zeros((9, 9))
        for i in range(3):
            for j in range(3): Tm[3 * j + i, 3 * i + j] = 1.0
        self.Bsym = {c: _range_basis(bs.P[c] @ (np.eye(9) + Tm) / 2) for c in range(bs.ncls)}
        self.Banti = {c: _range_basis(bs.P[c] @ (np.eye(9) - Tm) / 2) for c in range(bs.ncls)}

        # width adjuster: random combinations of the symmetric tensors on the 3.5-4.0 A classes that leave ALL mean-field flip energies unchanged
        near_sym = np.vstack([self.class_block(c, self.Bsym[c]) for c in self.near])               # (m, nx) orthonormal
        _, S_, Vt_ = np.linalg.svd((near_sym @ self.flip_coef).T); self.width_basis = Vt_[int(np.sum(S_ > 1e-9)):] @ near_sym
        if verbose:
            print('parameters:', nx, '(symmetric', sum(len(b) for b in self.Bsym.values()), '+ DM', sum(len(b) for b in self.Banti.values()), ') | C3i adjusters:', self.adj3,
                  '| C2-only adjusters:', self.adj2, '| width-adjuster space:', len(self.width_basis), 'dimensions')
        self.members, self.stats = self.load_store()

    # ---- parameter vectors and models ----
    def tensors_from_vector(self, x):                                      # basis-independent storage: class tensors (3x3, micro-eV)
        cl = spec_from_vector(x, self.bs)['classes']; return {c: self.bs.class_tensor(c, cl[c], warn=False) for c in range(self.bs.ncls)}

    def vector_from_tensors(self, T): return np.array([self.bs.basis(c)[k].ravel() @ T[c].ravel() for c, k in self.keys])

    def model_at(self, x):
        """(crystal_params, model_params) of the zero-field model with the exchange of the parameter vector x (micro-eV)."""
        cpt, pt = with_tensor_exchange(self.crystal_params, self.model_params, spec_from_vector(x, self.bs)); set_field(pt, np.zeros(3)); return cpt, pt

    def mf_flips(self, x):
        cpt, pt = self.model_at(x); h = np.sum(self.s_ref * local_field(pt, self.s_ref), axis=1) * GHZ_PER_K
        return np.array([h[self.c3].mean(), h[~self.c3].mean()])           # (C3i, C2) flip energies in GHz

    def class_block(self, c, rows):
        """Coefficient vectors (n, nx) of the tensors given as rows (n, 9) of bond class c."""
        out = np.zeros((len(rows), self.nx)); sel = [i for i, k in enumerate(self.keys) if k[0] == c]
        out[:, sel] = rows @ self.bs.basis(c).reshape(len(self.bs.basis(c)), 9).T; return out

    # ---- drawing and the adjusters ----
    def draw_member(self, rng):
        """Uniform coefficients in the orthonormal bases of the allowed symmetric tensors (+-2 micro-eV on the 3.5-4.0 A classes, +-0.75 on the 5.3 A classes) and of
        the allowed antisymmetric tensors (DM: +-2 and +-0.5 micro-eV), centred on zero."""
        x = np.zeros(self.nx)
        for c in range(self.bs.ncls):
            near = c in self.near
            us = rng.uniform(-1, 1, len(self.Bsym[c])) * self.prior['sym_near' if near else 'sym_far']; ua = rng.uniform(-1, 1, len(self.Banti[c])) * self.prior['dm_near' if near else 'dm_far']
            x += us @ self.class_block(c, self.Bsym[c]) + ua @ self.class_block(c, self.Banti[c])
        return x

    def adj_limit(self, key):
        """Largest |value| (micro-eV of iso or pd) of an adjuster term on this class: factor x prior half-width in orthonormal-coefficient units, divided by the norm of the unit tensor."""
        near = key[0] in self.near
        return self.prior['adj_factor_near' if near else 'adj_factor_far'] * self.prior['sym_near' if near else 'sym_far'] / np.linalg.norm(self.dirs_all[key])

    def width_limit(self): return self.prior['adj_factor_width'] * self.prior['sym_near']          # largest amplitude of the unit-norm width direction w
    def in_range(self, key, value): return abs(value) <= self.adj_limit(key)

    # ---- zero-field bands and the mean-field check ----
    def band_measures(self, x, n_k):
        """Zero-field bands of Moon's structure on an n_k^3 grid (search['band_grid']): C2-like modes (weight on C3i < 1/2) give the band bottom and top, C3i-like
        modes the C3i band. Raises ValueError / LinAlgError if Moon's structure is not a stable minimum (H not positive definite on the grid)."""
        cpt, pt = self.model_at(x); s, rep = moon_state(pt, cpt, FrozenLSWT(pt, cpt, 2), verbose=False)
        M = model_from_params(s, pt, cpt); w, f3 = [], []; Zc, c3 = self.Zc, self.c3
        for k in k_grid(self.L, n_k, self.search['band_grid']):
            out = M.modes(k, vectors=True); amp = (np.abs(out['xi']) ** 2).reshape(Zc, 2, Zc).sum(axis=1)
            w.append(out['w'] * GHZ_PER_K); f3.append(amp[c3].sum(axis=0) / amp.sum(axis=0))
        w, f3 = np.array(w), np.array(f3); c2 = f3 < 0.5
        return dict(bottom=w[c2].min(), top=w[c2].max(), c3i_modes=w[~c2], c3i_median=float(np.median(w[~c2])), c3i_below=bool(w.min() < w[c2].min() - 1e-9),
                    s=s, E=rep['E'], pt=pt, cpt=cpt, M=M)

    def mean_field_check(self, bm, n_k):
        """Luttinger-Tisza: the lowest eigenvalue of the spin-spin coupling matrix over k must be at k = 0 (at_gamma) and its eigenspace must contain Moon's pattern
        (overlap = norm of the projection of Moon's unit-spin pattern, divided by its norm). TN_K = S(S+1)/3 * |lowest eigenvalue| (K) is the mean-field ordering
        temperature of the pseudospins with the coupling matrix of the energy (normalisation not checked against the partner's number)."""
        pt, M = bm['pt'], bm['M']; L, Zc = self.L, self.Zc; A0 = pt['K_total'] + pt['K_total'].T; e0, V0 = np.linalg.eigh(A0); e_k = []
        ks = np.vstack([k_grid(L, n_k, 'shifted'), 2 * np.pi / L * np.array([[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]])])
        for k in ks: Ak = flatten_coupling(M.K3(k)); e_k.append(np.linalg.eigvalsh((Ak + Ak.conj().T) / 2)[0])
        sub = V0[:, e0 < e0[0] + 1e-6 * max(1.0, abs(e0[0]))]
        ov = max(np.linalg.norm(sub.T @ moon_spins(self.meta, L, sg).ravel()) / np.sqrt(Zc) for sg in (1, -1))
        return dict(at_gamma=bool(e0[0] <= min(e_k) + self.search['mf_k_tol']), overlap=float(ov), e0=float(e0[0]), TN_K=float(-S0 * (S0 + 1) / 3 * e0[0]) if e0[0] < 0 else float('nan'))

    # ---- solving a member ----
    def adjust_member(self, rng, x=None, adjusters=None):
        """Draw a member (or take x and adjusters = (k3, k2, w)) and solve the three adjusters. Differences from the plain version: (1) with search['feasible_adjusters'] the
        (C3i, C2) adjuster pair is the first of a random order whose starting values (exact from the mean-field flip energies) are in range, instead of one random pair;
        (2) the Newton iteration on (bottom, top) is projected onto the allowed range (clipped) instead of rejecting a transient overshoot, and fails only if it cannot
        converge inside the range ('adjuster at its limit'); (3) up to n_adjust_tries random width directions w per draw. Returns ((xa, bm, k3, k2, w), 'ok') or (None, reason)."""
        zf, S = self.zero_field, self.search; target = np.array([zf['onset0'], zf['top0']]); x_draw = self.draw_member(rng) if x is None else x
        dirs_all, coef_dir, width_basis, flip0, flip_coef = self.dirs_all, self.coef_dir, self.width_basis, self.flip0, self.flip_coef
        pairs = [(a_, b_) for a_ in self.adj3 for b_ in self.adj2]; reason = 'no feasible adjusters'
        for attempt in range(1 if adjusters is not None else S['n_adjust_tries']):
            if adjusters is None:
                w = rng.normal(size=len(width_basis)) @ width_basis; w /= np.linalg.norm(w)
                cand = [pairs[i] for i in rng.permutation(len(pairs))] if S['feasible_adjusters'] else [pairs[rng.integers(len(pairs))]]
            else: k3_, k2_, w = adjusters; cand = [(k3_, k2_)]
            for k3, k2 in cand:
                D = np.stack([dirs_all[k3], dirs_all[k2], w], axis=1); xr = x_draw - D @ np.linalg.lstsq(D, x_draw, rcond=None)[0]       # the adjusters are solved from zero
                a3 = (zf['c3i'] - (flip0 + xr @ flip_coef)[0]) / coef_dir[k3][0]
                if not self.in_range(k3, a3): reason = 'C3i adjuster outside range'; continue
                x1 = xr + a3 * dirs_all[k3]; a2 = (zf['onset0'] + 5.0 - (flip0 + x1 @ flip_coef)[1]) / coef_dir[k2][1]                 # the C2 flip sits a few GHz above the band bottom
                if not self.in_range(k2, a2): reason = 'C2 adjuster outside range'; continue
                break
            else: continue                                                                    # no feasible pair for this w: next attempt
            lim = np.array([self.adj_limit(k2), self.width_limit()])
            dd = [dirs_all[k2], w]; a = np.array([a2, 0.0])
            def evaluate(a_):
                xa_ = x1 + a_[0] * dd[0] + a_[1] * dd[1]; bm_ = self.band_measures(xa_, S['k_solve']); return xa_, np.array([bm_['bottom'], bm_['top']]), bm_
            try: xa, g, bm = evaluate(a)
            except (ValueError, np.linalg.LinAlgError): reason = 'Moon not a stable minimum'; continue
            J = None; failed = None
            for it in range(S['max_newton'] + 1):
                r = g - target
                if abs(r[0]) < 0.5 * zf['tol_onset'] and abs(r[1]) < 0.5 * zf['tol_top']: break
                if it == S['max_newton']: failed = 'adjuster at its limit' if np.any(np.abs(a) >= lim - 1e-9) else 'band edges did not converge'; break
                try:
                    if J is None:                                                             # finite-difference Jacobian once, then Broyden updates
                        J = np.zeros((2, 2))
                        for j in range(2):
                            da = np.zeros(2); da[j] = 0.05; J[:, j] = (evaluate(a + da)[1] - g) / 0.05
                    a_new = np.clip(a + np.clip(np.linalg.solve(J, -r), -2.0, 2.0), -lim, lim); step = a_new - a
                    if np.linalg.norm(step) < 1e-9: failed = 'adjuster at its limit'; break
                    xa, g_new, bm = evaluate(a_new)
                except (ValueError, np.linalg.LinAlgError): failed = 'Moon not stable / singular Jacobian'; break
                J = J + np.outer((g_new - g) - J @ step, step) / (step @ step); a, g = a_new, g_new
            if failed is None: return (xa, bm, k3, k2, w), 'ok'
            reason = failed
        return None, reason

    def solve_member(self, rng, x=None, adjusters=None):
        """The partner's construction: draw a member (or start from the given x and adjusters), solve the three adjusters (adjust_member), then test conditions (iii) and (iv).
        The ground state is tested (moon_lowest) but is not a filter here. Returns (member or None, reason)."""
        zf = self.zero_field
        res, why = self.adjust_member(rng, x, adjusters)
        if res is None: return None, why
        xa, bm, k3, k2, w = res
        if bm['c3i_below']: return None, 'a C3i-like mode lies below the C2 band'
        if abs(bm['c3i_median'] - zf['c3i']) > zf['tol_c3i']: return None, 'C3i band off target'
        mf = self.mean_field_check(bm, self.search['k_lt'])
        if not mf['at_gamma']: return None, 'mean-field ordering not at k = 0'
        if mf['overlap'] < zf['mf_overlap_min']: return None, f"mean-field pattern not Moon's (overlap {mf['overlap']:.2f})"
        E_free, _ = find_ground_state(bm['pt'], 'free', n_starts=self.search['n_starts_gs'], seed=int(rng.integers(1 << 30)))
        return dict(x=xa, bm=bm, mf=mf, E_free=E_free, moon_lowest=bool(E_free >= bm['E'] - self.search['tol_gs']), adjusters=(k3, k2, w)), 'accepted'

    # ---- the field test ----
    def field_predictions(self, bm):
        """Follow Moon's structure upward in field along the wedge directions and their negatives, in stages that end at the onset target fields (0.1, 0.2, 0.3, 0.4 T,
        B_max). After each stage the onsets of that stage are tested against the partner's tolerances; with search['early_field_reject'] a member that misses one is stopped
        there (it could not be selected anyway), and its prediction is padded with NaN. Returns B, the direction-averaged lowest magnon, the fraction of stable directions,
        the field of the largest step of the direction-averaged magnetization, and the median first change of state (> rot_deg) over directions."""
        S = self.search
        pt, cpt = bm['pt'], bm['cpt']; fol = FieldFollower(pt, cpt, S['k_field'])
        B = np.arange(0.0, S['B_max'] + 1e-9, S['dB']); nB = len(B); dirs = field_directions(S['n_directions'], True, True); nd = len(dirs)
        onset_t = [t for t in self.field_targets if t['q'] == 'onset']; ends = sorted({t['B'] for t in onset_t if t['B'] < B[-1] - 1e-9}) + [float(B[-1])]
        W = np.full((nd, nB), np.nan); M = np.full((nd, nB), np.nan); ST = np.zeros((nd, nB), bool); first = np.full(nd, np.nan)
        s_cur = [bm['s']] * nd; i0 = 0; i1 = 0; truncated = None; t0 = time.time()
        for stage_end in ends:
            i1 = int(round(stage_end / S['dB']))
            if i1 <= i0: continue
            Bs = B[i0:i1 + 1]
            for j, u in enumerate(dirs):
                set_field(pt, B[i0] * u); r = fol.follow(u, Bs, s_cur[j], S['dB'], S['jump'], seed=j)
                sl = slice(i0, i1 + 1); W[j, sl] = np.where(r['stable'], r['wmin_GHz'], np.nan); M[j, sl] = r['M_par']; ST[j, sl] = r['stable']
                Sp = r['spins']; ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(Sp[1:], Sp[:-1]), axis=2), np.sum(Sp[1:] * Sp[:-1], axis=2))).max(axis=1)
                idx = np.where(ang > S['rot_deg'])[0]
                if np.isnan(first[j]) and len(idx): first[j] = Bs[idx[0] + 1]
                s_cur[j] = Sp[-1]
            set_field(pt, np.zeros(3)); i0 = i1
            with np.errstate(all='ignore'): wav = np.nanmean(W[:, :i1 + 1], axis=0)
            miss = []
            for t in onset_t:
                if t['B'] <= stage_end + 1e-9:
                    v = float(np.interp(t['B'], B[:i1 + 1], wav)) + self.onset_offset
                    if not (np.isfinite(v) and abs(v - t['value']) <= t['tol']): miss.append((t['B'], v))
            if S['verbose_field']: print(f"    followed to {stage_end:g} T ({time.time() - t0:.0f} s)" + (f", onset target missed {miss}" if miss else ''), flush=True)
            if miss and S['early_field_reject']: truncated = stage_end; break
        with np.errstate(all='ignore'):
            wavg = np.nanmean(W, axis=0); sf = ST.mean(axis=0).astype(float); sf[i1 + 1:] = np.nan
            if truncated is None:
                Mavg = np.nanmean(M, axis=0); dM = np.abs(np.diff(Mavg))
                step_field = float(0.5 * (B[1:] + B[:-1])[np.nanargmax(dM)]) if np.any(np.isfinite(dM)) else float('nan')
                first_reorient = float(np.nanmedian(first)) if np.any(np.isfinite(first)) else float('nan')
            else: step_field = first_reorient = float('nan')
        return dict(B=B, wavg=wavg, stable_fraction=sf, step_field=step_field, first_reorient=first_reorient, frac_reoriented=float(np.mean(np.isfinite(first))), truncated_at=truncated)

    def score_targets(self, pred):
        """(ok, chi2, rows): every onset within its tolerance and the largest step of the direction-averaged magnetization inside its window; chi2 ranks the members."""
        onset = pred['wavg'] + self.onset_offset; rows, ok, chi2 = [], True, 0.0
        for t in self.field_targets:
            if t['q'] == 'onset':
                v = float(np.interp(t['B'], pred['B'], onset)); fin = bool(np.isfinite(v)); good = bool(fin and abs(v - t['value']) <= t['tol'])
                rows.append((f"onset({t['B']:g} T)", v, t['value'], good)); chi2 += ((v - t['value']) / t['tol']) ** 2 if fin else 1e3
            else:
                v = pred['step_field']; out = max(t['lo'] - v, 0.0, v - t['hi']) if np.isfinite(v) else np.inf; good = bool(out == 0.0)
                rows.append((f"largest M step in [{t['lo']:g}, {t['hi']:g}] T", v, 0.5 * (t['lo'] + t['hi']), good)); chi2 += (out / 0.05) ** 2 if np.isfinite(out) else 1e3
            ok &= good
        return bool(ok), float(chi2), rows

    # ---- persistent store of ALL members that pass the zero-field conditions of the method ----
    def save_store(self):
        os.makedirs(self.store['dir'], exist_ok=True)
        with open(self.store_path, 'wb') as f: pickle.dump(dict(members=self.members, stats=self.stats), f)

    def load_store(self):
        """(members, stats) stored in the file (empty if there is none); the parameter vectors are rebuilt in the CURRENT basis (the SVD basis is not unique)."""
        if not os.path.exists(self.store_path): return [], {}
        with open(self.store_path, 'rb') as f: d = pickle.load(f)
        for m in d['members']: m['x'] = self.vector_from_tensors(m['tensors'])
        return d['members'], d.get('stats', {})

    def add_member(self, out, origin='random', parent=None):
        """Field predictions and scoring of an accepted zero-field member; selected = the method's field selection is met."""
        bm = out['bm']; pred = self.field_predictions(bm); ok, chi2, rows = self.score_targets(pred)
        m = dict(id=max([q['id'] for q in self.members], default=-1) + 1, origin=origin, parent=parent, x=out['x'], tensors=self.tensors_from_vector(out['x']), selected=ok, chi2=chi2,
                 rows=rows, pred=pred, bottom=bm['bottom'], top=bm['top'], c3i_median=bm['c3i_median'], E_moon=bm['E'], E_free=out['E_free'], moon_lowest=out['moon_lowest'],
                 mf=out['mf'], adjusters=out['adjusters'])
        self.members.append(m); self.save_store(); return m

    # ---- building the ensemble ----
    def build(self, n_select=10, max_tries=2000, time_limit_s=None, seed=0, verbose=True):
        """Random draws, resumable: stops after n_select selected members, max_tries tries or time_limit_s seconds. Returns the list of members."""
        rng = np.random.default_rng(seed + len(self.members) + sum(self.stats.values())); t0 = time.time()
        for tries in range(max_tries):
            if sum(m['selected'] for m in self.members) >= n_select or (time_limit_s and time.time() - t0 > time_limit_s): break
            out, why = self.solve_member(rng); key = why.split(' (')[0]; self.stats[key] = self.stats.get(key, 0) + 1
            if out is None:
                if verbose: print(f'try {tries + 1}: {why}', flush=True)
                continue
            m = self.add_member(out)
            if verbose:
                print(f"try {tries + 1}: zero-field conditions met -> member {m['id']} (bottom {m['bottom']:.1f}, top {m['top']:.1f}, C3i {m['c3i_median']:.0f} GHz, TN {m['mf']['TN_K']:.2f} K); "
                      f"field selection: {'MET' if m['selected'] else 'not met'}, Moon lowest: {m['moon_lowest']}, chi2 {m['chi2']:.1f}", flush=True)
        self.save_store()
        if verbose: print('outcomes:', self.stats, '|', sum(m.get('selected', False) for m in self.members), 'selected of', len(self.members), 'zero-field members')
        return self.members

    def refine(self, member, n_iter=60, sigma=0.15, seed=0, verbose=True):
        """Optional, NOT part of the partner's method: refine a member on the field-target chi2 (the three adjusters are re-solved every step).
        Start from a member that was followed to the end (member['pred']['truncated_at'] is None)."""
        rng_ = np.random.default_rng(seed); cur = member
        for it in range(n_iter):
            x_try = cur['x'].copy(); idx = rng_.choice(self.nx, size=rng_.integers(1, 6), replace=False); x_try[idx] += sigma * rng_.normal(size=len(idx))
            out, why = self.solve_member(rng_, x_try, cur['adjusters'])
            if out is None: sigma = max(sigma * 0.95, 0.02); continue
            _, chi2, _ = self.score_targets(self.field_predictions(out['bm']))
            if chi2 < cur['chi2']:
                cur = self.add_member(out, origin='refined', parent=cur['id']); sigma = min(sigma * 1.3, 0.6)
                if verbose: print(f"iter {it}: member {cur['id']}  chi2 {chi2:.1f}  selected {cur['selected']}", flush=True)
            else: sigma = max(sigma * 0.9, 0.02)
        return cur

    # ---- the viable set and the outputs of its members ----
    def viable_members(self):
        """Every stored member that is selected (store['rule']), best chi2 first, near-copies removed."""
        pool = sorted([m for m in self.members if (m['selected'] or self.store['rule'] == 'zero_field') and (m['moon_lowest'] or not self.store['require_moon_lowest'])], key=lambda m: m['chi2']); kept = []
        for m in pool:
            if all(np.linalg.norm(m['x'] - k['x']) >= self.store['min_separation'] for k in kept): kept.append(m)
        return kept

    def member_state(self, member):
        """Moon's structure of a member and its spin-wave model, for the routines that take them (bands, DoS, exciton model, sweeps).
        Returns dict(crystal_params, model_params, spins, magnons, report)."""
        cpt, pt = self.model_at(member['x']); s, rep = moon_state(pt, cpt, FrozenLSWT(pt, cpt, 2), verbose=False)
        return dict(crystal_params=cpt, model_params=pt, spins=s, magnons=model_from_params(s, pt, cpt), report=rep)

    def compute_viable_outputs(self, viable=None, verbose=True):
        """Zero-field sideband and field-averaged DoS of every viable member: computed once, cached in the member (and the store) and on disk
        (member['spectrum'], member['sweep_path'] = sweep result saved in store['dir'], readable with load_result). Returns the viable list."""
        viable = self.viable_members() if viable is None else viable
        if verbose: print(f"{len(viable)} viable members (rule '{self.store['rule']}', separation >= {self.store['min_separation']} micro-eV) of {len(self.members)} stored")
        axis, det = ENERGY_AXIS_GHZ, DETUNING_AXIS_GHZ; os.makedirs(self.store['dir'], exist_ok=True)
        for m in viable:
            cpt, pt = self.model_at(m['x'])
            if 'spectrum' not in m:
                s, rep = moon_state(pt, cpt, FrozenLSWT(pt, cpt, 2), verbose=False)
                point = compute_sideband_point(build_exciton_model(s, pt, cpt), k_grid(self.L, self.spectrum['points_per_axis'])); rho_V, _ = weighted_dos(point, axis, self.spectrum['sigma_GHz'])
                m['spectrum'] = dict(det=det, A=sideband_spectrum([point], det, axis, [rho_V], 0.0, align_line=True, multi_magnon=True, max_order=1),
                                     line_GHz=float(np.mean(point.nu_zpl_GHz)), lam=float(np.mean(point.lam)), overlap=sideband_metrics(axis, rho_V.mean(axis=0))['overlap'])
            m['sweep_path'] = os.path.join(self.store['dir'], f"member_{m['id']:04d}_sweep.pkl")
            if not os.path.exists(m['sweep_path']):
                sw = sweep_field(cpt, pt, ground_state='follow', exciton=False, **{'verbose': verbose, **self.sweep})
                if sw['complete']: save_result(sw, m['sweep_path'])
            self.save_store()
            if verbose: print(f"member {m['id']}: chi2 {m['chi2']:.1f}, zero-field line {m['spectrum']['line_GHz']:.1f} GHz, overlap with the measured band {m['spectrum']['overlap']:.3f}", flush=True)
        return viable

    def plot_viable(self, viable=None):
        """Figure 1: zero-field one-magnon sideband of every viable member against the measured one, and onset versus field against the targets.
        Figure 2: field-averaged DoS of every viable member (needs compute_viable_outputs). Returns (fig1, fig2)."""
        viable = self.viable_members() if viable is None else viable; det = DETUNING_AXIS_GHZ
        fig1, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4.5))
        a0.plot(det, measured_sideband(det), 'k', lw=2, label='measured')
        for m in viable: a0.plot(m['spectrum']['det'], m['spectrum']['A'] / m['spectrum']['A'].max(), lw=1, alpha=0.8, label=f"member {m['id']}")
        a0.axvspan(*MEASURED_SIDEBAND_WINDOW_GHZ, color='0.92', zorder=0); a0.set_xlim(-10, 125)
        a0.set_xlabel('detuning from the principal line (GHz)'); a0.set_ylabel('normalised intensity'); a0.set_title('zero-field one-magnon sideband', fontsize=10); a0.legend(fontsize=7, ncol=2)
        for m in viable: a1.plot(m['pred']['B'], m['pred']['wavg'] + self.onset_offset, lw=1, alpha=0.8, label=f"member {m['id']}")
        for t in self.field_targets:
            if t['q'] == 'onset': a1.errorbar(t['B'], t['value'], yerr=t['tol'], fmt='ks', capsize=3)
        a1.set_xlabel('|B| (T)'); a1.set_ylabel('model onset, direction average (GHz)'); a1.set_title('onset versus field (black: targets)', fontsize=10)

        ncol = min(3, max(1, len(viable))); nrow = ceil(len(viable) / ncol)
        fig2, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False, sharex=True, sharey=True)
        for ax, m in zip(axs.ravel(), viable):
            sw = load_result(m['sweep_path']); dos, _ = powder_dos(sw); dos = np.ma.masked_invalid(dos)
            ax.pcolormesh(sw['fields_T'], sw['energy_GHz'], dos, norm=mcolors.LogNorm(vmin=dos.max() * 1e-3, vmax=dos.max()), cmap='magma', shading='auto')
            ax.set_title(f"member {m['id']}: chi2 {m['chi2']:.1f}", fontsize=9); ax.set_xlabel('|B| (T)'); ax.set_ylabel('energy (GHz)')
        for ax in axs.ravel()[len(viable):]: ax.set_visible(False)
        fig2.tight_layout()
        return fig1, fig2
