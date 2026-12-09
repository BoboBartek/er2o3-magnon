"""Field-direction sampling and the powder-averaged field-sweep engine."""

import pickle
import time
from functools import partial
import numpy as np
from .constants import GHZ_PER_K
from .crystal import num_c3i
from .exchange import exchange_tag
from .energy import cell_energy, net_moment, set_field
from .groundstate import find_ground_state
from .lswt import model_from_params
from .kspace import band_energies, k_grid
from .fieldfollow import FieldFollower
from .moon import moon_state
from .exciton import build_exciton_model
from .absorption import compute_sideband_point
from .dos import gaussian_dos, weighted_dos


__all__ = ['field_directions', 'point_observables', 'sweep_field', 'save_result', 'load_result']


def field_directions(n_directions, symmetric=True, both_signs=False):
    """n_directions quasi-uniform unit vectors on the sphere (golden-angle spiral). symmetric=True keeps only those in the wedge
    {x>=0, y>=0, z>=0, x>=y, x>=z} (about n_directions/24): a quantity summed over a k grid that is closed under the cubic point group is invariant under
    the 24 signed cyclic permutations acting on the field direction, so each wedge direction stands for 24 equivalent ones with equal weight.
    both_signs=True appends the negatives (needed when the state is FOLLOWED in field: a fixed magnetic state is not invariant under time reversal)."""
    i = np.arange(n_directions) + 0.5
    z = 1 - 2 * i / n_directions; phi = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z)
    v = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    if symmetric:
        x, y, zz = v.T
        v = v[(x >= 0) & (y >= 0) & (zz >= 0) & (x >= y) & (x >= zz)]
    return np.vstack([v, -v]) if both_signs else v

# One engine for all field sweeps. For every (field magnitude, field direction) it finds the ground state, builds the magnon model and stores a record with
#   'E' (K per cell), 'moment' (net moment, mu_B per cell), 'dos' (plain magnon DoS per cell on the common energy axis, states per GHz),
#   and, with exciton=True, the exciton-magnon quantities 'rho_V' (weighted DoS per excited class),
#   'nu_zpl', 'dE0', 'Erel', 'lam'.
# Everything else (powder-averaged DoS, magnetisation, sideband maps, onsets) is post-processing of these records.
def _same_settings(a, b):
    """True if two settings dicts (arrays, numbers, strings) are identical."""
    if set(a) != set(b): return False
    return all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) or isinstance(b[k], np.ndarray) else repr(a[k]) == repr(b[k]) for k in a)

def point_observables(spins, crystal_params, model_params, k_vecs, axis_GHz, sigma_GHz=1.0, exciton=False):
    """Record of ONE ground state at the field stored in model_params (see the description above). Raises LinAlgError if the state is not a local
    minimum of the magnon problem."""
    rec = dict(E=cell_energy(model_params, spins), moment=net_moment(model_params, spins))
    if exciton:
        X = build_exciton_model(spins, model_params, crystal_params); pt = compute_sideband_point(X, k_vecs)
        rho_V, rec['dos'] = weighted_dos(pt, axis_GHz, sigma_GHz)
        rec.update(rho_V=rho_V, nu_zpl=pt.nu_zpl_GHz, dE0=pt.dE0_K * GHZ_PER_K, Erel=pt.Erel_K * GHZ_PER_K, lam=pt.lam)
    else:
        M = model_from_params(spins, model_params, crystal_params)
        rec['dos'] = gaussian_dos(band_energies(M, k_vecs).ravel() * GHZ_PER_K, axis_GHz, sigma_GHz) / len(k_vecs)
    return rec

def sweep_field(crystal_params, model_params, B_max=1.0, B_step=0.04, B_min=0.0, n_directions=96, directions=None,
                ground_state='free', n_starts=40, jump='local', dB_step=0.005, spins0=None, hysteresis=False, stability_points_per_axis=6,
                points_per_axis=8, cutoff_GHz=150.0, n_energies=600, sigma_GHz=1.0, exciton=False,
                max_retries=2, retry_failed=False, seed=0, resume=None, verbose=True):
    """Powder-averaged magnon (and, optionally, exciton-magnon) data versus applied field.

    Fields: B_min, B_min + B_step, ..., <= B_max (tesla). Directions: `directions` (an (n, 3) array, equal weights) or the n_directions-point sphere reduced
    to the symmetry wedge (about n_directions/24 directions, see field_directions).
    ground_state:
      'free'         independent multi-start minimisation at every (field, direction) with all 32 spins free (find_ground_states, n_starts starts);
      'body_centred' the same with body-centre partners forced parallel (the observed I-centring);
      'follow'       the state is FOLLOWED quasi-statically: start from `spins0` (default: the observed Moon structure at B = 0, moon_state) and ramp the
                     field in steps <= dB_step (FieldFollower; `jump` = 'local' or 'global' decides where the state goes when it becomes unstable).
                     Directions then include their negatives. hysteresis=True also ramps each direction back down (diagnostics only).
    Observables: DoS on the energy axis 0..cutoff_GHz (n_energies points, Gaussian width sigma_GHz) from a points_per_axis^3 k grid (increase it for
    convergence; it must be even); exciton=True adds the weighted sideband data of every C3i class.
    A point that fails (typically LinAlgError: H(k) not positive definite, i.e. the state is not a minimum) is retried max_retries times with a new seed and
    twice as many starts, then recorded as failed and skipped by every average.
    Persistence is left to the caller: pass `resume=` a previous result (same settings) to skip the points it already contains (retry_failed=True recomputes
    its failed points). An interrupted run (KeyboardInterrupt) returns what was computed with result['complete'] = False, ready for resume=.
    Use save_result / load_result to keep a result between sessions. The field stored in model_params is restored on exit.
    Returns a dict: fields_T, directions, energy_GHz, classes, records {(field index, direction index): record}, follow (per-direction diagnostics of a followed
    sweep, arrays (n_directions, n_fields), else None), failed, settings, complete."""
    if ground_state not in ('free', 'body_centred', 'follow'): raise ValueError("ground_state must be 'free', 'body_centred' or 'follow'")
    if points_per_axis % 2: raise ValueError('points_per_axis must be even')
    follow = ground_state == 'follow'
    B_values = B_min + B_step * np.arange(int(round((B_max - B_min) / B_step)) + 1)
    i0 = int(np.where(np.abs(B_values) < 1e-12)[0][0]) if np.any(np.abs(B_values) < 1e-12) else None      # index of zero field (computed once)
    if follow and i0 != 0 and spins0 is None: raise ValueError("ground_state='follow' starts from the observed structure at B = 0: use B_min = 0 or give spins0 at B_min")
    dirs = field_directions(n_directions, True, follow) if directions is None else np.asarray(directions, float)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    if len(dirs) == 0: raise ValueError(f'n_directions = {n_directions} leaves no direction in the symmetry wedge (about n_directions/24 are kept); use e.g. 96 or more')
    L = crystal_params['cell_width']; k_vecs = k_grid(L, points_per_axis); axis = np.linspace(0.0, cutoff_GHz, n_energies)
    settings = dict(B_values=B_values, directions=dirs, ground_state=ground_state, jump=jump, dB_step=dB_step, points_per_axis=points_per_axis,
                    cutoff_GHz=cutoff_GHz, n_energies=n_energies, sigma_GHz=sigma_GHz, exciton=exciton, hysteresis=hysteresis,
                    exchange=exchange_tag(crystal_params))
    records, diag, diag_down = {}, {}, {}
    if resume is not None:
        if _same_settings(resume['settings'], settings):
            records = dict(resume['records']); diag = dict(resume.get('follow_by_direction', {})); diag_down = dict(resume.get('follow_down_by_direction', {}))
            if retry_failed: records = {k: v for k, v in records.items() if not v.get('failed')}
            if verbose: print(f'resuming: {len(records)} points already done')
        elif verbose: print('the settings of `resume` differ from this call: starting from scratch')
    saved_field = model_params.get('B_field')
    obs = partial(point_observables, crystal_params=crystal_params, model_params=model_params, k_vecs=k_vecs, axis_GHz=axis, sigma_GHz=sigma_GHz, exciton=exciton)
    failed_rec = lambda e: dict(failed=True, error=f'{type(e).__name__}: {e}')
    t0 = time.time(); n_new = 0

    def independent_point(B_vec):
        """Ground state at B_vec, then its record; on failure retry with more starts."""
        err = None
        for attempt in range(max_retries + 1):
            try:
                set_field(model_params, B_vec)
                E, s = find_ground_state(model_params, ground_state, n_starts * 2**attempt, seed=seed + attempt)
                return obs(s)
            except Exception as e: err = e
        return failed_rec(err)

    try:
        set_field(model_params, np.zeros(3))                                # start from zero field whatever field the model was left at
        if i0 is not None and (i0, 0) not in records:                       # zero field: one state serves every direction
            if follow:
                if spins0 is None: spins0, _ = moon_state(model_params, crystal_params, verbose=verbose)
                try: records[(i0, 0)] = obs(np.asarray(spins0, float))
                except Exception as e: records[(i0, 0)] = failed_rec(e)
            else: records[(i0, 0)] = independent_point(np.zeros(3))
        if follow:
            fol = FieldFollower(model_params, crystal_params, stability_points_per_axis)
            if spins0 is None: spins0, _ = moon_state(model_params, crystal_params, fol.lswt, verbose=verbose)
            spins0 = np.asarray(spins0, float)
            for j, u in enumerate(dirs):
                if j in diag: continue
                def at_field(i, s, j=j):
                    if i == i0: return None                                  # the zero-field record is shared by all directions
                    try: records[(i, j)] = obs(s)
                    except Exception as e: records[(i, j)] = failed_rec(e)
                set_field(model_params, np.zeros(3))
                r = fol.follow(u, B_values, spins0, dB_step, jump, seed=seed + j, at_field=at_field)
                for i in range(len(B_values)):
                    if i != i0 and not r['stable'][i]: records[(i, j)] = dict(failed=True, error='no stable state (followed state)')
                r.pop('extra'); diag[j] = r
                if hysteresis:                                               # back down from the state reached at the top field
                    rd = fol.follow(u, B_values[::-1], r['spins'][-1], dB_step, jump, seed=seed + 7919 + j); rd.pop('extra')
                    diag_down[j] = {k: v[::-1] for k, v in rd.items()}        # stored in order of increasing field
                n_new += 1
                if verbose:
                    jumps = B_values[r['transition']]; bad = B_values[~r['stable']]
                    print(f'direction {j + 1}/{len(dirs)} {np.round(u, 3)}: jumps at {np.round(jumps, 3)} T' + (f', no stable state at {np.round(bad, 3)} T' if len(bad) else '')
                          + f'  [{time.time() - t0:.0f} s]')
        else:
            todo = [(iB, j) for iB in range(len(B_values)) for j in (range(1) if iB == i0 else range(len(dirs)))]
            for iB, j in todo:
                if (iB, j) in records: continue
                records[(iB, j)] = independent_point(B_values[iB] * dirs[j]); n_new += 1
                if verbose and records[(iB, j)].get('failed'): print(f"  B = {B_values[iB]:.3f} T, direction {np.round(dirs[j], 3)}: failed ({records[(iB, j)]['error']}); skipped")
                if verbose and (n_new == 1 or n_new % 10 == 0):
                    el = time.time() - t0; print(f'  {n_new} new points, {el:.0f} s elapsed (B = {B_values[iB]:.3f} T), ~{el / n_new * (len(todo) - len(records)):.0f} s left')
    except KeyboardInterrupt:
        print('interrupted: returning the points computed so far (pass the result back as resume= to continue)')
    finally:
        if saved_field is not None: set_field(model_params, saved_field)
        else: set_field(model_params, np.zeros(3))
    complete = (len(diag) == len(dirs)) if follow else all((iB, j) in records for iB in range(len(B_values)) for j in (range(1) if iB == i0 else range(len(dirs))))
    failed = [(float(B_values[iB]), int(j), records[(iB, j)]['error']) for (iB, j) in sorted(records) if records[(iB, j)].get('failed')]
    if verbose and failed: print(f'{len(failed)} points failed and are skipped (fields: ' + ', '.join(f'{b:g} T' for b in sorted({f[0] for f in failed})) + '); retry them with retry_failed=True')
    keys = ('stable', 'wmin_GHz', 'transition', 'kick_failed', 'E', 'M_par', 'centring_deg', 'spins')
    stack = lambda d: {k: np.array([d[j][k] for j in range(len(dirs))]) for k in keys} if len(d) == len(dirs) else None
    return dict(fields_T=B_values, directions=dirs, energy_GHz=axis, classes=np.where(model_params['metadata']['class_site'] <= num_c3i)[0], records=records,
                follow=stack(diag) if follow else None, follow_down=stack(diag_down) if follow and hysteresis else None, follow_by_direction=diag,
                follow_down_by_direction=diag_down, failed=failed, settings=settings, complete=complete, exciton=exciton, sigma_GHz=sigma_GHz)

def save_result(result, path):
    """Write a sweep result to `path` (pickle); there is no default location. Load it again with load_result and pass it to sweep_field(resume=...)."""
    with open(path, 'wb') as fh: pickle.dump(result, fh)

def load_result(path):
    """Read a result written by save_result (pickle: only load files you trust)."""
    with open(path, 'rb') as fh: return pickle.load(fh)
