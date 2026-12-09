"""Direction averages of sweep results, exported tables, sideband maps and onsets."""

from types import SimpleNamespace
import numpy as np
from .absorption import sideband_onset, sideband_spectrum


__all__ = ['records_at', 'powder_dos', 'powder_moment', 'follow_summary', 'export_table', 'export_dos',
           'zero_field_line_GHz', 'sideband_map', 'onset_vs_field']


# Post-processing of sweep results: averages over the field directions (equal weights; failed points are skipped).
def records_at(result, iB):
    """(direction index, record) pairs of the valid records at field index iB. Zero field is stored once and stands for every direction."""
    out = []
    for j in range(len(result['directions'])):
        rec = result['records'].get((iB, j))
        if rec is None and abs(result['fields_T'][iB]) < 1e-12: rec = result['records'].get((iB, 0))
        if rec is not None and not rec.get('failed'): out.append((j, rec))
    return out

def powder_dos(result):
    """Direction-averaged DoS and its standard deviation over directions, each (n_energies, n_fields), states per GHz per cell (NaN where no direction is valid)."""
    nE, nB = len(result['energy_GHz']), len(result['fields_T']); dos = np.full((nE, nB), np.nan); std = np.full((nE, nB), np.nan)
    for iB in range(nB):
        recs = records_at(result, iB)
        if recs: arr = np.array([r['dos'] for _, r in recs]); dos[:, iB], std[:, iB] = arr.mean(0), arr.std(0)
    return dos, std

def powder_moment(result):
    """Direction-averaged |M| and M parallel to B (mu_B per cell, sign convention of g), each (n_fields,)."""
    nB = len(result['fields_T']); Mn = np.full(nB, np.nan); Mp = np.full(nB, np.nan)
    for iB in range(nB):
        recs = records_at(result, iB)
        if recs:
            Mn[iB] = np.mean([np.linalg.norm(r['moment']) for _, r in recs])
            Mp[iB] = np.mean([r['moment'] @ result['directions'][j] for j, r in recs])
    return Mn, Mp

def follow_summary(result):
    """Summary of a followed sweep: for every field the fraction of directions with a stable state, the lowest magnon (mean over directions and minimum), the
    powder magnetisation along B, and for every direction the fields at which the state jumped."""
    f = result['follow']
    if f is None: raise ValueError("this sweep was not run with ground_state='follow' (or is incomplete)")
    B = result['fields_T']; w = np.where(f['stable'], f['wmin_GHz'], np.nan)
    with np.errstate(all='ignore'):
        return dict(fields_T=B, stable_fraction=f['stable'].mean(0), wmin_mean=np.nanmean(w, 0), wmin_min=np.nanmin(w, 0), M_par=np.nanmean(f['M_par'], 0),
                    jumps=[B[t] for t in f['transition']])

def export_table(path, columns, names):
    """Write columns (equal-length 1D arrays) to a text file `path` with a header line of names; the caller chooses the path."""
    np.savetxt(path, np.column_stack(columns), header=' '.join(names), fmt='%.8g')

def export_dos(result, path):
    """Direction-averaged DoS versus field as a table: energy (GHz) and one column per field."""
    dos, _ = powder_dos(result); export_table(path, [result['energy_GHz'], *dos.T], ['energy_GHz'] + [f'B={b:g}T' for b in result['fields_T']])

# Sideband spectra from the exciton records of sweep_field(..., exciton=True). Every (direction, excited class) contributes a line at its own principal-line
# position; the one-magnon sideband is [nbar(|Omega|) + Theta(Omega)] rho_V(|Omega|) with Omega the detuning from that line (see sideband_spectrum).
def zero_field_line_GHz(result):
    """Mean principal-line position (GHz, over the excited classes) at B = 0. The bare transition energy is not predicted at the GHz level, so the
    detuning axis is anchored by placing this line at zero. Returns 0 if the sweep has no valid B = 0 point."""
    i0 = np.where(np.abs(result['fields_T']) < 1e-12)[0]
    rec = result['records'].get((i0[0], 0)) if len(i0) else None
    return float(np.mean(rec['nu_zpl'])) if rec is not None and not rec.get('failed') else 0.0

def sideband_map(result, detuning_axis_GHz, temperature_K=0.0, align_line=False, weighted=True, anchor_zero_field=True,
                 multi_magnon=False, max_order=3):
    """(n_detuning, n_fields) powder-averaged sideband spectrum. Needs a sweep run with exciton=True.
    align_line=True removes the line shifts (detuning from each line's own position); weighted=False replaces rho_V by the plain DoS.
    anchor_zero_field=True: detuning is measured from the mean B = 0 principal line, so only the field and class dependence of the line enters;
    False: from the bare transition (dE0 - Erel as computed). multi_magnon=True adds the processes with up to max_order magnons (needs rho_V up to the
    top of the magnon spectrum).
    Fields at which every direction failed are NaN columns."""
    if not result['exciton']: raise ValueError('this sweep was run without exciton=True')
    out = np.zeros((len(detuning_axis_GHz), len(result['fields_T']))); offset = zero_field_line_GHz(result) if anchor_zero_field else 0.0
    axis = result['energy_GHz']
    for iB in range(len(result['fields_T'])):
        recs = [r for _, r in records_at(result, iB)]
        if not recs: out[:, iB] = np.nan; continue                                  # every direction of this field failed: leave a gap
        if weighted: rho = [r['rho_V'] for r in recs]
        else: rho = [np.repeat(r['dos'][None, :], len(result['classes']), axis=0) for r in recs]
        shim = [SimpleNamespace(classes=result['classes'], nu_zpl_GHz=r['nu_zpl'] - offset) for r in recs]
        out[:, iB] = sideband_spectrum(shim, detuning_axis_GHz, axis, rho, temperature_K, align_line, multi_magnon, max_order)
    return out

def onset_vs_field(result, detuning_range_GHz=(-5.0, 150.0), n_points=1551, fraction=0.05, **map_kwargs):
    """Stokes onset (GHz) of the powder-averaged sideband at every field: the first point above `fraction` of the maximum (sideband_onset). map_kwargs go to sideband_map."""
    nu = np.linspace(*detuning_range_GHz, n_points); C = sideband_map(result, nu, **map_kwargs)
    return np.array([sideband_onset(nu, C[:, i], fraction) if np.all(np.isfinite(C[:, i])) else np.nan for i in range(C.shape[1])])
