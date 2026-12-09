"""Plotting helpers."""

import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from .constants import ENERGY_UNIT_FROM_KELVIN, GHZ_PER_K
from .dos import weighted_dos
from .powder import follow_summary, powder_dos, powder_moment, sideband_map


__all__ = ['plot_magnon_summary', 'plot_field_map', 'plot_dos_vs_field', 'plot_sideband_vs_field',
           'plot_weighted_dos', 'plot_follow_summary', 'set_plot_style']


# --- Plotting helpers ---------------------------------------------------------------------------------------------------------------

# Three panels: dispersion (solid +k, dashed -k), density of states, damping enhancement
def plot_magnon_summary(band_structure, dos=None, damping=None, energy_unit='K', show_minus_k=True, title='Magnon dispersion'):
    """Dispersion along the k-path (+ density of states and damping enhancement when given). Returns (figure, axes)."""
    unit = ENERGY_UNIT_FROM_KELVIN[energy_unit]  # energies are stored in K; multiply for display
    k_path = band_structure.k_path
    # Panels are optional and added only when the data are supplied
    panels = ['bands'] + (['dos'] if dos is not None else []) + (['damping'] if damping is not None else [])
    widths = {'bands': 3, 'dos': 1, 'damping': 2}
    # Width ratios give the dispersion three times the width of the DoS panel
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), constrained_layout=True,
                             gridspec_kw={'width_ratios': [widths[p] for p in panels]})
    # Map panel name -> axes
    axes = dict(zip(panels, np.atleast_1d(axes)))

    # Put the special-point labels on the horizontal axis
    def label_k_axis(ax):
        ax.set_xlim(0, k_path.tick_distance[-1])
        ax.set_xticks(k_path.tick_distance); ax.set_xticklabels(k_path.tick_labels)
        for position in k_path.tick_distance:
            ax.axvline(position, color='grey', lw=0.5)

    ax = axes['bands']
    # Solid blue: +k
    ax.plot(k_path.distance, unit * band_structure.energy_plus_k, color='C0', lw=0.8)
    if show_minus_k:
        # Dashed red: -k. They coincide for reciprocal states; any visible gap is non-reciprocity
        ax.plot(k_path.distance, unit * band_structure.energy_minus_k, color='C3', lw=0.5, ls='--')
    label_k_axis(ax)
    ax.set_ylabel(f'ħω ({energy_unit})')
    ax.set_title(title + (' (solid +k, dashed −k)' if show_minus_k else ''))

    if dos is not None:
        ax_dos = axes['dos']
        # Share the energy axis with the dispersion panel so the DoS can be read against the bands
        ax_dos.plot(dos.dos / unit, unit * dos.energy_axis)  # DoS per unit energy transforms inversely to the energy axis
        ax_dos.set_ylim(ax.get_ylim())
        ax_dos.set_xlabel(f'states / {energy_unit} / cell'); ax_dos.set_title('Density of states')

    if damping is not None:
        ax_damp = axes['damping']
        # Elliptical modes (enhancement > 1) are damped faster at the same frequency
        ax_damp.plot(k_path.distance, damping.enhancement, lw=0.8)
        label_k_axis(ax_damp)
        ax_damp.set_ylabel('Γ / (α ω)'); ax_damp.set_title(f'Damping enhancement (α = {damping.gilbert_alpha})')
    return fig, axes

def plot_field_map(fields, y, C, xlabel, ylabel, cbar_label, norm='linear', cmap='magma', vmin=None, vmax=None, title=None, ax=None):
    """Colour map C (len(y), len(fields)) against field and y; NaN columns are left blank. norm='log' for a logarithmic colour scale."""
    Cm = np.ma.masked_invalid(C)
    if norm == 'log' and (Cm > 0).any():
        pos = Cm[Cm > 0]; vmin = max(pos.max() * 1e-3, pos.min()) if vmin is None else vmin
        nrm = mcolors.LogNorm(vmin=vmin, vmax=vmax); data = np.ma.masked_less_equal(Cm, 0)
    else: nrm = mcolors.Normalize(vmin=0.0 if vmin is None else vmin, vmax=vmax); data = Cm
    fig, ax = plt.subplots(figsize=(8, 5.2)) if ax is None else (ax.figure, ax)
    mesh = ax.pcolormesh(fields, y, data, cmap=cmap, norm=nrm, shading='auto'); fig.colorbar(mesh, ax=ax, pad=0.02).set_label(cbar_label)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title: ax.set_title(title, fontsize=10)
    return fig, ax

def plot_dos_vs_field(result, energy_unit='GHz', norm='log', show_moment=False, cmap='magma', title=None):
    """Direction-averaged magnon DoS (states per energy unit per cell) versus |B|; show_moment=True overlays the powder-averaged moment along B (right axis)."""
    dos, _ = powder_dos(result); f = ENERGY_UNIT_FROM_KELVIN[energy_unit] / GHZ_PER_K          # GHz -> energy_unit
    fig, ax = plot_field_map(result['fields_T'], result['energy_GHz'] * f, dos / f, 'applied field |B| (T)', f'energy ({energy_unit})',
                             f'states / {energy_unit} / cell', norm=norm, cmap=cmap, title=title or 'Direction-averaged magnon density of states')
    if show_moment:
        ax2 = ax.twinx(); _, Mp = powder_moment(result); ax2.plot(result['fields_T'], Mp, 'w-', lw=1.5); ax2.set_ylabel(r'powder moment along $B$ ($\mu_B$ / cell)')
    return fig, ax

def plot_sideband_vs_field(result, detuning_range_GHz=(-30.0, 120.0), n_points=600, temperature_K=0.0, align_line=False, weighted=True,
                           anchor_zero_field=True, multi_magnon=False, max_order=3, norm='linear', cmap='magma', vmax=None, title=None,
                           onset_markers=None, activation_markers=None):
    """Colour map of the sideband spectrum: x = |B| (T), y = detuning from the principal line (GHz), colour = sideband weight per GHz (see sideband_map).
    onset_markers {B (T): onset (GHz)} and activation_markers {B (T): (energy, error) (GHz)} mark measured values if given (they are measured from the principal
    line at each field, so compare with the map only where the line does not move)."""
    nu = np.linspace(*detuning_range_GHz, n_points)
    C = sideband_map(result, nu, temperature_K, align_line, weighted, anchor_zero_field, multi_magnon, max_order)
    kind = ('weighted' if weighted else 'unweighted DoS') + (', lines aligned' if align_line else ', line shifts included') + \
           (f', T = {temperature_K:g} K' if temperature_K > 0 else ', T -> 0 (Stokes only)')
    fig, ax = plot_field_map(result['fields_T'], nu, C, 'applied field magnitude |B| (T)',
                             'detuning from the B = 0 principal line (GHz)' if anchor_zero_field else 'detuning from the bare transition (GHz)',
                             'sideband weight per GHz', norm=norm, cmap=cmap, vmax=vmax, title=title or f'Sideband spectrum ({kind})')
    if onset_markers: ax.plot(list(onset_markers), list(onset_markers.values()), 's', mfc='w', mec='k', ms=8, label='measured onset')
    if activation_markers:
        ax.errorbar(list(activation_markers), [v[0] for v in activation_markers.values()], yerr=[v[1] for v in activation_markers.values()],
                    fmt='^', mfc='w', mec='k', ecolor='w', ms=7, capsize=3, label='measured activation energy')
    if onset_markers or activation_markers: ax.legend(fontsize=8, loc='upper right')
    return fig, ax

def plot_weighted_dos(point, energy_axis_GHz, sigma_GHz=1.0, class_index=None):
    """One ground state: plain DoS, weighted DoS rho_V (class-averaged, or one class) and the matrix-element weight W = rho_V / rho_DoS."""
    rho_V, rho_dos = weighted_dos(point, energy_axis_GHz, sigma_GHz)
    rv = rho_V.mean(axis=0) if class_index is None else rho_V[class_index]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a0.plot(energy_axis_GHz, rho_dos / rho_dos.max(), 'k', label='plain DoS (normalised)')
    a0.plot(energy_axis_GHz, rv / rv.max(), 'C1', label=r'weighted DoS $\rho_V$ (normalised)')
    a0.set_ylabel('relative weight'); a0.legend()
    with np.errstate(all='ignore'): W = np.where(rho_dos > 1e-6 * rho_dos.max(), rv / rho_dos, np.nan)
    a1.semilogy(energy_axis_GHz, W, 'C3'); a1.set_ylabel(r'$W = \rho_V/\rho_{\rm DoS}$'); a1.set_xlabel('magnon energy relative to the line (GHz)')
    a0.set_title(f"lambda = {np.mean(point.lam):.4f}, E_rel = {np.mean(point.Erel_K) * GHZ_PER_K:.2f} GHz (class mean)", fontsize=10)
    return fig, (a0, a1)

def plot_follow_summary(result):
    """Followed sweep: lowest magnon versus field (mean over directions and the lowest direction) and the powder magnetisation with its derivative."""
    s = follow_summary(result); fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6))
    a0.plot(s['fields_T'], s['wmin_mean'], 'C0', label='mean over directions'); a0.plot(s['fields_T'], s['wmin_min'], 'C1', label='lowest direction')
    a0.set_xlabel('applied field |B| (T)'); a0.set_ylabel('lowest magnon (GHz)'); a0.legend()
    a1.plot(s['fields_T'], s['M_par'], 'C2'); a1.set_xlabel('applied field |B| (T)'); a1.set_ylabel(r'powder moment along $B$ ($\mu_B$ / cell)')
    a1b = a1.twinx(); a1b.plot(s['fields_T'], np.gradient(s['M_par'], s['fields_T']), 'C3', lw=0.8); a1b.set_ylabel('dM/dB')
    return fig, (a0, a1)

def set_plot_style():
    """Serif fonts, usetex False (so no TeX installation is needed): the style of the original figures. Call once before plotting."""
    plt.rcParams.update({"text.usetex": False, "font.family": "serif"})
