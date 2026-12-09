"""Comparison with measured photoluminescence-excitation sidebands."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from .constants import trapezoid
from .powder import onset_vs_field


__all__ = ['DATA_FILE', 'load_measured_ple', 'MEASURED_SIDEBAND_WINDOW_GHZ', 'MEASURED_ONSET_GHZ',
           'MEASURED_ACTIVATION_GHZ', 'measured_sideband', 'measured_sideband_density', 'sideband_metrics', 'measured_metrics',
           'onset_table']


# ---- Measured zero-field sideband and the scores used to compare spectra with it ------------------------------------
# PLE intensity (normalised) versus detuning from the principal line, digitised from a high-resolution rendering of the published figure (axis ticks calibrated;
# accuracy about 0.3 GHz and 0.01 in intensity). It is the PLE, not the absorption. The wing of the principal line under the sideband is removed with a
# straight line (0.123 at 60 GHz to 0.064 at 100 GHz, 0.062 beyond, 0.123 below 60 GHz), which is a choice, not a measurement.
# The digitised data live in data/measured_ple_fig1d.csv at the root of the repository (two columns: detuning in GHz, PLE intensity).
# They are loaded on first use, so the rest of the package works without the file; pass another path to load_measured_ple if needed.
DATA_FILE = Path(__file__).resolve().parents[2] / 'data' / 'measured_ple_fig1d.csv'


@lru_cache(maxsize=None)
def load_measured_ple(path=None):
    """(detuning axis in GHz, PLE intensity) of the digitised zero-field PLE, read from data/measured_ple_fig1d.csv (or from `path`)."""
    path = DATA_FILE if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: the measured PLE is read from data/measured_ple_fig1d.csv of the repository; '
                                'pass the location of that file as load_measured_ple(path) if the package is not used from a clone')
    gd, y = np.loadtxt(path, delimiter=',', comments='#', unpack=True)
    gd.flags.writeable = y.flags.writeable = False
    return gd, y

# Shaded sideband window of the measured figure
MEASURED_SIDEBAND_WINDOW_GHZ = (63.2, 96.5)                                    # shaded sideband band of Fig. 1d

MEASURED_ONSET_GHZ = {0.0: 63.3, 0.2: 44.6}                                    # sideband onset at 0 and 200 mT

MEASURED_ACTIVATION_GHZ = {0.0: (52.6, 0.9), 0.1: (44.2, 2.2), 0.2: (36.0, 8.0)}   # thermal activation energy Delta/h and its uncertainty

# Measured zero-field PLE on any axis, optionally background-subtracted and normalised to its maximum.
# NOTE: the straight-line background is a modelling choice, not a measurement
def measured_sideband(axis_GHz, subtract_background=True):
    """Measured zero-field PLE on axis_GHz (0 outside the digitised range 55-125 GHz), normalised to its maximum when the background is subtracted."""
    gd, y = load_measured_ple()
    # Subtract the straight-line wing of the principal line under the sideband (a choice, not a measurement)
    if subtract_background:
        # straight-line wing of the principal line (a modelling choice, see header)
        base = np.where(gd <= 100, 0.123 + (0.064 - 0.123) * (gd - 60) / 40.0, 0.062); base = np.where(gd < 60, 0.123, base); y = np.clip(y - base, 0, None)
    # Interpolate onto the requested axis; zero outside the digitised range and below 55 GHz
    out = np.interp(axis_GHz, gd, np.where(gd < 55, 0.0, y), left=0.0, right=0.0)
    return out / out.max() if subtract_background else out

# Unit-area version restricted to 55-100 GHz: the reference of the overlap score
def measured_sideband_density(axis_GHz):
    """Measured sideband restricted to 55-100 GHz and normalised to unit area: the reference of the overlap score."""
    # Restrict to 55-100 GHz and normalise to unit area
    axis_GHz = np.asarray(axis_GHz, float); d = np.where((axis_GHz < 55) | (axis_GHz > 100), 0.0, measured_sideband(axis_GHz)); return d / trapezoid(d, axis_GHz)

# Scalar scores of a spectrum: onset, 5-95% span, peaks, and overlap with the measured band (1 means identical shape)
def sideband_metrics(axis_GHz, spectrum, prominence=0.05):
    """Scores of a sideband spectrum (weight per GHz on axis_GHz): 'onset' (first point above 5% of the maximum), 'p5' / 'p95' / 'span' (5-95% of the weight),
    'n_peaks' and 'peaks' (prominence > 5% of the maximum) and 'overlap' with the measured band (1 = identical)."""
    # Cumulative weight, used to read off the 5% and 95% points
    # Peaks with prominence above 5% of the maximum
    axis_GHz = np.asarray(axis_GHz, float); y = np.asarray(spectrum, float); cw = np.cumsum(y) / y.sum(); pk = find_peaks(y, prominence=prominence * y.max())[0]
    p5, p95 = axis_GHz[np.searchsorted(cw, 0.05)], axis_GHz[np.searchsorted(cw, 0.95)]  # 5% and 95% quantiles of the spectral weight
    return dict(onset=float(axis_GHz[np.where(y >= 0.05 * y.max())[0][0]]), p5=float(p5), p95=float(p95), span=float(p95 - p5), n_peaks=len(pk),
                peaks=[float(axis_GHz[i]) for i in pk], overlap=float(trapezoid(np.minimum(y / trapezoid(y, axis_GHz), measured_sideband_density(axis_GHz)), axis_GHz)))

# The same scores for the measured band itself
def measured_metrics(axis_GHz=None):
    """sideband_metrics of the measured band itself (onset 63.2, 5-95% span 66.2-93.2 GHz, peaks near 67.2, 74.0, 90.0, 94.5 GHz)."""
    axis_GHz = np.linspace(0.0, 300.0, 1201) if axis_GHz is None else axis_GHz; return sideband_metrics(axis_GHz, measured_sideband_density(axis_GHz))

def onset_table(result, measured_onset=None, measured_activation=None, **kw):
    """Print the sideband onset versus field next to measured values if given: measured_onset {B (T): onset (GHz)}, measured_activation {B (T): (energy, error) (GHz)}; returns the onsets (GHz)."""
    measured_onset = measured_onset or {}; measured_activation = measured_activation or {}
    B = result['fields_T']; onset = onset_vs_field(result, **kw)
    print('  B (T) | onset (GHz) | measured onset | activation energy (GHz)')
    for i, b in enumerate(B):
        meas = measured_onset.get(round(float(b), 3)); act = measured_activation.get(round(float(b), 3))
        print(f'  {b:5.3f} | {onset[i]:11.1f} | ' + f"{'' if meas is None else f'{meas:6.1f}':>14s} | " + ('' if act is None else f'{act[0]:.1f} +- {act[1]:.1f}'))
    return onset
