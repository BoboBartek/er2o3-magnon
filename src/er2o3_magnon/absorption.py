"""Optical absorption sidebands (independent-boson model): sideband data, thermal factors, multi-magnon series, spectrum and onset."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from .constants import GHZ_PER_K
from .exciton import coupling_amplitudes, excited_ion_static


__all__ = ['SidebandPoint', 'compute_sideband_point', 'bose', 'multi_magnon_series', 'sideband_spectrum', 'sideband_onset']


# ---- Sideband data at one ground state: weights, line position and relaxation energy -----------------------------------------
# Everything the sideband needs at ONE ground state: frequencies, weights |V|^2/(hbar omega)^2, line-shift ingredients
@dataclass
class SidebandPoint:
    classes: np.ndarray       # (n_R,) excited C3i classes
    nu_GHz: np.ndarray        # (n_k, Z) magnon frequencies nu_n(k)
    weight: np.ndarray        # (n_R, n_k, Z) |V_n(k)|^2 / (hbar omega_n(k))^2   (dimensionless; its k-average sum is lambda)
    dE0_K: np.ndarray         # (n_R,) static shift of the exciton energy
    Erel_K: np.ndarray        # (n_R,) relaxation energy  <sum_n |V_n|^2 / hbar omega_n>_k

    @property
    # lambda = total weight of the one-magnon sideband relative to the principal line (first order)
    def lam(self):            # Huang-Rhys-like coupling = sideband-to-line area ratio (first order), per excited class
        return self.weight.sum(axis=2).mean(axis=1)

    @property
    # Position of the principal line relative to the bare transition: (dE0 - Erel)/h
    def nu_zpl_GHz(self):     # principal-line position relative to the bare transition: (dE0 - Erel)/h
        return (self.dE0_K - self.Erel_K) * GHZ_PER_K

# Single pass over the k grid: energies, couplings and sums. NOTE: cost is dominated by the eigenproblems (about 7 s on the 8^3 grid)
def compute_sideband_point(X, k_vecs, classes=None):
    """Loops over the k-grid once: magnon energies, couplings V_n(k) of every excited class, and the derived dE0, Erel."""
    classes = X.excited_classes if classes is None else np.asarray(classes)
    static = {r: excited_ion_static(X, r) for r in classes}  # k-independent part (dE0, f_R), computed once per class
    nu = np.empty((len(k_vecs), X.magnon.Z)); wgt = np.empty((len(classes), len(k_vecs), X.magnon.Z)); erel = np.zeros(len(classes))
    for ik, k in enumerate(k_vecs):
        w, V = coupling_amplitudes(X, k, classes, static)
        # |x_nk|^2 N_c = |V|^2/(hbar w)^2 and E_rel = <sum_n |V|^2/hbar w>_k
        nu[ik] = w * GHZ_PER_K; wgt[:, ik] = np.abs(V)**2 / w**2; erel += (np.abs(V)**2 / w).sum(axis=1)
    return SidebandPoint(classes, nu, wgt, np.array([static[r][0] for r in classes]), erel / len(k_vecs))

# ---- Sideband spectrum: thermal factors, line shifts and the weight ----------------------------------
# Bose occupation of a magnon of frequency nu; zero at T = 0
def bose(nu_GHz, temperature_K):
    """Bose occupation of a magnon of frequency nu (GHz); 0 at T = 0."""
    if temperature_K <= 0: return np.zeros_like(nu_GHz, float)
    with np.errstate(over='ignore'):
        return 1.0 / np.expm1(np.maximum(nu_GHz, 1e-9) / GHZ_PER_K / temperature_K)  # nbar = 1/(e^{h nu/k_B T} - 1); the floor avoids 1/0 at nu = 0

# Exact independent-boson sideband with any number of magnons. NOTE: needs rho_V up to the TOP of the magnon spectrum (cutoff above the band top), otherwise high-order terms are truncated
def multi_magnon_series(rho_V, energy_axis_GHz, temperature_K=0.0, max_order=3):
    """Exact independent-boson sideband, all numbers of created/annihilated magnons:
        A_sb(Omega) = exp(-lambda_T) * sum_{m=1}^{max_order} R^{*m}(Omega) / m!,
        R(Omega) = [nbar(|Omega|) + Theta(Omega)] rho_V(|Omega|),   lambda_T = integral of R  (= sum_p |x_p|^2 (2 nbar_p + 1)).
    A term m is the sum over every way of changing the occupations of any modes by a total of m quanta (Delta_p = M_p - N_p:
    several quanta in one mode and one quantum in each of several modes alike); the 1/m! counts each set of modes once.
    rho_V: (n_E,) one-sided weighted DoS on energy_axis_GHz (uniform, starting at 0, ideally reaching the top of the magnon spectrum).
    Returns a list [(Omega_m (GHz), term_m)] for m = 1 .. max_order, each already multiplied by exp(-lambda_T)."""

    # Self-convolutions are done with FFTs
    from math import factorial

    # Uniform grid spacing: the convolution integrals become sums times h
    h = energy_axis_GHz[1] - energy_axis_GHz[0]; nb = bose(energy_axis_GHz, temperature_K)

    pos = (nb + 1.0) * rho_V  # Stokes side: (nbar + 1) rho_V(Omega), Omega > 0
    # anti-Stokes side nbar rho_V(|Omega|) mirrored to Omega < 0; i0 = index of Omega = 0

    if temperature_K > 0: R = np.concatenate([(nb * rho_V)[:0:-1], pos]); i0 = len(rho_V) - 1  # Omega from -W to +W

    else: R, i0 = pos, 0

    # cur holds R^{*m}, updated in the loop
    lam_T = R.sum() * h; pref = np.exp(-lam_T); cur = R.copy(); out = []  # lambda_T = integral of R = sum_p |x_p|^2 (2 nbar_p + 1); exp(-lambda_T) is the Debye-Waller-like factor
    for m in range(1, max_order + 1):
        if m > 1: cur = fftconvolve(cur, R) * h  # R^{*m}: m-fold convolution (FFT), the m-magnon term of exp(R(t))
        # the m-fold convolution starts at m times the lowest Omega of R
        out.append(((np.arange(len(cur)) - m * i0) * h, pref * cur / factorial(m)))
    return out

# Powder- and class-averaged spectrum on a detuning axis. Every (direction, class) enters with its own line position
def sideband_spectrum(points, detuning_axis_GHz, energy_axis_GHz, rho_V, temperature_K=0.0, align_line=False, multi_magnon=False, max_order=3):
    """Powder/class-averaged sideband spectrum A_sb(nu) on `detuning_axis_GHz`.
    points: list of SidebandPoint (one per field direction); rho_V: list of (n_R, n_E) arrays from weighted_dos, on the one-sided
    axis `energy_axis_GHz` (0..cutoff). Every (direction, excited class) contributes its own line at nu_ZPL.
    multi_magnon=False: one-magnon sideband to first order in lambda:  [nbar(|Omega|) + Theta(Omega)] rho_V(|Omega|), Omega = nu - nu_ZPL.
    multi_magnon=True : all orders up to max_order magnons (multi_magnon_series, includes exp(-lambda_T)); needs rho_V up to the top of the
                        magnon spectrum (cutoff_GHz of the sweep), and a detuning axis up to max_order times that to show the higher orders.
    align_line=False : detuning measured from the bare transition (194 THz): each (direction, class) is shifted by its own nu_ZPL.
    align_line=True  : detuning measured from each line's own ZPL (Omega itself): the shift is removed (what the plain DoS assumes)."""
    
    # Running sum and number of (direction, class) members
    A = np.zeros_like(detuning_axis_GHz, float); n = 0
    for pt, rv in zip(points, rho_V): # Loop over field directions and their corresponding weighted DoS arrays
        for i in range(len(pt.classes)): # Loop over excited classes within this field direction
            Om = detuning_axis_GHz if align_line else detuning_axis_GHz - pt.nu_zpl_GHz[i]  # Omega = detuning relative to the line's ZPL if not aligning lines
            if multi_magnon: # Use the multi-magnon series expansion for this class and add to the spectrum
                for Om_m, term in multi_magnon_series(rv[i], energy_axis_GHz, temperature_K, max_order): A += np.interp(Om, Om_m, term, left=0.0, right=0.0) # Interpolate each term of the multi-magnon series onto the detuning axis
            else:
                a = np.abs(Om); vals = np.interp(a, energy_axis_GHz, rv[i], left=0.0, right=0.0) # Interpolate the one-magnon DoS onto the absolute detuning axis
                A += np.where(Om > 0, bose(a, temperature_K) + 1.0, bose(a, temperature_K)) * vals  # [nbar(|Omega|) + Theta(Omega)] rho_V(|Omega|)
            n += 1
    return A / n  # equal weights over (direction, excited class)

# Edge of the Stokes (or anti-Stokes) side: the first point above `fraction` of the maximum
# NOTE: this is used to plot onset (default Stokes) vs. field to compare to measured sideband edges
def sideband_onset(detuning_axis_GHz, spectrum, fraction=0.05, side='stokes', min_peak=1e-6):
    """Detuning (GHz) of the sideband edge nearest the line: the first point where the spectrum exceeds `fraction` of its maximum on the
    chosen side ('stokes': Omega > 0, 'anti': Omega < 0); nan if the spectrum there never exceeds min_peak (no sideband on that side)."""
    sel = detuning_axis_GHz > 0 if side == 'stokes' else detuning_axis_GHz < 0
    ax, sp = detuning_axis_GHz[sel], spectrum[sel] # Select the portion of the detuning axis and spectrum corresponding to the chosen side
    if sp.max() < min_peak: return np.nan # Return NaN if the spectrum never exceeds the minimum peak threshold on this side
    hit = np.where(sp >= fraction * sp.max())[0] # Indices where the spectrum exceeds the fraction of its maximum on this side
    return np.nan if len(hit) == 0 else (ax[hit[0]] if side == 'stokes' else ax[hit[-1]]) # Return the detuning of the first (stokes) or last (anti-stokes) point exceeding the fraction of the maximum
