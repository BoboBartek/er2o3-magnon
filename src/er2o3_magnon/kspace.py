"""k grids, high-symmetry paths, band structures, the Gamma point and Gilbert damping."""

from dataclasses import dataclass
import numpy as np


__all__ = ['GAMMA_OFFSET', 'k_grid', 'band_energies', 'HIGH_SYMMETRY_POINTS', 'DEFAULT_PATH_LABELS', 'KPath', 'build_k_path',
           'BandStructure', 'compute_band_structure', 'energies_near_gamma', 'GAMMA_DIRECTION', 'gamma_point_energies', 'Damping',
           'compute_damping']


# Shared k-space utilities: one k grid, one band-energy routine, one Gaussian-broadened density of states.
GAMMA_OFFSET = 1e-4      # exact k = 0 is replaced by a tiny step of this size (fraction of 2 pi / L): the dipolar term is non-analytic there

def k_grid(cell_width, points_per_axis=8, kind='shifted'):
    """k points (1/Angstrom) of a uniform grid over the first Brillouin zone of the cubic cell.
    'shifted' (default): f = (i + 1/2)/n - 1/2 in each reciprocal direction (n even). It never contains Gamma and is exactly closed under sign changes
        and permutations of the components, i.e. under the cubic point group and k -> -k, which is what the 24-fold reduction of field directions needs.
    'gamma': Gamma-centred grid f = (i - n/2)/n; Gamma itself is replaced by a tiny step along [100] (the non-analytic dipolar term makes exact k = 0 ambiguous)."""
    zone = 2 * np.pi / cell_width
    if kind == 'gamma':
        f = (np.arange(points_per_axis) - points_per_axis // 2) / points_per_axis
        k = zone * np.array(np.meshgrid(f, f, f, indexing='ij')).reshape(3, -1).T
        k[np.all(k == 0, axis=1)] = GAMMA_OFFSET * zone * np.array([1.0, 0.0, 0.0])
        return k
    if kind != 'shifted' or points_per_axis % 2: raise ValueError("kind='shifted' needs an even points_per_axis (an odd grid would contain Gamma)")
    f = (np.arange(points_per_axis) + 0.5) / points_per_axis - 0.5
    return zone * np.array(np.meshgrid(f, f, f, indexing='ij')).reshape(3, -1).T

def band_energies(model, k_vecs):
    """Positive magnon energies (K) of a MagnonModel at every k, shape (n_k, n_bands). Raises LinAlgError if some H(k) is not positive definite,
    i.e. if the ground state used to build the model is not a local minimum."""
    return np.array([model.modes(k)['w'] for k in k_vecs])

# Special points of the simple-cubic Brillouin zone, in reduced coordinates (fractions of 2*pi/cell_width).
# Reduced coordinates of the special points of the simple-cubic zone in units of 2*pi/L
HIGH_SYMMETRY_POINTS = {'Γ': (0.0, 0.0, 0.0),    # zone centre
                        'X': (0.5, 0.0, 0.0),    # centre of a zone face
                        'M': (0.5, 0.5, 0.0),    # middle of a zone edge
                        'R': (0.5, 0.5, 0.5)}    # zone corner

DEFAULT_PATH_LABELS = ('Γ', 'X', 'M', 'Γ', 'R', 'X')

# ---- k-space paths and grids --------------------------------------------------------------------------------------------------------
# A path through k-space: the k vectors, the cumulative distance (horizontal axis) and the tick marks
@dataclass
class KPath:
    k_vectors: np.ndarray       # (n_k, 3) wave vectors in 1/Angstrom
    distance: np.ndarray        # (n_k,) cumulative distance along the path in 1/Angstrom (horizontal axis of the plot)
    tick_distance: np.ndarray   # position of each high-symmetry point along that axis
    tick_labels: list           # names of the high-symmetry points, in the order visited

# Straight segments between consecutive special points (the last point is included)
def build_k_path(cell_width, labels=DEFAULT_PATH_LABELS, points_per_segment=40):
    """k-points on straight segments joining consecutive high-symmetry points (the last point is included)."""
    # reduced coordinate 1 <-> k = 2*pi/L
    zone_unit = 2 * np.pi / cell_width                        # reduced coordinate 1  <->  k = 2*pi/L
    corners = [zone_unit * np.array(HIGH_SYMMETRY_POINTS[name]) for name in labels]
    k_vectors, distance, tick_distance = [], [], [0.0]
    # One straight segment per pair of consecutive special points
    for start, end in zip(corners[:-1], corners[1:]):
        segment = end - start
        length = np.linalg.norm(segment)
        for fraction in np.linspace(0.0, 1.0, points_per_segment, endpoint=False):
            k = start + fraction * segment
            # NOTE: Gamma itself is skipped because the dipolar term is non-analytic there; step slightly along the outgoing direction instead
            if np.linalg.norm(k) == 0.0:                      # exactly at Γ: step slightly along the outgoing direction
                k = GAMMA_OFFSET * zone_unit * segment / length
            k_vectors.append(k)
            distance.append(tick_distance[-1] + fraction * length)
        tick_distance.append(tick_distance[-1] + length)
    last = corners[-1] if np.linalg.norm(corners[-1]) > 0 else -GAMMA_OFFSET * zone_unit * segment / length
    k_vectors.append(last)
    distance.append(tick_distance[-1])
    return KPath(np.array(k_vectors), np.array(distance), np.array(tick_distance), list(labels))

# ---- dispersion ---------------------------------------------------------------------------------------------------------------------
# Bands along a path at +k and at -k (they differ if the state is not reciprocal)
@dataclass
class BandStructure:
    k_path: KPath
    energy_plus_k: np.ndarray     # (n_k, n_bands) hbar*omega(+k) in K
    energy_minus_k: np.ndarray    # (n_k, n_bands) hbar*omega(-k) in K

    @property
    # Diagnostic: exactly zero for reciprocal states; nonzero values signal a state without a k -> -k symmetry
    def plus_minus_asymmetry(self):
        """Largest |omega(k) - omega(-k)| (K); zero if the bands are symmetric under k -> -k."""
        return np.abs(self.energy_plus_k - self.energy_minus_k).max()

# One eigenproblem per k point (twice: +k and -k)
def compute_band_structure(magnon_model, k_path):
    """Magnon energies at +k and -k for every k-point of the path (raises if H(k) is not positive definite)."""
    energy_plus_k = np.array([magnon_model.modes(k)['w'] for k in k_path.k_vectors])
    energy_minus_k = np.array([magnon_model.modes(-k)['w'] for k in k_path.k_vectors])  # -k separately: the spectrum need not be reciprocal
    return BandStructure(k_path, energy_plus_k, energy_minus_k)

# NOTE: the limit k -> 0 depends on the direction (non-analytic dipolar term); this function exposes the spread
def energies_near_gamma(magnon_model, cell_width, directions=((1, 0, 0), (1, 1, 0), (1, 1, 1)), step=1e-5):
    """Lowest and highest band as k -> 0 along several directions (they differ because the dipolar term is non-analytic at Γ)."""
    zone_unit = 2 * np.pi / cell_width
    limits = {}
    for direction in directions:
        energies = magnon_model.modes(step * zone_unit * np.array(direction, float))['w']  # approach k -> 0 along `direction`: the G = 0 term gives N = k_hat k_hat^T
        limits[tuple(direction)] = (energies.min(), energies.max())
    return limits

GAMMA_DIRECTION = (1.0, 0.0, 0.0)    # direction of the tiny k that stands in for k = 0 (same as the first step of the Γ -> X path)

# NOTE: 'k = 0' here means a tiny k along [100]; it is NOT the exact k = 0 of modes(np.zeros(3)). The two agree except for modes with a net oscillating moment
def gamma_point_energies(magnon_model, cell_width, direction=GAMMA_DIRECTION, step=GAMMA_OFFSET):
    """The 32 positive-frequency magnon energies (K, ascending) at k = 0, taken at the tiny wave VECTOR
    k = step * (2*pi/cell_width) * direction, exactly the way compute_band_structure takes its energies_plus_k.
    (The dipolar term is non-analytic at k = 0, so a small displacement along a fixed direction is used; k must be a 3-vector.)"""
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    k = step * (2 * np.pi / cell_width) * direction
    return magnon_model.modes(k)['w']

# ---- damping ------------------------------------------------------------------------------------------------------------------------
# Decay rates and the 'enhancement' Gamma/(alpha*omega) along a path
@dataclass
class Damping:
    gilbert_alpha: float
    decay_rate: np.ndarray        # (n_k, n_bands) Gamma = -Im(hbar*omega), K
    enhancement: np.ndarray       # (n_k, n_bands) Gamma / (alpha * hbar*omega); 1 for circular precession, > 1 for elliptical

# Uses the damped solver at each k; the enhancement is almost independent of alpha for small alpha, so the default alpha = 0.01 is only a probe
def compute_damping(magnon_model, k_path, gilbert_alpha=0.01):
    """Decay rate of every mode along the path for Gilbert damping alpha (the enhancement is almost independent of alpha for small alpha)."""
    results = [magnon_model.modes(k, alpha=gilbert_alpha) for k in k_path.k_vectors]  # damped solver: complex eigenvalues hbar(omega' - i Gamma)
    energy = np.array([r['w'] for r in results])
    decay_rate = np.array([r['Gamma'] for r in results])
    return Damping(gilbert_alpha, decay_rate, decay_rate / (gilbert_alpha * energy))  # enhancement Gamma/(alpha omega): 1 for circular precession, (a+b)/(2 sqrt(ab)) for H = diag(a, b)
