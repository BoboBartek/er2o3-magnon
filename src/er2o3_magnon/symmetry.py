"""Space-group operations of the structure and the symmetry classification of exchange bonds (BondSymmetry)."""

from itertools import permutations
from itertools import product
import numpy as np
from .constants import UEV_TO_K, _PERM_T
from .crystal import num_c3i, site_g_tensors
from .parameters import R_EX, SHELL_EDGES


__all__ = ['space_group_ops', 'BondSymmetry', 'bond_symmetry']


# --- Symmetry-allowed Anisotropic Exchange (bond-dependent tensors) ---
# Exchange between the J operators of two ions, projected onto the ground doublets (J_i -> (g_i / g_L) s_i
# For every bond b = (A, B, delta): H_ex = sum_b s_A^T [ g_A^T X_b g_B / g_L^2 ] s_B,        X_b = 3x3 exchange tensor (K).
# Here X_b may be any tensor the Ia-3 symmetry allows: bonds are grouped into symmetry classes (orbits of the 48 operations, bond reversal included)
# allowed tensors of each bond equivalence class follow the exchange tensor's stabilizer: X = R X R^T (note det(R) cancels) or X^T = R X R^T if the operation reverses the bond), 
# and the tensor given for one representative bond is projected onto that subspace and carried to every equivalent bond
# by X' = R X R^T (X'^T for reversed bonds). The model is symmetric and Hermitian by construction.

# ======================================================================================================================================================
# THE INPUT: `spec`
# `spec` is a plain Python dict that you write by hand (or build with spec_from / isotropic_spec). It says what the exchange is for each symmetry class of
# bonds; everything else in this cell (symmetry classes, projection, a tensor for every bond) is derived from it.

# Structure
#   spec = {'classes': {c: recipe, ...}}
#   c is the bond-class number (0, 1, ... as printed by exchange_bond_table; the numbering depends on R_ex). The keys may be listed in any order and the dict
#   may be incomplete: a class that is not listed has zero exchange (NOT the scalar model's J_0). A class number that does not exist raises an error.
#
#   recipe = dict whose entries are ADDED to build the 3x3 exchange tensor X of the representative bond of class c (all optional, micro-eV, J > 0 AFM):
#       iso     : J * 1                                        ordinary Heisenberg exchange
#       pd      : J_pd * (1 - 3 r r^T)                         pseudo-dipolar (r = unit vector along the representative bond)
#       dm_vec  : D vector (3,)                                DM term D . (s_A x s_B), written as an antisymmetric matrix
#       dm      : D                                            DM along the one allowed direction (only if the class has exactly one)
#   Any other key raises an error: there are no pair-type lists such as 'C2-C2' and no arbitrary 'tensor' entry.
#   X is projected onto what the bond's own symmetry allows (a note is printed if part of it was forbidden), then carried to every other bond of
#   the class by X' = R X R^T (X'^T for the reversed bond), R being the operation that maps the representative onto that bond.
#
# Example (classes 1 and 2 are C2-C3i, class 0 is C3i-C3i, the others are C2-C2)
#   {'classes': {0: dict(iso=0.0), 1: dict(iso=0.784), 2: dict(iso=1.5), 3: dict(iso=0.0), 4: dict(iso=1.0), 5: dict(iso=0.0),
#                6: dict(iso=1.0, pd=-2.22), 7: dict(iso=1.0)}}
# ======================================================================================================================================================

# The cache keys are the structure (atom positions, site labels, cell width). The crystal constants (C3i_axes, C2_axes, g_C3i, g_C2, alpha) are fixed and
# not part of the keys: re-run this cell after editing them.
_OPS_CACHE = {}      # results of space_group_ops: one entry per structure; stores the symmetry operations for that structure

def space_group_ops(metadata, cell_width):
    """Operations (R, t, perm) of the structure: R a signed permutation matrix, t a translation (cell widths), perm[c] the class that class c is mapped onto.
    An operation is kept if it maps the class positions onto each other AND the local axes (g g^T of the Z1 g-tensors of the sites) consistently. 48 operations (Ia-3). Cached."""
    # preserving local axes is because R must also be a symmetry of the Hamiltonian (not just atom positions), whence we require R @ g_c g_c^T @ R.T = g_perm[c] g_perm[c].T for the local g-tensors.
    # this is equivalent to g_perm[c] * (R * s_c) = R * (g_c * s_c) i.e. moment of transformed spin at g(c) = rotated moment of original spin at c.

    # key for caching the space group operations for this structure
    # contains cell width, memory of all atom positions, and memory of class-site mapping... tuple structure & .tobytes() makes it hashable for caching (immutable key)
    key = (float(cell_width), metadata['all_pos'].tobytes(), metadata['class_site'].tobytes())

    if key in _OPS_CACHE: return _OPS_CACHE[key] # if the operations for this structure are already cached, return them

    # compute the space group operations for this structure if not cached
    gZ1 = site_g_tensors('Z1'); G = np.array([gZ1[s - 1] for s in metadata['class_site']]) # G: local g-tensors for each rep. atom (size (Num_cls, 3, 3))
    frac = (metadata['class_pos'] / cell_width) % 1.0 # wrap into [0, 1) to match to expected pos. of representative ion
    def find(f): # finds the index of the class whose representative position is closest to f (in fractional coordinates)
        d = np.linalg.norm((frac - f + 0.5) % 1.0 - 0.5, axis=1); i = int(np.argmin(d))
        return i if d[i] < 1e-4 else None
    ops = []

    # iterate over all possible permutations + inversions of (x, y, z) (6 x 8 = 48 operations expected for Ia-3)
    # these are all possible candidates because R must send the crystallographic basis onto itself (up to permutation and inversion)
    for p in permutations(range(3)): 
        for sg in product((1, -1), repeat=3): 
            R = np.zeros((3, 3)); R[range(3), p] = sg # sets R[i, p[i]] = sg[i] for i in range(3)
            # iterate over all possible translations by 1/4 along each axis (4 x 4 x 4 = 64 possibilities)
            # expect to find translation (1/2, 1/2, 1/2) to center atom for body-centered Ia-3, i.e. t = (2, 2, 2), as well as trivial (0, 0, 0)
            for t in product(range(4), repeat=3):
                perm = [find((R @ frac[c] + np.array(t) / 4) % 1.0) for c in range(len(frac))] # find the corresponding class index for each transformed representative position
                if None in perm: continue
                if all(np.allclose(R @ G[c] @ G[c].T @ R.T, G[j] @ G[j].T, atol=1e-6) for c, j in enumerate(perm)): # check if the transformed g-tensors match the target g-tensors for the permutation
                    ops.append((R, np.array(t) / 4, perm)) # store operation (rotation + translation) and (c --> perm[c]) class mapping
    if len(ops) != 48: print(f'note: {len(ops)} space-group operations found (48 expected for Ia-3)')
    _OPS_CACHE[key] = ops
    return ops

_BONDS_CACHE = {}    # results of bond_symmetry: one entry per structure and R_ex; stores the BondSymmetry objects for each structure and R_ex

_PROJECTION_NOTES = set() # remembers 'forbidden by symmetry' warnings so validation steps do not repeatedly report the same issue

# Dzyaloshinskii-Moriya (DM) interaction
# NOTE: for exchange, X_AB = X_BA^T but not necessary that X_AB = X_AB^T so decomposes into isotropic (1) + symmetric traceless (5) + antisymmetric (3) components
# Antisymmetric exchange favors orthogonal/canted spin alignment, not collinear (anti)ferromagnetic alignment.
def _levi(v): 
    """Antisymmetric A that satisfies s_A^T A s_B = v . (s_A x s_B)."""
    return np.array([[0, v[2], -v[1]], [-v[2], 0, v[0]], [v[1], -v[0], 0]], float)

# Functions: lists every exchange bond in cubic cell, sorts bonds into symmetry classes, and builds, 
# for each class, the projectors onto the symmetry-allowed J-space tensors
class BondSymmetry:
    """Exchange bonds (A, B, delta) with 0 < |delta| <= R_ex (every ordered bond of every class representative, periodic images included), their symmetry
    classes and the projectors onto the symmetry-allowed J-space tensors of each class."""
    def __init__(self, metadata, cell_width, R_ex=R_EX, tol=1e-3):
        # self.reps stores the representative positions (Num_cls, 3) for each class, self.L the cell width
        self.reps, self.L = metadata['class_pos'], cell_width

        self.type = np.where(np.asarray(metadata['class_site']) <= num_c3i, 'C3i', 'C2') # assign type 'C3i' or 'C2' to each class, necessary to specify superexchange path
        Z = len(self.reps); cells = np.array(list(np.ndindex(3, 3, 3))) - 1 # generate all periodic image offsets within a 3x3x3 supercell centered at the origin i.e. {-1, 0, 1}^3
        A, B, D = [], [], []
        for i in range(Z): # loop through pairs of classes
            for j in range(Z):
                d = self.reps[j] + cells * cell_width - self.reps[i]; r = np.linalg.norm(d, axis=1) # vectors (and mags thereof) from rep. class i to all periodic images of rep. class j
                # NOTE: one shell is sufficient to capture all bonds within the cutoff R_ex, may not be true for crystals with stronger superexchange interactions
                for dv in d[(r > 1e-9) & (r <= R_ex + tol)]: # store ALL bonds (A, B, delta_AB) within the cutoff (R_EX = 5.45 A contains all NN & next-NN bonds)
                    # NOTE: bonds enter twice as (i, j, delta), (j, i -delta)
                    A.append(i); B.append(j); D.append(dv)
        self.A, self.B, self.D = np.array(A), np.array(B), np.array(D) # store bonds into class attributes
        self.r = np.linalg.norm(self.D, axis=1) # store bond lengths for each bond into class attributes
        self.index = {(i, j, tuple(np.round(d, 3))): n for n, (i, j, d) in enumerate(zip(A, B, D))} # map from (i, j, delta) to bond index n for quick lookup
        self.ops = space_group_ops(metadata, cell_width) # store space group operations (R, t, perm) for later use in bond classification
        self._classify() # fetches symmetry operations and runs the classification

    def _find(self, i, j, d): # find the bond index corresponding to (i, j, d) if it exists, else return None
        return self.index.get((i, j, tuple(np.round(d, 3))))

    def _classify(self): 
        # symmetry operation maps bond onto bonds, classify bonds into symmetry-equivalent classes (exchange tensors MUST be related appropriately)
        nb = len(self.A); self.cls = np.full(nb, -1); self.map = [None] * nb            # cls[n] = class of bond n, -1 = unassigned; map[n] = (R, reversed): bond n = image of its class representative
        self.rep, groups = [], [] # rep[c] = bond no. of class c's representative, groups[c] = list of stabilizing operations for rep. of class c
        for n in range(nb):
            if self.cls[n] >= 0: continue # first unclassified index starts a new class
            c = len(self.rep); self.rep.append(n); stab = []
            a0, b0, d0 = self.A[n], self.B[n], self.D[n] # first bond becomes 'representative' of a new class

            # loop over all symmetry operations and classify bonds into the current class if they are images of the representative bond
            for R, t, perm in self.ops: # loop over all symmetry operations (rotation R, translation t, permutation perm)
                for rev in (False, True): # consider both the original and reversed bond directions
                    i, j, d = (perm[a0], perm[b0], R @ d0) if not rev else (perm[b0], perm[a0], -(R @ d0))
                    m = self._find(i, j, d)
                    if m is None: # image must be a listed bond, else list of bonds not closed under symmetry
                        # this can occur of R_ex is not large enough to include all bonds in the system
                        raise RuntimeError('bond image not found (R_ex cuts through a shell?)') 
                    if self.cls[m] < 0: self.cls[m] = c; self.map[m] = (R, rev) # assign bond m to class c (if unassigned) and store the mapping (R, rev) that generates m from its representative
                    if m == n: stab.append((R, rev)) # image is representative itself --> (R, rev) a stabilizer. 
                    # NOTE: the stabilizers of a bond represent its local site symmetry, and control how much freedom the exchange tensor has.
            groups.append(stab)
        self.ncls = len(self.rep) # number of symmetry-equivalent bond classes

        # Builds projectors. np.kron(R, R) 9x9 matrix sending vec(X) -> vec(R X R^T) w/ PERM_T accounting for bond reversal.
        # NOTE: X must be fixed under R, so vec(X) MUST lie in the eigenspace of np.kron(R, R) with eigenvalue 1.
        # X = R X R^T <--> vec(X) = np.kron(R, R) vec(X), using row-major vectorization x_(3a+b) = X_ab
        self.P = [np.mean([(_PERM_T if rev else np.eye(9)) @ np.kron(R, R) for R, rev in stab], axis=0) for stab in groups]

    def allowed(self, c):
        """(number of symmetric parameters, number of DM components, orthonormal basis of the allowed DM vectors) of class c."""
        P = self.P[c] # projector for representative of class c
        S = 0.5 * (np.eye(9) + _PERM_T); As = 0.5 * (np.eye(9) - _PERM_T) # projectors onto symmetric & antisymmetric components; S(vec(X)) = vec(0.5 * (X + X.T)), As(vec(X)) = vec(0.5 * (X - X.T))

        # NOTE: P @ S: projector onto symmetry-allowed AND symmetric tensors, P @ As: projector onto symmetry-allowed AND antisymmetric tensors for rep. of class c
        # Can prove [P, S] = [P, As] = 0, i.e., P commutes with the symmetric and antisymmetric projectors, so PS and PAs are also projectors.
        # tr(P @ S) gives the dimension of the symmetry-allowed symmetric subspace, tr(P @ As) gives the dimension of the symmetry-allowed antisymmetric subspace.
        # NOTE: for another member b = g * rep, P --> M(g) P M(g)^T, where M(g) is the 9x9 matrix representing the action of g on 3x3 tensors, so considering only the rep. is sufficient.
        ns, na = int(round(np.trace(P @ S))), int(round(np.trace(P @ As)))
        vecs = []

        # build the allowed part of any antisymmetric tensor
        for e in np.eye(3): # _levi(e) are a basis for antisymmetric 3x3 matrices, so loop over Cartesian directions
            Xa = (P @ _levi(e).ravel()).reshape(3, 3) 
            Xa = 0.5 * (Xa - Xa.T)
            vecs.append([Xa[1, 2], Xa[2, 0], Xa[0, 1]]) # this gives the columns of 3x3 orthogonal projector onto space spanned by allowed DM directions for antisymmetric exchange tensors

        # three recovered vecs span allowed DM directions, SVD gives orthonormal basis, first na columns form the orthonormal basis of the allowed DM vectors.
        U = np.linalg.svd(np.array(vecs).T)[0]
        return ns, na, (U[:, :na].T if na else np.zeros((0, 3))) # na x 3 array of basis rows for DM vectors to construct na allowed antisymmetric exchange tensors for bond representative of class c

    def basis(self, c):
        """Orthonormal basis (n_s + n_a, 3, 3) of the symmetry-allowed tensors of class c (Frobenius product, micro-eV): the free exchange parameters of the class.
        P_c is an orthogonal projector, so the first n_s + n_a left singular vectors span its range; the basis is cached so it is the same on every call."""
        if not hasattr(self, '_basis'): self._basis = {}
        if c not in self._basis:
            U = np.linalg.svd(self.P[c])[0]; r = int(round(np.trace(self.P[c])))
            self._basis[c] = U[:, :r].T.reshape(r, 3, 3)
        return self._basis[c]



# --- Functions That Build The Exchange Interaction ---

    def shell(self, c):
        # return the shell index of the representative bond of class c
        """Shell index 0 (~3.5 A), 1 (~4.0 A), 2 (~5.3 A) of class c, from SHELL_EDGES (bonds beyond the last edge count as shell 2)."""
        return int(np.searchsorted(SHELL_EDGES, self.r[self.rep[c]]))

    def pair(self, c):
        # returns bond identifiers: bond index, classes of atoms A & B forming the bond, and bond type (C2-C2, C2-C3i, or C3i-C3i, never C3i-C2)
        n = self.rep[c]; return '-'.join(sorted([self.type[self.A[n]], self.type[self.B[n]]], key=lambda s: s != 'C2'))

    def table(self):
        print(' class  pair      shell  r (A)   bonds/cell  sym. params  DM comps  representative delta (A)')
        for c in range(self.ncls):
            ns, na, _ = self.allowed(c); n = self.rep[c]
            print(f'  {c:3d}   {self.pair(c):8s}  {self.shell(c) + 1:3d}   {self.r[n]:6.3f}   {np.sum(self.cls == c) / 2:8.1f}     {ns:3d}        {na:2d}     {np.round(self.D[n], 3)}')
        print('  (isotropic J is one of the symmetric parameters, the pseudo-dipolar term another)')

    def class_tensor(self, c, entry, warn=True):
        """J-space tensor (micro-eV) of the representative bond of class c, projected onto the allowed subspace."""

        unknown = set(entry) - {'iso', 'pd', 'dm', 'dm_vec', 'basis'} # check that entry only contains allowed keys
        if unknown: raise ValueError(f"class {c}: unknown recipe key(s) {sorted(unknown)}; the allowed keys are 'iso', 'pd', 'dm', 'dm_vec' and 'basis'")

        n = self.rep[c]; rh = self.D[n] / self.r[n]; X = np.zeros((3, 3)) # bond index of class rep., unit vector along the bond, and initial zero tensor
        X += entry.get('iso', 0.0) * np.eye(3) + entry.get('pd', 0.0) * (np.eye(3) - 3 * np.outer(rh, rh)) # isotropic and symmetric traceless (pseudo-dipolar) components

        ns, na, dmb = self.allowed(c) # number of symmetric parameters, number of allowed DM components, and DM basis for class c

        # add antisymmetric (Dzyaloshinskii-Moriya) component if specified
        if 'dm' in entry: # when only one component exists
            if na != 1: raise ValueError(f'class {c}: DM has {na} allowed components; give dm_vec instead of dm')
            X += _levi(entry['dm'] * dmb[0])
        if 'dm_vec' in entry: X += _levi(np.asarray(entry['dm_vec'], float)) # full DM vector specified (na != 1)

        # full parametrization: coefficients (micro-eV) along the orthonormal basis of ALL allowed tensors (ns + na of them), self.basis(c)
        if 'basis' in entry:
            B = self.basis(c); th = np.asarray(entry['basis'], float)
            if th.shape != (len(B),): raise ValueError(f'class {c}: basis needs {len(B)} coefficients (n_s + n_a), got {th.size}')
            X += np.tensordot(th, B, axes=1)

        Xp = (self.P[c] @ X.ravel()).reshape(3, 3) # projection onto the allowed subspace (a no-op for 'basis' coefficients)
        removed = np.abs(Xp - X).max() # maximum deviation removed by the projection
        if warn and removed > 1e-9 * max(1.0, np.abs(X).max()) and (c, round(removed, 9)) not in _PROJECTION_NOTES:
            _PROJECTION_NOTES.add((c, round(removed, 9)))
            print(f'  note: class {c}: part of the requested tensor is forbidden by symmetry and was removed (max {np.abs(Xp - X).max():.3g} micro-eV)')
        return Xp # returns the projected exchange tensor for the bond class representative

    def bond_tensors(self, spec):
        """J-space exchange tensor X_b (K) of every ordered bond, (n_bonds, 3, 3). spec = {'classes': {c: recipe}}; a class that is not listed has zero exchange."""
        extra = set(spec) - {'classes'} # check for unexpected keys in the spec dictionary (standardized to ['classes'])

        if extra: raise ValueError(f"spec must have the form {{'classes': {{c: recipe}}}}; unexpected key(s) {sorted(map(str, extra))}")
        classes = {int(k): v for k, v in spec.get('classes', {}).items()} # retrieve classes from spec dictionary ({} if no exchange specified)

        bad = sorted(set(classes) - set(range(self.ncls))) # report unknown bond classes
        if bad: raise ValueError(f'unknown bond class number(s) {bad}: this structure has classes 0..{self.ncls - 1} (see exchange_bond_table)')

        Xc = [self.class_tensor(c, classes.get(c, {})) * UEV_TO_K for c in range(self.ncls)]   # builds exchange tensor for each bond class representative
        X = np.zeros((len(self.A), 3, 3))
        for n in range(len(self.A)): # construct tensors for all other bonds based on identification (class no. & mapping from representative bond)
            R, rev = self.map[n]; Xn = R @ Xc[self.cls[n]] @ R.T; X[n] = Xn.T if rev else Xn
        return X

    def check_hermitian(self, X):
        """max |X_b - X_{reverse(b)}^T| (must vanish)."""
        return max(np.abs(X[n] - X[self._find(self.B[n], self.A[n], -self.D[n])].T).max() for n in range(len(self.A)))

# Cache for Bond Symmetry
# includes all structure info for finding space groups + R_ex which specifies the exchange interaction
def bond_symmetry(metadata, cell_width, R_ex=R_EX):
    # build BondSymmetry object once (for particular crystal & exchange metadata) and cache it for future use (avoids recomputation)
    """Cached BondSymmetry (it depends only on the structure and R_ex)."""

    key = (float(cell_width), float(R_ex), metadata['all_pos'].tobytes(), metadata['class_site'].tobytes()) # 'fingerprint' of everything the result depends on
    # NOTE: .tobytes() and float(...) are used to create a hashable key for caching purposes (array is mutable and cannot be used as a caching key)

    if key not in _BONDS_CACHE: _BONDS_CACHE[key] = BondSymmetry(metadata, cell_width, R_ex)
    return _BONDS_CACHE[key]
