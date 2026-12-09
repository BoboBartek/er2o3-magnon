"""Er2O3 crystal structure and single-ion data.

Bixbyite (space group Ia-3): the 32 Er ions of the cubic cell are 8 C3i + 24 C2 ions, grouped into 4 + 6 magnetically inequivalent
sites and 32 equivalence classes. Also the g tensors of the Z1 (ground) and Y1 (excited) Kramers doublets and the helpers that
flatten the classes into the arrays used throughout the model."""

from itertools import product
import numpy as np


__all__ = ['A_CELL', 'U_DISP', 'num_c3i', 'num_sites', 'nn_pos', 'site_positions', 'C2_DISPLACEMENT', 'displace_c2',
           'get_equivalence_classes', 'equivalence_classes', 'rotation_matrix_withzalong', 'rotate_a_matrixalong', 'rotate_matrix_about',
           'g_C3i', 'g_C2', 'C3i_axes', 'C2_axes', 'site_g_tensors', 'g_vec_Z1', 'g_vec_Y1', 'get_optimization_metadata']


# Crystal and interaction parameters
# Er2O3 is a bixbyite (space group Ia-3, cubic, 80 ions per conventional cell). The 32 Er ions form 8 C3i and 24 C2 ions; they are grouped into
# 4 + 6 magnetically inequivalent sites and 32 equivalence classes (periodic images of one ion form one class). The C2 ions are displaced from
# the ideal fcc positions along their own twofold axes (Wyckoff 24d, (u, 0, 1/4)); the displacement U_DISP is applied when the positions are built.
A_CELL = 10.550486         # cubic cell width, Angstrom

U_DISP = 0.032945          # displacement of every C2 ion along its own C2 axis, in cell widths

a = A_CELL / 4             # lattice unit, Angstrom (the cubic cell is 4a wide)

# Magnetically inequivalent sites of the crystal structure: sites 1..num_c3i are C3i, num_c3i+1..num_sites are C2
num_c3i, num_sites = 4, 10

# For each pair of sites, list the separation vectors to NN sites (Angstroms)
# 0-3: C3i sites, 4-9: C2 sites. The tensor is symmetric; None = no NNs of that type.
# The six face-diagonal bond vectors of the IDEAL (undisplaced) fcc C2 positions, length a*sqrt(2).
# NOTE: the real nearest-neighbour distances 3.49 / 3.98 A only appear after the C2 atoms are displaced (U_DISP, next cells)
XZ, XZ_, XY, XY_, YZ, YZ_ = [a, 0, a], [a, 0, -a], [a, a, 0], [a, -a, 0], [0, a, a], [0, a, -a]

# Reverse a bond vector
neg = lambda v: [-x for x in v]

# A C3i-C2 contact together with its reverse
pair = lambda v: [v, neg(v)]                  # C3i-C2 bonds: +v, -v

# A C2-C2 contact: two bond vectors in one plane and their reverses
quad = lambda v, w: [v, w, neg(w), neg(v)]    # C2-C2 bonds: four vectors in one plane

# nn_pos[i, j] = list of bond vectors from a site-i atom to its nearest site-j neighbours (None if none). Sites 0-3 are C3i, 4-9 are C2
nn_pos = np.empty((num_sites, num_sites), dtype=object)

# Row = C3i site 1..4, column = C2 site 5..10. The signs differ between rows because the four C3i sublattices have different <111> axes
c3i_to_c2 = [[XZ,  XZ_, XY,  XY_, YZ,  YZ_],   # site 1 -> sites 5..10
             [XZ_, XZ,  XY,  XY_, YZ_, YZ ],   # site 2
             [XZ_, XZ,  XY_, XY,  YZ,  YZ_],   # site 3
             [XZ,  XZ_, XY_, XY,  YZ_, YZ ]]   # site 4

# Fill the table symmetrically: nn_pos[i, j] = nn_pos[j, i] (the reverse bond list is stored in pair())
for i, row in enumerate(c3i_to_c2):
    for j, v in enumerate(row, start=num_c3i):
        nn_pos[i, j] = nn_pos[j, i] = pair(v)

# C2-C2 blocks: sites (5,6)-(7,8) in the yz plane, (5,6)-(9,10) in xy, (7,8)-(9,10) in xz
# C2-C2 blocks: C2 sublattices that share a plane are bonded within it
for (i0, j0), bonds in {(4, 6): quad(YZ, YZ_), (4, 8): quad(XY, XY_), (6, 8): quad(XZ, XZ_)}.items():
    for i, j in product((i0, i0 + 1), (j0, j0 + 1)):
        nn_pos[i, j] = nn_pos[j, i] = bonds

# Store Positions of Each Sublattice (sets: duplicates and ordering are irrelevant)
# b is half the cube edge; the cell is the cube [-b, b]^3
b = 2 * a  # half-width of the unit cell

# site label -> set of ideal positions (a set removes duplicates automatically)
site_positions = {str(s): set() for s in range(1, num_sites + 1)}

# C3i Sites 1-4
# C3i site 1: cube centre and the eight corners
site_positions['1'].update([(0, 0, 0)] + list(product((b, -b), repeat=3)))

# C3i sites 2-4: face centres / edge midpoints grouped by their <111> axis
site_positions['2'].update([(0, 0, -b), (0, 0, b), (b, b, 0), (b, -b, 0), (-b, b, 0), (-b, -b, 0)])

site_positions['3'].update([(b, 0, 0), (-b, 0, 0), (0, b, -b), (0, b, b), (0, -b, -b), (0, -b, b)])

site_positions['4'].update([(0, b, 0), (0, -b, 0), (b, 0, b), (b, 0, -b), (-b, 0, b), (-b, 0, -b)])

# C2 Sites 5-10: NNs of the C3i sites that lie inside the unit cell (|x|, |y|, |z| <= b); these are the ideal (undisplaced fcc) positions, displaced below
# Generate the C2 positions: each is a nearest-neighbour bond vector away from a C3i atom; keep those inside the closed cube
for i in range(num_c3i):
    for pos in site_positions[str(i + 1)]:
        for j in range(num_c3i, num_sites):
            for d in nn_pos[i, j]:
                neighbour = tuple(map(float, np.add(pos, d).tolist()))
                # Inside or on the surface of the cube
                if max(map(abs, neighbour)) <= b: # checks if the neighbour is within/on the unit cell
                    site_positions[str(j + 1)].add(neighbour)

# --- Structure: the 24 C2 Er atoms sit on the Ia-3 position 24d = (u, 0, 1/4), not on the ideal fcc sites ---
# Each C2 atom is displaced from its ideal site by U_DISP cell widths ALONG ITS OWN C2 AXIS; the sign of each displacement is fixed by the space group.
# Table: ideal position in cell widths (mod 1) -> (axis index of the C2 axis, sign). Taken from the full Er+O coordinate list of the published structure (Maleki & Flatte),
# whose 80 atoms are invariant under all 48 operations of Ia-3 (checked: site-symmetry orders 6, 2, 1 for the 8 C3i, 24 C2 and 48 O atoms).
# NOTE: keys are ideal positions modulo 1 in cell widths; values are (axis index of the displacement, sign).
# The sign table makes the structure invariant under all 48 operations of Ia-3 (checked against the full Er+O list)
C2_DISPLACEMENT = {(0.0, 0.25, 0.25): (2, 1), (0.0, 0.25, 0.75): (2, 1), (0.0, 0.75, 0.25): (2, -1), (0.0, 0.75, 0.75): (2, -1), (0.25, 0.0, 0.25): (0, 1), (0.25, 0.0, 0.75): (0, -1), (0.25, 0.25, 0.0): (1, 1), (0.25, 0.25, 0.5): (1, -1), (0.25, 0.5, 0.25): (0, -1), (0.25, 0.5, 0.75): (0, 1), (0.25, 0.75, 0.0): (1, 1), (0.25, 0.75, 0.5): (1, -1), (0.5, 0.25, 0.25): (2, -1), (0.5, 0.25, 0.75): (2, -1), (0.5, 0.75, 0.25): (2, 1), (0.5, 0.75, 0.75): (2, 1), (0.75, 0.0, 0.25): (0, 1), (0.75, 0.0, 0.75): (0, -1), (0.75, 0.25, 0.0): (1, -1), (0.75, 0.25, 0.5): (1, 1), (0.75, 0.5, 0.25): (0, -1), (0.75, 0.5, 0.75): (0, 1), (0.75, 0.75, 0.0): (1, -1), (0.75, 0.75, 0.5): (1, 1)}

# Move an ideal C2 position along its own twofold axis by U_DISP cell widths
def displace_c2(pos, cell_width=4 * a):
    """Ideal C2 position (Angstrom) -> real position. Periodic images (atoms on opposite faces) get the same displacement vector."""
    frac = np.asarray(pos, float) / cell_width
    # Quantise to quarter cell widths so floating-point noise cannot break the dictionary lookup; the modulo maps opposite faces onto one key
    key = tuple(float(v) for v in (np.round(frac * 4) / 4) % 1.0)
    axis, sign = C2_DISPLACEMENT[key]
    # NOTE: periodic images on opposite faces get the same displacement vector, so they still differ by exactly one cell width
    shifted = list(map(float, pos)); shifted[axis] += sign * U_DISP * cell_width
    return tuple(shifted)

# Apply the displacement to every C2 site (the C3i sites sit on high-symmetry points and do not move)
for s_ in range(num_c3i + 1, num_sites + 1):
    site_positions[str(s_)] = {displace_c2(p) for p in site_positions[str(s_)]}

# Two atoms of the same sublattice are equivalent if their coordinates differ by a unit-cell shift vector.
# This means that one atom, in a neighboring unit cell, occupies the same position as its equivalent atoms.
# This can only be true for atoms on corners, edges, or faces of the unit cell, assuming a cubic.

# All coordinates lie in [-b, b], so this only identifies atoms on opposite faces (-b ~ +b): group by that key.
# Group the atoms of one site into classes of periodic images
def get_equivalence_classes(site_coords):
    # key = canonical position (a coordinate of -b is replaced by +b); value = set of equivalent cube positions
    classes = {}
    for pos in site_coords:   # rounding makes the face test robust to floating-point noise (displaced atoms are no longer exact multiples of a)
        classes.setdefault(tuple(float(round(b if np.isclose(x, -b) else x, 6)) for x in pos), set()).add(pos)
    # One entry per physical ion; the length of each entry is that ion's multiplicity n_A in the cube
    return list(classes.values())

# A single cell is regarded as unit cell + all out-of-cell neighbours, so all interactions are internal to it
# NOTE: result is a dict site label -> list of classes, 32 classes in total (8 C3i, 24 C2)
equivalence_classes = {site: get_equivalence_classes(coords) for site, coords in site_positions.items()}  # 32 classes

# --- Rotations (g-tensors) ---
def rotation_matrix_withzalong(direc):
    """Rotation matrix whose rows are a basis (x', y', z') with z' along `direc`. Use only for the C3i g tensor (direc = a <111> direction)."""
    # Unit vector along the requested axis; it becomes the z axis of the rotated frame
    z = np.asarray(direc) / np.sqrt(np.sum(np.square(direc)))
    # Polar and azimuthal angles of that axis
    theta, phi = np.arccos(z[2]), np.arctan2(z[1], z[0])
    # A unit vector perpendicular to z (polar angle + 90 degrees, same azimuth).
    # NOTE: the in-plane direction is arbitrary. That is harmless for the C3i g tensor because g_x = g_y there, i.e. the tensor is
    # axially symmetric about its z axis; it would NOT be harmless for a tensor with three distinct principal values
    x = np.array([np.sin(theta + np.pi/2) * np.cos(phi), np.sin(theta + np.pi/2) * np.sin(phi), np.cos(theta + np.pi/2)])
    # Rows are (x', y', z') = a right-handed orthonormal triad written in crystal coordinates
    return np.array([x, np.cross(z, x), z])

def rotate_a_matrixalong(matrix, direc):
    """Express `matrix` (given in a frame with z along direc) in the crystal frame. C3i only."""
    # R maps crystal components to local components (R v), so R^T maps local -> crystal
    R = rotation_matrix_withzalong(direc)
    # g_crystal = R^T g_local R: a tensor that is diagonal in the local frame, written in crystal axes
    return R.T @ matrix @ R

def rotate_matrix_about(matrix, axis, phi):
    """R^T M R for an elementary rotation by phi about axis 'x', 'y' or 'z'."""
    # Elementary rotation by phi about one coordinate axis; used to tilt the C2 principal axes by +/- alpha
    c, s = np.cos(phi), np.sin(phi)
    # One 3x3 rotation matrix per axis, picked by the dictionary key.
    # NOTE: all three have the same handedness, so a positive phi means the same sense of rotation about x, y and z
    R = np.array({'x': [[1, 0, 0], [0, c, s], [0, -s, c]],     # same handedness as 'y' and 'z' (R^T M R = R_axis(+phi) M R_axis(+phi)^T)
                  'y': [[c, 0, -s], [0, 1, 0], [s, 0, c]],
                  'z': [[c, s, 0], [-s, c, 0], [0, 0, 1]]}[axis])
    return R.T @ matrix @ R

# Principal g-tensors of the Z1 and Y1 crystal-field levels
# Principal values (g_perp, g_perp, g_par) in the local frame whose z axis is the site's <111> axis.
# Z1 = ground Kramers doublet (4I15/2), Y1 = excited doublet (4I13/2). NOTE: the overall minus sign is the electron-like convention used
# throughout; it is absorbed into the Zeeman vector and never changes the physics of the ground state
g_C3i = {'Z1': -np.diag([3.2, 3.2, 12.2]), 'Y1': -np.diag([0.01, 0.01, 13.8])}

# C2 g-tensors for each C2-axis orientation: the principal values are
# cyclically permuted so the largest one lies along the C2 axis
# Principal values for each C2 axis orientation: the three values are cyclically permuted so the largest lies along the C2 axis
g_C2 = {'Z1': {'z': -np.diag([1.6, 4.71, 11.93]), 'y': -np.diag([4.71, 11.93, 1.6]), 'x': -np.diag([11.93, 1.6, 4.71])},
        'Y1': {'z': -np.diag([1.08, 4.36, 10.07]), 'y': -np.diag([4.36, 10.07, 1.08]), 'x': -np.diag([10.07, 1.08, 4.36])}}

# Tilt of the C2 principal axes about the C2 axis (Z1: +2.06 deg, Y1: -11.7 deg). NOTE: this alpha is a tilt angle, unrelated to the Gilbert damping alpha used later
alpha = {'Z1': 2.06 * np.pi / 180, 'Y1': -11.7 * np.pi / 180}  # tilt of the C2 principal axes, applied as +alpha / -alpha

# Easy axis of each magnetically inequivalent site, as in the real Er2O3 structure: C3i sites 1-4 along <111>, C2 sites 5-10 along their twofold axis.
# Local easy axes of the four C3i sublattices
C3i_axes = [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]   # sites 1-4

# C2 sites 5..10: twofold axis labels
C2_axes = ['x', 'x', 'y', 'y', 'z', 'z']                      # sites 5-10 (C2 axis)

# NOTE: returns a list of 10 tensors (one per site, ordered 1..10), NOT one per class; per-class tensors are built in get_optimization_metadata
def site_g_tensors(level):
    """g-tensors of sites 1-10 in the crystallographic basis for crystal-field level 'Z1' or 'Y1'."""
    # First four: C3i tensors rotated onto each <111> axis. Last six: C2 tensors tilted about their axis by +/- alpha (opposite signs for the two sites sharing an axis)
    return ([rotate_a_matrixalong(g_C3i[level], direc=d) for d in C3i_axes] +
            [rotate_matrix_about(g_C2[level][ax], ax, sign * alpha[level]) for ax, sign in zip(C2_axes, [1, -1] * 3)])

# Z1 tensors build the ground-state lattice; Y1 tensors are used only for the single excited ion in the exciton-magnon part
g_vec_Z1, g_vec_Y1 = site_g_tensors('Z1'), site_g_tensors('Y1')

def get_optimization_metadata(equivalence_classes, g_tensors):
    """
    Flattens the equivalence classes into the arrays used throughout the model:
    - 'all_pos'        (N_atoms, 3)      positions of all atoms in the unit cell
    - 'atom_class_map' (N_atoms,)        equivalence-class index of each atom
    - 'atom_labels'    (N_atoms,)        (site key, class index within that site) of each atom
    - 'all_g'          (N_atoms, 3, 3)   g-tensor of each atom
    - 'class_g'        (N_classes, 3, 3) g-tensor of each class
    - 'class_pos'      (N_classes, 3)    position of one atom of each class
    - 'class_site'     (N_classes,)      sublattice site (1-10) of each class
    - 'class_size'     (N_classes,)      number of unit-cell atoms in each class
    - 'num_classes'
    """
    # Flat lists filled below: one entry per ATOM (every cube position) or per CLASS (every physical ion)
    all_pos, atom_class_map, atom_labels, class_g, class_site = [], [], [], [], []
    # Loop over Wyckoff sites 1..10, then over the classes within a site
    for site_idx, (site_key, classes) in enumerate(equivalence_classes.items()):
        # Loop over the classes of this site
        for local_idx, eq_class in enumerate(classes):
            # Every cube copy of the class is an atom; all copies map to the same class index
            for pos in eq_class:
                all_pos.append(pos)
                atom_class_map.append(len(class_g))
                atom_labels.append((site_key, local_idx))
            # All classes of one site share that site's g tensor.
            # NOTE: g_tensors must therefore be ordered like equivalence_classes (sites 1..10)
            class_g.append(g_tensors[site_idx])
            class_site.append(int(site_key))

    # Convert to arrays
    atom_class_map, class_g = np.array(atom_class_map), np.array(class_g, dtype=float)
    class_pos = np.array([all_pos[np.where(atom_class_map == c)[0][0]] for c in range(len(class_g))], dtype=float)   # one representative position per class
    # NOTE: 'atom' = cube position (63 of them, including face/edge/corner copies); 'class' = physical ion (32).
    # class_size[A] = number of cube copies of class A; it is the weight 1/n_A used to avoid double counting in the lattice sums
    return {'all_pos': np.array(all_pos, dtype=float), 'atom_class_map': atom_class_map, 'atom_labels': atom_labels,
            'all_g': class_g[atom_class_map], 'class_g': class_g, 'class_pos': class_pos, 'class_site': np.array(class_site),
            'class_size': np.bincount(atom_class_map), 'num_classes': len(class_g)}
