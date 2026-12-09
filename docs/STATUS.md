# Status, known issues and roadmap

Applies to the first public draft (v0.1.0), December 2026.

## Disclaimer

This is an early, unreviewed research code and document. Both may contain errors: in equations, derivations, numerical values, references and
implementation. Parts of the document describe functions that are not (yet) in the package. The package has no automated test suite and has not
been physically validated. The list below is the authors' own current
account of what is unverified or wrong; it is probably not complete. The software and the document are provided as is, without warranty
of any kind (see [`LICENSE`](../LICENSE)). Please do not cite results from this repository as established, and check anything you rely on.

## What has been checked

| Component | Status | Notes |
|---|---|---|
| Package code (`src/er2o3_magnon/`) | Not independently verified | No automated tests are included. |
| README quickstart | Runs | About 8 s. |
| Derivation of the magnon eigenproblem (document Section 5; Appendices A.1, B) | Partly checked | `verification/check_lswt.py` (21 checks, all passing): Hessian of the classical energy, linearized torque and Landau–Lifshitz dynamics, dispersion determinant, Cholesky reduction, Bogoliubov equivalence, mirror partners, normalization and periodicity, on a random 4-spin cluster and a two-class Bloch model. Not checked: the Ewald sums, the Er₂O₃ parameters, the Bloch step with the real lattice. |
| Ewald representation of the dipolar sum (Section 5.4; Appendix E; `ewald.py`) | Partly checked | The identity is proved for the sum regularized by Poisson summation. Its equality with the conditionally convergent direct sum over expanding spheres is quoted from the literature, not reproved. The real-space tensor was checked against a numerical Hessian (≈ 6×10⁻¹⁰). The full sum has not been compared with an independent direct summation. |
| Comparison with experiment (Sections 4, 7, 8; `experiment.py`, `ensemble.py`) | Open | No tested exchange reproduces all of the measured features at once (see *Open points*). |
| LaTeX build | Builds | pdfLaTeX, TeX Live 2023. A few overfull boxes (tables and code lines) remain. The GitHub workflow has not yet run. |

## Known issues to fix

**Document errors and editorial**

1. **Periodicity relation (Section 5.5, label `eq:Gshift`).** It is written
   H(**k**+**G**) = U_G H(**k**) U_G†. The correct relation is
   H(**k**+**G**) = U_G† H(**k**) U_G with U_G = diag(e^{i**G**·**r**_A} 𝟙₂); this was verified
   numerically (`verification/check_lswt.py`), and the proof of the mirror-partner proposition uses the corrected form.
2. **Typos in Section 5.** "than" → "then" (5.1); "Boguliobov" → "Bogoliubov" (5.1);
   "Lifschitz" → "Lifshitz" (5.1); "e^{-iw_n t}" → "e^{-iω_n(**k**)t}" (5.3.3).
3. **Structure of Section 5.** The subsections "When the solver refuses", "Branch tracking" and
   "From code to equations" sit under "Dipolar lattice sums by Ewald summation" but concern the
   eigensolver and the band paths; they should move to 5.2.4 and 5.5.
4. **Notation.** In the document H(**k**) is the stiffness matrix and M(**k**) = iS₀𝕁H(**k**) the dynamical
   matrix, whereas the experimental Supplement calls the stiffness M(**k**).
5. **Typesetting.** A few tables and code lines overflow the margin.

**Consistency between the document and the package**

- Several functions named in the Code boxes of the document do not exist in the package:
  `symplectic_modes`, `relaxation_energy_check`, `excited_ion_perturbation`, `torus_sites`, `torus_hamiltonian`, `torus_forces`,
  `impurity_class_spectra`, `impurity_observables`, `validate_follower`, `validate_impurity_crystal`, `validate_tensor_exchange`,
  `k0_modes_vs_field`, `plot_k0_modes_vs_field`. The excited-ion impurity term (Appendix F) is therefore not implemented in the package.
- Most other functions named in the Code boxes exist in the package under the same name, but their signatures and behaviour have not been compared
  with the text systematically.

**Numerical values carried over from earlier work without re-derivation**

- Pair-creation weights (10⁻⁴ to 3×10⁻³) and the ≈ 15 GHz bound state of the excited-ion impurity
  (Appendix F, Section 6.11), whose code is not in the package.
- The estimate |t_nn| ≈ 9 to 220 MHz of the exciton hopping (Section 6).

**References and data to verify**

- Ref. [1] is now the arXiv preprint of the experimental paper (arXiv:2612.04508, a preprint, no journal reference yet). The document cites it and its Supplement for
  parameters, numbers and the workflow; the citations (numbers, section and figure labels of the Supplement, e.g. S1.5) have to be checked against the posted version.
- Ref. [2] was assembled from a code comment (Böttger et al. for g‖; EPR for g⊥; Gupta et al. for
  g⊥(Y₁)) and has to be checked against the primary sources.
- Ref. [3]: an earlier draft gave the first author as "Y. Maleki"; the published paper and the
  experimental papers use "K. Maleki". Check all initials and bibliographic data.
- `data/measured_ple_fig1d.csv` is a digitised spectrum from the experimental paper (arXiv:2612.04508); the exact source figure and panel should be stated here.

## Open points (modelling and physics)

*Stability and the macrospin assumption*
- The macrospin (cell-periodic) state is not tested against enlarged magnetic cells; positivity of
  H(**k**) is checked only on a grid of wavevectors, and no Lipschitz bound turns that into a proof.
- States returned by the minimizer should be accepted only after the stability test; the fraction that
  fail it has not been reported.

*Spin-wave theory*
- For S₀ = 1/2 the Holstein–Primakoff expansion is not controlled by 1/S₀. The accuracy is measured by
  ⟨a†a⟩ (zero-point occupation), which has not been evaluated for the accepted states.
- Damping is phenomenological and not used (the crystal is treated as undamped). An open-system
  treatment, in which the magnon modes decohere through coupling to an environment, is a possible
  extension.
- Sample shape: the model uses a sphere (demagnetizing tensor 𝟙/3) at **k** = 0; the experimental
  sample shape is not modelled, and for polycrystalline samples a single tensor is itself an
  idealization. This affects only modes with a net oscillating moment near Γ.

*Ewald summation*
- The dependence of D(**k**) and of the final observables on the splitting parameter η and the
  tolerance τ has not been quantified; τ is the size of the Gaussian factor at the cutoff, not an error bound.

*Exchange and single-ion input*
- Uniqueness: the 59-parameter exchange space has not been analysed for sensitivity or identifiability.
  No uniqueness claim is made.
- Open question: no tested exchange reproduces simultaneously the Moon structure as a minimum, the
  sideband onset, width and peak structure, and the C₃ᵢ doublet splitting. It is not known whether the
  59-parameter space contains such a point.
- The *g*-tensors rest on the cited sources; Z₂ admixture (field-dependent *g*) and the Z₁/Y₁
  pseudospin identification are untested. Second-order (virtual Z₂) corrections to the projected
  exchange have not been estimated.
- Truncation of the dipolar sum: the dependence of ground-state energies and critical points on the
  interaction radius, and the difference between the copy-averaged and the single-representative sum,
  have not been measured.

*Exciton–magnon coupling and sidebands*
- The exciton band is assumed flat; the hopping amplitude estimate is not derived in the text, and the
  band itself has not been computed.
- The independent-boson treatment assumes a small coupling parameter λ; this has not been checked at
  the accepted parameters, and the excited-ion impurity term is not included in the main calculation.
- The Condon approximation neglects a possible direct one-magnon channel and its interference; the
  tilt dependence of the transition dipole is not estimated.
- Magnon lifetime and bath heating are not modelled.

*Field following and averages*
- Field following is a local method (each sweep records `kick_failed` flags); the sideband onset can
  be biased by the sampling grid unless a Γ-aware or refined grid is used; powder-average convergence
  near reorientation transitions is the least reliable.

## Roadmap

**Before the next release (v0.2)**
- Fix the known document errors above and regroup the subsections of Section 5.
- Make the Code boxes agree with the package: implement the missing functions or remove them from the document; compare signatures.
- Add `CITATION.cff` fields that are still missing (affiliations, ORCIDs) and acknowledgments.
- Turn the open points above into GitHub issues, labelled by type (error, verification, modelling).
- Check the first run of the GitHub workflow that builds the PDF.

**Verification**
- Compare the full Ewald sum with an independent direct summation at several wavevectors; study the η
  and τ dependence of D(**k**) and of the observables.
- Repeat the derivation checks with the real Er₂O₃ cell and the Ewald sums, to test the Bloch step and the dipolar sums.
- Prove positivity of H(**k**) on the whole zone (Lipschitz bound), or refine the grid; compare the
  **k** = 0 state with enlarged magnetic cells.
- Evaluate ⟨a†a⟩ for the accepted states to quantify the 1/S₀ error.
- Re-run the symmetry-reduction checks with Ewald-summed dipolar sums.

**Physics**
- Sensitivity or profile-likelihood analysis of the exchange parameters; decide whether an exchange
  consistent with all experimental constraints exists.
- Implement and reproduce the excited-ion impurity results and decide whether the impurity term must enter the main calculation;
  compute the exciton band and the direct one-magnon channel.
- Include magnon damping from an environment (open-system treatment) as an extension of the quantum
  approach; model the sample shape.

**Release**
- Tag `v0.1.0` as a pre-release with the compiled PDF attached; consider an archived DOI (Zenodo) once the open points are triaged.
