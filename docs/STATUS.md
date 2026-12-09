# Status, known issues and roadmap

Applies to the first public draft (v0.1.0), December 2026.

## Disclaimer

This is an early, unreviewed research code and document (in progress). Both may contain errors: in equations, derivations, numerical values, and implementation. Parts of the document will describe functions that are not (yet) in the package. 
A work in progress item is an automated test suite for several workflows, which the package does not currently have. 

The list below is the authors' own current account of what is unverified or wrong; it is probably not complete. The software and the document are provided as is, without warranty
of any kind (see [`LICENSE`](../LICENSE)). 
Please do not cite results from this repository as established, and check anything you rely on.

## Known issues to fix

**Document errors and editorial**
The document is a current work in progress. 

**References and data to verify**

- Ref. [1] is now the arXiv preprint of the experimental paper (arXiv:2612.04508). The document cites it and its Supplement for parameters, numbers and the workflow; the citations (numbers, section and figure labels of the Supplement, e.g. S1.5) have to be checked against the posted version.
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
- Complete the document and make sure its description of the code is consistent with the functionalities of this package.
- Add `CITATION.cff` fields that are still missing (affiliations, ORCIDs) and acknowledgments.
- Turn the open points above into GitHub issues, labelled by type (error, verification, modelling).
- Check the first run of the GitHub workflow that builds the PDF.

**Verification**
- Compare the full Ewald sum with an independent direct summation at several wavevectors; study the η
  and τ dependence of D(**k**). 
- Prove positivity of H(**k**) on the whole zone (Lipschitz bound), or refine the grid; compare the
  **k** = 0 state with enlarged magnetic cells.
- Evaluate ⟨a†a⟩ for the accepted states to quantify the 1/S₀ error.
- Re-run the symmetry-reduction checks with Ewald-summed dipolar sums.

**Physics**
- Implement and reproduce the excited-ion impurity results and decide whether the impurity term must enter the main calculation; compute the exciton band and the direct one-magnon channel.
- (Potential) Include magnon damping from an environment (open-system treatment) as an extension of the quantum
  approach; expand the model of the sample shape, results currently assume a spherical sample.

**Release**
- Tag `v0.1.0` as a pre-release with the compiled PDF attached
