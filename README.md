# er2o3_magnon

Macrospin spin-wave model of magnons and exciton-magnon coupling in Er$_2$O$_3$ (bixbyite, space group Ia-3): classical energy of the
32-ion cell, ground states, linear spin-wave theory with Ewald-summed dipolar interactions, magnon density of states, field sweeps, and the
magnon-assisted optical sidebands of the C3i-site transition.

The experiments that this model is built to describe are reported in M. Shmukler, M. Machiya, B. Fecko, H. Zhang and T. Zhong,
*A hybrid magnon–optical quantum system in a stoichiometric erbium antiferromagnet*,
[arXiv:2612.04508](https://arxiv.org/abs/2612.04508) (2026), a preprint.

> [!WARNING]
> **Early work in progress (v0.1.0).** This code and the accompanying model description have not been peer reviewed. The physics may contain
> errors, the numerical results have not been validated against the full experimental data, and parts of the document describe functions that
> do not exist yet in this package. [`docs/STATUS.md`](docs/STATUS.md) lists what has and has not been checked, the known issues and the
> planned next steps. Please read it before relying on any result, and do not cite results from this repository as established.

Units throughout: distances in Angstrom, energies in kelvin (convert with `GHZ_PER_K`), fields in tesla.

## Contents of the repository

| Path | Contents |
|---|---|
| `src/er2o3_magnon/` | the Python package (layout below) |
| `data/` | digitised measured spectrum used for comparison |
| `docs/model_description/` | LaTeX source of the model description (theory, derivations, workflow); see *Documentation* |
| `docs/STATUS.md` | status, known issues, open points and roadmap |
| `verification/` | numerical consistency checks of the linear spin-wave derivations in the document |

## Install

```bash
git clone <repository-url>
cd er2o3_magnon
pip install -e .
```

The distribution is called `er2o3-magnon` and is imported as `er2o3_magnon`. Requires Python >= 3.9, NumPy, SciPy and Matplotlib.

## Quickstart

```python
import er2o3_magnon as em

cp = em.default_crystal_params()            # zero-field Er2O3, uniform isotropic exchange
mp = em.prepare_model(cp)                   # builds the dipolar sums (a few seconds)
spins, report = em.moon_state(mp, cp, verbose=False)      # the observed magnetic structure (Moon et al. 1968)

magnons = em.model_from_params(spins, mp, cp)             # linear spin-wave theory around that state
path = em.build_k_path(cp['cell_width'])                  # Gamma - X - M - Gamma - R - X
bands = em.compute_band_structure(magnons, path)
print(bands.energy_plus_k.shape, 'bands (k points x modes); lowest at k ~ 0: %.1f GHz'
      % (em.gamma_point_energies(magnons, cp['cell_width']).min() * em.GHZ_PER_K))
```

## Layout

| Module | Contents |
|---|---|
| `constants`, `crystal`, `parameters` | constants, Er2O3 structure and g tensors, interaction parameters |
| `symmetry`, `exchange` | Ia-3 operations, symmetry-allowed exchange tensors |
| `dipolar`, `ewald` | real-space and Ewald dipolar sums |
| `energy`, `model` | classical energy; `prepare_model`, `default_crystal_params` |
| `groundstate`, `moon` | minimisation and ground-state search; the observed structure |
| `lswt`, `kspace`, `fieldfollow` | spin waves, k grids and bands, quasi-static field following |
| `exciton`, `absorption` | exciton-magnon coupling, sideband spectra |
| `dos`, `sweeps`, `powder` | density of states, field sweeps, direction averages |
| `targets`, `ensemble` | measured targets; `ExchangeEnsemble`: search for exchange tensors compatible with them, and the analysis of the viable members |
| `experiment`, `plotting` | comparison with measured sidebands, plotting helpers |

## Exchange ensemble

`ExchangeEnsemble` draws symmetry-allowed exchange tensors, adjusts them to the zero-field band edges, filters them (C3i band, mean-field ordering,
ground state), follows Moon's structure in field against the measured onsets, and keeps the members that pass (stored in `outputs/er2o3_viable/`).

```python
ens = em.ExchangeEnsemble()                      # default Er2O3 model; options such as search=dict(k_field=4) override the method settings
ens.build(n_select=10, max_tries=2000, seed=0)   # resumable random search (long: minutes to hours depending on the acceptance rate)
viable = ens.compute_viable_outputs()            # zero-field sideband and field sweep of every viable member
fig_spectra, fig_dos = ens.plot_viable(viable)
state = ens.member_state(viable[0])              # spins and MagnonModel of a member, for bands, DoS, etc.
```

Targets and tolerances are in `er2o3_magnon/targets.py`.

## Data

`data/measured_ple_fig1d.csv` is the digitised zero-field PLE spectrum that `experiment.py` compares the model with (read on first use by
`load_measured_ple`). The model itself does not need it.

## Documentation

`docs/model_description/` holds the LaTeX source of the model description: the macrospin energy, ground states, the linear spin-wave
derivation (classical and quantum-mechanical), the exciton-magnon coupling, the independent-boson sidebands and the computational workflow.
Build it with

```bash
cd docs/model_description
latexmk -pdf main.tex        # or run `pdflatex main.tex` three times
```

(a full TeX Live installation contains every package used). The CI workflow builds it on every push, and a compiled PDF is attached to each
tagged release. The Code boxes in the document name functions of this package; a few of them (mostly for the excited-ion impurity term) are not
implemented yet, see [`docs/STATUS.md`](docs/STATUS.md).

## Project status

Work in progress; see [`docs/STATUS.md`](docs/STATUS.md). Known problems and open questions are tracked as GitHub issues (label
`error-report` for errors in the document).

## Authors

Bartek Fecko and Matt Shmukler.

<!-- TODO: add affiliations, contact and acknowledgments. -->

## Citation

If you use this software or the model description, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows it under
*Cite this repository*). Results obtained with this early version should be described as preliminary.

## License

Released under the [MIT License](LICENSE).

## Feedback and contributions

Corrections are welcome. To report an error in the document or the code, open an issue (the template *Error or inconsistency* asks for the
place, the problem and, if possible, a reference or a check). Pull requests that fix typos or clear errors are welcome; for larger changes
please open an issue first.
