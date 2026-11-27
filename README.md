# Fourier interactions in a four-qubit model of nuclear binding-energy residuals

[Read the article (PDF)](paper/paper_en.pdf) · [Read the preprint with detailed results (PDF)](paper/preprint_en.pdf)

How much of a fitted quantum model's accuracy depends on interactions among its four encoded angles? This repository accompanies a study of nuclear binding energies and two-neutron separation energies. An exact finite Fourier expansion allows terms involving two or more angles to be removed while the encoder and all fitted weights are held fixed. Independently trained classical Fourier models test how much accuracy an encoder can recover when it is allowed to adapt.

The study uses three evaluation protocols: five-fold AME2020 interpolation, a neutron-rich holdout, and a retrospective test on newly experimental AME2020 entries using AME2016 for training and validation. All circuits are simulated on a CPU.

## Retrospective test

Root-mean-square errors in MeV are pooled over three initialization seeds. The test contains 71 binding energies and 44 two-neutron separation energies.

| Model or intervention | Binding energy | Two-neutron separation energy |
| --- | ---: | ---: |
| Fitted four-qubit model | 1.161 | 0.653 |
| Same fitted model after removing multi-angle terms | 2.459 | 0.891 |
| Independently trained additive Fourier model | 1.148 | 0.548 |
| Independently trained full Fourier model | 0.822 | 0.416 |

Removing multi-angle terms from the fitted circuit raises both errors. A separately trained additive model recovers comparable binding-energy accuracy. Paired intervals from resampling isotopic chains and results for the other protocols are available in [metrics.json](results/spectral/metrics.json).

## Reproduction

Run the following commands from the repository root. The numerical workflow was run on Linux x86-64 with CPU PyTorch. GNU Make and the GNU SHA-256 utility are required. Building figures and manuscripts also requires TeX Live with pdfLaTeX, BibTeX, latexmk, elsarticle, TikZ, Quantikz, PGFPlots, standalone and Times fonts.

To verify the archived numerical results without installing Python packages or downloading the mass tables:

```sh
make verify-results
```

To recreate the software environment and repeat the complete analysis, preferably in a fresh clone:

```sh
conda env create -f environment.yml
conda activate quantum_computing
make reproduce
```

The workflow fetches and verifies the two input tables, fits the models, reconstructs partition memberships, regenerates the sensitivity analysis and plotted data, checks the numerical outputs, and compiles both manuscripts. It writes results back to the paths shown below. The SHA-256 checks identify the exact reference run. Numerical libraries and CPU differences can affect refits. Fit durations and compiled PDF metadata vary between runs and are excluded from numerical checksum comparisons.

For individual stages:

| Command | Purpose |
| --- | --- |
| `make fetch-data` | Download any missing mass tables and verify both inputs against the published digests. |
| `make train` | Run all model fits using the verified local mass tables. |
| `make analyze` | Rebuild the partitions, partner-sensitivity analysis, numerical tables and plot data from the saved fits and predictions. Requires both mass tables. |
| `make -B -j2 papers` | Compile the six vector figure files and both English manuscripts using the saved plot data and tables. |

## Data and outputs

The source mass evaluations are distributed by the IAEA Atomic Mass Data Center. The observed energies in the prediction files derive from those evaluations. The two-neutron separation energy is the difference between the binding energies of neighboring isotopes with neutron numbers differing by two. The [input manifest](checksums/inputs.sha256) records the reference digests. [AME2016 mass table](https://www-nds.iaea.org/amdc/ame2016/mass16.txt) · [AME2020 mass table](https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt)

| Location | Contents |
| --- | --- |
| [Analysis code](src/) | AME parsers, model definitions, fitting, evaluation and figure-data generation. |
| [Partitions](results/spectral/partitions.csv) | Proton and neutron numbers and training, validation or test membership for each protocol and fold. The temporal training and validation labels come from AME2016 and the test labels from AME2020. |
| [Predictions](results/spectral/predictions.csv) | Observed energies, predictions and Fourier-order contributions by nuclide, observable, fold and seed, in MeV. |
| [Fits](results/spectral/fits.csv) | Selected epochs, fit times, kernel hyperparameters and calibration coefficients where applicable. |
| [Separation-energy sensitivity](results/spectral/separation_sensitivity.csv) | Errors and paired intervals grouped by the status of the lighter isotope. The outside-training subset includes both test and validation partners. |
| [Figures](figures/spectral/) | LaTeX sources, plotted numerical values and compiled vector figures. Two partition layouts serve the single- and double-column manuscripts. |
| [Manuscripts](paper/) | Article, extended preprint, numerical tables and bibliography. |

For the definitions of the observables, model architectures, split construction and bootstrap intervals, see the [preprint](paper/preprint_en.pdf).
