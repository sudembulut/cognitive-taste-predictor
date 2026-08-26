# Cognitive Taste Predictor

Predicting the taste of a molecule from its chemical structure, and of a liquid
sample from electronic-tongue sensor signals.

Three machine learning modalities on one problem domain: classical models on
molecular fingerprints and descriptors, a graph neural network on molecular
graphs, and computer vision on time-series sensor data encoded as images. Each
is measured against a baseline it could lose to — and two of them did.

## Headline results

| Modality | Method | Macro-F1 | Beat its baseline? |
|---|---|---:|---|
| Molecules | MACCS fingerprint + Random Forest | **0.679** | — *(is the baseline)* |
| Molecules | AttentiveFP graph neural network | 0.636 ± 0.007 | **No** — loses on all 5 classes, both splits |
| E-tongue | 75 summary statistics + Random Forest | **1.000** | — *(is the baseline)* |
| E-tongue | Gramian Angular Field + ImageNet ResNet18 | 0.950 ± 0.041 | **No** — gap is 1.71× the fold spread |

Both deep-learning approaches lost to simpler alternatives. At 2289 molecules
and 68 wine samples that is the expected outcome, and reporting it plainly was
worth more than engineering the opposite. Each negative result is quantified
against noise, not asserted:

- The graph network's shortfall exceeds its own seed-to-seed spread by 5.8× on
  the random split and 2.6× on the scaffold split — not a coin flip.
- On the e-tongue task, **a single sensor channel** with five summary statistics
  reaches 0.939, statistically tied with the entire CNN pipeline.

Three findings that survived deliberate attempts to break them:

- **The two molecular datasets are not independent.** 747 of 2080 BitterSweet
  molecules (35.9%) were already in our training folds once re-canonicalised
  through the same pipeline — raw string matching had shown only 1–16%. Treating
  BitterSweet as external validation without this check reports training
  performance as generalisation.
- **"Bitter molecules are heavier" is not supported here.** Three independent
  lines of evidence disagree with it: a Mann-Whitney test (p=0.059, n.s.),
  descriptor distributions, and SHAP rankings where molecular weight sits around
  1110th of 1441 features. Hydrophobicity separates the classes strongly; mass
  does not.
- **No model in this project can distinguish enantiomers.** ChemTastesDB carries
  zero stereochemistry — 0 of 2944 SMILES contain `@`, `/` or `\` — so the
  representation cannot express a difference the taste receptor plainly makes.
  This is a ceiling on every number above, stated wherever those numbers appear.

## Task

Five-class single-label classification: `bitter`, `sour`, `sweet`, `tasteless`,
`umami`.

## Data

| Source | Content | Citation |
|---|---|---|
| ChemTastesDB | 2947 curated molecular tastants | Rojas et al., DOI [10.5281/zenodo.5747393](https://doi.org/10.5281/zenodo.5747393) |
| BitterSweet | bitter/sweet molecule sets | [cosylabiiit/bittersweet](https://github.com/cosylabiiit/bittersweet) |
| IBM chemsense | 68 red-wine e-tongue traces, 15 channels | [IBM/AI-assisted-chemical-sensing](https://github.com/IBM/AI-assisted-chemical-sensing) |

`Saltiness` (12 molecules), `Non-sweetness`, `Multitaste`, and `Miscellaneous` are
excluded from the modeling set; `notebooks/01_data_acquisition_and_eda.ipynb`
states the reasoning and accounts for every excluded row.

## Results

Macro-F1 by feature representation and model, on both the random and the
scaffold split. `gap` is `random - scaffold`; a negative gap means the
scaffold split scored *higher*, which `notebooks/03_classic_ml_and_shap.ipynb`
explains in detail (it is a low-support-class artefact of macro-averaging,
not evidence that the scaffold split is easier — see that notebook's Section
2 for the full accounting, including per-class F1, support, and the residual
gap that survives after excluding the `sour` class). Accuracy is not used as
a headline metric anywhere in this project; per-class F1 with support is
reported alongside macro-F1 wherever a single number would hide a minority
class, per `notebooks/03`'s Section 3.

<!-- Generated from results/*.json by notebooks/06_model_comparison.ipynb, Section 5. Do not edit by hand. -->
|                                 |   random |   scaffold |
|:--------------------------------|---------:|-----------:|
| ('GNN', 'AttentiveFP')          |    0.636 |      0.635 |
| ('classical', 'maccs+logreg')   |    0.603 |      0.617 |
| ('classical', 'maccs+rf')       |    0.679 |      0.729 |
| ('classical', 'maccs+xgb')      |    0.645 |      0.724 |
| ('classical', 'mordred+logreg') |    0.615 |      0.603 |
| ('classical', 'mordred+rf')     |    0.651 |      0.656 |
| ('classical', 'mordred+xgb')    |    0.658 |      0.687 |
| ('classical', 'morgan+logreg')  |    0.62  |      0.628 |
| ('classical', 'morgan+rf')      |    0.632 |      0.683 |
| ('classical', 'morgan+xgb')     |    0.653 |      0.674 |

The `AttentiveFP` row is a mean over five seeds (0.636 ± 0.007 random, 0.635 ± 0.036
scaffold); every classical row is a single run. `notebooks/06_model_comparison.ipynb`
works through what that asymmetry does to the comparison.

Best combination overall: `maccs__rf`, macro-F1 0.679 (random split) / 0.729
(scaffold split). `notebooks/03_classic_ml_and_shap.ipynb` also covers:

- why this model's accuracy (0.840 on the scaffold split) overstates its
  quality relative to macro-F1 (0.729), and which classes the gap hides;
- SHAP on a `mordred`-descriptor random forest, naming which physicochemical
  properties actually separate `bitter` from `sweet`, and checking that
  against the literature expectation (partially supported: polarity and
  hydrogen-bonding descriptors point the expected direction, molecular
  weight does not);
- decoding the Morgan-fingerprint model's most important bits back into
  drawn substructures, and whether that independent representation agrees
  with the SHAP story (it does, on the coarse aromatic/polar split, though
  neither representation's single top feature is a simple textbook one).

### Method 2: does the molecular graph beat the fingerprint?

No. AttentiveFP on molecular graphs scores below `maccs+rf` on both splits, and on
both the gap is larger than the GNN's own seed-to-seed spread — −0.043 against a
spread of 0.007 on the random split, −0.095 against 0.036 on the scaffold split. The
classical model wins all five classes on both splits, ten out of ten comparisons.

Both asymmetries in the comparison favour the GNN and neither rescues it: its number
is a five-seed mean where the classical figures are single runs, and its
hyperparameters were selected on the validation fold where the classical models'
were hardcoded and never tuned. A graph network failing to beat a random forest on
2289 molecules is an ordinary outcome at this dataset size, not a bug.

**A ceiling on every number above.** ChemTastesDB carries no stereochemistry — zero
of its 2944 SMILES contain `@`, `/`, or `\` — so the `chirality` and `stereo`
features are constant columns and **no model in this project can distinguish
enantiomers**, whatever its architecture. Taste is stereospecific;
`notebooks/04_gnn_attentivefp.ipynb` Section 2 works through what that rules out.

`data/splits/README.md` documents both split strategies in detail, including
the exact per-class, per-fold prevalence numbers behind the scaffold split's
non-stratified class shift referenced above.

### Method 3: an electronic tongue, for when you don't know the formula

Methods 1 and 2 both start from a SMILES string. Method 3 doesn't have one: it
classifies 68 red-wine samples from 15-channel electronic-tongue voltage traces,
using a Gramian Angular Field image encoding fed to a frozen ImageNet-pretrained
ResNet18 with a linear head, cross-validated against a summary-statistics Random
Forest baseline on identical folds.

<!-- Generated from results/etongue_cv.json by notebooks/05_etongue_gaf_cnn.ipynb, Section 5. Do not edit by hand. -->
| method                |   macro_f1_mean |   macro_f1_std |
|:----------------------|----------------:|---------------:|
| GAF + frozen ResNet18 |            0.95 |          0.041 |
| summary stats + RF    |            1    |          0     |

**The pretrained CNN did not beat the summary-statistics baseline**, and the
0.050 gap exceeds the pooled fold-to-fold standard deviation (0.029) by 1.7×. The
baseline's zero spread sits at the ceiling (macro-F1's maximum value of 1.000)
and is a ceiling artefact, not evidence of a zero noise floor — `notebooks/
05_etongue_gaf_cnn.ipynb` Section 5 works through that distinction, and Section 6
carries the mandatory feature-ablation ladder, which argues against a trivial
shortcut behind the baseline's perfect score without ruling out a leak — no
ablation can. That ladder also shows one channel of the fifteen (V7-9, five
statistics) scores 0.939 on its own, statistically tied with the CNN pipeline,
and that the load-bearing caveat is the single measurement session per variety
this dataset cannot resolve. Both methods are far above the 1-in-7 chance level
of 0.143.

**Method 3 is not comparable to methods 1 and 2** and is not placed in the table
above: different data (wine samples, not molecules) and a different task
(identify the wine, not the taste class). It answers a question the other two
methods can't: what do you do when you don't know the sample's chemical formula.

## Setup

```bash
python3.13 -m venv .venv
make setup
make data
make clean-data
make splits
make features
make train
make graphs
make train-gnn
make etongue
make validate
make test
```

**Import order on macOS:** `torch` bundles its own OpenMP runtime; `xgboost` links
Homebrew's. If a single process imports `torch` before `xgboost` runs its first
`.fit()`, the two OpenMP runtimes collide and the process segfaults. `ctp/__init__.py`
imports `xgboost` at package import time, so any notebook or script that imports
something from `ctp` before touching torch is already covered. `conftest.py`
provides a second layer for the test suite, covering test modules that `import
torch` before they import anything from `ctp`. If you write code that imports both
`xgboost` and `torch` directly without going through `ctp`, the rule is still:
`import xgboost` before `import torch`.

Getting the import order right avoids the segfault on `xgboost.fit()`, but once
xgboost's OpenMP runtime has won that race, it creates a second one: a torch kernel
dispatch large enough to actually run in parallel (an AttentiveFP forward pass, a
frozen ResNet18 forward pass, a bilinear image resize, and similar) will itself
segfault. The fix is `ctp.openmp.single_threaded`, a context manager that forces
torch to a single thread for the scope of the call. `ctp/models/gnn.py`,
`ctp/models/attention.py`, `ctp/models/etongue_cnn.py`, and `ctp/features/gaf.py`
already wrap every such dispatch site. If you add new torch code that runs a real
forward/backward pass, an optimizer step, or similarly sized tensor work, wrap it in
`with single_threaded():` too — see that function's docstring for the measured
crash landmarks and the reasoning.

## Demo

```bash
make checkpoints   # fits and saves both models on the training fold
make app           # opens the Streamlit page
```

Paste a SMILES string and both models answer side by side: `maccs + random forest`
(the project's best classical result) and `AttentiveFP` (the graph network). They
agree on the obvious cases and disagree on about 17% of held-out molecules, which is
the part worth looking at — the presets include one molecule each way.

Checkpoints live in `models/` and are gitignored. If they are missing the page says
which `make` target creates them rather than failing.

## Layout

- `notebooks/` — the narrative, run in numbered order:
  `01` data and EDA, `02` featurization, `03` classical models and SHAP,
  `04` AttentiveFP on graphs, `05` electronic tongue (GAF + CNN), `06` method 1
  versus method 2
- `app/streamlit_app.py` — the demo page: paste a molecule, see both models' answers
- `src/ctp/` — every reusable piece of logic, imported by the notebooks
- `data/splits/` — committed train/val/test assignments, so results reproduce exactly
- `results/` — metrics as JSON; the tables above are generated from these files

## How this project was built

Every result here had to survive an attempt to disprove it. That constraint
shaped the code as much as the models did.

**Every method is measured against a baseline it could lose to.** The e-tongue
CNN's baseline — five summary statistics per channel — is not decoration; it
scored a perfect macro-F1 and the CNN never beat it. The comparison is reported
as it came out.

**Differences are stated in units of noise.** A stochastic method is reported as
a mean with a spread across seeds or folds, and any gap against a competitor is
expressed as a multiple of that spread. A difference smaller than the spread is
reported as no difference.

**A perfect score is treated as a claim requiring evidence.** When the e-tongue
baseline scored 1.000 on every fold, `notebooks/05` runs a feature-ablation
ladder — searching all 15 channels, and using a second classifier whose
inductive bias differs from the one under audit — to test whether the task is
trivially separable. It is not, but the ladder also revealed that a single
channel nearly matches the full pipeline, which changed what the notebook
claims.

**Ceiling effects are flagged, not quietly exploited.** A method scoring 1.000
cannot fluctuate upward, so its zero spread is an artefact rather than a
measured noise floor. `results/etongue_cv.json` carries a computed flag for
this, and the notebook states it next to the ratio it would otherwise inflate.

**Prose is checked against measurement, not the other way round.** Several
claims written into notebooks were contradicted by the cells above them and were
rewritten — including one asserting that attention concentrates on heteroatoms
(measured: 47 of 344 molecules have essentially uniform attention), and one
asserting the graph model wins a particular class (it wins none).

**Reproducibility is enforced, not hoped for.** Split assignments are committed,
metrics are written to `results/*.json` and the README tables are generated from
those files rather than typed. Re-running `make etongue` reproduces its results
file byte-for-byte.

165 tests cover the pipeline, including a leakage regression test that reads the
committed splits and asserts the canonical-SMILES sets are pairwise disjoint,
and subprocess tripwire tests that fail loudly if a platform-specific crash
guard is ever removed.

## Limitations

- **2289 molecules is a small dataset** for the claims deep learning usually
  makes. The negative results here should be read as "not at this scale," not as
  "graph networks do not work."
- **The e-tongue result is 68 samples across 7 wines**, almost certainly one
  measurement session per variety. It demonstrates these wines are separable
  *by this instrument, on this day* — not that the model would identify a new
  bottle months later on a different sensor array.
- **No stereochemistry**, as above. This is the hardest ceiling in the project.
- **`sour` has 37 molecules.** Macro-F1 weights it equally with `bitter`'s 1095,
  so per-class F1 with support is reported wherever a single number would hide
  that.
