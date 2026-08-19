# Cognitive Taste Predictor

Predicting the taste of a molecule from its chemical structure, and of a liquid
sample from electronic-tongue sensor signals.

This repository works through three machine learning modalities on the same
problem domain: classical models on molecular fingerprints and descriptors, graph
neural networks on molecular graphs, and computer vision on time-series sensor
data encoded as images.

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

<!-- Generated from results/*.json by notebooks/03_classic_ml_and_shap.ipynb, Section 7. Do not edit by hand. -->
|                        |   random |   scaffold |    gap |
|:-----------------------|---------:|-----------:|-------:|
| ('maccs', 'logreg')   |    0.603 |      0.617 | -0.014 |
| ('maccs', 'rf')       |    0.679 |      0.729 | -0.051 |
| ('maccs', 'xgb')      |    0.645 |      0.724 | -0.078 |
| ('mordred', 'logreg') |    0.615 |      0.603 |  0.012 |
| ('mordred', 'rf')     |    0.651 |      0.656 | -0.005 |
| ('mordred', 'xgb')    |    0.658 |      0.687 | -0.029 |
| ('morgan', 'logreg')  |    0.62  |      0.628 | -0.008 |
| ('morgan', 'rf')      |    0.632 |      0.683 | -0.051 |
| ('morgan', 'xgb')     |    0.653 |      0.674 | -0.021 |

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

`data/splits/README.md` documents both split strategies in detail, including
the exact per-class, per-fold prevalence numbers behind the scaffold split's
non-stratified class shift referenced above.

## Setup

```bash
python3.13 -m venv .venv
make setup
make data
make clean-data
make splits
make features
make train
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

## Layout

- `notebooks/` — the narrative, run in numbered order
- `src/ctp/` — every reusable piece of logic, imported by the notebooks
- `data/splits/` — committed train/val/test assignments, so results reproduce exactly
- `results/` — metrics as JSON; the tables above are generated from these files
