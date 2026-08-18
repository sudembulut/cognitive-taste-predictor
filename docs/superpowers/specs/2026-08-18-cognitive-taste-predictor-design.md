# Cognitive Taste Predictor — Design

**Date:** 2026-08-18
**Status:** Approved

## Purpose

Build a data science project that predicts taste from chemical structure and from
electronic-tongue sensor signals, covering three distinct machine learning
modalities in one repository:

1. Classical ML on molecular fingerprints and descriptors
2. Graph neural networks on molecular graphs
3. Computer vision on time-series sensor data encoded as images

The primary goal is **learning by doing**: each stage must run end to end and be
understandable step by step. Professional presentation is secondary but the
repository should remain publishable without rework. All documentation, notebook
prose, and code are written in English.

Derived from the literature guide *"Bilişsel Tat Algısı ve Veri Bilimi"*
(reviewed 2026-08-18).

## Prediction Task

**Six-class single-label classification** of a molecule's taste:

`sweet · bitter · umami · sour · salty · tasteless`

ChemTastesDB's remaining classes (`non-sweet`, `multitaste`, `miscellaneous`) are
excluded — they are either negative-definitions or unlabeled residue and would
add noise without adding signal.

The class distribution is severely imbalanced (the source reports ~1183 bitter
against ~98 umami; sour and salty are expected to be smaller still). Exact counts
after cleaning are determined in EDA. **If any class holds fewer than 30 molecules
after cleaning, the handling of that class is an open decision to be made at that
point** — either report it separately with its low support stated, or merge it —
rather than assumed now.

## Environment

- macOS arm64 (Apple Silicon), Python 3.13, plain `venv` + `pip`.
- No conda, no Docker. Every required package ships arm64 wheels for 3.13
  (verified 2026-08-18: rdkit, torch, torch_geometric, mordredcommunity, xgboost,
  shap, streamlit, pyts, imbalanced-learn), so a heavier environment manager adds
  complexity without benefit.
- `mordredcommunity` replaces `mordred`. The original package has been unmaintained
  since 2019 and does not run on modern Python; the community fork keeps the same API.
- Torch runs on CPU/MPS. With ~2900 molecules no GPU is needed.
- `requirements.txt` pins exact versions.

## Repository Layout

```
cognitive-taste-predictor/
├── README.md                  # academic summary, DOI citations, result tables
├── requirements.txt           # pinned versions
├── Makefile                   # setup / data / features / train-* shortcuts
├── .gitignore                 # .venv, data/raw, models/*.pt, checkpoints
├── data/
│   ├── raw/                   # downloaded sources — not committed
│   ├── processed/             # cleaned table, PyG graphs, GAF images — not committed
│   └── splits/                # random.json, scaffold.json — committed
├── notebooks/
│   ├── 01_data_acquisition_and_eda.ipynb
│   ├── 02_molecular_featurization.ipynb
│   ├── 03_classic_ml_and_shap.ipynb
│   ├── 04_gnn_attentivefp.ipynb
│   ├── 05_etongue_gaf_cnn.ipynb
│   └── 06_model_comparison.ipynb
├── src/ctp/
│   ├── config.py              # paths, class map, fixed seed
│   ├── data/
│   │   ├── download.py        # Zenodo + GitHub fetchers
│   │   └── chemtastes.py      # load + clean + class mapping
│   ├── features/
│   │   ├── fingerprints.py    # Morgan/ECFP, MACCS
│   │   ├── descriptors.py     # Mordred / RDKit descriptors
│   │   └── graphs.py          # SMILES -> PyG Data
│   ├── models/
│   │   ├── classic.py         # RF / XGBoost / LogReg pipelines
│   │   ├── gnn.py             # AttentiveFP wrapper + training loop
│   │   └── sensor_cnn.py      # GAF + ResNet transfer learning
│   ├── evaluation/
│   │   ├── metrics.py         # shared metric set
│   │   └── plots.py
│   └── splits.py              # canonical split generation
├── results/                   # metrics as JSON — committed
├── tests/                     # pytest
├── app/streamlit_app.py       # SMILES in -> taste probabilities out
└── models/                    # trained weights — not committed
```

Notebooks tell the story; `src/ctp/` holds every piece of reusable logic and is
imported by the notebooks. Nothing that matters lives only inside a notebook cell.

## Data Sources

| Source | Content | Role |
|---|---|---|
| ChemTastesDB (Zenodo DOI 10.5281/zenodo.5747393) | 2944 curated molecular tastants: name, PubChem CID, CAS, canonical SMILES, taste class | Primary training data |
| BitterSweet (`cosylabiiit/bittersweet`) | bitter/sweet train and test TSVs | External validation |
| IBM chemsense (`IBM/AI-assisted-chemical-sensing`) | 15-channel potentiometric e-tongue readings on wine samples | Method 3 input |

`src/ctp/data/download.py` fetches each source into `data/raw/`, skips files that
already exist, and verifies integrity by SHA256. Only
`ChemTastesDB_database.xlsx` (275 KB) is taken from the Zenodo record; the `.rar`
holding HyperChem 3D structures is skipped — it is unused and would introduce an
`unrar` dependency.

## Cleaning Pipeline

Implemented in `chemtastes.py`, one function per step, each unit tested:

1. **Parse** every SMILES with RDKit; count and report failures.
2. **Desalt / defragment** — keep the largest fragment of multi-component entries
   (e.g. sodium saccharin → saccharin anion).
3. **Canonicalize** SMILES.
4. **Deduplicate** on canonical SMILES. Without this, the same molecule written two
   ways can land in both train and test, leaking the label.
5. **Drop conflicting labels** — the same canonical SMILES annotated with two
   different tastes is removed and logged.
6. **Filter** to the six target classes.

Output: `data/processed/tastants.parquet` with columns
`id, smiles_canonical, taste, pubchem_cid, source`.

**No data is dropped silently.** Every failed parse, every coerced descriptor
column, every conflicting label is counted and reported, so the EDA can state
"started with 2944, continued with N, here is the breakdown of the difference."

## Splits

Two split files, both generated **before and independently of** featurization, so
every model is evaluated on exactly the same molecules regardless of which
representation it consumes:

- **`data/splits/random.json`** — stratified three-way train / val / test split with a
  fixed seed. Comparable to published literature.
- **`data/splits/scaffold.json`** — Bemis-Murcko scaffold split. Under a random split,
  close analogues of the same molecular skeleton appear in both train and test and
  scores inflate; the scaffold split measures generalization to unseen skeletons.

Both are reported. The gap between them is itself a finding worth writing up.

The split is **three-way** on purpose: the GNN early-stops on validation macro-F1
and the classical models tune hyperparameters on validation, so both report on an
untouched test set. A two-way split would force the GNN to early-stop on test and
bias the comparison in its favor.

Split files are small and are **committed to git**, so the exact same test set is
reproduced on any clone or any later re-run.

## Method 1 — Classical ML (notebook 03)

**Representations**, compared against each other:
- Morgan / ECFP fingerprints, 1024 bits, radius 2
- MACCS keys, 167 bits
- Mordred descriptors

Mordred writes error strings into cells it cannot compute. These are coerced to
numeric; columns more than 20% missing are dropped; the rest are median-imputed.
The imputer lives **inside** the pipeline so the median is computed from training
folds only.

**Models:** Logistic Regression (honest baseline), Random Forest, XGBoost.

**Class imbalance:** `class_weight` is the primary approach. SMOTE is evaluated as
a compared variant. SMOTE is applied **only to the training fold, inside an
`imblearn.Pipeline`** — applying it before the split leaks synthetic relatives of
test molecules into training and inflates scores. Wrapping it in the pipeline makes
that mistake structurally impossible rather than merely discouraged.

**Metrics:** macro-F1, balanced accuracy, per-class F1, one-vs-rest macro ROC-AUC,
and the confusion matrix. **Accuracy is explicitly not a headline metric** — with
this imbalance, a model that answers "bitter" to everything scores well on it.

**Explainability:** SHAP is run on the **descriptor** model, not the fingerprint
model. "Bit #713 is important" teaches nothing, whereas "logP and TPSA drive the
bitter/sweet boundary" is a claim that can be checked against the biochemical
literature. For the fingerprint model, important bits are instead decoded back to
their substructures and highlighted on the molecule.

## Method 2 — Graph Neural Network (notebook 04)

**Graph construction** (`features/graphs.py`), SMILES → PyG `Data`:
- Node features: atomic number, degree, formal charge, hybridization, aromaticity,
  attached hydrogen count, chirality — one-hot encoded.
- Edge features: bond type, conjugation, ring membership, stereochemistry.
- `edge_index` built from the RDKit adjacency matrix.

**Model:** `torch_geometric.nn.models.AttentiveFP`.

**Training:** Adam, lr 1e-3, dropout 0.2, class-weighted cross-entropy, early
stopping on validation macro-F1, loss curves plotted per epoch.

**Interpretability:** attention weights are projected back onto atoms and the
molecule is colored by them, answering "which functional group is the model
looking at when it calls this bitter?" This is compared against the SHAP findings
from Method 1 — whether the two independent explanations tell the same story is
one of the more interesting results in the project.

## Method 3 — E-Tongue Sensor Signals (notebook 05)

15-channel time-series voltage readings from IBM chemsense are converted to
Gramian Angular Field images with `pyts`, then fed to an ImageNet-pretrained
ResNet18 (frozen backbone, new classification head).

**A baseline is mandatory.** Summary statistics per channel (mean, standard
deviation, slope, min/max) are extracted from the same series and fed to a Random
Forest. If GAF+CNN does not beat this baseline, the report says so plainly —
a visually impressive method that adds nothing must be reported as adding nothing.

The dataset is small, so results are reported as mean ± standard deviation over
cross-validation folds rather than from a single split.

## Comparison (notebook 06)

Methods 1 and 2 solve the same task on the same test set and are directly
comparable; the comparison table is for them.

**Method 3 is not placed in that table.** It uses different data and solves a
different task (classifying wine samples, not molecules). Ranking it against
Methods 1 and 2 would be meaningless. It appears in its own section as the answer
to "what do you do when you don't know the sample's chemical formula?"

## Streamlit Demo (`app/streamlit_app.py`)

The user pastes a SMILES string or picks a preset example (caffeine → bitter,
sucralose → sweet, MSG → umami). The app renders the molecule with RDKit, runs
**both** the Random Forest and the AttentiveFP model, and shows the six taste
probabilities side by side. Where the two models disagree is the most instructive
part of the demo.

The `streamlit-ketcher` drawing widget is a nice addition but not required. The
SMILES-input version ships first; Ketcher is added only if it installs cleanly.

If a trained model file is missing, the app does not crash — it tells the user
which notebook to run first.

## Testing

Notebooks are not tested; `src/ctp/` is. Four areas, with pytest:

1. **Leakage test** — read the split files and assert that the canonical-SMILES
   sets of train, val, and test are pairwise disjoint. This test exists so that a
   future change to the data pipeline cannot silently reintroduce leakage.
2. **Featurization determinism** — the same SMILES featurized twice yields a
   bit-identical vector.
3. **Cleaning functions** — small, explicit cases for desalting, conflicting-label
   removal, and deduplication.
4. **Metrics** — macro-F1 verified against a hand-computable confusion matrix.

## Error Handling

- Nothing is dropped silently; every exclusion is counted and surfaced in the report.
- Downloading is the only step requiring network access. On failure it stops with a
  clear message and leaves no partial file behind.
- Mordred computation errors are coerced and counted, not swallowed.
- The Streamlit app degrades with an instruction rather than a traceback when
  artifacts are missing.

## Reproducibility

- A single seed in `config.py` seeds `random`, `numpy`, and `torch` together.
- Split files are committed, so the test set is stable across clones and across time.
- Metrics are written to `results/*.json` and committed; README tables are generated
  from those files rather than typed by hand.
- Raw data and model weights are gitignored and regenerated with `make data` and the
  training notebooks.
- `requirements.txt` pins exact versions.

## Out of Scope

- FartDB / HuggingFace large-scale corpus and generative molecule design.
- E-nose and machine-vision (E-eye) modalities and multi-modal data fusion.
- Deploying the Streamlit app to a public host.
- The HyperChem 3D structures from the ChemTastesDB archive.
