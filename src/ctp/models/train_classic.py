"""Train every classical model / feature / split combination and record results.

Both split strategies are run, and both sets of numbers are reported. The gap
between the random and scaffold results is the honest estimate of how much of the
random-split score comes from having seen close analogues during training.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from ctp.config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
    TASTE_CLASSES,
    decode_labels,
    encode_labels,
    set_seed,
)
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.fingerprints import featurize
from ctp.models.classic import FEATURE_KINDS, MODELS, build_pipeline, load_features
from ctp.persistence import save_classic
from ctp.splits import load_split, split_frame

SPLIT_NAMES = ("random", "scaffold")

# The combination the demo serves. maccs+rf is Plan 1's best classical result
# (macro-F1 0.679, random test fold), and MACCS is the only fingerprint fast enough
# to featurize inside a web request — Mordred takes seconds per molecule.
DEMO_MODEL = "rf"
DEMO_FEATURE_KIND = "maccs"
DEMO_SPLIT = "random"


def _fit_and_score(
    model: str,
    feature_kind: str,
    matrix,
    ids,
    labels,
    split,
    resampling: str = "class_weight",
) -> dict:
    index_of = {molecule_id: position for position, molecule_id in enumerate(ids)}

    def rows(fold: str):
        positions = [index_of[i] for i in split[fold] if i in index_of]
        return matrix[positions], labels[positions]

    X_train, y_train = rows("train")
    X_test, y_test = rows("test")

    pipeline = build_pipeline(model, feature_kind, seed=SEED, resampling=resampling)

    if model == "xgb" and resampling == "class_weight":
        # XGBoost has no class_weight parameter, so balancing is supplied as
        # per-sample weights instead. Same intent, different mechanism.
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        pipeline.fit(X_train, y_train, model__sample_weight=weights)
    else:
        pipeline.fit(X_train, y_train)

    y_pred = decode_labels(pipeline.predict(X_test))

    y_proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X_test)
        # The estimator's `classes_` are integer codes into TASTE_CLASSES. Rebuild
        # the column order so column j always means TASTE_CLASSES[j], whatever
        # subset of classes happened to appear in this training fold. This holds
        # for logreg and rf regardless of which classes are missing. XGBoost's
        # sklearn API is stricter: it requires the encoded labels in a training
        # fold to form a contiguous 0..k-1 range, and raises
        # `ValueError: Invalid classes inferred...` if a fold is missing a class
        # from the middle of that range rather than only from the end. That means
        # a fold missing a middle class fails loudly at fit time instead of being
        # silently misordered here. It does not trigger on any split currently in
        # this repository, since every training fold contains all five classes.
        column_for = {int(code): position for position, code in enumerate(pipeline.named_steps["model"].classes_)}
        y_proba = np.column_stack(
            [
                proba[:, column_for[code]] if code in column_for else np.zeros(len(proba))
                for code in range(len(TASTE_CLASSES))
            ]
        )

    return classification_metrics(
        decode_labels(y_test), y_pred, y_proba=y_proba, labels=TASTE_CLASSES
    )


def _checkpoint_demo_model(tastants: pd.DataFrame, label_of: dict[str, str]) -> None:
    """Fit the demo's classical model on the training fold and save it.

    Deliberately the training fold, not the whole dataset: a model fitted on all
    2289 molecules would recognise anything the user pastes from the data, and the
    demo would be showing memorisation while implying generalisation.
    """
    split = load_split(SPLITS_DIR / f"{DEMO_SPLIT}.json")
    train = split_frame(tastants, split, "train")

    features = featurize(train["smiles_canonical"].tolist(), kind=DEMO_FEATURE_KIND)
    labels = encode_labels(train["taste"].astype(str).tolist())

    pipeline = build_pipeline(DEMO_MODEL, DEMO_FEATURE_KIND)
    pipeline.fit(features, labels)

    path = save_classic(pipeline, feature_kind=DEMO_FEATURE_KIND, n_train=len(train))
    print(f"  checkpointed {DEMO_FEATURE_KIND}+{DEMO_MODEL} on {len(train)} training molecules -> {path}")


def main() -> None:
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    label_of = dict(zip(tastants["id"].astype(str), tastants["taste"].astype(str)))

    for split_name in SPLIT_NAMES:
        split = load_split(SPLITS_DIR / f"{split_name}.json")
        runs: dict[str, dict] = {}

        for feature_kind, model in product(FEATURE_KINDS, MODELS):
            matrix, ids = load_features(feature_kind)
            labels = encode_labels([label_of[i] for i in ids])

            result = _fit_and_score(model, feature_kind, matrix, ids, labels, split)
            key = f"{feature_kind}__{model}"
            runs[key] = result
            print(
                f"{split_name:<9} {key:<18} "
                f"macro-F1 {result['macro_f1']:.3f}  "
                f"bal-acc {result['balanced_accuracy']:.3f}  "
                f"AUC {result['macro_roc_auc_ovr']:.3f}"
            )

        path = save_metrics(f"classic_{split_name}", runs)
        print(f"\nwrote {path}\n")

    _checkpoint_demo_model(tastants, label_of)

    compare_resampling(tastants, label_of)


def compare_resampling(tastants: pd.DataFrame, label_of: dict[str, str]) -> None:
    """Class weighting versus SMOTE, on the random split, for the tree models.

    The spec makes class weighting the primary strategy; this run is what justifies
    that choice with a number instead of an assertion. SMOTE interpolates between
    neighbouring minority samples, which is a questionable operation on molecular
    fingerprints - the midpoint of two bit vectors corresponds to no real molecule -
    so it is worth knowing whether it helps here at all.
    """
    split = load_split(SPLITS_DIR / "random.json")
    comparison: dict[str, dict] = {}

    for feature_kind, model, resampling in product(
        ("morgan", "mordred"), ("rf", "xgb"), ("class_weight", "smote", "none")
    ):
        matrix, ids = load_features(feature_kind)
        labels = encode_labels([label_of[i] for i in ids])

        result = _fit_and_score(
            model, feature_kind, matrix, ids, labels, split, resampling=resampling
        )
        key = f"{feature_kind}__{model}__{resampling}"
        comparison[key] = result
        print(f"smote-cmp {key:<28} macro-F1 {result['macro_f1']:.3f}")

    path = save_metrics("classic_smote_comparison", comparison)
    print(f"\nwrote {path}\n")


if __name__ == "__main__":
    main()
