"""Method 3 end to end: GAF+CNN against the summary-statistics baseline.

Both methods see the same 68 samples on the same stratified folds, and both report
through the project's standard metric function. The comparison at the end states the
gap in units of the fold-to-fold standard deviation, because with 68 samples and
roughly 14 test samples per fold a small difference means nothing.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ctp.config import RESULTS_DIR, SEED, set_seed
from ctp.data.chemsense import WINE_CLASSES, encode_wine_labels, load_traces
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.gaf import encode_dataset
from ctp.models.etongue_baseline import build_baseline, summary_features
from ctp.models.etongue_cnn import build_head, embed, fit_head, predict_proba

N_FOLDS = 5


def _fold_metrics(y_true_names, y_pred_names, proba) -> dict:
    return classification_metrics(
        y_true_names, y_pred_names, y_proba=proba, labels=list(WINE_CLASSES)
    )


def _summarise(fold_results: list[dict]) -> dict:
    scores = [result["macro_f1"] for result in fold_results]
    return {
        "folds": fold_results,
        "macro_f1_mean": float(np.mean(scores)),
        "macro_f1_std": float(np.std(scores)),
        "macro_f1_min": float(np.min(scores)),
        "macro_f1_max": float(np.max(scores)),
    }


def _compare_methods(cnn: dict, baseline: dict) -> dict:
    """Compare two method summaries produced by `_summarise` on identical folds.

    The pooled spread is a root-mean-square of the two fold-to-fold standard
    deviations, not their mean: variances add, not SDs, and mean-of-SDs only
    matches RMS when the two SDs are equal. It diverges most exactly when one
    method's spread collapses to zero, as summary_rf's does here - averaging
    would quietly halve the only real spread and inflate the gap ratio.

    summary_rf's zero spread is itself suspect: it comes from scoring macro-F1
    1.0 (the ceiling) on every fold, so it cannot be evidence of a genuinely
    zero noise floor - a ceiling-pinned score has nowhere to fluctuate but
    down. `ceiling_effect_present` surfaces that so a reader (or a later
    caveat) doesn't have to trust the pooled figure blind.
    """
    gap = cnn["macro_f1_mean"] - baseline["macro_f1_mean"]
    pooled_std = float(np.sqrt(np.mean([cnn["macro_f1_std"] ** 2, baseline["macro_f1_std"] ** 2])))
    ceiling_effect_present = bool(
        (cnn["macro_f1_mean"] == 1.0 and cnn["macro_f1_std"] == 0.0)
        or (baseline["macro_f1_mean"] == 1.0 and baseline["macro_f1_std"] == 0.0)
    )
    return {
        "gap_cnn_minus_baseline": gap,
        "pooled_fold_std": pooled_std,
        "fold_std_by_method": {
            "gaf_cnn": cnn["macro_f1_std"],
            "summary_rf": baseline["macro_f1_std"],
        },
        "gap_in_pooled_std": float(abs(gap) / pooled_std) if pooled_std > 0 else None,
        "distinguishable": bool(pooled_std > 0 and abs(gap) > pooled_std),
        "ceiling_effect_present": ceiling_effect_present,
    }


def run_cross_validation() -> dict:
    set_seed()

    X, y_names, sample_ids = load_traces()
    codes = encode_wine_labels(y_names)

    print(f"loaded {X.shape[0]} traces of shape {X.shape[1:]} across {len(WINE_CLASSES)} classes")

    # Encode and embed once. The backbone is frozen and label-blind, so this is a
    # fixed transformation of the inputs, not something fitted on the data.
    mosaics = encode_dataset(X)
    embeddings = embed(mosaics)
    baseline_features, _ = summary_features(X)
    print(f"mosaics {mosaics.shape}, embeddings {embeddings.shape}, "
          f"baseline features {baseline_features.shape}")

    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_assignments = list(splitter.split(np.zeros(len(codes)), codes))

    cnn_results, baseline_results = [], []
    for fold_index, (train_idx, test_idx) in enumerate(fold_assignments, start=1):
        y_test_names = y_names[test_idx]

        # Standardise on the training fold only, then apply to test. Fitting the
        # scaler on all 68 rows would let test-fold statistics into training — a
        # small leak on this dataset, but exactly the kind that makes a 68-sample
        # result untrustworthy. Measured worth it: standardising cut the fold-to-fold
        # spread from 0.094 to 0.041 at the same mean.
        scaler = StandardScaler().fit(embeddings[train_idx])

        head = build_head(seed=SEED + fold_index)
        fit_head(head, scaler.transform(embeddings[train_idx]), codes[train_idx],
                 seed=SEED + fold_index)
        cnn_proba = predict_proba(head, scaler.transform(embeddings[test_idx]))
        cnn_pred = np.array([WINE_CLASSES[index] for index in cnn_proba.argmax(axis=1)])
        cnn_metrics = _fold_metrics(y_test_names, cnn_pred, cnn_proba)
        cnn_metrics["fold"] = fold_index
        cnn_metrics["n_test"] = int(len(test_idx))
        cnn_results.append(cnn_metrics)

        forest = build_baseline(seed=SEED + fold_index)
        forest.fit(baseline_features[train_idx], y_names[train_idx])
        forest_proba_raw = forest.predict_proba(baseline_features[test_idx])
        # Re-order the forest's columns into WINE_CLASSES order; a fold whose training
        # split lacks a class would otherwise silently misalign the probabilities.
        forest_proba = np.zeros((len(test_idx), len(WINE_CLASSES)))
        for column, name in enumerate(forest.classes_):
            forest_proba[:, WINE_CLASSES.index(name)] = forest_proba_raw[:, column]
        forest_pred = forest.predict(baseline_features[test_idx])
        forest_metrics = _fold_metrics(y_test_names, forest_pred, forest_proba)
        forest_metrics["fold"] = fold_index
        forest_metrics["n_test"] = int(len(test_idx))
        baseline_results.append(forest_metrics)

        print(f"  fold {fold_index}: n_test {len(test_idx):2d}  "
              f"CNN {cnn_metrics['macro_f1']:.3f}  baseline {forest_metrics['macro_f1']:.3f}")

    cnn = _summarise(cnn_results)
    baseline = _summarise(baseline_results)

    comparison = _compare_methods(cnn, baseline)
    payload = {
        "n_samples": int(X.shape[0]),
        "n_folds": N_FOLDS,
        "classes": list(WINE_CLASSES),
        "sample_ids": sample_ids,
        "chance_level_macro_f1": 1.0 / len(WINE_CLASSES),
        "methods": {"gaf_cnn": cnn, "summary_rf": baseline},
        "comparison": comparison,
    }

    print()
    print(f"GAF+CNN  macro-F1 {cnn['macro_f1_mean']:.3f} +/- {cnn['macro_f1_std']:.3f}")
    print(f"baseline macro-F1 {baseline['macro_f1_mean']:.3f} +/- {baseline['macro_f1_std']:.3f}")
    print(f"gap {comparison['gap_cnn_minus_baseline']:+.3f}, pooled fold sd (RMS) "
          f"{comparison['pooled_fold_std']:.3f} -> "
          f"{'distinguishable' if comparison['distinguishable'] else 'NOT distinguishable'}")
    if comparison["gap_in_pooled_std"] is not None:
        print(f"gap is {comparison['gap_in_pooled_std']:.2f}x the pooled fold sd")
    if comparison["ceiling_effect_present"]:
        print("caveat: one method sits at the macro-F1 ceiling (1.000) with zero "
              "measured spread on this run - that zero is a ceiling artifact, not "
              "evidence of a genuinely noise-free method, so the pooled sd above "
              "understates the true denominator and the ratio should not be read "
              "with more confidence than that.")
    print(f"chance-level macro-F1 for {len(WINE_CLASSES)} balanced classes: "
          f"{payload['chance_level_macro_f1']:.3f}")

    return payload


def main() -> None:
    payload = run_cross_validation()
    path = save_metrics("etongue_cv", payload, results_dir=RESULTS_DIR)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
