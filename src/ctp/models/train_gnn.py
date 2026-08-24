"""Train AttentiveFP on both splits, selecting on validation and reporting on test.

Two things distinguish this from Plan 1's classical training run.

First, hyperparameters are chosen on the validation fold. Plan 1 hardcoded them and
never touched `val`; the spec's justification for a three-way split assumed
otherwise, and this restores it.

Second, every configuration is trained under several seeds and reported as a mean
with a spread. A single GNN run is noisy enough that one number could beat or lose
to Plan 1's Random Forest by accident, and the comparison this plan exists to make
would then be reporting a coin flip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from ctp.config import PROCESSED_DIR, RESULTS_DIR, SEED, SPLITS_DIR, TASTE_CLASSES, set_seed
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.graphs import VOCABULARY_FILENAME, GraphVocabulary, build_dataset
from ctp.models.classic import decode_labels
from ctp.models.gnn import build_model, class_weights, fit, predict
from ctp.persistence import save_gnn
from ctp.splits import load_split, split_frame

SPLIT_NAMES = ("random", "scaffold")

# The split whose trained weights the demo serves.
DEMO_SPLIT = "random"

# Deliberately small. The point is to exercise validation-based selection honestly,
# not to squeeze the last hundredth out of macro-F1 — and a large grid searched on
# 344 validation molecules would mostly be fitting validation noise.
HYPERPARAMETER_GRID: tuple[dict, ...] = (
    {"hidden_channels": 64, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 128, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 64, "num_layers": 3, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 64, "num_layers": 2, "num_timesteps": 3, "dropout": 0.3, "lr": 1e-3},
)

SEEDS: tuple[int, ...] = (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)

BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 25


def load_graph_folds(split_name: str) -> dict[str, list]:
    """Encode each fold of a committed split as PyG graphs."""
    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)
    split = load_split(SPLITS_DIR / f"{split_name}.json")

    folds = {}
    for fold in ("train", "val", "test"):
        frame = split_frame(tastants, split, fold)
        dataset = build_dataset(frame, vocab)
        if len(dataset) != len(frame):
            raise ValueError(
                f"{split_name}/{fold}: encoded {len(dataset)} graphs for {len(frame)} molecules. "
                "Every split molecule must encode, or this model is scored on a different "
                "test set than Plan 1's."
            )
        folds[fold] = dataset
    return folds


def _loaders(folds: dict[str, list], seed: int) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(folds["train"], batch_size=BATCH_SIZE, shuffle=True, generator=generator),
        "val": DataLoader(folds["val"], batch_size=BATCH_SIZE, shuffle=False),
        "test": DataLoader(folds["test"], batch_size=BATCH_SIZE, shuffle=False),
    }


def search_hyperparameters(folds: dict[str, list], vocab: GraphVocabulary, seed: int = SEED) -> tuple[dict, list[dict]]:
    """Pick a configuration on validation macro-F1. The test fold is not touched."""
    weights = class_weights(folds["train"])
    loaders = _loaders(folds, seed)

    trials = []
    for config in HYPERPARAMETER_GRID:
        model = build_model(
            vocab.node_width(),
            vocab.edge_width(),
            hidden_channels=config["hidden_channels"],
            num_layers=config["num_layers"],
            num_timesteps=config["num_timesteps"],
            dropout=config["dropout"],
            seed=seed,
        )
        outcome = fit(
            model,
            loaders["train"],
            loaders["val"],
            weights,
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
            lr=config["lr"],
            seed=seed,
        )
        trials.append({"config": config, "val_macro_f1": outcome["best_val_macro_f1"], "best_epoch": outcome["best_epoch"]})
        print(f"    {config} -> val macro-F1 {outcome['best_val_macro_f1']:.3f} @ epoch {outcome['best_epoch']}")

    best = max(trials, key=lambda trial: trial["val_macro_f1"])
    return best["config"], trials


def run_seed(folds: dict[str, list], vocab: GraphVocabulary, config: dict, seed: int) -> dict:
    """Train one model under one seed and score it on the test fold."""
    weights = class_weights(folds["train"])
    loaders = _loaders(folds, seed)

    model = build_model(
        vocab.node_width(),
        vocab.edge_width(),
        hidden_channels=config["hidden_channels"],
        num_layers=config["num_layers"],
        num_timesteps=config["num_timesteps"],
        dropout=config["dropout"],
        seed=seed,
    )
    outcome = fit(
        model,
        loaders["train"],
        loaders["val"],
        weights,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=config["lr"],
        seed=seed,
    )

    y_true_codes, proba = predict(model, loaders["test"])
    y_pred_codes = proba.argmax(axis=1)

    payload = classification_metrics(
        decode_labels(y_true_codes),
        decode_labels(y_pred_codes),
        y_proba=proba,
        labels=TASTE_CLASSES,
    )
    payload["seed"] = seed
    payload["best_epoch"] = outcome["best_epoch"]
    payload["best_val_macro_f1"] = outcome["best_val_macro_f1"]
    payload["history"] = outcome["history"]
    return payload


def _checkpoint_demo_model(folds: dict[str, list], vocab: GraphVocabulary, config: dict) -> None:
    """Fit AttentiveFP on the demo split's training fold and save it.

    Fit once under the fixed SEED rather than swept over SEEDS: the demo serves a
    single checkpoint, not a distribution of them, so there is nothing to average.
    """
    demo_model = build_model(
        vocab.node_width(),
        vocab.edge_width(),
        hidden_channels=config["hidden_channels"],
        num_layers=config["num_layers"],
        num_timesteps=config["num_timesteps"],
        dropout=config["dropout"],
        seed=SEED,
    )
    fit(
        demo_model,
        DataLoader(folds["train"], batch_size=BATCH_SIZE, shuffle=True,
                   generator=torch.Generator().manual_seed(SEED)),
        DataLoader(folds["val"], batch_size=BATCH_SIZE, shuffle=False),
        class_weights(folds["train"]),
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=config["lr"],
        seed=SEED,
    )
    checkpoint = save_gnn(
        demo_model,
        config=config,
        node_dim=vocab.node_width(),
        edge_dim=vocab.edge_width(),
        n_train=len(folds["train"]),
    )
    print(f"  checkpointed AttentiveFP on {len(folds['train'])} training molecules -> {checkpoint}")


def main() -> None:
    set_seed()
    vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)

    for split_name in SPLIT_NAMES:
        print(f"\n=== {split_name} split ===")
        folds = load_graph_folds(split_name)
        print(f"  folds: {[(k, len(v)) for k, v in folds.items()]}")

        print("  hyperparameter search on validation:")
        config, trials = search_hyperparameters(folds, vocab)
        print(f"  selected: {config}")

        runs = [run_seed(folds, vocab, config, seed) for seed in SEEDS]
        scores = [run["macro_f1"] for run in runs]
        print(f"  test macro-F1 over {len(SEEDS)} seeds: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

        payload = {
            "selected_config": config,
            "search_trials": trials,
            "seeds": list(SEEDS),
            "runs": runs,
            "macro_f1_mean": float(np.mean(scores)),
            "macro_f1_std": float(np.std(scores)),
            "macro_f1_min": float(np.min(scores)),
            "macro_f1_max": float(np.max(scores)),
        }
        path = save_metrics(f"gnn_{split_name}", payload)
        print(f"  wrote {path}")

        if split_name == DEMO_SPLIT:
            _checkpoint_demo_model(folds, vocab, config)


if __name__ == "__main__":
    main()
