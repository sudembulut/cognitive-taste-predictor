"""Saving and loading the two molecular models the demo serves.

Training a model and serving it are different jobs with different lifetimes, and
this module is the seam between them. Everything it writes is self-describing: the
weights travel with the feature kind they expect, the size of the fold they were fit
on, and the class order they assume, so a loader never has to guess and a stale
artefact fails loudly instead of quietly meaning something else.

Checkpoints live in `models/`, which is gitignored — they are reproducible outputs,
not source. Their absence is an ordinary state, not an error condition, which is why
`MissingArtefactError` carries the make target that creates them.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from ctp.config import MODELS_DIR, SEED, TASTE_CLASSES
from ctp.models.gnn import build_model
from ctp.openmp import single_threaded

CLASSIC_CHECKPOINT = "classic_maccs_rf.joblib"
GNN_CHECKPOINT = "gnn_attentivefp.pt"

CHECKPOINT_TARGET = "make checkpoints"


class MissingArtefactError(FileNotFoundError):
    """A checkpoint the caller needs has not been produced yet.

    Carries the make target that creates it so callers — the Streamlit app in
    particular — can tell the user what to run instead of showing a traceback.
    """

    def __init__(self, path: Path, make_target: str = CHECKPOINT_TARGET) -> None:
        self.path = path
        self.make_target = make_target
        super().__init__(f"{path} not found. Run `{make_target}` to create it.")


def _check_class_order(classes: list[str], path: Path) -> None:
    if classes != list(TASTE_CLASSES):
        raise ValueError(
            f"{path} was written with class order {classes}, but this project now uses "
            f"{list(TASTE_CLASSES)}. Its probability columns would be misread. "
            f"Re-create it with `{CHECKPOINT_TARGET}`."
        )


def _fitted_classes(pipeline) -> list[str]:
    """The taste names this pipeline's probability columns actually mean, in order.

    `predict_proba` returns one column per entry of the estimator's `classes_`, which
    are the integer codes into `TASTE_CLASSES` that `encode_labels` produced — and only
    the ones that appeared in the fold it was fitted on. Reading them off the fitted
    estimator, rather than writing `TASTE_CLASSES` down again, is what gives
    `_check_class_order` something real to check: a checkpoint fitted on a fold missing
    a class has fewer columns than the five the demo reads positionally, and would
    silently misname every taste after the gap. `train_classic._fit_and_score` already
    refuses to assume this at evaluation time; the checkpoint should not be the one
    place it is trusted blind.

    A `Pipeline` forwards `classes_` to its final step, so this works for both the
    plain and the resampling pipeline `ctp.models.classic.build_pipeline` returns.
    """
    return [TASTE_CLASSES[int(code)] for code in pipeline.classes_]


def save_classic(pipeline, feature_kind: str, n_train: int, models_dir: Path = MODELS_DIR) -> Path:
    """Pickle a fitted classical pipeline together with its provenance."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / CLASSIC_CHECKPOINT
    joblib.dump(
        {
            "pipeline": pipeline,
            "metadata": {
                "feature_kind": feature_kind,
                "n_train": int(n_train),
                "classes": _fitted_classes(pipeline),
                "seed": SEED,
            },
        },
        path,
    )
    return path


def load_classic(models_dir: Path = MODELS_DIR):
    """Load the classical pipeline and its metadata."""
    path = models_dir / CLASSIC_CHECKPOINT
    if not path.is_file():
        raise MissingArtefactError(path)

    payload = joblib.load(path)
    metadata = payload["metadata"]
    _check_class_order(metadata["classes"], path)
    return payload["pipeline"], metadata


def save_gnn(
    model,
    config: dict,
    node_dim: int,
    edge_dim: int,
    n_train: int,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Save AttentiveFP's weights plus everything needed to rebuild its architecture.

    A state dict alone is not loadable: `build_model` needs the input widths and the
    hyperparameters that shaped the layers. Storing them together means the loader
    never has to re-read `results/gnn_random.json` or the graph vocabulary.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / GNN_CHECKPOINT
    torch.save(
        {
            "state_dict": model.state_dict(),
            "metadata": {
                "config": dict(config),
                "node_dim": int(node_dim),
                "edge_dim": int(edge_dim),
                "n_train": int(n_train),
                # Unlike the classical pipeline there is nothing to read back off the
                # model here, and nothing to read back is the point: the output layer
                # is built with `out_channels=len(TASTE_CLASSES)` and trained against
                # `encode_labels` codes, so column j means `TASTE_CLASSES[j]` by
                # construction whatever classes the fold happened to contain. A fold
                # missing a class produces a dead column, not a shifted one.
                "classes": list(TASTE_CLASSES),
                "seed": SEED,
            },
        },
        path,
    )
    return path


def load_gnn(models_dir: Path = MODELS_DIR):
    """Rebuild AttentiveFP from its checkpoint, in eval mode, plus its metadata."""
    path = models_dir / GNN_CHECKPOINT
    if not path.is_file():
        raise MissingArtefactError(path)

    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    _check_class_order(metadata["classes"], path)

    config = metadata["config"]
    # Both `build_model` and `load_state_dict` are torch work large enough to
    # cross the parallel grain size once xgboost's OpenMP runtime has claimed the
    # process — see `ctp.openmp.single_threaded`'s docstring, which records
    # `load_state_dict` as a separately reproduced crash site (a tensor-copy
    # crash, not a kernel-dispatch one).
    with single_threaded():
        model = build_model(
            metadata["node_dim"],
            metadata["edge_dim"],
            hidden_channels=config["hidden_channels"],
            num_layers=config["num_layers"],
            num_timesteps=config["num_timesteps"],
            dropout=config["dropout"],
        )
        model.load_state_dict(payload["state_dict"])
    # Eval mode is not cosmetic here: AttentiveFP has dropout, and a demo that
    # returned a different answer each time the user pressed the button would be
    # indistinguishable from a bug.
    model.eval()
    return model, metadata
