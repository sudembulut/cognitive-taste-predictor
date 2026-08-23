"""Shared OpenMP thread-scoping guard.

Extracted from `ctp.models.gnn` so a second crash site (`ctp.features.gaf`) can
reuse the same guard instead of duplicating it.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def single_threaded():
    """Third OpenMP guard in this codebase — scoped, unlike the other two.

    `conftest.py` and `src/ctp/__init__.py` both `import xgboost` before anything
    else, so xgboost's OpenMP runtime always wins the race against torch's bundled
    copy. That avoids a segfault when xgboost later fits a model, but it creates a
    different one: once xgboost's OpenMP runtime has claimed the process, torch's
    own multi-threaded kernels segfault the first time they actually dispatch
    parallel work.

    Reproduced two ways: (1) a plain `import xgboost; import torch; ...;
    F.softmax(...)` script, exit code 139; (2) empirically in this module, by
    process of elimination while wrapping calls one at a time. The crash is
    *not* unique to AttentiveFP's forward pass, as first suspected — every one of
    the following segfaulted when left outside this scope, each confirmed with a
    standalone repro: the forward call itself, `loss.backward()`,
    `optimizer.step()` (Adam's own elementwise parameter update), the post-forward
    `F.softmax` call in `predict`, and `copy.deepcopy(model.state_dict())` /
    `model.load_state_dict(...)` in `fit` (plain tensor copies, not AttentiveFP
    internals). So the real trigger is any multi-threaded torch kernel dispatch,
    of any kind, once xgboost's OpenMP has loaded — not something specific to this
    one model's forward pass. That is why `train_one_epoch` wraps its whole
    per-batch body, `predict` wraps forward through `F.softmax`, and `fit` wraps
    its whole checkpoint/loop body (which is otherwise just calls into the
    already-wrapped `train_one_epoch`/`predict`, plus the deepcopy/load_state_dict
    calls) — not just the bare model call in each.

    Restricting torch to a single thread avoids the crash, but unlike the other
    two guards it is not free: measured on this dataset, an epoch takes 0.55 s
    single-threaded against 0.40 s multi-threaded, a 38% slowdown. Because it has a
    real cost, this guard is scoped to only the functions that actually run or
    checkpoint the model (`train_one_epoch`, `predict`, `fit`) instead of being
    applied for the life of the process like the other two — merely importing this
    module, or doing ordinary tensor work elsewhere (e.g. `ctp.features.graphs`),
    pays nothing. The previous thread count is restored afterwards either way.

    A second crash site turned up in `ctp.features.gaf.to_model_input`, whose
    `F.interpolate(..., mode="bilinear")` call segfaulted the same way for the same
    reason — that is what motivated moving this helper out of `ctp.models.gnn` and
    into this shared module, so both call sites can use it without duplicating the
    logic (or the reasoning above).
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
