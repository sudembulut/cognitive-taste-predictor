import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from ctp.data.chemsense import WINE_CLASSES
from ctp.models import etongue_cnn


@pytest.fixture(scope="module")
def mosaics():
    rng = np.random.default_rng(0)
    return rng.uniform(-1.0, 1.0, size=(6, 320, 320)).astype(np.float32)


def test_backbone_is_frozen_and_in_eval_mode():
    backbone = etongue_cnn.build_backbone()

    assert not backbone.training
    assert all(not parameter.requires_grad for parameter in backbone.parameters())


def test_embed_returns_one_vector_per_sample(mosaics):
    embeddings = etongue_cnn.embed(mosaics)

    assert embeddings.shape == (6, etongue_cnn.EMBEDDING_DIM)
    assert np.isfinite(embeddings).all()


def test_embedding_is_deterministic(mosaics):
    # The whole "embed once, train the head per fold" design rests on this.
    assert np.allclose(etongue_cnn.embed(mosaics), etongue_cnn.embed(mosaics), atol=1e-6)


def test_embedding_is_independent_of_batch_size(mosaics):
    # BatchNorm in train mode would make this fail; it passes only because the
    # backbone is in eval mode and uses its running statistics.
    assert np.allclose(
        etongue_cnn.embed(mosaics, batch_size=2),
        etongue_cnn.embed(mosaics, batch_size=6),
        atol=1e-5,
    )


def test_head_is_shaped_for_the_seven_wine_classes():
    head = etongue_cnn.build_head()

    assert head.in_features == etongue_cnn.EMBEDDING_DIM
    assert head.out_features == len(WINE_CLASSES) == 7


def test_head_initialisation_is_seeded():
    first = etongue_cnn.build_head(seed=7)
    second = etongue_cnn.build_head(seed=7)
    different = etongue_cnn.build_head(seed=8)

    assert torch.allclose(first.weight, second.weight)
    assert not torch.allclose(first.weight, different.weight)


def test_fit_head_drives_the_loss_down_on_a_separable_problem():
    rng = np.random.default_rng(1)
    embeddings = np.concatenate([
        rng.normal(offset, 0.05, size=(5, etongue_cnn.EMBEDDING_DIM))
        for offset in range(7)
    ]).astype(np.float32)
    embeddings = (embeddings - embeddings.mean(axis=0)) / (embeddings.std(axis=0) + 1e-8)
    codes = np.repeat(np.arange(7), 5)

    head = etongue_cnn.build_head()
    outcome = etongue_cnn.fit_head(head, embeddings, codes)

    # Measured on this exact synthetic problem with the default lr and epochs:
    # 1.926 -> 0.547. The assertion is "loss more than halved", not an absolute
    # floor — 35 synthetic 512-d vectors converge far more slowly than the real
    # ReLU embeddings do (those reach ~0.035), and an absolute threshold tuned to
    # the real data would fail here for no useful reason.
    first_loss = outcome["history"][0]["train_loss"]
    assert outcome["final_loss"] < first_loss / 2
    assert len(outcome["history"]) == 200


def test_predict_proba_returns_normalised_rows():
    rng = np.random.default_rng(2)
    embeddings = rng.normal(size=(4, etongue_cnn.EMBEDDING_DIM)).astype(np.float32)
    head = etongue_cnn.build_head()

    proba = etongue_cnn.predict_proba(head, embeddings)

    assert proba.shape == (4, len(WINE_CLASSES))
    assert (proba >= 0).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_embed_fit_head_and_predict_proba_survive_in_a_subprocess_with_openmp_env_vars_unset():
    # Regression test for the segfault described in `ctp.openmp.single_threaded`'s
    # docstring, mirroring
    # `test_to_model_input_survives_in_a_subprocess_with_openmp_env_vars_unset` in
    # `tests/features/test_gaf.py` for this module's four guard sites:
    # `build_backbone`, `embed`'s backbone forward pass, `fit_head`'s per-epoch
    # loop, and `predict_proba`. This has to run in a subprocess rather than call
    # these functions directly: a segfault kills the pytest worker outright, so an
    # in-process assertion could never observe the failure as a normal test
    # failure. The env vars are unset explicitly so this test does not depend on
    # (and cannot be fooled by) anything set in the calling shell or in
    # `conftest.py`.
    #
    # The script prints a marker after each stage so that, if it does segfault, the
    # assertion message below shows how far it got before dying — `embed` alone
    # already covers `build_backbone` plus its own forward-pass guard, so this one
    # script exercises all four sites without four separate torch/resnet18
    # startups.
    script = (
        "import ctp\n"
        "import numpy as np\n"
        "from ctp.models.etongue_cnn import build_head, embed, fit_head, predict_proba\n"
        "mosaics = np.random.default_rng(0).uniform(-1.0, 1.0, size=(3, 320, 320)).astype('float32')\n"
        "embeddings = embed(mosaics)\n"
        "print('embed ok', tuple(embeddings.shape))\n"
        "head = build_head()\n"
        "codes = np.array([0, 1, 2])\n"
        "fit_head(head, embeddings, codes, max_epochs=2)\n"
        "print('fit_head ok')\n"
        "proba = predict_proba(head, embeddings)\n"
        "print('predict_proba ok', tuple(proba.shape))\n"
    )

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}
    }

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"exit code {result.returncode} (139 == segfault); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
