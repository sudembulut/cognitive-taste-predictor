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
