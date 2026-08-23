import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from ctp.features import gaf
from ctp.openmp import single_threaded


@pytest.fixture
def series():
    # 15 channels x 80 timesteps, each channel a distinguishable non-constant signal.
    # The phase shift is what makes the channels different from one another, which
    # the mosaic-placement test relies on.
    time = np.linspace(0.0, 4.0 * np.pi, 80)
    return np.stack([np.sin(time + k) * (k + 1) for k in range(15)])


def test_encode_fields_returns_one_square_field_per_channel(series):
    fields = gaf.encode_fields(series)

    assert fields.shape == (15, gaf.GAF_IMAGE_SIZE, gaf.GAF_IMAGE_SIZE)


def test_fields_are_bounded_and_finite(series):
    fields = gaf.encode_fields(series)

    assert np.isfinite(fields).all()
    assert fields.min() >= -1.0 - 1e-9
    assert fields.max() <= 1.0 + 1e-9


def test_each_channel_is_scaled_independently():
    # Two channels carrying the SAME shape at very different amplitudes and offsets
    # must produce the same field, because GAF rescales each series on its own. If
    # scaling were global instead, the small-amplitude channel would collapse toward
    # a constant and its field would differ. This is the property the real data
    # depends on: measured within-channel range is a median 5.32 against a global
    # spread of -333 to +191.
    #
    # atol is 1e-6, not tighter: the rescaling is float arithmetic and the measured
    # difference between a series and 15x that series is ~2e-8, not zero.
    time = np.linspace(0.0, 4.0 * np.pi, 80)
    shape = np.sin(time)
    pair = np.stack([shape, shape * 15.0 - 300.0])

    fields = gaf.encode_fields(pair)

    assert np.allclose(fields[0], fields[1], atol=1e-6)


def test_tile_mosaic_places_fifteen_fields_and_zero_fills_the_sixteenth(series):
    fields = gaf.encode_fields(series)

    mosaic = gaf.tile_mosaic(fields)

    assert mosaic.shape == (gaf.MOSAIC_SIZE, gaf.MOSAIC_SIZE)
    assert mosaic.dtype == np.float32
    size = gaf.GAF_IMAGE_SIZE
    # Channel 5 belongs in row 1, column 1 (row-major over a 4x4 grid).
    assert np.allclose(mosaic[size:2 * size, size:2 * size], fields[5], atol=1e-6)
    # The 16th cell has no channel and must be exactly zero.
    assert (mosaic[3 * size:, 3 * size:] == 0).all()


def test_encode_dataset_maps_every_sample(series):
    X = np.stack([series.T, (series * 2.0).T])  # (2, 80, 15)

    mosaics = gaf.encode_dataset(X)

    assert mosaics.shape == (2, gaf.MOSAIC_SIZE, gaf.MOSAIC_SIZE)


def test_encoding_is_deterministic(series):
    X = series.T[np.newaxis, :, :]

    assert np.array_equal(gaf.encode_dataset(X), gaf.encode_dataset(X))


def test_to_model_input_produces_a_normalised_three_channel_batch(series):
    mosaics = gaf.encode_dataset(series.T[np.newaxis, :, :])

    batch = gaf.to_model_input(mosaics)

    assert batch.shape == (1, 3, gaf.MODEL_INPUT_SIZE, gaf.MODEL_INPUT_SIZE)
    assert batch.dtype == torch.float32

    # The three planes are replicas of one grayscale image, not three signals.
    # Undo each plane's own ImageNet normalisation and they must coincide.
    #
    # This arithmetic runs on a real (224, 224) tensor, large enough to trigger
    # torch's multi-threaded OpenMP dispatch, so it needs the same guard as
    # `to_model_input` itself for the same reason (see
    # `ctp.openmp.single_threaded`'s docstring) — `to_model_input` has already
    # returned by this point, restoring the thread count it found on entry, so this
    # is not covered by the guard inside that function.
    with single_threaded():
        planes = [batch[0, c] * gaf.IMAGENET_STD[c] + gaf.IMAGENET_MEAN[c] for c in range(3)]
        close_01 = torch.allclose(planes[0], planes[1], atol=1e-5)
        close_02 = torch.allclose(planes[0], planes[2], atol=1e-5)
    assert close_01
    assert close_02


def test_to_model_input_survives_in_a_subprocess_with_openmp_env_vars_unset():
    # Regression test for the segfault described in `ctp.openmp.single_threaded`'s
    # docstring: `F.interpolate(..., mode="bilinear")` in `to_model_input` crashes
    # the process (exit 139) once xgboost's OpenMP runtime has claimed it, unless
    # the torch work is scoped to a single thread. This has to run in a subprocess
    # rather than call `to_model_input` directly: a segfault kills the pytest
    # worker outright, so an in-process assertion could never observe the failure
    # as a normal test failure. The env vars are unset explicitly so this test does
    # not depend on (and cannot be fooled by) anything set in the calling shell or
    # in `conftest.py`.
    script = (
        "import ctp\n"
        "from ctp.features.gaf import to_model_input, MOSAIC_SIZE\n"
        "import numpy as np\n"
        "batch = to_model_input(np.random.rand(2, MOSAIC_SIZE, MOSAIC_SIZE).astype('float32'))\n"
        "print(tuple(batch.shape))\n"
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
        timeout=60,
    )

    assert result.returncode == 0, (
        f"exit code {result.returncode} (139 == segfault); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


def test_a_constant_series_is_rejected_rather_than_silently_encoded():
    # Measured: 0 of 1020 series in the real dataset are constant, so this never
    # fires on our data. It exists so that if that ever changes, it fails loudly
    # here instead of producing a degenerate field nobody notices.
    flat = np.ones((15, 80))

    with pytest.raises(ValueError, match="constant"):
        gaf.encode_fields(flat)
