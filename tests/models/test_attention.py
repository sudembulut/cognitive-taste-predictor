import os
import subprocess
import sys

import numpy as np
import torch

from ctp.features import graphs
from ctp.models import attention, gnn


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def batch_of_one(data):
    return torch.zeros(data.x.shape[0], dtype=torch.int64)


def test_forward_with_attention_reproduces_the_official_forward_exactly():
    # This is the load-bearing test. `attention.py` re-implements AttentiveFP's
    # forward pass in order to reach mol_conv's attention weights. If PyTorch
    # Geometric ever changes that forward pass, this fails loudly instead of the
    # attention pictures silently becoming wrong.
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32, dropout=0.0)
    model.eval()

    with torch.no_grad():
        official = model(data.x, data.edge_index, data.edge_attr, batch_of_one(data))
        mirrored, _ = attention.forward_with_attention(
            model, data.x, data.edge_index, data.edge_attr, batch_of_one(data)
        )

    assert torch.allclose(official, mirrored, atol=1e-5)


def test_atom_attention_returns_one_normalised_score_per_atom():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    scores = attention.atom_attention(model, data)

    assert scores.shape == (data.x.shape[0],)
    assert (scores >= 0).all()
    assert np.isclose(scores.sum(), 1.0)


def test_atom_attention_is_deterministic():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    assert np.allclose(attention.atom_attention(model, data), attention.atom_attention(model, data))


def test_atom_attention_handles_a_molecule_with_no_bonds():
    # [Br-] is a desalting leftover with one atom and zero edges. It is in the
    # committed splits, so it must not crash — and its single atom must carry all
    # the attention rather than producing nan.
    vocab = graphs.build_vocabulary(["CCO", "[Br-]"])
    data = graphs.encode_graph("[Br-]", vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    scores = attention.atom_attention(model, data)

    assert scores.shape == (1,)
    assert np.isclose(scores[0], 1.0)


def test_draw_molecule_returns_an_image_sized_as_requested():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)
    scores = attention.atom_attention(model, data)

    image = attention.draw_molecule_with_attention(CAFFEINE, scores, size=(300, 200))

    assert image.size == (300, 200)


def test_build_model_and_atom_attention_survive_in_a_subprocess_with_openmp_env_vars_unset():
    # Regression test for the segfault described in `ctp.openmp.single_threaded`'s
    # docstring, mirroring
    # `test_to_model_input_survives_in_a_subprocess_with_openmp_env_vars_unset` in
    # `tests/features/test_gaf.py` and the analogous test in
    # `tests/models/test_etongue_cnn.py`. `gnn.build_model`'s `AttentiveFP(...)`
    # construction and `attention.forward_with_attention`/`attention.atom_attention`'s
    # forward passes were never wrapped in `single_threaded()` when this guard was
    # extracted out of `gnn.py` into `ctp.openmp` -- unlike `gnn.train_one_epoch`,
    # `gnn.predict`, and `gnn.fit`, which already wrap every dispatch site they run.
    #
    # `hidden_channels=256` is not the reviewer's number picked at random: measured
    # directly against this environment (unguarded, OMP_NUM_THREADS/etc. unset),
    # `attention.atom_attention` exits 0 at hidden_channels 64 and 128, and exits
    # 139 (segfault) at 192 and above, every time across repeated runs. 256 keeps a
    # safety margin above that measured threshold while staying fast. Plain
    # `gnn.build_model` construction alone did not reproduce a crash on this machine
    # even up to hidden_channels=8192 -- construction dispatches many small
    # per-parameter init ops rather than one large batched op, so it is guarded here
    # for parity with the other three sites in `etongue_cnn.py`, not because this
    # test can independently prove it needs the guard.
    #
    # This has to run in a subprocess rather than call these functions directly: a
    # segfault kills the pytest worker outright, so an in-process assertion could
    # never observe the failure as a normal test failure. The env vars are unset
    # explicitly so this test does not depend on (and cannot be fooled by) anything
    # set in the calling shell or in `conftest.py`.
    script = (
        "import ctp\n"
        "from ctp.features import graphs\n"
        "from ctp.models import attention, gnn\n"
        "smiles = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'\n"
        "vocab = graphs.build_vocabulary([smiles])\n"
        "data = graphs.encode_graph(smiles, vocab)\n"
        "model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=256)\n"
        "print('build_model ok')\n"
        "scores = attention.atom_attention(model, data)\n"
        "print('atom_attention ok', tuple(scores.shape))\n"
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
