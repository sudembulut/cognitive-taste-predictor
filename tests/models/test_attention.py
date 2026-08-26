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
