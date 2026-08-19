import json

import pandas as pd
import pytest
import torch

from ctp.features import graphs


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ETHANOL = "CCO"
BROMIDE = "[Br-]"


def test_vocabulary_records_only_observed_categories():
    vocab = graphs.build_vocabulary([ETHANOL])

    # Ethanol is carbon and oxygen only: atomic numbers 6 and 8.
    assert vocab.node["atomic_num"] == [6, 8]
    assert all(isinstance(v, list) for v in vocab.node.values())


def test_vocabulary_width_leaves_one_unknown_slot_per_feature():
    vocab = graphs.build_vocabulary([ETHANOL])

    expected = sum(len(values) + 1 for values in vocab.node.values())
    assert vocab.node_width() == expected

    expected_edge = sum(len(values) + 1 for values in vocab.edge.values())
    assert vocab.edge_width() == expected_edge


def test_encode_graph_produces_float_one_hot_rows_that_sum_to_the_feature_count():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)

    assert data.x.dtype == torch.float32
    assert data.x.shape[1] == vocab.node_width()
    # One hot per feature means each atom row sums to the number of node features.
    assert torch.allclose(data.x.sum(dim=1), torch.full((data.x.shape[0],), float(len(graphs.NODE_FEATURES))))

    assert data.edge_attr.dtype == torch.float32
    assert data.edge_attr.shape[1] == vocab.edge_width()
    assert torch.allclose(
        data.edge_attr.sum(dim=1), torch.full((data.edge_attr.shape[0],), float(len(graphs.EDGE_FEATURES)))
    )


def test_unseen_category_lands_in_the_unknown_slot_rather_than_erroring():
    # Vocabulary knows only carbon and oxygen; nitrogen must not raise.
    vocab = graphs.build_vocabulary([ETHANOL])
    data = graphs.encode_graph("CN", vocab)

    assert data.x.shape[1] == vocab.node_width()
    assert torch.isfinite(data.x).all()
    # Nitrogen is unknown, so the last slot of the atomic_num block is set.
    unknown_index = len(vocab.node["atomic_num"])
    assert data.x[1, unknown_index] == 1.0


def test_a_molecule_with_no_bonds_still_encodes():
    # [Br-] comes from desalting lithium bromide and has zero edges. It must survive:
    # the committed splits include it, and dropping it would change the test set.
    vocab = graphs.build_vocabulary([ETHANOL, BROMIDE])
    data = graphs.encode_graph(BROMIDE, vocab)

    assert data.x.shape[0] == 1
    assert data.edge_index.shape[1] == 0
    assert data.edge_attr.shape == (0, vocab.edge_width())


def test_encoding_is_deterministic():
    vocab = graphs.build_vocabulary([CAFFEINE])
    first = graphs.encode_graph(CAFFEINE, vocab)
    second = graphs.encode_graph(CAFFEINE, vocab)

    assert torch.equal(first.x, second.x)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.edge_attr, second.edge_attr)


def test_vocabulary_round_trips_through_json(tmp_path):
    vocab = graphs.build_vocabulary([CAFFEINE, ETHANOL])
    path = tmp_path / "vocab.json"

    vocab.save(path)
    restored = graphs.GraphVocabulary.load(path)

    assert restored.node == vocab.node
    assert restored.edge == vocab.edge
    assert restored.node_width() == vocab.node_width()


def test_build_dataset_attaches_labels_and_ids_in_frame_order():
    vocab = graphs.build_vocabulary([CAFFEINE, ETHANOL])
    df = pd.DataFrame(
        {
            "id": ["0001", "0002"],
            "smiles_canonical": [CAFFEINE, ETHANOL],
            "taste": ["bitter", "sweet"],
        }
    )

    dataset = graphs.build_dataset(df, vocab)

    assert [d.mol_id for d in dataset] == ["0001", "0002"]
    assert dataset[0].y.tolist() == [0]  # bitter is index 0 of TASTE_CLASSES
    assert dataset[1].y.tolist() == [2]  # sweet is index 2
    assert dataset[0].y.dtype == torch.int64
