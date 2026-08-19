import pandas as pd
import pytest
import torch

from ctp.config import PROCESSED_DIR, SPLITS_DIR
from ctp.features import graphs
from ctp.splits import load_split, split_frame


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ETHANOL = "CCO"
BROMIDE = "[Br-]"
HYDROXIDE = "[OH-]"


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


@pytest.mark.parametrize("ion", [BROMIDE, HYDROXIDE])
def test_a_molecule_with_no_bonds_still_encodes(ion):
    # [Br-] and [OH-] come from desalting and have one atom and zero edges. They
    # must survive: the committed splits include them, and dropping either would
    # change the test set. This is zero *bonds*, not zero *atoms*, and must not
    # be confused with the unparseable-SMILES case checked below.
    vocab = graphs.build_vocabulary([ETHANOL, ion])
    data = graphs.encode_graph(ion, vocab)

    assert data.x.shape[0] == 1
    assert data.edge_index.shape[1] == 0
    assert data.edge_attr.shape == (0, vocab.edge_width())


@pytest.mark.parametrize("bad_smiles", ["not a molecule", "", "C((("])
def test_unparseable_smiles_raises_instead_of_returning_an_empty_graph(bad_smiles):
    # `from_smiles` does not raise on unparseable input - it silently falls back
    # to a 0-atom, 0-edge `Data`. Left unchecked, that empty graph would pass
    # through indistinguishable from a real (if bond-free) molecule, poisoning
    # training with a silent zero. `encode_graph` must refuse it instead, the
    # same way `fingerprints._mol_or_raise` refuses an unparseable SMILES.
    vocab = graphs.build_vocabulary([ETHANOL])

    with pytest.raises(ValueError, match="could not parse SMILES"):
        graphs.encode_graph(bad_smiles, vocab)


def test_unparseable_smiles_error_names_the_offending_string():
    vocab = graphs.build_vocabulary([ETHANOL])

    with pytest.raises(ValueError, match=r"C\(\(\("):
        graphs.encode_graph("C(((", vocab)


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


@pytest.mark.skipif(
    not (PROCESSED_DIR / "tastants.parquet").exists(),
    reason=(
        "data/processed/tastants.parquet is gitignored and not present in this "
        "checkout. Regenerate it with `make clean-data` to run this test."
    ),
)
@pytest.mark.skipif(
    not (PROCESSED_DIR / graphs.VOCABULARY_FILENAME).exists(),
    reason=(
        f"data/processed/{graphs.VOCABULARY_FILENAME} is gitignored and not "
        "present in this checkout. Regenerate it with `python -m ctp.features.graphs` "
        "to run this test."
    ),
)
@pytest.mark.parametrize("split_name", ["random", "scaffold"])
def test_committed_split_molecules_all_encode_one_graph_per_row_in_order(split_name):
    """No-molecule-dropped regression test (spec-mandated).

    This is the load-bearing guarantee of the whole GNN plan: every molecule in
    every fold of both committed splits must encode to exactly one `Data` object,
    in the frame's row order, with `mol_id` matching the frame's `id` column. If
    `encode_graph` ever silently dropped or reordered a molecule (e.g. because a
    future change let some other exception be swallowed, or because iteration
    order changed), the GNN would end up scored on a different test set than
    Plan 1's classical models and the whole comparison would be void - while a
    row-count-only check could still pass by accident. This test reads the real,
    committed split files and the real processed table so that stronger
    guarantee is pinned rather than merely implied.
    """
    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    vocab = graphs.GraphVocabulary.load(PROCESSED_DIR / graphs.VOCABULARY_FILENAME)
    split = load_split(SPLITS_DIR / f"{split_name}.json")

    for fold in ("train", "val", "test"):
        subset = split_frame(tastants, split, fold)
        assert len(subset) > 0

        dataset = graphs.build_dataset(subset, vocab)

        assert len(dataset) == len(subset)
        assert [d.mol_id for d in dataset] == subset["id"].astype(str).tolist()
