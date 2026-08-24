import numpy as np
import pytest

from ctp import inference
from ctp.config import PROCESSED_DIR, TASTE_CLASSES
from ctp.features.graphs import VOCABULARY_FILENAME
from ctp.persistence import CLASSIC_CHECKPOINT, GNN_CHECKPOINT, MissingArtefactError, MODELS_DIR

CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
SUCRALOSE = "OCC1OC(OC2(CCl)OC(CCl)C(O)C2O)C(O)C(O)C1Cl"

# ChemTastesDB id 0526, "Acesulfame K". Its raw "canonical SMILES" column carries the
# potassium counter-ion as a separate fragment; found by loading the raw spreadsheet
# via ctp.data.chemtastes.RAW_FILENAME/RAW_SHEET and checking which training-fold rows
# have a multi-fragment ("." containing) raw SMILES. The training table's
# smiles_canonical for this row is the desalted anion, "CC1=CC(=O)[N-]S(=O)(=O)O1" —
# the same string ctp.data.chemtastes.largest_fragment_smiles produces from the raw
# form, and lands in the random split's TRAINING fold.
ACESULFAME_K_SALT = "[K+].CC1=CC(=O)[N-]S(=O)(=O)O1"
ACESULFAME_K_DESALTED = "CC1=CC(=O)[N-]S(=O)(=O)O1"

requires_artefacts = pytest.mark.skipif(
    not (
        (MODELS_DIR / CLASSIC_CHECKPOINT).is_file()
        and (MODELS_DIR / GNN_CHECKPOINT).is_file()
        and (PROCESSED_DIR / VOCABULARY_FILENAME).is_file()
    ),
    reason="checkpoints not built; run `make checkpoints`",
)


def test_canonical_smiles_normalises_equivalent_spellings():
    # The same molecule written two ways must canonicalise to one string, or the
    # training-set check would miss it.
    assert inference.canonical_smiles("C1=CC=CC=C1") == inference.canonical_smiles("c1ccccc1")


def test_canonical_smiles_rejects_nonsense_rather_than_returning_something():
    with pytest.raises(ValueError, match="could not parse"):
        inference.canonical_smiles("not-a-molecule")


def test_canonical_smiles_strips_a_counter_ion_like_the_training_pipeline_does():
    # Acesulfame K's raw SMILES carries a potassium counter-ion as a second fragment;
    # the training pipeline's largest_fragment_smiles strips it, and canonical_smiles
    # must match that behaviour exactly so the two strings are comparable.
    assert inference.canonical_smiles(ACESULFAME_K_SALT) == ACESULFAME_K_DESALTED


def test_canonical_smiles_leaves_a_plain_molecule_unaffected():
    # A molecule with no counter-ion to strip must canonicalise the same as before:
    # the desalting step is a no-op for single-fragment input.
    assert inference.canonical_smiles(CAFFEINE) == inference.canonical_smiles(CAFFEINE)
    assert "." not in inference.canonical_smiles(CAFFEINE)
    assert inference.canonical_smiles("C1=CC=CC=C1") == inference.canonical_smiles("c1ccccc1")


def test_missing_checkpoints_raise_an_error_that_names_the_fix(tmp_path):
    with pytest.raises(MissingArtefactError) as excinfo:
        inference.TastePredictor.load(models_dir=tmp_path)

    assert "make checkpoints" in str(excinfo.value)


@requires_artefacts
def test_missing_splits_file_raises_an_error_that_names_the_fix(tmp_path):
    # Real checkpoints, vocabulary, and tastants.parquet are needed to reach the
    # splits check at all; only the splits directory is swapped for an empty one.
    with pytest.raises(MissingArtefactError) as excinfo:
        inference.TastePredictor.load(splits_dir=tmp_path)

    assert "make splits" in str(excinfo.value)


@requires_artefacts
def test_predict_returns_one_entry_per_model_over_the_five_classes():
    predictor = inference.TastePredictor.load()

    results = predictor.predict(CAFFEINE)

    assert len(results) == 2
    assert [r.model_name for r in results] == ["maccs + random forest", "AttentiveFP"]
    for result in results:
        assert set(result.probabilities) == set(TASTE_CLASSES)
        assert result.taste in TASTE_CLASSES
        assert np.isclose(sum(result.probabilities.values()), 1.0, atol=1e-5)
        assert result.probabilities[result.taste] == max(result.probabilities.values())


@requires_artefacts
def test_both_models_call_caffeine_bitter():
    # Measured before this plan was written: maccs+rf 0.93, AttentiveFP 1.00.
    # If this ever fails, a checkpoint is stale or the class order has drifted.
    predictor = inference.TastePredictor.load()

    results = predictor.predict(CAFFEINE)

    assert all(result.taste == "bitter" for result in results)


@requires_artefacts
def test_prediction_is_deterministic():
    # AttentiveFP has dropout; if the loaded model were left in train mode this
    # would return different answers on repeated calls.
    predictor = inference.TastePredictor.load()

    first = predictor.predict(CAFFEINE)
    second = predictor.predict(CAFFEINE)

    for a, b in zip(first, second):
        assert a.probabilities == b.probabilities


@requires_artefacts
def test_a_training_molecule_is_reported_as_such():
    predictor = inference.TastePredictor.load()

    # Measured: sucralose lands in the random split's TRAINING fold, stored under the
    # name "4-1'-6'-Trichloro sucrose". Caffeine does not — it is in test/val — so
    # asserting this of caffeine would fail.
    name = predictor.training_molecule_name(SUCRALOSE)

    assert name is not None
    assert "sucrose" in name.lower()


@requires_artefacts
def test_a_held_out_molecule_is_not_reported_as_training_data():
    # Caffeine is in the database but NOT in the training fold, so the warning must
    # stay silent for it — this is the case that would mislead a user if it fired.
    predictor = inference.TastePredictor.load()

    assert predictor.training_molecule_name(CAFFEINE) is None


@requires_artefacts
def test_a_salt_form_paste_of_a_training_molecule_is_reported_as_such():
    # Acesulfame K (ChemTastesDB id 0526) is in the random split's TRAINING fold,
    # stored desalted as "CC1=CC(=O)[N-]S(=O)(=O)O1" under the name "Acesulfame K". A
    # user pasting the salt form straight from a source SMILES must still be
    # recognised as that same training-fold molecule.
    predictor = inference.TastePredictor.load()

    name = predictor.training_molecule_name(ACESULFAME_K_SALT)

    assert name is not None
    assert "acesulfame" in name.lower()


@requires_artefacts
def test_a_molecule_outside_the_training_fold_is_not_reported():
    predictor = inference.TastePredictor.load()

    # A trivial alkane that is not a tastant in this database.
    assert predictor.training_molecule_name("CCCCCCCCCCCCCCCCCC") is None


@requires_artefacts
def test_unparseable_input_raises_before_any_model_runs():
    predictor = inference.TastePredictor.load()

    with pytest.raises(ValueError, match="could not parse"):
        predictor.predict("this is not chemistry")
