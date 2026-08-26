"""One SMILES string in, both models' taste probabilities out.

This is the whole modelling surface the demo touches. The Streamlit page holds no
featurization and no model handling of its own, so the two can be tested apart and
the app stays a view.

Both models are asked for probabilities over `TASTE_CLASSES` in that exact order, so
the two vectors are directly comparable position by position — which is what makes
the side-by-side display meaningful rather than merely adjacent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.loader import DataLoader

from ctp.config import MODELS_DIR, PROCESSED_DIR, SPLITS_DIR, TASTE_CLASSES
from ctp.data.chemtastes import largest_fragment_smiles
from ctp.features.fingerprints import maccs_keys
from ctp.features.graphs import VOCABULARY_FILENAME, GraphVocabulary, encode_graph
from ctp.models.gnn import predict as gnn_predict
from ctp.persistence import MissingArtefactError, load_classic, load_gnn
from ctp.splits import load_split, split_frame

CLASSIC_NAME = "maccs + random forest"
GNN_NAME = "AttentiveFP"

DEMO_SPLIT = "random"


def canonical_smiles(smiles: str) -> str:
    """RDKit-canonical form of a SMILES string: largest fragment, stereochemistry removed.

    Applies the same `largest_fragment_smiles` normalisation the training pipeline
    used to produce `smiles_canonical`, so the string returned here is directly
    comparable to the training data and the structure that reaches the models is the
    kind they were trained on. Multi-component input in ChemTastesDB is usually a
    tastant paired with a counter-ion (sodium benzoate, potassium acesulfame); without
    this step a salt-form paste of a training molecule would neither match its
    training-fold entry nor look like the single-fragment structures the models saw
    during training.

    Stereochemistry is then stripped for the same two reasons, which is why it happens
    here rather than in a separate lookup key. ChemTastesDB carries no stereochemistry
    at all — 0 of its 2289 entries contain `@`, `/` or `\\` — while 973 of the 1601
    training-fold molecules have at least one potential stereocentre. So a stereo-
    annotated paste (PubChem's isomeric SMILES for sucralose, say) would never match
    its own training row, and the training-fold warning would fire or stay silent
    depending on a spelling the models cannot read. It would also hand the models a
    structure of a kind they never saw: AttentiveFP's node features include a
    chirality code, which for every training molecule was the unspecified one.
    Flattening here keeps one string doing both jobs, so the lookup key and the
    featurized structure cannot drift apart. The cost is that the structure drawn from
    this string has no stereo bonds — which is the honest picture, since it is exactly
    what both models are given.

    Raises rather than returning None on unparseable input: a silent None here would
    become a confusing failure three layers up, and this project's cleaning pipeline
    made the same choice for the same reason.
    """
    canonical = largest_fragment_smiles(smiles)
    if canonical is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")

    # `largest_fragment_smiles` returns RDKit's own canonical output, so this re-parse
    # cannot fail; the guard is here so a future change to that function cannot turn
    # into an AttributeError on None.
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")
    # Removes tetrahedral tags, double-bond stereo, and non-tetrahedral tags such as
    # the square-planar `@SP1` alike, so the result is comparable to the flat training
    # keys whatever the input spelled.
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@dataclass(frozen=True)
class Prediction:
    """One model's answer for one molecule."""

    model_name: str
    taste: str
    probabilities: dict[str, float]


class TastePredictor:
    """Both trained models, loaded once and reused.

    Loading costs about 0.06 s for the forest and is instant for the graph network,
    but the forest checkpoint is 36 MB — reloading it per request would dominate the
    response time for no reason.
    """

    def __init__(self, pipeline, classic_metadata, gnn_model, gnn_metadata, vocabulary, training_names):
        self._pipeline = pipeline
        self._classic_metadata = classic_metadata
        self._gnn_model = gnn_model
        self._gnn_metadata = gnn_metadata
        self._vocabulary = vocabulary
        self._training_names = training_names

    @property
    def n_train(self) -> int:
        """How many molecules both models were fitted on."""
        return int(self._classic_metadata["n_train"])

    @classmethod
    def load(
        cls,
        models_dir: Path = MODELS_DIR,
        processed_dir: Path = PROCESSED_DIR,
        splits_dir: Path = SPLITS_DIR,
    ) -> TastePredictor:
        """Load both checkpoints, the graph vocabulary, and the training-fold index."""
        pipeline, classic_metadata = load_classic(models_dir=models_dir)
        gnn_model, gnn_metadata = load_gnn(models_dir=models_dir)

        vocabulary_path = processed_dir / VOCABULARY_FILENAME
        if not vocabulary_path.is_file():
            raise MissingArtefactError(vocabulary_path, make_target="make graphs")

        tastants_path = processed_dir / "tastants.parquet"
        if not tastants_path.is_file():
            raise MissingArtefactError(tastants_path, make_target="make clean-data")

        vocabulary = GraphVocabulary.load(vocabulary_path)

        tastants = pd.read_parquet(tastants_path)

        splits_path = splits_dir / f"{DEMO_SPLIT}.json"
        if not splits_path.is_file():
            raise MissingArtefactError(splits_path, make_target="make splits")
        split = load_split(splits_path)

        train = split_frame(tastants, split, "train")
        training_names = dict(zip(train["smiles_canonical"], train["name"]))

        return cls(pipeline, classic_metadata, gnn_model, gnn_metadata, vocabulary, training_names)

    def training_molecule_name(self, smiles: str) -> str | None:
        """The molecule's name if this exact structure was in the training fold.

        Comparison is on RDKit-canonical SMILES, so a differently-written spelling of
        the same molecule is still recognised — including a salt form or a stereo-
        annotated one, both of which `canonical_smiles` normalises away. Returns None
        for anything else — which includes molecules from the val and test folds, since
        those were genuinely not trained on.

        Stereo-insensitivity is deliberate: neither model can read a stereocentre, so a
        warning that fired for one enantiomer and not the other would be reporting a
        distinction the rest of the page correctly says these models cannot make.
        """
        return self._training_names.get(canonical_smiles(smiles))

    def predict(self, smiles: str) -> list[Prediction]:
        """Both models' probabilities for one molecule, classical first."""
        canonical = canonical_smiles(smiles)

        fingerprint = maccs_keys(canonical).reshape(1, -1)
        classic_proba = self._pipeline.predict_proba(fingerprint)[0]

        graph = encode_graph(canonical, self._vocabulary)
        # `predict` expects a labelled batch; the label is unused for inference but
        # the loader's collation requires the attribute to exist.
        graph.y = torch.tensor([0], dtype=torch.int64)
        _, gnn_proba = gnn_predict(self._gnn_model, DataLoader([graph], batch_size=1))

        return [
            _as_prediction(CLASSIC_NAME, classic_proba),
            _as_prediction(GNN_NAME, gnn_proba[0]),
        ]


def _as_prediction(model_name: str, probabilities: np.ndarray) -> Prediction:
    probabilities = np.asarray(probabilities, dtype=float)
    ranked = {name: float(value) for name, value in zip(TASTE_CLASSES, probabilities)}
    return Prediction(
        model_name=model_name,
        taste=TASTE_CLASSES[int(probabilities.argmax())],
        probabilities=ranked,
    )
