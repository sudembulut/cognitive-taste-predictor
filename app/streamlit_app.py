"""Paste a molecule, see what two models trained on the same data say about it.

The interesting case is not agreement. Both models are right about caffeine; that
demonstrates nothing a metrics table did not already say. The interesting case is
the 17% of held-out molecules where they disagree, because there the two
representations — a hand-designed fingerprint and a learned graph embedding — are
telling you different things about the same structure.

This module is a view. Every prediction, featurization and file path lives in
`ctp.inference`; nothing here does chemistry.
"""

from __future__ import annotations

import logging
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from ctp.inference import TastePredictor, canonical_smiles
from ctp.persistence import MissingArtefactError

PRESETS = {
    "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Sucralose": "OCC1OC(OC2(CCl)OC(CCl)C(O)C2O)C(O)C(O)C1Cl",
    "MSG (glutamate)": "NC(CCC(=O)O)C(=O)O",
    "Aloin — the two models disagree": "O=C1c2c(O)cccc2C(C2OC(CO)C(O)C(O)C2O)c2cc(CO)cc(O)c21",
    "Alapyridaine — they disagree the other way": "CC(C(=O)[O-])[n+]1cc(O)ccc1CO",
}


@st.cache_resource
def _load_predictor() -> TastePredictor:
    return TastePredictor.load()


def main() -> None:
    st.set_page_config(page_title="Cognitive Taste Predictor", page_icon="🧪", layout="wide")
    st.title("What does this molecule taste like?")

    try:
        predictor = _load_predictor()
    except MissingArtefactError as error:
        st.error(f"Missing artefact: `{error.path}`")
        st.info(f"Run `{error.make_target}` in the project root, then reload this page.")
        st.stop()

    # Below the load, not above it: this sentence asserts that two trained models exist
    # and how much data they saw, and the branch above is the page that tells the user
    # they do not exist. The fold size comes from the checkpoint's own metadata so it
    # cannot drift from the models actually loaded. The 17% is left written down —
    # `results/` stores per-model metrics only, never the two models' predictions side
    # by side, so deriving it here would mean running both models over all 344 test
    # molecules on every page load to restate a number the README already carries.
    st.caption(
        f"Two models trained on the same {predictor.n_train} molecules, shown side by "
        "side. They disagree on 17% of held-out molecules — those are the interesting ones."
    )

    choice = st.selectbox("Start from an example, or choose Custom", ["Custom"] + list(PRESETS))
    default = "" if choice == "Custom" else PRESETS[choice]
    smiles = st.text_input("SMILES", value=default, placeholder="Cn1cnc2c1c(=O)n(C)c(=O)n2C")

    if not smiles.strip():
        st.stop()

    try:
        canonical = canonical_smiles(smiles)
    except ValueError:
        st.error("That is not a SMILES string RDKit can parse. Check the syntax and try again.")
        st.stop()

    # Parsing is only the first thing that can fail, and the error boundary has to cover
    # the second. `[Pt@SP1](N)(N)(Cl)Cl` parses perfectly well and then raises
    # `ValueError: 'SP2D' is not in list` inside PyTorch Geometric's hybridization map,
    # because a square-planar platinum centre is nothing like the organic small
    # molecules this vocabulary was built from. Both models run before anything is
    # drawn so that a structure that cannot be featurized fails in one place, with one
    # message, instead of half-rendering a page and then showing a traceback.
    try:
        known_as = predictor.training_molecule_name(canonical)
        predictions = predictor.predict(canonical)
    except Exception:
        logging.exception("Failed to featurize or predict on structure: %s", canonical)
        st.error(
            "RDKit can read that structure, but these models cannot turn it into "
            "features. Both representations — a 167-bit structural key and an "
            "atom-and-bond graph — were built from organic small molecules, and "
            "elements or bonding geometries outside that space (metal complexes are "
            "the usual case) have no encoding here. Try a carbon-based molecule."
        )
        st.stop()

    structure, results = st.columns([1, 2])

    with structure:
        st.subheader("Structure")
        st.image(Draw.MolToImage(Chem.MolFromSmiles(canonical), size=(340, 260)))
        st.code(canonical, language=None)

        if known_as is not None:
            st.warning(
                f"**{known_as}** was in the training fold. Both models have seen this exact "
                "structure with its true label, so what follows is closer to recall than to "
                "prediction. Paste something outside the dataset to see them generalise."
            )

    with results:
        st.subheader("Predictions")

        table = pd.DataFrame(
            {prediction.model_name: prediction.probabilities for prediction in predictions}
        ).round(3)
        st.dataframe(table, use_container_width=True)
        st.bar_chart(table)

        tastes = {prediction.taste for prediction in predictions}
        if len(tastes) == 1:
            st.success(f"Both models say **{predictions[0].taste}**.")
        else:
            verdicts = " · ".join(
                f"{prediction.model_name}: **{prediction.taste}** "
                f"({prediction.probabilities[prediction.taste]:.2f})"
                for prediction in predictions
            )
            st.warning(f"The models disagree — {verdicts}")
            st.caption(
                "On held-out molecules the fingerprint model wins these disagreements about "
                "twice as often as the graph model, but not always: the graph model is the one "
                "that gets alapyridaine right. A disagreement means the two representations "
                "read this structure differently, not that either is authoritative."
            )

    with st.expander("What these models are, and what they cannot do"):
        st.markdown(
            f"""
- **maccs + random forest** — a 167-bit structural key fed to a forest. Best classical
  combination in this project: macro-F1 0.679 on the held-out random split.
- **AttentiveFP** — a graph neural network reading the molecule as atoms and bonds.
  Macro-F1 0.636 ± 0.007 over five seeds, so on this dataset the fingerprint wins.
- Both were fitted on the **{predictor.n_train} molecules of the training fold only**,
  never on validation or test data.
- **Neither can tell enantiomers apart.** ChemTastesDB contains no stereochemistry at
  all, so the representations given to both models cannot express the difference —
  and taste is stereospecific. D- and L- forms of the same amino acid can taste
  different; these models would score them identically. Stereo tags in what you paste
  are removed before anything is drawn or predicted, which is why the structure above
  has none: it is the molecule as the models see it.
- **They answer anything.** Any structure RDKit can parse gets five probabilities that
  sum to one, however far it sits from the molecules these models were fitted on:
  measured here, AttentiveFP calls a thirty-carbon alkane `bitter` at 0.99 and boric
  acid `sour` at 1.00. A high probability says the structure resembles that class more
  than the other four, not that the molecule is a tastant at all.
- Five classes only: bitter, sour, sweet, tasteless, umami. Saltiness was excluded —
  12 molecules, all salts that desalting reduces to bare ions.
"""
        )


if __name__ == "__main__":
    main()
