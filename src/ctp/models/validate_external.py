"""Evaluate the classical model on BitterSweet molecules it has never seen.

Our model predicts five classes; BitterSweet labels only bitter and sweet. The
comparison is made fair by restricting the model's probability vector to those two
columns and taking the argmax between them, rather than by counting every
`tasteless` or `umami` prediction as an error on a question that was never asked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctp.config import PROCESSED_DIR, SEED, SPLITS_DIR, TASTE_CLASSES, set_seed
from ctp.data import bittersweet
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.fingerprints import featurize
from ctp.models.classic import build_pipeline, decode_labels, encode_labels, load_features
from ctp.splits import load_split

MIN_USABLE = 100


def main() -> None:
    set_seed()

    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    label_of = dict(zip(tastants["id"].astype(str), tastants["taste"].astype(str)))
    smiles_of = dict(zip(tastants["id"].astype(str), tastants["smiles_canonical"]))

    split = load_split(SPLITS_DIR / "random.json")
    seen = {smiles_of[i] for i in split["train"] + split["val"] if i in smiles_of}

    external = bittersweet.load()
    usable, removed = bittersweet.remove_overlap(external, seen)

    print(f"BitterSweet molecules loaded : {len(external)}")
    print(f"overlapping with our training: {removed}")
    print(f"usable for external validation: {len(usable)}")

    if len(usable) < MIN_USABLE:
        payload = {
            "status": "insufficient",
            "n_loaded": int(len(external)),
            "n_overlapping": int(removed),
            "n_usable": int(len(usable)),
            "note": (
                "Fewer than 100 non-overlapping molecules remain, so no external "
                "validation claim is made. The overlap itself is the finding."
            ),
        }
        save_metrics("external_bittersweet", payload)
        print("\n" + payload["note"])
        return

    matrix, ids = load_features("morgan")
    labels = encode_labels([label_of[i] for i in ids])
    index_of = {molecule_id: position for position, molecule_id in enumerate(ids)}
    train_rows = [index_of[i] for i in split["train"] if i in index_of]

    pipeline = build_pipeline("rf", "morgan", seed=SEED)
    pipeline.fit(matrix[train_rows], labels[train_rows])

    X_external = featurize(usable["smiles_canonical"].tolist(), kind="morgan")
    proba = pipeline.predict_proba(X_external)

    column_for = {
        int(code): position
        for position, code in enumerate(pipeline.named_steps["model"].classes_)
    }
    bitter_code = TASTE_CLASSES.index("bitter")
    sweet_code = TASTE_CLASSES.index("sweet")

    bitter_p = proba[:, column_for[bitter_code]]
    sweet_p = proba[:, column_for[sweet_code]]
    y_pred = np.where(bitter_p >= sweet_p, "bitter", "sweet")

    binary_proba = np.column_stack([bitter_p, sweet_p])
    result = classification_metrics(
        usable["label"].tolist(), y_pred, y_proba=binary_proba, labels=["bitter", "sweet"]
    )
    result.update(
        {
            "status": "ok",
            "n_loaded": int(len(external)),
            "n_overlapping": int(removed),
            "n_usable": int(len(usable)),
        }
    )

    save_metrics("external_bittersweet", result)
    print(
        f"\nexternal macro-F1 {result['macro_f1']:.3f}  "
        f"AUC {result['macro_roc_auc_ovr']:.3f}"
    )


if __name__ == "__main__":
    main()
