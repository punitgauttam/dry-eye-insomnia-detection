
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
INVENTORY = REPORTS / "image_inventory_detailed.csv"
CLINICAL = ROOT / "data" / "processed" / "eda_parsed_data.csv"
OUT = REPORTS / "image_baseline"

RANDOM_STATE = 42
N_SPLITS = 5

IMAGE_FEATURES = [
    "mean_red",
    "mean_green",
    "mean_blue",
    "std_intensity",
    "gray_entropy_bits",
    "edge_variance",
]

MODALITIES = [
    "Meibography",
    "Ocular_Redness",
    "Tear_Meniscus_Height",
]


def load_and_prepare():
    for path in [INVENTORY, CLINICAL]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    images = pd.read_csv(INVENTORY)
    clinical = pd.read_csv(CLINICAL)

    required_image = [
        "candidate_participant_id",
        "modality_folder",
        "filename_group",
        "eyelid",
        *IMAGE_FEATURES,
    ]

    missing = [c for c in required_image if c not in images.columns]
    if missing:
        raise ValueError(
            f"Image inventory is missing columns: {missing}"
        )

    if "ID" not in clinical.columns or "DED" not in clinical.columns:
        raise ValueError("Clinical table must contain ID and DED.")

    images["candidate_participant_id"] = pd.to_numeric(
        images["candidate_participant_id"], errors="coerce"
    )
    clinical["ID"] = pd.to_numeric(clinical["ID"], errors="coerce")
    clinical["DED"] = pd.to_numeric(clinical["DED"], errors="coerce")

    images = images.dropna(
        subset=["candidate_participant_id"]
    ).copy()

    images["candidate_participant_id"] = (
        images["candidate_participant_id"].astype(int)
    )

    clinical = clinical.dropna(subset=["ID", "DED"]).copy()
    clinical["ID"] = clinical["ID"].astype(int)
    clinical["DED"] = clinical["DED"].astype(int)

    if clinical["ID"].duplicated().any():
        raise ValueError(
            "Clinical data has duplicate IDs; resolve them before modelling."
        )

    if not set(clinical["DED"].unique()).issubset({0, 1}):
        raise ValueError("DED target must contain only 0 and 1.")

    images = images[
        images["modality_folder"].isin(MODALITIES)
    ].copy()

    # Do not use the filename-derived diagnosis as the target.
    # Use the DED label from the clinical table.
    group_counts = (
        images.groupby("candidate_participant_id")["filename_group"]
        .nunique(dropna=True)
    )

    if (group_counts > 1).any():
        raise ValueError(
            "Conflicting filename-derived groups for a participant."
        )

    # Image-derived group labels are used only as a consistency audit.
    image_group = (
        images.groupby("candidate_participant_id")["filename_group"]
        .first()
        .rename("image_filename_group")
    )

    clinical_lookup = clinical.set_index("ID")["DED"]

    overlap = set(images["candidate_participant_id"]) & set(
        clinical["ID"]
    )

    if not overlap:
        raise ValueError(
            "No matching participant IDs between image inventory "
            "and clinical data. Verify the ID mapping before proceeding."
        )

    mapping_audit = image_group.to_frame().join(
        clinical_lookup.rename("clinical_DED"),
        how="inner",
    )

    expected_group = mapping_audit["clinical_DED"].map({
        0: "CONTROL",
        1: "DED",
    })

    mapping_audit["label_matches"] = (
        mapping_audit["image_filename_group"] == expected_group
    )

    mapping_audit.to_csv(
        OUT / "participant_label_mapping_audit.csv"
        if OUT.exists()
        else REPORTS / "image_participant_label_mapping_audit.csv",
        index=True,
    )

    if not mapping_audit["label_matches"].all():
        raise ValueError(
            "Image filename groups do not all match clinical DED labels. "
            "Inspect reports/image_participant_label_mapping_audit.csv. "
            "Do not train until the mapping is resolved."
        )

    # One image row per modality and, for meibography, per eyelid.
    # Mean is used only if duplicate files exist for the same slot.
    images["eyelid_slot"] = (
        images["eyelid"]
        .fillna("ALL")
        .astype(str)
        .str.upper()
    )

    images["slot"] = (
        images["modality_folder"].astype(str)
        + "__"
        + images["eyelid_slot"]
    )

    for feature in IMAGE_FEATURES:
        images[feature] = pd.to_numeric(
            images[feature], errors="coerce"
        )

    aggregate = (
        images.groupby(
            ["candidate_participant_id", "slot"]
        )[IMAGE_FEATURES]
        .mean()
    )

    # Pivot into one row per participant.
    wide = aggregate.unstack("slot")
    wide.columns = [
        f"{slot}__{feature}"
        for feature, slot in wide.columns
    ]
    wide.index.name = "participant_id"
    wide = wide.reset_index()

    target = clinical[["ID", "DED"]].rename(
        columns={"ID": "participant_id"}
    )

    data = wide.merge(
        target,
        on="participant_id",
        how="inner",
        validate="one_to_one",
    )

    # Verify that all three modalities are represented.
    feature_columns = [
        c for c in data.columns
        if c not in {"participant_id", "DED"}
    ]

    if not feature_columns:
        raise ValueError("No image features were generated.")

    if len(data) != len(target):
        print(
            f"WARNING: {len(data)} image-linked participants "
            f"out of {len(target)} clinical participants."
        )

    if data["DED"].nunique() != 2:
        raise ValueError("Both target classes are required.")

    return data, feature_columns


def make_models():
    return {
        "Dummy_baseline": DummyClassifier(strategy="prior"),
        "Logistic_Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),
        "Random_Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                max_depth=3,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


def evaluate(y, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "sensitivity": recall_score(
            y, predictions, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    data, features = load_and_prepare()

    X = data[features]
    y = data["DED"].astype(int)

    print("=" * 65)
    print("IMAGE-DERIVED FEATURE BASELINE")
    print("=" * 65)
    print("Participants:", len(data))
    print("Image-derived features:", len(features))
    print("\nTarget distribution:")
    print(y.value_counts().sort_index().to_string())

    print("\nFeature missingness:")
    print(X.isna().sum().to_string())

    pd.DataFrame({
        "feature": features,
        "missing_count": X.isna().sum().values,
        "missing_percent": (
            X.isna().mean().values * 100
        ).round(2),
    }).to_csv(OUT / "image_features_used.csv", index=False)

    data.to_csv(
        OUT / "participant_image_feature_table.csv",
        index=False,
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []
    predictions = []

    for name, model in make_models().items():
        print(f"\nEvaluating {name}...")

        probs = cross_val_predict(
            clone(model),
            X,
            y,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        metrics = evaluate(y.to_numpy(), probs)
        metrics["model"] = name
        results.append(metrics)

        predictions.append(pd.DataFrame({
            "participant_id": data["participant_id"].values,
            "y_true": y.values,
            "probability_ded": probs,
            "prediction_at_0_5": (probs >= 0.5).astype(int),
            "model": name,
        }))

        print(
            f"ROC-AUC={metrics['roc_auc']:.3f} | "
            f"Balanced accuracy={metrics['balanced_accuracy']:.3f} | "
            f"Sensitivity={metrics['sensitivity']:.3f} | "
            f"Specificity={metrics['specificity']:.3f}"
        )

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        OUT / "cross_validation_metrics.csv",
        index=False,
    )

    pd.concat(predictions, ignore_index=True).to_csv(
        OUT / "out_of_fold_predictions.csv",
        index=False,
    )

    report = {
        "task": "Exploratory DED classification using image-derived statistics",
        "participants": int(len(data)),
        "feature_count": len(features),
        "features": features,
        "validation": "Stratified five-fold cross-validation by participant",
        "target_source": "Clinical DED column",
        "results": result_df.to_dict(orient="records"),
        "limitations": [
            "This is not a CNN or raw-image deep-learning model.",
            "Image colour, entropy, and edge statistics are exploratory descriptors.",
            "Only 99 participants are available.",
            "Internal cross-validation is not external clinical validation.",
            "Filename-label agreement does not independently establish diagnostic validity.",
        ],
    }

    (OUT / "image_baseline_report.json").write_text(
        json.dumps(report, indent=2, default=float),
        encoding="utf-8",
    )

    print("\nCROSS-VALIDATION RESULTS")
    print(result_df.round(3).to_string(index=False))

    print("\nReports saved under:", OUT)


if __name__ == "__main__":
    main()
