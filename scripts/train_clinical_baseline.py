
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
DATA_PATH = ROOT / "data" / "processed" / "eda_parsed_data.csv"
REPORTS = ROOT / "reports"
OUTPUT_DIR = REPORTS / "clinical_baseline"

TARGET = "DED"

# Keep this first experiment deliberately small.
# These are the eight clinical features examined in the EDA.
FEATURES = [
    "Blinking_Frequency",
    "Tear_Meniscus_Height_mm",
    "Redness_Bulbar_Temporal",
    "Redness_Bulbar_Nasal",
    "Redness_Limbal_Temporal",
    "Redness_Limbal_Nasal",
    "Tear_Osmolarity_Right",
    "Tear_Osmolarity_Left",
]

RANDOM_STATE = 42
N_SPLITS = 5


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clinical dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = [TARGET] + FEATURES
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}"
        )

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Target labels must be known and binary.
    df = df.dropna(subset=[TARGET]).copy()

    target_values = set(df[TARGET].unique())

    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"Expected binary target values 0 and 1; found {target_values}"
        )

    df[TARGET] = df[TARGET].astype(int)

    if df[TARGET].nunique() != 2:
        raise ValueError("Both DED classes must be present.")

    # The original dataset should have one record per participant.
    if "ID" in df.columns:
        duplicated_ids = df["ID"].duplicated(keep=False)

        if duplicated_ids.any():
            duplicate_report = df.loc[
                duplicated_ids, ["ID", TARGET]
            ].sort_values("ID")

            duplicate_report.to_csv(
                OUTPUT_DIR / "duplicate_participant_ids.csv",
                index=False,
            )

            raise ValueError(
                "Repeated participant IDs detected. "
                "Resolve the repeated-record structure before "
                "running ordinary stratified cross-validation. "
                "See duplicate_participant_ids.csv."
            )

    return df


def make_models():
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    dummy = DummyClassifier(strategy="prior")

    return {
        "Dummy_baseline": dummy,
        "Logistic_Regression": logistic,
        "Random_Forest": random_forest,
    }


def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "sensitivity_recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if (tn + fp) else np.nan
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "brier_score": brier_score_loss(
            y_true, probabilities
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    print("=" * 65)
    print("CLINICAL BASELINE MODEL EVALUATION")
    print("=" * 65)
    print("Participants:", len(df))
    print("Features:", len(FEATURES))
    print("Target distribution:")
    print(y.value_counts().sort_index().to_string())

    if y.value_counts().min() < N_SPLITS:
        raise ValueError(
            "The minority class has fewer records than CV folds."
        )

    # Record exactly which variables are used.
    pd.DataFrame({
        "feature": FEATURES,
        "missing_count": X.isna().sum().values,
        "missing_percent": (
            X.isna().mean().values * 100
        ).round(2),
    }).to_csv(
        OUTPUT_DIR / "features_used.csv",
        index=False,
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = make_models()

    results = []
    prediction_frames = []

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        # Each participant receives an out-of-fold prediction.
        # Preprocessing is fitted inside each training fold.
        probabilities = cross_val_predict(
            clone(model),
            X,
            y,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        metrics = calculate_metrics(y.to_numpy(), probabilities)
        metrics["model"] = model_name
        results.append(metrics)

        prediction_frames.append(pd.DataFrame({
            "row_index": df.index,
            "participant_id": (
                df["ID"].values if "ID" in df.columns
                else df.index.to_numpy()
            ),
            "y_true": y.to_numpy(),
            "probability_ded": probabilities,
            "prediction_at_0_5": (
                probabilities >= 0.5
            ).astype(int),
            "model": model_name,
        }))

        print(
            f"ROC-AUC: {metrics['roc_auc']:.3f} | "
            f"Balanced accuracy: {metrics['balanced_accuracy']:.3f} | "
            f"Sensitivity: {metrics['sensitivity_recall']:.3f} | "
            f"Specificity: {metrics['specificity']:.3f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "sensitivity_recall",
            "specificity",
            "f1",
            "roc_auc",
            "average_precision",
            "brier_score",
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        ]
    ]

    results_df.to_csv(
        OUTPUT_DIR / "cross_validation_metrics.csv",
        index=False,
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "out_of_fold_predictions.csv",
        index=False,
    )

    # Save descriptive results, not a claim of clinical validity.
    report = {
        "task": "Binary classification of the supplied DED label",
        "participants": int(len(df)),
        "class_counts": {
            str(k): int(v) for k, v in y.value_counts().items()
        },
        "features": FEATURES,
        "validation": (
            "Stratified 5-fold cross-validation with out-of-fold "
            "predictions; preprocessing is fitted within each fold."
        ),
        "random_state": RANDOM_STATE,
        "metrics": results_df.to_dict(orient="records"),
        "limitations": [
            "Only 99 participants are available.",
            "These estimates have substantial sampling uncertainty.",
            "Cross-validation is internal validation, not external validation.",
            "The supplied DED labels require verification against the "
            "dataset's clinical diagnostic criteria.",
            "Potential overlap between diagnostic criteria and predictors "
            "must be investigated.",
            "The model is a research baseline, not a diagnostic device.",
        ],
    }

    (OUTPUT_DIR / "baseline_report.json").write_text(
        json.dumps(report, indent=2, default=float),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 65)
    print(results_df.round(3).to_string(index=False))

    print("\nSaved files:")
    print(OUTPUT_DIR / "cross_validation_metrics.csv")
    print(OUTPUT_DIR / "out_of_fold_predictions.csv")
    print(OUTPUT_DIR / "features_used.csv")
    print(OUTPUT_DIR / "baseline_report.json")

    print(
        "\nImportant: these are preliminary research estimates, "
        "not evidence of clinical diagnostic performance."
    )


if __name__ == "__main__":
    main()
