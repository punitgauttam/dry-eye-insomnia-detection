"""Reproducible participant-level comparison of small tabular baselines.

All models use the same fixed five folds for the 99 participants. Any imputation
and scaling is part of the estimator pipeline and is fitted inside each fold.
No participant identifier or filename-derived label is used as a predictor.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_clinical_baseline as clinical  # noqa: E402
import train_image_baseline as image_features  # noqa: E402

OUT = ROOT / "reports" / "model_comparison"

# The dataset README states that participants were assigned to DED/control with the
# TFOS DEWS II diagnostic protocol: symptoms (OSDI or DEQ-5) plus a homeostasis marker
# (non-invasive tear break-up time, tear osmolarity, or ocular-surface staining).
# Any of these columns used as predictors partly re-derives the label.
SYMPTOM_SCORES = ["OSDI_Score", "DEQ5_Score"]
DEWS_SIGNS = [
    "First_NIKBUT", "Mean_NIKBUT", "Tear_Osmolarity_Right", "Tear_Osmolarity_Left",
    "Corneal_Staining", "Conjunctival_Staining",
]
DEFINITIONAL = SYMPTOM_SCORES + DEWS_SIGNS
OTHER_CLINICAL = [
    "Age", "Gender", "Blinking_Frequency", "Tear_Meniscus_Height_mm",
    "Redness_Bulbar_Temporal", "Redness_Bulbar_Nasal", "Redness_Limbal_Temporal",
    "Redness_Limbal_Nasal", "Meiboscale_Lower", "Meiboscale_Upper", "Lipid_Layer_Thickness",
]

TABULAR_FEATURE_SETS = {
    "All tabular (incl. DEWS II criteria)": (
        OTHER_CLINICAL + DEFINITIONAL,
        "Label-leaky upper bound: includes symptom scores and DEWS II homeostasis markers.",
    ),
    "Symptom scores only (OSDI, DEQ-5)": (
        SYMPTOM_SCORES,
        "Label-leaky: symptom scores are part of the DED definition.",
    ),
    "Clinical-8 baseline (used by the app)": (
        clinical.FEATURES,
        "Partly leaky: includes tear osmolarity, a DEWS II homeostasis marker.",
    ),
    "Non-criteria clinical (no symptoms, NIKBUT, osmolarity, staining)": (
        OTHER_CLINICAL,
        "Excludes every variable named in the DEWS II diagnostic rule.",
    ),
}
SEED = 42
FOLDS = 5


def metric_row(y_true: np.ndarray, probability: np.ndarray) -> dict:
    predicted = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def model_set() -> dict:
    # Same settings as the existing baseline experiments, plus one small
    # non-neural boosting comparator. No hyperparameter search is performed.
    models = clinical.make_models()
    models["Gradient_Boosting"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", GradientBoostingClassifier(random_state=SEED, n_estimators=50, max_depth=1)),
    ])
    return models


def evaluate(dataset_name: str, table: pd.DataFrame, features: list[str], ids: np.ndarray,
             y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[dict], list[dict]]:
    rows, predictions = [], []
    X = table[features].reset_index(drop=True)
    models = model_set()
    for name, estimator in models.items():
        oof_probability = np.full(len(y), np.nan, dtype=float)
        fold_scores = []
        for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
            fitted = clone(estimator)
            fitted.fit(X.iloc[train_idx], y[train_idx])
            probability = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
            oof_probability[valid_idx] = probability
            fold_scores.append(metric_row(y[valid_idx], probability))
        overall = metric_row(y, oof_probability)
        for metric in ("roc_auc", "balanced_accuracy", "accuracy", "precision", "recall", "f1"):
            vals = [score[metric] for score in fold_scores]
            overall[f"{metric}_fold_mean"] = float(np.mean(vals))
            overall[f"{metric}_fold_sd"] = float(np.std(vals, ddof=1))
        overall.update({"dataset": dataset_name, "model": name, "n_participants": len(y)})
        rows.append(overall)
        for idx, probability in enumerate(oof_probability):
            predictions.append({
                "dataset": dataset_name, "model": name,
                "participant_id": int(ids[idx]), "y_true": int(y[idx]),
                "probability_ded": float(probability),
                "prediction_at_0_5": int(probability >= 0.5),
            })
    return rows, predictions


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clinical_data = clinical.load_dataset().copy()
    clinical_data["ID"] = pd.to_numeric(clinical_data["ID"], errors="raise").astype(int)
    clinical_data = clinical_data.sort_values("ID").reset_index(drop=True)

    image_features.OUT.mkdir(parents=True, exist_ok=True)
    image_data, image_columns = image_features.load_and_prepare()
    image_data["participant_id"] = image_data["participant_id"].astype(int)
    image_data = image_data.sort_values("participant_id").reset_index(drop=True)

    if clinical_data["ID"].tolist() != image_data["participant_id"].tolist():
        raise ValueError("Clinical and image-feature tables must contain the same sorted participants.")
    ids = clinical_data["ID"].to_numpy()
    y = clinical_data[clinical.TARGET].astype(int).to_numpy()
    if not np.array_equal(y, image_data["DED"].astype(int).to_numpy()):
        raise ValueError("Clinical and image-derived labels do not align by participant ID.")
    if pd.Series(ids).duplicated().any() or len(ids) != 99:
        raise ValueError("Expected exactly one record for each of 99 unique participants.")

    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(ids, y))
    # Persist participant assignment so every feature set/model can be audited.
    fold_rows = []
    for fold, (_, val_idx) in enumerate(splits, 1):
        fold_rows.extend({"participant_id": int(ids[i]), "DED": int(y[i]), "fold": fold} for i in val_idx)
    pd.DataFrame(fold_rows).sort_values("participant_id").to_csv(OUT / "participant_folds.csv", index=False)

    results, prediction_rows = [], []
    feature_sets = [(name, clinical_data, cols) for name, (cols, _) in TABULAR_FEATURE_SETS.items()]
    feature_sets.append(("Aggregated image statistics (24 features)", image_data, image_columns))
    for name, data, cols in feature_sets:
        rows, predictions = evaluate(name, data, cols, ids, y, splits)
        results.extend(rows)
        prediction_rows.extend(predictions)
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUT / "out_of_fold_predictions.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps({
        "participants": 99,
        "class_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "seed": SEED,
        "folds": FOLDS,
        "validation": "One fixed StratifiedKFold assignment over sorted participant IDs, shared across all evaluated feature sets and models.",
        "tabular_feature_sets": {
            name: {"features": cols, "leakage_note": note}
            for name, (cols, note) in TABULAR_FEATURE_SETS.items()
        },
        "label_definition_note": (
            "Dataset README: groups assigned with the TFOS DEWS II diagnostic protocol "
            "(symptom score plus a homeostasis marker)."
        ),
        "image_feature_count": len(image_columns),
        "image_features": image_columns,
        "models": list(model_set()),
        "metrics_file": "metrics.csv",
    }, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(result_df[["dataset", "model", "roc_auc", "roc_auc_fold_sd", "balanced_accuracy", "accuracy"]].round(3).to_string(index=False))
    print(f"Saved common-fold metrics, participant assignments, and OOF predictions to {OUT}")


if __name__ == "__main__":
    main()
