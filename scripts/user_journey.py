"""Validation and inference helpers for the Streamlit user journey.

This module does not make diagnostic claims. It keeps user-reported context,
clinical measurements, image checks, and evidence retrieval as separate inputs.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
CLINICAL_MODALITIES = ("Meibography", "Ocular_Redness", "Tear_Meniscus_Height")

def _reported_auc(kind: str) -> float | None:
    """Read the cross-validated ROC-AUC produced by the training scripts (None if not run)."""
    import json
    try:
        if kind == "clinical":
            report = json.loads((ROOT / "reports" / "clinical_baseline" / "baseline_report.json").read_text(encoding="utf-8"))
            return next(float(m["roc_auc"]) for m in report["metrics"] if m["model"] == "Random_Forest")
        report = json.loads((ROOT / "reports" / "image_cnn" / "final_metrics.json").read_text(encoding="utf-8"))
        return float(report["roc_auc"])
    except (OSError, ValueError, KeyError, StopIteration):
        return None


QUESTIONNAIRE_FIELDS = {
    "screen_time_hours": "Daily screen time (hours/day)",
    "symptoms": "Self-reported symptoms",
    "other_symptom": "Other self-reported symptom/context",
    "symptom_frequency": "Symptom frequency",
    "symptom_duration": "Symptom duration",
    "contact_lens_use": "Contact lens use",
    "environment": "Environmental exposure",
    "sleep_hours": "Sleep (hours/night)",
}


def image_feedback(info: dict, source: str) -> dict[str, str]:
    """Describe supported photo checks without implying clinical interpretation."""
    if source in {"personal_photo", "camera_photo"}:
        status = (
            "The app can display this ordinary photo and report basic file, size, "
            "exposure, contrast, and color statistics. No trained image model is "
            "compatible with ordinary phone/computer photos in this project."
        )
    elif source == "clinical_upload":
        status = (
            "The photo is only eligible for the experimental CNN if it is a "
            "standardized clinical image in a trained modality, you confirm that "
            "match, and the basic quality checks pass."
        )
    else:
        status = "No supported image analysis is available for this input."
    return {
        "status": status,
        "scope": (
            "Brightness, contrast, and red-dominant pixel fraction describe this "
            "image file only. Lighting, camera processing, crop, skin, and "
            "compression affect them; they are not clinical measurements or a "
            "dry-eye prediction."
        ),
    }


def inspect_image(data: bytes, min_dimension: int = 64, max_pixels: int = 40_000_000) -> dict:
    """Validate common image bytes and return simple, non-diagnostic quality checks."""
    if not data:
        raise ValueError("The image file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            image_format = (source.format or "").upper()
            width, height = source.size
            if image_format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Use a JPEG, PNG, or WebP image.")
            if width * height > max_pixels:
                raise ValueError("The image is too large to process safely (over 40 megapixels).")
            if min(width, height) < min_dimension:
                raise ValueError(f"Image is too small; both dimensions must be at least {min_dimension} pixels.")
            source.verify()
        with Image.open(io.BytesIO(data)) as source:
            rgb = source.convert("RGB")
            pixels = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The selected file is not a readable image.") from exc

    gray = pixels.astype(np.float32).mean(axis=2)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    checks = [f"{width} × {height} pixels", f"format: {image_format}"]
    if width < 256 or height < 256:
        checks.append("low resolution for detailed image interpretation")
    if brightness < 20 or brightness > 235:
        checks.append("very dark or bright exposure")
    if contrast < 12:
        checks.append("low image contrast")
    if len(checks) == 2:
        checks.append("basic size and exposure checks passed")

    red = pixels[:, :, 0].astype(np.int16)
    green = pixels[:, :, 1].astype(np.int16)
    blue = pixels[:, :, 2].astype(np.int16)
    red_dominance = (red > green * 1.15) & (red > blue * 1.15) & (red > 70)
    return {
        "image": rgb,
        "format": image_format,
        "width": width,
        "height": height,
        "brightness_mean": brightness,
        "contrast_std": contrast,
        "quality_notes": checks,
        "red_dominant_fraction": float(red_dominance.mean()),
    }


def clinical_feature_definitions() -> list[tuple[str, str]]:
    """Return the exact predictors used by the clinical baseline."""
    from train_clinical_baseline import FEATURES

    definitions = {
        "Blinking_Frequency": "blink frequency; dataset units",
        "Tear_Meniscus_Height_mm": "tear meniscus height; mm",
        "Redness_Bulbar_Temporal": "bulbar redness, temporal region; dataset scale",
        "Redness_Bulbar_Nasal": "bulbar redness, nasal region; dataset scale",
        "Redness_Limbal_Temporal": "limbal redness, temporal region; dataset scale",
        "Redness_Limbal_Nasal": "limbal redness, nasal region; dataset scale",
        "Tear_Osmolarity_Right": "tear osmolarity, right eye; dataset units",
        "Tear_Osmolarity_Left": "tear osmolarity, left eye; dataset units",
    }
    return [(feature, definitions.get(feature, "")) for feature in FEATURES]


@lru_cache(maxsize=1)
def clinical_training_ranges() -> dict[str, tuple[float, float]]:
    """Observed training min/max, used to reject out-of-domain user inputs."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_clinical_baseline import FEATURES, load_dataset

    data = load_dataset()
    return {name: (float(data[name].min()), float(data[name].max())) for name in FEATURES}


def validate_clinical_measurements(values: dict[str, object]) -> tuple[bool, list[str]]:
    """Require all eight measured model features and keep them in observed ranges."""
    issues = []
    ranges = clinical_training_ranges()
    for name, (low, high) in ranges.items():
        value = values.get(name)
        if value is None or value == "" or value == "I don't know":
            issues.append(f"{name} is required for this model.")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            issues.append(f"{name} must be numeric.")
            continue
        if not math.isfinite(number):
            issues.append(f"{name} must be a finite number.")
        elif number < low or number > high:
            issues.append(f"{name} is outside the observed training range ({low:g} to {high:g}).")
    return not issues, issues


@lru_cache(maxsize=1)
def _clinical_model():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_clinical_baseline import FEATURES, TARGET, load_dataset, make_models

    training = load_dataset()
    model = make_models()["Random_Forest"]
    model.fit(training[FEATURES], training[TARGET])
    return model, FEATURES


def predict_clinical_measurements(values: dict[str, object]) -> dict:
    """Fit the reported RF baseline on all 99 records and score valid measurements."""
    valid, issues = validate_clinical_measurements(values)
    if not valid:
        raise ValueError(" ".join(issues))
    model, features = _clinical_model()
    import pandas as pd
    row = pd.DataFrame([[float(values[name]) for name in features]], columns=features)
    score = float(model.predict_proba(row)[0, 1])
    return {
        "predicted_label": int(score >= 0.5),
        "ded_class_score": score,
        "model": "Random forest clinical baseline",
        "training_participants": 99,
        "validation_auc": _reported_auc("clinical"),
        "is_diagnostic": False,
    }


def image_model_supported(source: str, confirmed_clinical: bool, modality: str) -> bool:
    """CNN is restricted to user-confirmed clinical image files in trained modalities."""
    return (
        source == "clinical_upload"
        and confirmed_clinical
        and modality in CLINICAL_MODALITIES
    )


def image_quality_suitable_for_cnn(notes: list[str]) -> bool:
    """Conservatively gate the clinical CNN on the basic quality warnings."""
    disqualifying = ("low resolution", "very dark or bright", "low image contrast")
    return not any(any(flag in note for flag in disqualifying) for note in notes)


def predict_clinical_image(image: Image.Image, modality: str) -> dict:
    """Average the five saved fold CNNs for a user-confirmed clinical image."""
    if modality not in CLINICAL_MODALITIES:
        raise ValueError("The image modality is not supported by the saved CNN.")
    model_dir = ROOT / "reports" / "image_cnn" / "models"
    checkpoints = sorted(model_dir.glob("resnet18_fold_*.pt"))
    if len(checkpoints) != 5:
        raise RuntimeError("All five saved CNN fold checkpoints are required for inference.")
    try:
        import torch
        from torch import nn
        from torchvision import models, transforms
    except Exception as exc:
        raise RuntimeError("Optional PyTorch and torchvision are required for clinical-image CNN inference.") from exc

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    scores = []
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("image_size") != 224 or checkpoint.get("classes") != ["CONTROL", "DED"]:
            raise RuntimeError(f"Unexpected CNN checkpoint format: {path.name}")
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        with torch.no_grad():
            scores.append(float(torch.softmax(model(tensor), dim=1)[0, 1]))
        del model
    score = float(np.mean(scores))
    return {
        "predicted_label": int(score >= 0.5),
        "ded_class_score": score,
        "model": "Saved five-fold ResNet-18 ensemble",
        "modality": modality,
        "training_images": 396,
        "training_participants": 99,
        "validation_auc": _reported_auc("cnn"),
        "is_diagnostic": False,
    }


def questionnaire_summary(values: dict) -> str:
    """Format entered questionnaire fields with explicit self-report provenance."""
    lines = []
    for key, label in QUESTIONNAIRE_FIELDS.items():
        value = values.get(key)
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, list):
            value = ", ".join(map(str, value))
        lines.append(f"{label}: {value}")
    return "Self-reported by the user: " + ("; ".join(lines) if lines else "no questionnaire responses provided.")


def conversation_context(question: str, history: list[dict], questionnaire: dict, clinical_result: dict | None, image_result: dict | None) -> tuple[str, str]:
    """Return retrieval query and provenance note; user/model context is not source evidence."""
    previous_questions = [m["content"] for m in history if m.get("role") == "user"][-3:]
    reported = questionnaire_summary(questionnaire)
    model_parts = []
    for item in (clinical_result, image_result):
        if item:
            model_parts.append(
                f"research model output: {item['model']} predicted supplied DED label "
                f"{item['predicted_label']} with class score {item['ded_class_score']:.3f}"
            )
    non_evidence = reported
    if model_parts:
        non_evidence += "; Exploratory model outputs (not medical facts): " + "; ".join(model_parts)
    query_parts = previous_questions + [question, non_evidence]
    return "\n".join(x for x in query_parts if x), non_evidence
