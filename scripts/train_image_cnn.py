
from pathlib import Path
import argparse
import json
import random
import warnings

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INVENTORY_PATH = ROOT / "reports" / "image_inventory_detailed.csv"
CLINICAL_PATH = ROOT / "data" / "processed" / "eda_parsed_data.csv"

OUT = ROOT / "reports" / "image_cnn"
MODEL_DIR = OUT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
EPOCHS = 8
BATCH_SIZE = 16
IMAGE_SIZE = 224
LEARNING_RATE = 0.0001
NUM_WORKERS = 0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATASET
# ============================================================

class EyeImageDataset(Dataset):
    def __init__(self, frame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]

        with Image.open(row["absolute_path"]) as image:
            image = image.convert("RGB")

            if self.transform:
                image = self.transform(image)

        label = int(row["DED"])

        return image, label, int(row["participant_id"])


def resolve_path(value):
    path = Path(str(value))

    candidates = [
        path if path.is_absolute() else ROOT / path,
        path if path.is_absolute() else ROOT / "data" / "raw" / path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def load_dataset():
    if not INVENTORY_PATH.exists():
        raise FileNotFoundError(
            f"Image inventory not found: {INVENTORY_PATH}"
        )

    if not CLINICAL_PATH.exists():
        raise FileNotFoundError(
            f"Clinical dataset not found: {CLINICAL_PATH}"
        )

    inventory = pd.read_csv(INVENTORY_PATH)
    clinical = pd.read_csv(CLINICAL_PATH)

    required_inventory = {
        "relative_path",
        "candidate_participant_id",
    }
    missing = required_inventory - set(inventory.columns)

    if missing:
        raise ValueError(
            f"Inventory missing columns: {sorted(missing)}. "
            f"Available: {list(inventory.columns)}"
        )

    required_clinical = {"ID", "DED"}
    missing = required_clinical - set(clinical.columns)

    if missing:
        raise ValueError(
            f"Clinical data missing columns: {sorted(missing)}. "
            f"Available: {list(clinical.columns)}"
        )

    inventory["participant_id"] = pd.to_numeric(
        inventory["candidate_participant_id"],
        errors="coerce",
    )

    clinical["participant_id"] = pd.to_numeric(
        clinical["ID"],
        errors="coerce",
    )

    clinical["DED"] = pd.to_numeric(
        clinical["DED"],
        errors="coerce",
    )

    clinical = clinical[
        ["participant_id", "DED"]
    ].dropna()

    if clinical["participant_id"].duplicated().any():
        raise ValueError(
            "Clinical table contains duplicate participant IDs. "
            "Resolve these before model training."
        )

    if not set(clinical["DED"].unique()).issubset({0, 1}):
        raise ValueError("DED must contain only binary labels 0 and 1.")

    # Use clinical labels, not filename labels.
    data = inventory.merge(
        clinical,
        on="participant_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = data[data["_merge"] != "both"]

    if len(unmatched):
        unmatched[
            ["relative_path", "participant_id", "_merge"]
        ].to_csv(OUT / "unmatched_images.csv", index=False)

        raise ValueError(
            f"{len(unmatched)} images could not be linked to clinical "
            "labels. See reports/image_cnn/unmatched_images.csv"
        )

    data = data.drop(columns=["_merge"])

    data["absolute_path"] = data["relative_path"].map(resolve_path)

    missing_images = data[data["absolute_path"].isna()]

    if len(missing_images):
        missing_images.to_csv(
            OUT / "missing_image_paths.csv",
            index=False,
        )
        raise FileNotFoundError(
            f"{len(missing_images)} image paths could not be resolved. "
            "See reports/image_cnn/missing_image_paths.csv"
        )

    data["participant_id"] = data["participant_id"].astype(int)
    data["DED"] = data["DED"].astype(int)

    # Fail early if a participant has conflicting image labels.
    label_counts = data.groupby("participant_id")["DED"].nunique()

    if (label_counts > 1).any():
        raise ValueError(
            "Conflicting DED labels were found for a participant."
        )

    if data["participant_id"].nunique() < N_SPLITS:
        raise ValueError("Not enough participants for cross-validation.")

    print("\nDATASET SUMMARY")
    print("=" * 65)
    print("Images:", len(data))
    print("Participants:", data["participant_id"].nunique())
    print("DED distribution by participant:")
    print(
        data.drop_duplicates("participant_id")["DED"]
        .value_counts()
        .sort_index()
        .rename(index={0: "CONTROL", 1: "DED"})
        .to_string()
    )

    if "modality_folder" in data.columns:
        print("\nImages by modality:")
        print(data["modality_folder"].value_counts().to_string())

    print("\nImages per participant:")
    print(
        data.groupby("participant_id").size()
        .value_counts()
        .sort_index()
        .rename_axis("image_count")
        .to_string()
    )

    return data


# ============================================================
# TRANSFORMS
# ============================================================

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# MODEL
# ============================================================

def create_model():
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)

    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained ResNet-18 weights. "
            "Check internet access and rerun. Do not silently switch "
            "to randomly initialized weights.\n"
            f"Original error: {exc}"
        ) from exc

    # Freeze the early pretrained layers.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune the final residual block and classification head.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, 2)

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    return model.to(DEVICE)


# ============================================================
# TRAINING AND PREDICTION
# ============================================================

def make_loader(frame, training=False):
    dataset = EyeImageDataset(
        frame,
        transform=TRAIN_TRANSFORM if training else VAL_TRANSFORM,
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=training,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    for images, labels, _ in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def predict(model, loader):
    model.eval()

    records = []

    for images, labels, participant_ids in loader:
        images = images.to(DEVICE)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)[:, 1]

        for pid, label, probability in zip(
            participant_ids.tolist(),
            labels.tolist(),
            probabilities.cpu().tolist(),
        ):
            records.append({
                "participant_id": int(pid),
                "true_label": int(label),
                "probability_DED": float(probability),
            })

    return pd.DataFrame(records)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "participants": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_true, probabilities))
            if len(np.unique(y_true)) == 2 else None
        ),
        "average_precision": (
            float(average_precision_score(y_true, probabilities))
            if len(np.unique(y_true)) == 2 else None
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ============================================================
# GROUPED CROSS-VALIDATION
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Participant-grouped 5-fold ResNet-18 experiment.")
    parser.add_argument(
        "--select-epoch-on-validation", action="store_true",
        help=("Keep the epoch with the lowest validation-fold loss. This peeks at the "
              "evaluation fold and gives optimistically biased metrics; by default the "
              "model after the final epoch is evaluated instead."),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    epoch_selection = (
        "best_validation_loss_epoch (optimistic: selected on the evaluation fold)"
        if args.select_epoch_on_validation
        else f"fixed: model after epoch {EPOCHS} (evaluation fold not used for selection)"
    )
    print("=" * 70)
    print("DRY-EYE RESNET-18 IMAGE MODEL")
    print("=" * 70)
    print("Device:", DEVICE)
    print("Cross-validation folds:", N_SPLITS)
    print("Epochs per fold:", EPOCHS)
    print("Epoch selection:", epoch_selection)

    data = load_dataset()

    # Every participant's images must remain in the same fold.
    groups = data["participant_id"].to_numpy()
    labels = data["DED"].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    all_predictions = []
    histories = []
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(data, labels, groups),
        start=1,
    ):
        train_df = data.iloc[train_idx].copy()
        val_df = data.iloc[val_idx].copy()

        train_participants = set(train_df["participant_id"])
        val_participants = set(val_df["participant_id"])

        overlap = train_participants.intersection(val_participants)

        if overlap:
            raise RuntimeError(
                f"Participant leakage detected in fold {fold}: {overlap}"
            )

        print("\n" + "=" * 70)
        print(f"FOLD {fold}/{N_SPLITS}")
        print("=" * 70)
        print("Training images:", len(train_df))
        print("Validation images:", len(val_df))
        print("Training participants:", len(train_participants))
        print("Validation participants:", len(val_participants))

        train_loader = make_loader(train_df, training=True)
        val_loader = make_loader(val_df, training=False)

        model = create_model()

        # Balance the loss using the training fold only.
        participant_labels = (
            train_df.drop_duplicates("participant_id")["DED"]
        )

        counts = participant_labels.value_counts()

        class_weights = torch.tensor([
            len(participant_labels) / (2 * counts.get(0, 1)),
            len(participant_labels) / (2 * counts.get(1, 1)),
        ], dtype=torch.float32, device=DEVICE)

        criterion = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=LEARNING_RATE,
            weight_decay=0.01,
        )

        best_val_loss = float("inf")
        best_epoch = 0
        best_path = MODEL_DIR / f"resnet18_fold_{fold}.pt"

        for epoch in range(1, EPOCHS + 1):
            train_loss = run_epoch(
                model, train_loader, criterion, optimizer
            )
            val_loss = run_epoch(
                model, val_loader, criterion
            )

            history = {
                "fold": fold,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }
            histories.append(history)

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"train loss={train_loss:.4f} | "
                f"validation loss={val_loss:.4f}"
            )

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
            if (args.select_epoch_on_validation and improved) or (
                not args.select_epoch_on_validation and epoch == EPOCHS
            ):
                best_epoch = epoch

                torch.save(
                    {
                        "fold": fold,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "image_size": IMAGE_SIZE,
                        "classes": ["CONTROL", "DED"],
                    },
                    best_path,
                )

        # Restore the saved checkpoint (final epoch by default).
        checkpoint = torch.load(
            best_path,
            map_location=DEVICE,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        image_predictions = predict(model, val_loader)
        image_predictions["fold"] = fold

        all_predictions.append(image_predictions)

        participant_predictions = (
            image_predictions.groupby("participant_id")
            .agg(
                true_label=("true_label", "first"),
                probability_DED=("probability_DED", "mean"),
                image_count=("probability_DED", "size"),
            )
            .reset_index()
        )

        metrics = calculate_metrics(
            participant_predictions["true_label"],
            participant_predictions["probability_DED"],
        )

        metrics["fold"] = fold
        metrics["evaluated_epoch"] = best_epoch
        metrics["lowest_validation_loss_seen"] = best_val_loss
        fold_metrics.append(metrics)

        print("\nFold participant-level metrics:")
        print(json.dumps(metrics, indent=2))

        del model, optimizer, train_loader, val_loader

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # OUT-OF-FOLD PARTICIPANT-LEVEL EVALUATION
    # ========================================================

    image_oof = pd.concat(all_predictions, ignore_index=True)

    image_oof.to_csv(
        OUT / "out_of_fold_image_predictions.csv",
        index=False,
    )

    participant_oof = (
        image_oof.groupby("participant_id")
        .agg(
            true_label=("true_label", "first"),
            probability_DED=("probability_DED", "mean"),
            image_count=("probability_DED", "size"),
            fold=("fold", "first"),
        )
        .reset_index()
    )

    participant_oof.to_csv(
        OUT / "out_of_fold_participant_predictions.csv",
        index=False,
    )

    overall = calculate_metrics(
        participant_oof["true_label"],
        participant_oof["probability_DED"],
    )

    pd.DataFrame(histories).to_csv(
        OUT / "training_history.csv",
        index=False,
    )

    pd.DataFrame(fold_metrics).to_csv(
        OUT / "fold_metrics.csv",
        index=False,
    )

    with open(OUT / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            **overall,
            "validation": (
                f"StratifiedGroupKFold (k={N_SPLITS}, seed={SEED}) grouped by participant; "
                "image probabilities averaged per participant"
            ),
            "epoch_selection": epoch_selection,
            "epochs": EPOCHS,
            "device": str(DEVICE),
            "torch_version": torch.__version__,
        }, f, indent=2, default=float)

    print("\n" + "=" * 70)
    print("FINAL OUT-OF-FOLD PARTICIPANT-LEVEL RESULTS")
    print("=" * 70)
    print(json.dumps(overall, indent=2))

    print("\nSaved reports:")
    print("Metrics:", OUT / "final_metrics.json")
    print("Fold metrics:", OUT / "fold_metrics.csv")
    print("Training history:", OUT / "training_history.csv")
    print("Image predictions:", OUT / "out_of_fold_image_predictions.csv")
    print("Participant predictions:", OUT / "out_of_fold_participant_predictions.csv")
    print("Model checkpoints:", MODEL_DIR)

    print(
        "\nResearch prototype only. These cross-validation estimates "
        "are not independent external clinical validation."
    )


if __name__ == "__main__":
    main()
