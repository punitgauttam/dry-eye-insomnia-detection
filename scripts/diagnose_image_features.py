
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RAW = ROOT / "data" / "raw"
OUT = REPORTS / "image_feature_diagnostics"

INVENTORY = REPORTS / "image_inventory_detailed.csv"
PARTICIPANT_TABLE = (
    REPORTS / "image_baseline" / "participant_image_feature_table.csv"
)

OUT.mkdir(parents=True, exist_ok=True)


def find_column(df, candidates, required=True):
    """Find a column using case-insensitive aliases."""
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of {candidates}.\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def resolve_image_path(row, path_column):
    """Resolve an inventory path against the project directory."""
    value = row.get(path_column)

    if pd.isna(value):
        return None

    path = Path(str(value))

    candidates = [
        path if path.is_absolute() else ROOT / path,
        path if path.is_absolute() else RAW / path,
        path if path.is_absolute() else ROOT / "data" / path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def calculate_image_statistics(path):
    """
    Recompute RGB statistics directly from the original image.
    This deliberately does not use previously extracted features.
    """
    with Image.open(path) as image:
        original_mode = image.mode
        original_size = image.size

        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)

    channel_means = rgb.mean(axis=(0, 1))
    channel_stds = rgb.std(axis=(0, 1))

    gray = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    )

    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)

    histogram = np.bincount(
        gray_uint8.ravel(), minlength=256
    ).astype(np.float64)

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(probabilities * np.log2(probabilities))

    # A simple sharpness proxy: variance of a four-neighbour
    # discrete Laplacian. This is exploratory, not a clinical marker.
    gray_float = gray.astype(np.float64)

    laplacian = (
        -4 * gray_float[1:-1, 1:-1]
        + gray_float[:-2, 1:-1]
        + gray_float[2:, 1:-1]
        + gray_float[1:-1, :-2]
        + gray_float[1:-1, 2:]
    )

    return {
        "recomputed_width": int(original_size[0]),
        "recomputed_height": int(original_size[1]),
        "original_mode": original_mode,
        "recomputed_mean_red": float(channel_means[0]),
        "recomputed_mean_green": float(channel_means[1]),
        "recomputed_mean_blue": float(channel_means[2]),
        "recomputed_std_red": float(channel_stds[0]),
        "recomputed_std_green": float(channel_stds[1]),
        "recomputed_std_blue": float(channel_stds[2]),
        "recomputed_gray_entropy_bits": float(entropy),
        "recomputed_laplacian_variance": float(laplacian.var()),
        "rgb_channels_equal": bool(
            np.allclose(channel_means, channel_means[0])
        ),
    }


def diagnose_original_images():
    print("\n" + "=" * 72)
    print("A. ORIGINAL IMAGE FEATURE RECOMPUTATION")
    print("=" * 72)

    if not INVENTORY.exists():
        print(f"Inventory not found: {INVENTORY}")
        return None

    inventory = pd.read_csv(INVENTORY)

    path_col = find_column(
        inventory,
        ["relative_path", "path", "image_path", "filepath", "full_path"],
    )

    modality_col = find_column(
        inventory,
        ["modality_folder", "modality", "folder"],
        required=False,
    )

    filename_col = find_column(
        inventory,
        ["filename", "file_name", "name"],
        required=False,
    )

    results = []
    missing_paths = []

    for i, row in inventory.iterrows():
        path = resolve_image_path(row, path_col)

        if path is None:
            missing_paths.append({
                "inventory_row": int(i),
                "path_value": str(row[path_col]),
            })
            continue

        record = {
            "inventory_row": int(i),
            "relative_path": str(row[path_col]),
            "resolved_path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
        }

        if modality_col:
            record["modality_folder"] = row[modality_col]

        if filename_col:
            record["filename"] = row[filename_col]

        try:
            record.update(calculate_image_statistics(path))
            record["read_error"] = None
        except Exception as exc:
            record["read_error"] = repr(exc)

        results.append(record)

        if len(results) % 50 == 0:
            print(f"Recomputed {len(results)} images...")

    recomputed = pd.DataFrame(results)
    recomputed.to_csv(
        OUT / "original_image_recomputed_features.csv",
        index=False,
    )

    pd.DataFrame(missing_paths).to_csv(
        OUT / "image_paths_not_found.csv",
        index=False,
    )

    if recomputed.empty:
        print("No original images could be inspected.")
        return None

    successful = recomputed[
        recomputed["read_error"].isna()
    ].copy()

    print("Inventory rows:", len(inventory))
    print("Images recomputed:", len(successful))
    print("Missing image paths:", len(missing_paths))
    print(
        "Image read errors:",
        int(recomputed["read_error"].notna().sum()),
    )

    print("\nOriginal image modes:")
    print(successful["original_mode"].value_counts().to_string())

    print("\nRGB channel equality, recomputed from original files:")
    print(
        successful["rgb_channels_equal"]
        .value_counts(dropna=False)
        .to_string()
    )

    # Compare freshly computed channel means with stored inventory
    # columns when their names are recognizable.
    aliases = {
        "red": [
            "mean_red", "mean_r", "red_mean", "r_mean",
        ],
        "green": [
            "mean_green", "mean_g", "green_mean", "g_mean",
        ],
        "blue": [
            "mean_blue", "mean_b", "blue_mean", "b_mean",
        ],
    }

    comparisons = []

    original = inventory.reset_index(drop=True)
    recomputed_reset = recomputed.reset_index(drop=True)

    for channel, candidates in aliases.items():
        stored_col = find_column(
            original, candidates, required=False
        )
        recomputed_col = f"recomputed_mean_{channel}"

        if stored_col is None:
            print(
                f"\nNo stored {channel} mean column recognized; "
                "skipping stored-versus-recomputed comparison."
            )
            continue

        stored = pd.to_numeric(
            original[stored_col], errors="coerce"
        )
        fresh = pd.to_numeric(
            recomputed_reset[recomputed_col], errors="coerce"
        )

        valid = stored.notna() & fresh.notna()

        difference = (stored[valid] - fresh[valid]).abs()

        comparisons.append({
            "channel": channel,
            "stored_column": stored_col,
            "compared_images": int(valid.sum()),
            "mean_absolute_difference": (
                float(difference.mean())
                if len(difference) else None
            ),
            "maximum_absolute_difference": (
                float(difference.max())
                if len(difference) else None
            ),
            "matches_within_0_01": (
                int(np.isclose(
                    stored[valid],
                    fresh[valid],
                    atol=0.01,
                    rtol=0,
                ).sum())
                if valid.any() else 0
            ),
        })

    comparison_df = pd.DataFrame(comparisons)
    comparison_df.to_csv(
        OUT / "stored_vs_recomputed_rgb.csv",
        index=False,
    )

    if not comparison_df.empty:
        print("\nStored versus freshly recomputed RGB means:")
        print(comparison_df.to_string(index=False))

    print(
        "\nSaved original-image features:",
        OUT / "original_image_recomputed_features.csv",
    )

    return recomputed


def diagnose_participant_features():
    print("\n" + "=" * 72)
    print("B. PARTICIPANT-LEVEL FEATURE TABLE")
    print("=" * 72)

    if not PARTICIPANT_TABLE.exists():
        print(f"Participant table not found: {PARTICIPANT_TABLE}")
        return {}

    df = pd.read_csv(PARTICIPANT_TABLE)

    id_col = find_column(
        df, ["participant_id", "candidate_participant_id", "ID"]
    )
    target_col = find_column(
        df, ["DED", "target", "label"]
    )

    excluded = {id_col, target_col}

    feature_cols = [
        c for c in df.columns if c not in excluded
    ]

    numeric = df[feature_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    summary = numeric.describe().T
    summary["missing_count"] = numeric.isna().sum()
    summary["unique_count"] = numeric.nunique(dropna=True)
    summary["variance"] = numeric.var()
    summary["constant"] = numeric.nunique(dropna=True) <= 1

    summary.to_csv(OUT / "participant_feature_summary.csv")

    print("Table shape:", df.shape)
    print("Unique participants:", df[id_col].nunique())
    print("Duplicate participant IDs:", int(df[id_col].duplicated().sum()))
    print("Missing feature cells:", int(numeric.isna().sum().sum()))

    print("\nTarget counts:")
    print(df[target_col].value_counts(dropna=False).to_string())

    constant = summary[summary["constant"]]

    print("\nConstant features:")
    print(
        constant.index.tolist()
        if not constant.empty else "None"
    )

    # Detect exact duplicate columns.
    duplicate_pairs = []

    for i, a in enumerate(feature_cols):
        for b in feature_cols[i + 1:]:
            if numeric[a].equals(numeric[b]):
                duplicate_pairs.append({
                    "feature_a": a,
                    "feature_b": b,
                })

    duplicates = pd.DataFrame(
        duplicate_pairs,
        columns=["feature_a", "feature_b"],
    )
    duplicates.to_csv(
        OUT / "exact_duplicate_feature_columns.csv",
        index=False,
    )

    print("\nExact duplicate feature-column pairs:")
    print(
        duplicates.to_string(index=False)
        if not duplicates.empty else "None"
    )

    # Correlation diagnostics.
    correlation = numeric.corr(method="pearson")
    correlation.to_csv(
        OUT / "participant_pearson_correlation.csv"
    )

    high_pairs = []

    columns = list(correlation.columns)

    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            value = correlation.loc[a, b]

            if pd.notna(value) and abs(value) >= 0.95:
                high_pairs.append({
                    "feature_a": a,
                    "feature_b": b,
                    "pearson_r": float(value),
                })

    high_df = pd.DataFrame(
        high_pairs,
        columns=["feature_a", "feature_b", "pearson_r"],
    )

    high_df.to_csv(
        OUT / "highly_correlated_feature_pairs.csv",
        index=False,
    )

    print("\nHighly correlated feature pairs (|r| >= 0.95):")
    print(
        high_df.to_string(index=False)
        if not high_df.empty else "None"
    )

    # Check whether each RGB channel is identical within each slot.
    rgb_results = []

    for col in feature_cols:
        if col.endswith("__mean_red"):
            prefix = col[:-len("__mean_red")]

            green = f"{prefix}__mean_green"
            blue = f"{prefix}__mean_blue"

            if green not in numeric.columns or blue not in numeric.columns:
                continue

            r = numeric[col]
            g = numeric[green]
            b = numeric[blue]

            valid = r.notna() & g.notna() & b.notna()

            rgb_results.append({
                "slot": prefix,
                "valid_rows": int(valid.sum()),
                "red_equals_green_fraction": (
                    float(np.isclose(
                        r[valid], g[valid], atol=1e-10
                    ).mean()) if valid.any() else None
                ),
                "red_equals_blue_fraction": (
                    float(np.isclose(
                        r[valid], b[valid], atol=1e-10
                    ).mean()) if valid.any() else None
                ),
                "green_equals_blue_fraction": (
                    float(np.isclose(
                        g[valid], b[valid], atol=1e-10
                    ).mean()) if valid.any() else None
                ),
            })

    rgb_df = pd.DataFrame(rgb_results)
    rgb_df.to_csv(OUT / "participant_rgb_channel_checks.csv", index=False)

    print("\nRGB checks on participant table:")
    print(
        rgb_df.to_string(index=False)
        if not rgb_df.empty else
        "No matching mean_red/mean_green/mean_blue column triplets found."
    )

    return {
        "participants": int(df[id_col].nunique()),
        "features": int(len(feature_cols)),
        "constant_features": constant.index.tolist(),
        "exact_duplicate_pairs": duplicate_pairs,
        "high_correlation_pairs": high_pairs,
    }


def main():
    print("=" * 72)
    print("DRY-EYE IMAGE FEATURE DIAGNOSTICS")
    print("=" * 72)
    print("Project:", ROOT)
    print("Output:", OUT)

    original_results = diagnose_original_images()
    participant_results = diagnose_participant_features()

    report = {
        "original_images_inspected": (
            int(len(original_results))
            if original_results is not None else 0
        ),
        "participant_table_diagnostics": participant_results,
        "interpretation": [
            "RGB equality is a diagnostic observation, not automatically a bug.",
            "Stored-versus-recomputed differences can reveal feature extraction errors.",
            "High feature correlation does not by itself prove data leakage.",
            "Image colour, entropy, and sharpness are exploratory quality descriptors, "
            "not validated dry-eye diagnostic biomarkers.",
            "Verify participant mapping and diagnostic label provenance before modelling.",
        ],
    }

    (OUT / "diagnostic_summary.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 72)
    print("Reports saved under:", OUT)
    print("Summary:", OUT / "diagnostic_summary.json")


if __name__ == "__main__":
    main()
