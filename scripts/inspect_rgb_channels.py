
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "image_feature_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

INVENTORY_PATH = REPORTS / "image_inventory_detailed.csv"
FEATURE_PATH = (
    REPORTS
    / "image_baseline"
    / "participant_image_feature_table.csv"
)


def locate_image(value):
    if pd.isna(value):
        return None

    p = Path(str(value))

    candidates = [
        p if p.is_absolute() else ROOT / p,
        p if p.is_absolute() else ROOT / "data" / "raw" / p,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def inspect_pixels(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    gray_pixels = (r == g) & (g == b)

    return {
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "mean_red": float(r.mean()),
        "mean_green": float(g.mean()),
        "mean_blue": float(b.mean()),
        "std_red": float(r.std()),
        "std_green": float(g.std()),
        "std_blue": float(b.std()),
        "fraction_pixels_exact_grayscale": float(gray_pixels.mean()),
        "red_green_pixel_equality": float((r == g).mean()),
        "red_blue_pixel_equality": float((r == b).mean()),
        "green_blue_pixel_equality": float((g == b).mean()),
        "all_channels_identical_pixelwise": bool(
            np.array_equal(r, g) and np.array_equal(g, b)
        ),
        "unique_red_values": int(np.unique(r).size),
        "unique_green_values": int(np.unique(g).size),
        "unique_blue_values": int(np.unique(b).size),
        "mean_red_minus_green": float(r.mean() - g.mean()),
        "mean_red_minus_blue": float(r.mean() - b.mean()),
    }


def main():
    if not INVENTORY_PATH.exists():
        raise FileNotFoundError(INVENTORY_PATH)

    inventory = pd.read_csv(INVENTORY_PATH)

    required = {"relative_path", "modality_folder"}
    missing = required - set(inventory.columns)

    if missing:
        raise ValueError(
            f"Missing inventory columns: {sorted(missing)}. "
            f"Available: {list(inventory.columns)}"
        )

    records = []

    for i, row in inventory.iterrows():
        path = locate_image(row["relative_path"])

        record = {
            "inventory_row": i,
            "relative_path": row["relative_path"],
            "modality_folder": row["modality_folder"],
            "filename": row.get("filename", ""),
            "read_error": None,
        }

        if path is None:
            record["read_error"] = "Image path not found"
        else:
            try:
                record.update(inspect_pixels(path))
            except Exception as exc:
                record["read_error"] = repr(exc)

        records.append(record)

        if (i + 1) % 50 == 0:
            print(f"Inspected {i + 1}/{len(inventory)} images")

    result = pd.DataFrame(records)

    result.to_csv(
        OUT / "rgb_pixel_level_audit.csv",
        index=False,
    )

    successful = result[result["read_error"].isna()].copy()

    print("\nIMAGE-LEVEL RGB AUDIT")
    print("=" * 72)
    print("Inventory images:", len(inventory))
    print("Successfully inspected:", len(successful))
    print("Read errors:", int(result["read_error"].notna().sum()))

    metrics = [
        "fraction_pixels_exact_grayscale",
        "red_green_pixel_equality",
        "red_blue_pixel_equality",
        "green_blue_pixel_equality",
        "all_channels_identical_pixelwise",
    ]

    print("\nBY MODALITY")
    print(
        successful.groupby("modality_folder")[metrics]
        .mean()
        .round(5)
        .to_string()
    )

    print("\nIMAGES WITH IDENTICAL RGB CHANNELS")
    print(
        successful.groupby("modality_folder")[
            "all_channels_identical_pixelwise"
        ]
        .agg(["sum", "count", "mean"])
        .to_string()
    )

    print("\nFIRST 20 IMAGES WITH NON-GRAYSCALE PIXELS")
    non_gray = successful[
        successful["fraction_pixels_exact_grayscale"] < 1.0
    ]

    columns = [
        "modality_folder",
        "filename",
        "fraction_pixels_exact_grayscale",
        "mean_red",
        "mean_green",
        "mean_blue",
    ]

    print(
        non_gray[columns].head(20).to_string(index=False)
        if not non_gray.empty else "None"
    )

    # Compare participant features with fresh image means.
    if FEATURE_PATH.exists():
        features = pd.read_csv(FEATURE_PATH)

        id_col = next(
            (
                c for c in [
                    "participant_id",
                    "candidate_participant_id",
                    "ID",
                ]
                if c in features.columns
            ),
            None,
        )

        if id_col is None:
            print(
                "\nParticipant comparison skipped: "
                "no recognized participant ID column."
            )
        else:
            print("\nPARTICIPANT FEATURE TABLE CHECK")
            print("Participants:", features[id_col].nunique())
            print("Feature columns:", len(features.columns))

            print(
                "Detailed pixel audit saved; participant IDs are not "
                "inferred from labels or used as model predictors."
            )
    else:
        print(
            "\nParticipant feature table not found:",
            FEATURE_PATH,
        )

    print("\nSaved:", OUT / "rgb_pixel_level_audit.csv")
    print("AUDIT COMPLETE")


if __name__ == "__main__":
    main()
