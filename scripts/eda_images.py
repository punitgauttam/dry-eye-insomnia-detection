
from pathlib import Path
from itertools import combinations
import hashlib
import json
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image, ImageFilter


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "image_eda_plots"

IMAGE_EXTENSIONS = {
    ".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"
}

# Average-hash distance threshold used to flag possible
# visually similar images. This is only a screening heuristic.
NEAR_DUPLICATE_THRESHOLD = 4


# ---------------------------------------------------------
# GENERAL UTILITIES
# ---------------------------------------------------------

def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:90]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        PLOTS / filename,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


def file_md5(path):
    digest = hashlib.md5()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def average_hash(image, size=8):
    """Generate a simple perceptual hash for similarity screening."""
    image = image.convert("L").resize(
        (size, size),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(image, dtype=np.float32)
    mean_value = pixels.mean()

    return "".join(
        "1" if value >= mean_value else "0"
        for value in pixels.ravel()
    )


def hamming_distance(hash_a, hash_b):
    return sum(a != b for a, b in zip(hash_a, hash_b))


# ---------------------------------------------------------
# FILENAME METADATA
# ---------------------------------------------------------

def parse_filename(path):
    """
    Extract candidate metadata from filenames.

    Examples:
        01_CNTRL_Upper.BMP
        72_CNTRL_Upper2.BMP
        02_DED_Lower.BMP
        01_CNTRL_Ocular_Redness.PNG
        01_CNTRL_TMH.PNG

    IDs and labels extracted from filenames must be verified
    against the dataset documentation before modelling.
    """

    stem = path.stem
    upper = stem.upper()

    group = None

    if re.search(r"(^|[_\-\s])CNTRL([_\-\s]|$)", upper):
        group = "CONTROL"
    elif re.search(r"(^|[_\-\s])DED([_\-\s]|$)", upper):
        group = "DED"

    eyelid = None

    # FIX: accepts UPPER, UPPER2, UPPER3, etc.
    # Also accepts LOWER, LOWER2, LOWER3, etc.
    if re.search(r"(^|[_\-\s])LOWER\d*(?=$|[_\-\s])", upper):
        eyelid = "LOWER"
    elif re.search(r"(^|[_\-\s])UPPER\d*(?=$|[_\-\s])", upper):
        eyelid = "UPPER"

    # Candidate ID: leading digits before the first separator.
    match = re.match(r"^(\d+)(?:[_\-\s]|$)", stem)

    participant_candidate = (
        int(match.group(1))
        if match
        else None
    )

    return {
        "modality_folder": path.parent.name,
        "filename": path.name,
        "filename_stem": stem,
        "candidate_participant_id": participant_candidate,
        "filename_group": group,
        "eyelid": eyelid,
    }


# ---------------------------------------------------------
# IMAGE FEATURES AND INTEGRITY
# ---------------------------------------------------------

def image_metrics(path):
    """
    Calculate exploratory image statistics.

    These features describe images and their technical quality.
    They are not, by themselves, validated clinical biomarkers.
    """

    result = {
        "width": None,
        "height": None,
        "mode": None,
        "format": None,
        "aspect_ratio": None,
        "mean_red": None,
        "mean_green": None,
        "mean_blue": None,
        "std_intensity": None,
        "gray_entropy_bits": None,
        "edge_variance": None,
        "average_hash": None,
        "exact_md5": None,
        "read_error": None,
    }

    try:
        # Verify image integrity.
        with Image.open(path) as original:
            original.verify()

        # Reopen after verify() before calculating features.
        with Image.open(path) as original:
            result["width"], result["height"] = original.size
            result["mode"] = original.mode
            result["format"] = original.format

            if result["height"]:
                result["aspect_ratio"] = (
                    result["width"] / result["height"]
                )

            image = original.convert("RGB")
            arr = np.asarray(image, dtype=np.uint8)

            result["mean_red"] = float(arr[:, :, 0].mean())
            result["mean_green"] = float(arr[:, :, 1].mean())
            result["mean_blue"] = float(arr[:, :, 2].mean())

            gray = np.asarray(
                image.convert("L"),
                dtype=np.uint8
            )

            result["std_intensity"] = float(gray.std())

            histogram = np.bincount(
                gray.ravel(),
                minlength=256
            )

            probabilities = histogram / histogram.sum()
            probabilities = probabilities[probabilities > 0]

            result["gray_entropy_bits"] = float(
                -(probabilities * np.log2(probabilities)).sum()
            )

            edges = np.asarray(
                image.convert("L").filter(ImageFilter.FIND_EDGES),
                dtype=np.float32
            )

            result["edge_variance"] = float(edges.var())
            result["average_hash"] = average_hash(image)
            result["exact_md5"] = file_md5(path)

    except Exception as exc:
        result["read_error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return result


# ---------------------------------------------------------
# MAIN IMAGE EDA
# ---------------------------------------------------------

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        path
        for path in RAW.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )

    if not paths:
        raise SystemExit(
            f"No image files found under {RAW}. "
            "Extract the image archives first."
        )

    print("=" * 65)
    print("DRY EYE DATASET: IMAGE EDA")
    print("=" * 65)
    print(f"Image files discovered: {len(paths)}")

    records = []

    for index, path in enumerate(paths, start=1):
        record = parse_filename(path)

        record["relative_path"] = str(
            path.relative_to(ROOT)
        )

        record["size_bytes"] = path.stat().st_size

        record.update(image_metrics(path))
        records.append(record)

        if index % 25 == 0 or index == len(paths):
            print(f"Processed {index}/{len(paths)} images")

    df = pd.DataFrame(records)

    # -----------------------------------------------------
    # 1. DETAILED INVENTORY
    # -----------------------------------------------------

    inventory_path = REPORTS / "image_inventory_detailed.csv"
    df.to_csv(inventory_path, index=False)

    # -----------------------------------------------------
    # 2. SUMMARY BY MODALITY, FORMAT AND IMAGE MODE
    # -----------------------------------------------------

    summary = (
        df.groupby(
            ["modality_folder", "format", "mode"],
            dropna=False
        )
        .agg(
            image_count=("filename", "size"),
            total_size_bytes=("size_bytes", "sum"),
            median_width=("width", "median"),
            median_height=("height", "median"),
            median_aspect_ratio=("aspect_ratio", "median"),
            unreadable_count=(
                "read_error",
                lambda s: int(s.notna().sum())
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        REPORTS / "image_modality_summary.csv",
        index=False
    )

    # -----------------------------------------------------
    # 3. EXACT DUPLICATES
    # -----------------------------------------------------

    valid = df[df["exact_md5"].notna()]

    exact_duplicate_rows = []

    for digest, group in valid.groupby("exact_md5"):
        if len(group) > 1:
            exact_duplicate_rows.append({
                "md5": digest,
                "count": len(group),
                "files": " | ".join(
                    group["relative_path"].astype(str)
                ),
            })

    pd.DataFrame(
        exact_duplicate_rows,
        columns=["md5", "count", "files"]
    ).to_csv(
        REPORTS / "image_exact_duplicates.csv",
        index=False
    )

    # -----------------------------------------------------
    # 4. PERCEPTUAL DUPLICATE CANDIDATES
    # -----------------------------------------------------

    hash_rows = df[
        df["average_hash"].notna()
    ].to_dict("records")

    near_duplicate_rows = []

    for a, b in combinations(hash_rows, 2):
        # Require identical dimensions for this screening pass.
        if (
            a["width"] != b["width"]
            or a["height"] != b["height"]
        ):
            continue

        if a["exact_md5"] == b["exact_md5"]:
            continue

        distance = hamming_distance(
            a["average_hash"],
            b["average_hash"]
        )

        if distance <= NEAR_DUPLICATE_THRESHOLD:
            near_duplicate_rows.append({
                "file_a": a["relative_path"],
                "file_b": b["relative_path"],
                "hamming_distance": distance,
                "modality_a": a["modality_folder"],
                "modality_b": b["modality_folder"],
                "warning": (
                    "Similarity candidate only; inspect manually."
                ),
            })

    pd.DataFrame(
        near_duplicate_rows,
        columns=[
            "file_a",
            "file_b",
            "hamming_distance",
            "modality_a",
            "modality_b",
            "warning",
        ],
    ).to_csv(
        REPORTS / "image_near_duplicate_candidates.csv",
        index=False
    )

    # -----------------------------------------------------
    # 5. FILENAME LABEL AUDIT
    # -----------------------------------------------------

    label_audit = (
        df.groupby(
            [
                "modality_folder",
                "filename_group",
                "eyelid",
            ],
            dropna=False
        )
        .size()
        .rename("count")
        .reset_index()
    )

    label_audit.to_csv(
        REPORTS / "image_filename_label_audit.csv",
        index=False
    )

    id_audit = (
        df.groupby(
            [
                "modality_folder",
                "candidate_participant_id",
            ],
            dropna=False
        )
        .size()
        .rename("file_count")
        .reset_index()
    )

    id_audit.to_csv(
        REPORTS / "image_candidate_id_audit.csv",
        index=False
    )

    # -----------------------------------------------------
    # 6. PARTICIPANT AND EYELID COVERAGE
    # -----------------------------------------------------

    meibography = df[
        df["modality_folder"].astype(str).str.contains(
            "meibography",
            case=False,
            na=False
        )
    ].copy()

    if not meibography.empty:
        eyelid_coverage = (
            meibography.groupby(
                [
                    "candidate_participant_id",
                    "eyelid",
                ],
                dropna=False
            )
            .size()
            .unstack(fill_value=0)
        )

        for side in ("UPPER", "LOWER"):
            if side not in eyelid_coverage.columns:
                eyelid_coverage[side] = 0

        eyelid_coverage["has_one_upper"] = (
            eyelid_coverage["UPPER"] == 1
        )

        eyelid_coverage["has_one_lower"] = (
            eyelid_coverage["LOWER"] == 1
        )

        eyelid_coverage["complete_pair"] = (
            eyelid_coverage["has_one_upper"]
            & eyelid_coverage["has_one_lower"]
        )

        eyelid_coverage.to_csv(
            REPORTS / "meibography_eyelid_coverage.csv"
        )

        print("\nMeibography eyelid coverage:")
        print(
            eyelid_coverage[
                ["UPPER", "LOWER", "complete_pair"]
            ]
            .value_counts(dropna=False)
            .to_string()
        )

        print(
            "\nComplete upper/lower pairs:",
            int(eyelid_coverage["complete_pair"].sum()),
            "of",
            len(eyelid_coverage),
        )

    # -----------------------------------------------------
    # 7. IMAGE DISTRIBUTIONS
    # -----------------------------------------------------

    numeric_features = [
        "width",
        "height",
        "aspect_ratio",
        "size_bytes",
        "mean_red",
        "mean_green",
        "mean_blue",
        "std_intensity",
        "gray_entropy_bits",
        "edge_variance",
    ]

    numeric_df = df[numeric_features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric_summary = numeric_df.describe().T
    numeric_summary["skewness"] = numeric_df.skew()
    numeric_summary["kurtosis"] = numeric_df.kurtosis()

    numeric_summary.to_csv(
        REPORTS / "image_numeric_summary.csv"
    )

    # Histograms for image-level numeric features.
    for column in numeric_features:
        values = numeric_df[column].dropna()

        if values.empty:
            continue

        plt.figure(figsize=(7, 4))

        plt.hist(
            values,
            bins=min(
                30,
                max(5, int(np.sqrt(len(values))))
            ),
            edgecolor="black",
        )

        plt.title(f"Image distribution: {column}")
        plt.xlabel(column)
        plt.ylabel("Image count")

        save_plot(f"hist_{safe_name(column)}.png")

    # -----------------------------------------------------
    # 8. RGB FEATURE DISTRIBUTIONS BY MODALITY
    # -----------------------------------------------------

    for column in [
        "mean_red",
        "mean_green",
        "mean_blue",
    ]:
        plt.figure(figsize=(9, 4))
        plotted = False

        for modality, group in df.groupby("modality_folder"):
            values = pd.to_numeric(
                group[column],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            plt.hist(
                values,
                bins=20,
                alpha=0.45,
                label=modality,
            )

            plotted = True

        if plotted:
            plt.title(f"{column} by modality")
            plt.xlabel(column)
            plt.ylabel("Image count")
            plt.legend()
            save_plot(f"{column}_by_modality.png")
        else:
            plt.close()

    # -----------------------------------------------------
    # 9. GROUP SUMMARY OF IMAGE FEATURES
    # -----------------------------------------------------

    feature_columns = [
        "mean_red",
        "mean_green",
        "mean_blue",
        "std_intensity",
        "gray_entropy_bits",
        "edge_variance",
        "width",
        "height",
        "size_bytes",
    ]

    group_summary = (
        df.groupby(
            ["modality_folder", "filename_group"],
            dropna=False
        )[feature_columns]
        .agg(["count", "mean", "std", "median"])
    )

    group_summary.to_csv(
        REPORTS / "image_features_by_group.csv"
    )

    # -----------------------------------------------------
    # 10. SUMMARY JSON
    # -----------------------------------------------------

    report = {
        "image_files_found": int(len(df)),
        "readable_images": int(
            df["read_error"].isna().sum()
        ),
        "unreadable_images": int(
            df["read_error"].notna().sum()
        ),
        "modalities": {
            str(key): int(value)
            for key, value in
            df["modality_folder"].value_counts().items()
        },
        "formats": {
            str(key): int(value)
            for key, value in
            df["format"].fillna("UNKNOWN").value_counts().items()
        },
        "exact_duplicate_groups": int(
            len(exact_duplicate_rows)
        ),
        "near_duplicate_candidate_pairs": int(
            len(near_duplicate_rows)
        ),
        "filename_group_counts": {
            str(key): int(value)
            for key, value in
            df["filename_group"].fillna("UNKNOWN").value_counts().items()
        },
        "candidate_participant_ids_detected": int(
            df["candidate_participant_id"].nunique(
                dropna=True
            )
        ),
        "note": (
            "Filename-derived IDs and labels are candidate metadata. "
            "Validate them against the dataset documentation and clinical "
            "records before joining or training. Image colour, entropy, "
            "and edge statistics are exploratory descriptors, not "
            "validated diagnostic biomarkers."
        ),
    }

    (REPORTS / "image_eda_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # 11. HTML REPORT
    # -----------------------------------------------------

    def html_table(frame):
        if frame is None or frame.empty:
            return "<p>No results available.</p>"

        return frame.to_html(
            index=False,
            border=0
        )

    plot_html = "".join(
        (
            f'<figure><img src="image_eda_plots/{plot.name}" '
            f'style="max-width:100%">'
            f'<figcaption>{plot.name}</figcaption></figure>'
        )
        for plot in sorted(PLOTS.glob("*.png"))
    )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Dry Eye Image EDA</title>
<style>
body {{
    font-family: Arial, sans-serif;
    max-width: 1250px;
    margin: 25px auto;
    padding: 0 20px;
    line-height: 1.5;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
    margin: 12px 0;
}}
td, th {{
    border: 1px solid #ddd;
    padding: 5px;
    text-align: left;
}}
th {{ background: #edf2f7; }}
.gallery {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 14px;
}}
figure {{
    border: 1px solid #ddd;
    padding: 10px;
    margin: 0;
}}
.warning {{
    background: #fff4d6;
    padding: 12px;
}}
</style>
</head>
<body>

<h1>Dry Eye Dataset: Image EDA</h1>

<div class="warning">
<b>Research caution:</b> These analyses describe image properties.
They do not establish clinical diagnoses or causation.
Filename labels and IDs must be verified before modelling.
</div>

<h2>Summary</h2>
<pre>{json.dumps(report, indent=2)}</pre>

<h2>Modality Summary</h2>
{html_table(summary)}

<h2>Image Numeric Summary</h2>
{html_table(numeric_summary.reset_index(names="feature"))}

<h2>Filename Label Audit</h2>
{html_table(label_audit)}

<h2>Image Features by Group</h2>
{html_table(group_summary.reset_index())}

<h2>Plots</h2>
<div class="gallery">
{plot_html}
</div>

<h2>Interpretation Checklist</h2>
<ul>
<li>Verify participant IDs and group labels against the README.</li>
<li>Do not use participant IDs or filename-derived group labels as predictors.</li>
<li>Review potential duplicate images before deciding whether they are genuine duplicates.</li>
<li>Do not automatically remove unusual images or outliers.</li>
<li>Split train/test data by participant, not by image.</li>
<li>Colour and sharpness metrics are not validated diagnostic biomarkers.</li>
</ul>

</body>
</html>
"""

    (REPORTS / "image_eda_report.html").write_text(
        html,
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # 12. FINAL OUTPUT
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("IMAGE EDA COMPLETED")
    print("=" * 65)

    print(f"Images discovered: {len(df)}")
    print(
        "Readable images:",
        int(df["read_error"].isna().sum())
    )
    print(
        "Unreadable images:",
        int(df["read_error"].notna().sum())
    )

    print("\nImages by modality:")
    print(df["modality_folder"].value_counts().to_string())

    print("\nFilename group counts:")
    print(
        df["filename_group"]
        .fillna("UNKNOWN")
        .value_counts()
        .to_string()
    )

    print("\nDetailed inventory:", inventory_path)
    print("HTML report:", REPORTS / "image_eda_report.html")
    print("Numeric summary:", REPORTS / "image_numeric_summary.csv")
    print("Plots:", PLOTS)

    print(
        "\nIMPORTANT: Verify image-to-clinical linkage before "
        "building a predictive model."
    )


if __name__ == "__main__":
    main()
