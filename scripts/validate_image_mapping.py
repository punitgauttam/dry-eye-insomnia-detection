
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

IMAGE_CSV = REPORTS / "image_inventory_detailed.csv"
CLINICAL_CSV = ROOT / "data" / "processed" / "eda_parsed_data.csv"


def main():
    for path in (IMAGE_CSV, CLINICAL_CSV):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    images = pd.read_csv(IMAGE_CSV)
    clinical = pd.read_csv(CLINICAL_CSV)

    required_image_columns = {
        "modality_folder",
        "filename",
        "candidate_participant_id",
        "filename_group",
        "eyelid",
        "read_error",
    }
    required_clinical_columns = {"ID", "DED"}

    if not required_image_columns.issubset(images.columns):
        raise ValueError(
            f"Image inventory missing columns: "
            f"{required_image_columns - set(images.columns)}"
        )

    if not required_clinical_columns.issubset(clinical.columns):
        raise ValueError(
            f"Clinical table missing columns: "
            f"{required_clinical_columns - set(clinical.columns)}"
        )

    # Normalize IDs before comparison.
    clinical["ID"] = pd.to_numeric(clinical["ID"], errors="coerce")
    clinical["DED"] = pd.to_numeric(clinical["DED"], errors="coerce")
    images["candidate_participant_id"] = pd.to_numeric(
        images["candidate_participant_id"], errors="coerce"
    )

    if clinical["ID"].isna().any():
        raise ValueError("Clinical table contains invalid participant IDs.")

    if clinical["ID"].duplicated().any():
        duplicates = clinical.loc[
            clinical["ID"].duplicated(keep=False), "ID"
        ].tolist()
        raise ValueError(f"Clinical IDs are not unique: {duplicates}")

    if clinical["DED"].isna().any():
        raise ValueError("Clinical DED labels contain missing values.")

    if not set(clinical["DED"].unique()).issubset({0, 1}):
        raise ValueError("Clinical DED labels must be encoded as 0 or 1.")

    clinical["expected_group"] = clinical["DED"].map(
        {0: "CONTROL", 1: "DED"}
    )

    # Participant-level coverage for each modality.
    clinical_ids = set(clinical["ID"].astype(int))
    modality_rows = []
    mapping_rows = []

    for modality, subset in images.groupby("modality_folder"):
        ids = set(
            subset["candidate_participant_id"].dropna().astype(int)
        )

        missing = sorted(clinical_ids - ids)
        unknown = sorted(ids - clinical_ids)

        modality_rows.append({
            "modality": modality,
            "image_count": len(subset),
            "unique_candidate_ids": len(ids),
            "missing_clinical_ids": len(missing),
            "unknown_image_ids": len(unknown),
            "unreadable_images": int(subset["read_error"].notna().sum()),
            "missing_ids": ", ".join(map(str, missing)),
            "unknown_ids": ", ".join(map(str, unknown)),
        })

        for _, row in subset.iterrows():
            pid = row["candidate_participant_id"]

            if pd.isna(pid):
                mapping_rows.append({
                    "modality": modality,
                    "filename": row["filename"],
                    "candidate_id": None,
                    "clinical_group": None,
                    "filename_group": row["filename_group"],
                    "mapping_status": "NO_CANDIDATE_ID",
                })
                continue

            pid = int(pid)
            match = clinical.loc[clinical["ID"] == pid]

            if match.empty:
                mapping_rows.append({
                    "modality": modality,
                    "filename": row["filename"],
                    "candidate_id": pid,
                    "clinical_group": None,
                    "filename_group": row["filename_group"],
                    "mapping_status": "ID_NOT_IN_CLINICAL_TABLE",
                })
                continue

            clinical_group = match.iloc[0]["expected_group"]
            filename_group = row["filename_group"]

            if pd.isna(filename_group):
                status = "NO_FILENAME_GROUP"
            elif filename_group != clinical_group:
                status = "GROUP_MISMATCH"
            else:
                status = "MATCH"

            mapping_rows.append({
                "modality": modality,
                "filename": row["filename"],
                "candidate_id": pid,
                "clinical_group": clinical_group,
                "filename_group": filename_group,
                "mapping_status": status,
            })

    modality_df = pd.DataFrame(modality_rows)
    mapping_df = pd.DataFrame(mapping_rows)

    modality_df.to_csv(
        REPORTS / "participant_modality_coverage.csv", index=False
    )
    mapping_df.to_csv(
        REPORTS / "image_clinical_mapping_audit.csv", index=False
    )

    # Check whether each participant has exactly one image in the
    # single-image modalities and one upper plus one lower image
    # in the meibography modality.
    coverage_rows = []

    for modality, subset in images.groupby("modality_folder"):
        counts = subset.groupby("candidate_participant_id").size()

        for pid in sorted(clinical_ids):
            count = int(counts.get(pid, 0))
            coverage_rows.append({
                "modality": modality,
                "participant_id": pid,
                "image_count": count,
            })

    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(
        REPORTS / "participant_image_counts.csv", index=False
    )

    meibo = images[
        images["modality_folder"].astype(str).str.contains(
            "meibography", case=False, na=False
        )
    ]

    eyelid_df = (
        meibo.groupby(
            ["candidate_participant_id", "eyelid"],
            dropna=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    for side in ("UPPER", "LOWER"):
        if side not in eyelid_df.columns:
            eyelid_df[side] = 0

    eyelid_df["has_one_upper"] = eyelid_df["UPPER"] == 1
    eyelid_df["has_one_lower"] = eyelid_df["LOWER"] == 1
    eyelid_df["complete_pair"] = (
        eyelid_df["has_one_upper"] & eyelid_df["has_one_lower"]
    )
    eyelid_df.to_csv(REPORTS / "meibography_eyelid_coverage.csv")

    status_counts = mapping_df["mapping_status"].value_counts().to_dict()

    summary = {
        "clinical_participants": len(clinical),
        "image_files": len(images),
        "readable_images": int(images["read_error"].isna().sum()),
        "mapping_status_counts": {
            str(k): int(v) for k, v in status_counts.items()
        },
        "all_images_match_clinical_group": bool(
            len(mapping_df) > 0
            and (mapping_df["mapping_status"] == "MATCH").all()
        ),
        "all_modalities_cover_all_participants": bool(
            len(modality_df) > 0
            and (
                (modality_df["missing_clinical_ids"] == 0)
                & (modality_df["unknown_image_ids"] == 0)
            ).all()
        ),
        "meibography_complete_pairs": int(
            eyelid_df["complete_pair"].sum()
        ),
        "meibography_participants_with_images": int(len(eyelid_df)),
        "note": (
            "Filename-derived IDs and groups are candidate mappings. "
            "Even if all checks pass, verify the repository documentation. "
            "Never use filename_group or participant ID as model input features."
        ),
    }

    (REPORTS / "image_mapping_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== IMAGE-TO-CLINICAL MAPPING AUDIT ===")
    print(json.dumps(summary, indent=2))

    print("\n=== MODALITY COVERAGE ===")
    print(modality_df.to_string(index=False))

    print("\n=== MAPPING STATUS ===")
    print(mapping_df["mapping_status"].value_counts().to_string())

    print("\n=== MEIBOGRAPHY EYELID COVERAGE ===")
    print(eyelid_df[
        ["UPPER", "LOWER", "complete_pair"]
    ].describe(include="all").to_string())

    print("\nReports saved under:", REPORTS)


if __name__ == "__main__":
    main()
