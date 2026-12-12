
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "clinical_deep_eda_plots"

TARGET = "DED"

FEATURES_OF_INTEREST = [
    "Blinking_Frequency",
    "Tear_Meniscus_Height_mm",
    "Redness_Bulbar_Temporal",
    "Redness_Bulbar_Nasal",
    "Redness_Limbal_Temporal",
    "Redness_Limbal_Nasal",
    "Tear_Osmolarity_Right",
    "Tear_Osmolarity_Left",
]


def load_data():
    candidates = [
        ROOT / "data" / "processed" / "eda_parsed_data.csv",
        ROOT / "data" / "raw" / "Results.tab",
    ]

    source = next((p for p in candidates if p.exists()), None)

    if source is None:
        raise FileNotFoundError(
            "Could not find data/processed/eda_parsed_data.csv "
            "or data/raw/Results.tab."
        )

    errors = []

    for sep in ([",", ";", "|"] if source.suffix.lower() == ".csv"
                else ["\t", ",", ";", "|"]):
        try:
            df = pd.read_csv(
                source,
                sep=sep,
                engine="python",
                on_bad_lines="error",
            )

            if df.shape[1] > 1:
                print("Loaded:", source)
                print("Detected delimiter:", repr(sep))
                return df

        except Exception as exc:
            errors.append(f"{sep!r}: {exc}")

    raise ValueError(
        f"Could not parse {source}.\n" + "\n".join(errors)
    )


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        PLOTS / filename,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def numeric_series(series):
    """Convert a column to numeric without treating invalid values as zero."""
    return pd.to_numeric(series, errors="coerce")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("\n" + "=" * 65)
    print("CLINICAL DEEP EDA")
    print("=" * 65)
    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))

    if TARGET not in df.columns:
        raise ValueError(
            f"Target {TARGET!r} was not found. "
            f"Available columns: {list(df.columns)}"
        )

    # -------------------------------------------------
    # 1. Schema and missingness
    # -------------------------------------------------

    schema = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percent": (
            df.isna().mean().values * 100
        ).round(2),
        "unique_values": [
            df[c].nunique(dropna=True) for c in df.columns
        ],
    })

    schema.to_csv(
        REPORTS / "clinical_deep_schema.csv",
        index=False,
    )

    missing = schema.sort_values(
        "missing_percent",
        ascending=False,
    )

    missing.to_csv(
        REPORTS / "clinical_deep_missingness.csv",
        index=False,
    )

    plt.figure(figsize=(12, 7))
    top_missing = missing.head(30).sort_values("missing_percent")

    plt.barh(
        top_missing["column"].astype(str),
        top_missing["missing_percent"],
    )

    plt.xlabel("Missing values (%)")
    plt.title("Clinical feature missingness")
    save_plot("missingness.png")

    # -------------------------------------------------
    # 2. Target distribution
    # FIXED: bar heights are numeric, not strings.
    # -------------------------------------------------

    target_counts = df[TARGET].value_counts(dropna=False)

    target_counts.rename_axis(TARGET).reset_index(
        name="count"
    ).to_csv(
        REPORTS / "clinical_target_distribution.csv",
        index=False,
    )

    print("\nTarget distribution:")
    print(target_counts.to_string())

    plt.figure(figsize=(7, 4))

    labels = [
        "MISSING" if pd.isna(value) else str(value)
        for value in target_counts.index
    ]

    bars = plt.bar(labels, target_counts.values)

    plt.title("Target distribution")
    plt.xlabel(TARGET)
    plt.ylabel("Number of records")

    for bar, count in zip(bars, target_counts.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(int(count)),
            ha="center",
            va="bottom",
        )

    save_plot("target_distribution.png")

    # -------------------------------------------------
    # 3. Select clinical features
    # -------------------------------------------------

    features = [
        c for c in FEATURES_OF_INTEREST if c in df.columns
    ]

    if not features:
        features = [
            c for c in df.select_dtypes(include="number").columns
            if c != TARGET
        ]

    if not features:
        raise ValueError("No numeric clinical features were found.")

    for col in features:
        df[col] = numeric_series(df[col])

    target_numeric = numeric_series(df[TARGET])

    print("\nFeatures selected for analysis:")
    for feature in features:
        print("-", feature)

    # -------------------------------------------------
    # 4. Univariate numerical statistics
    # -------------------------------------------------

    numeric = df[features]

    summary = numeric.describe().T
    summary["skewness"] = numeric.skew()
    summary["kurtosis"] = numeric.kurtosis()
    summary["iqr"] = summary["75%"] - summary["25%"]
    summary["missing_count"] = numeric.isna().sum()
    summary["missing_percent"] = numeric.isna().mean() * 100

    summary.to_csv(
        REPORTS / "clinical_deep_numeric_summary.csv"
    )

    outlier_rows = []

    for col in features:
        values = numeric[col].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_mask = (values < lower) | (values > upper)

        outlier_rows.append({
            "feature": col,
            "observations": len(values),
            "lower_iqr_fence": lower,
            "upper_iqr_fence": upper,
            "outlier_count": int(outlier_mask.sum()),
            "outlier_percent": float(outlier_mask.mean() * 100),
            "minimum": values.min(),
            "maximum": values.max(),
        })

        # Histogram.
        plt.figure(figsize=(7, 4))
        plt.hist(
            values,
            bins=min(20, max(5, int(np.sqrt(len(values))))),
            edgecolor="black",
        )
        plt.title(f"Distribution: {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        save_plot(f"hist_{col}.png")

        # Boxplot.
        plt.figure(figsize=(7, 3))
        plt.boxplot(values, vert=False)
        plt.title(f"Outlier screening: {col}")
        plt.xlabel(col)
        save_plot(f"box_{col}.png")

    pd.DataFrame(outlier_rows).to_csv(
        REPORTS / "clinical_deep_outlier_audit.csv",
        index=False,
    )

    # -------------------------------------------------
    # 5. Pearson and Spearman correlation matrices
    # -------------------------------------------------

    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")

    pearson.to_csv(
        REPORTS / "clinical_deep_pearson.csv"
    )

    spearman.to_csv(
        REPORTS / "clinical_deep_spearman.csv"
    )

    for method, matrix in [
        ("pearson", pearson),
        ("spearman", spearman),
    ]:
        fig, ax = plt.subplots(figsize=(10, 8))

        image = ax.imshow(
            matrix.to_numpy(dtype=float),
            vmin=-1,
            vmax=1,
            aspect="auto",
        )

        ax.set_xticks(range(len(matrix.columns)))
        ax.set_xticklabels(
            matrix.columns,
            rotation=90,
        )

        ax.set_yticks(range(len(matrix.index)))
        ax.set_yticklabels(matrix.index)

        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                value = matrix.iloc[i, j]

                if pd.notna(value):
                    ax.text(
                        j, i, f"{value:.2f}",
                        ha="center", va="center",
                        fontsize=8,
                    )

        ax.set_title(f"{method.title()} correlation matrix")
        fig.colorbar(image, ax=ax, label="Correlation")
        save_plot(f"{method}_correlation.png")

    # -------------------------------------------------
    # 6. Pairwise bivariate analysis
    # -------------------------------------------------

    pairwise_rows = []

    for i, feature_a in enumerate(features):
        for feature_b in features[i + 1:]:
            pair = df[[feature_a, feature_b]].dropna()

            if (
                len(pair) < 3
                or pair[feature_a].nunique() < 2
                or pair[feature_b].nunique() < 2
            ):
                continue

            pairwise_rows.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "n": len(pair),
                "pearson": pair[feature_a].corr(
                    pair[feature_b], method="pearson"
                ),
                "spearman": pair[feature_a].corr(
                    pair[feature_b], method="spearman"
                ),
            })

    pd.DataFrame(pairwise_rows).to_csv(
        REPORTS / "clinical_deep_pairwise_correlations.csv",
        index=False,
    )

    # Scatterplots for each pair of available features.
    for i, feature_a in enumerate(features):
        for feature_b in features[i + 1:]:
            pair = df[[feature_a, feature_b]].dropna()

            if len(pair) < 3:
                continue

            plt.figure(figsize=(6, 4))
            plt.scatter(
                pair[feature_a],
                pair[feature_b],
                alpha=0.75,
            )
            plt.xlabel(feature_a)
            plt.ylabel(feature_b)
            plt.title(f"{feature_a} vs {feature_b}")

            save_plot(
                f"scatter_{feature_a}_vs_{feature_b}.png"
            )

    # -------------------------------------------------
    # 7. Associations with DED target
    # -------------------------------------------------

    association_rows = []

    for col in features:
        pair = pd.DataFrame({
            "feature": df[col],
            "target": target_numeric,
        }).dropna()

        if (
            len(pair) < 3
            or pair["feature"].nunique() < 2
            or pair["target"].nunique() < 2
        ):
            continue

        group_0 = pair.loc[
            pair["target"] == 0, "feature"
        ]

        group_1 = pair.loc[
            pair["target"] == 1, "feature"
        ]

        association_rows.append({
            "feature": col,
            "n": len(pair),
            "pearson_with_target": pair["feature"].corr(
                pair["target"], method="pearson"
            ),
            "spearman_with_target": pair["feature"].corr(
                pair["target"], method="spearman"
            ),
            "mean_target_0": group_0.mean(),
            "mean_target_1": group_1.mean(),
            "median_target_0": group_0.median(),
            "median_target_1": group_1.median(),
            "std_target_0": group_0.std(),
            "std_target_1": group_1.std(),
        })

        plot_df = pd.DataFrame({
            "target": target_numeric,
            col: df[col],
        }).dropna()

        if plot_df["target"].nunique() >= 2:
            groups = [
                plot_df.loc[plot_df["target"] == value, col].values
                for value in sorted(plot_df["target"].unique())
            ]

            plt.figure(figsize=(7, 4))
            plt.boxplot(groups)

            plt.xticks(
                range(1, len(groups) + 1),
                [
                    str(value)
                    for value in sorted(plot_df["target"].unique())
                ],
            )

            plt.xlabel(TARGET)
            plt.ylabel(col)
            plt.title(f"{col} by {TARGET}")
            save_plot(f"{col}_by_target.png")

    associations = pd.DataFrame(association_rows)

    associations.to_csv(
        REPORTS / "clinical_deep_target_associations.csv",
        index=False,
    )

    # -------------------------------------------------
    # 8. Possible identifier and target leakage audit
    # -------------------------------------------------

    leakage_rows = []

    identifier_names = {
        "id",
        "participant_id",
        "subject_id",
        "patient_id",
        "record_id",
    }

    for col in df.columns:
        lower_name = str(col).lower()
        reasons = []

        if col == TARGET:
            reasons.append("TARGET_COLUMN_NOT_A_FEATURE")

        if lower_name in identifier_names:
            reasons.append("POTENTIAL_IDENTIFIER")

        if any(
            term in lower_name
            for term in ["diagnosis", "label", "outcome", "class"]
        ):
            reasons.append("MANUAL_LEAKAGE_REVIEW_REQUIRED")

        if reasons:
            leakage_rows.append({
                "column": col,
                "unique_values": df[col].nunique(dropna=True),
                "reasons": "; ".join(reasons),
            })

    pd.DataFrame(
        leakage_rows,
        columns=["column", "unique_values", "reasons"],
    ).to_csv(
        REPORTS / "clinical_deep_leakage_audit.csv",
        index=False,
    )

    # -------------------------------------------------
    # 9. Screen-time column search
    # -------------------------------------------------

    screen_keywords = [
        "screen",
        "computer",
        "mobile",
        "phone",
        "device",
        "digital",
        "hours_per_day",
    ]

    screen_columns = [
        col for col in df.columns
        if any(key in str(col).lower() for key in screen_keywords)
    ]

    # -------------------------------------------------
    # 10. Summary JSON
    # -------------------------------------------------

    report = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "target": TARGET,
        "target_counts": {
            str(key): int(value)
            for key, value in target_counts.items()
        },
        "selected_features": features,
        "screen_time_columns_found": screen_columns,
        "missing_values_total": int(df.isna().sum().sum()),
        "numeric_feature_count": int(len(features)),
        "warning": (
            "Correlations are exploratory associations, not causal "
            "evidence. Feature selection, imputation, and preprocessing "
            "must be fitted on training data only. Filename-derived "
            "group labels and participant IDs must not be model features."
        ),
    }

    (REPORTS / "clinical_deep_eda_summary.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    # -------------------------------------------------
    # 11. Print final results
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("CLINICAL DEEP EDA COMPLETED")
    print("=" * 65)

    print("\nTarget distribution:")
    print(target_counts.to_string())

    print("\nClinical feature summary:")
    print(summary.to_string())

    print("\nTarget associations:")
    if associations.empty:
        print("No valid associations could be calculated.")
    else:
        print(
            associations.sort_values(
                "spearman_with_target",
                key=lambda s: s.abs(),
                ascending=False,
            ).to_string(index=False)
        )

    print("\nScreen-time columns found:")
    print(screen_columns if screen_columns else "None found")

    print("\nReports saved under:", REPORTS)
    print("Plots saved under:", PLOTS)


if __name__ == "__main__":
    main()
