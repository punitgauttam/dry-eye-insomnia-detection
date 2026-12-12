
from pathlib import Path
import csv
import sys
import json
import re
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2_contingency

# The raw file contains a non-UTF-8 degree sign; keep console output safe on
# Windows code pages (cp1252) instead of crashing on print().
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "eda_plots"
ALPHA = 0.05

# Names taken from the accompanying dataset README.
EXPECTED_COLUMNS = [
    "ID",
    "DED",
    "Gender",
    "Age",
    "Lab_Temperature_C",
    "Relative_Humidity",
    "Blinking_Frequency",
    "OSDI_Score",
    "DEQ5_Score",
    "Tear_Meniscus_Height_mm",
    "Redness_Bulbar_Temporal",
    "Redness_Bulbar_Nasal",
    "Redness_Limbal_Temporal",
    "Redness_Limbal_Nasal",
    "Tear_Osmolarity_Right",
    "Tear_Osmolarity_Left",
    "First_NIKBUT",
    "Mean_NIKBUT",
    "Corneal_Staining",
    "Conjunctival_Staining",
    "Meiboscale_Lower",
    "Meiboscale_Upper",
    "Lipid_Layer_Thickness",
]


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:90]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=140, bbox_inches="tight")
    plt.close()


def read_raw_rows(path):
    """Inspect physical lines and preserve all non-empty records."""
    rows = []
    widths = []

    with path.open(
        "r", encoding="utf-8-sig", errors="replace", newline=""
    ) as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            fields = line.rstrip("\r\n").split("\t")
            rows.append((line_number, fields))
            widths.append(len(fields))

    if not rows:
        raise ValueError("The input file is empty.")

    print("\nRaw file diagnostics")
    print("-" * 60)
    print(f"Non-empty physical lines: {len(rows)}")
    print("Field counts in first 12 lines:")
    for line_number, fields in rows[:12]:
        print(
            f"Line {line_number}: {len(fields)} fields | "
            f"{fields[:4]}"
        )

    return rows, widths


def load_dataset(path):
    rows, widths = read_raw_rows(path)

    # The supplied file's header spans physical lines 2 and 3.
    # Detect the data records from their numeric ID and DED fields.
    data_rows = []

    for line_number, fields in rows:
        if len(fields) < 2:
            continue

        try:
            record_id = int(fields[0].strip())
            ded = int(fields[1].strip())
        except (ValueError, TypeError):
            continue

        if ded not in (0, 1):
            continue

        data_rows.append((line_number, fields))

    if not data_rows:
        raise ValueError(
            "Could not identify data rows. Inspect the raw-file diagnostics "
            "above; the delimiter or file format may be different."
        )

    observed_widths = pd.Series(
        [len(fields) for _, fields in data_rows]
    ).value_counts()

    print("\nData-row field counts:")
    print(observed_widths.to_string())

    # Never silently discard or truncate malformed rows.
    malformed = [
        (line_number, len(fields))
        for line_number, fields in data_rows
        if len(fields) != len(EXPECTED_COLUMNS)
    ]

    if malformed:
        examples = malformed[:15]
        raise ValueError(
            f"\nExpected {len(EXPECTED_COLUMNS)} fields per data row, "
            f"but found {len(malformed)} malformed rows.\n"
            f"Examples (line number, field count): {examples}\n"
            "No rows were dropped. The data file must be inspected before "
            "analysis can continue."
        )

    df = pd.DataFrame(
        [fields for _, fields in data_rows],
        columns=EXPECTED_COLUMNS,
    )
    df.insert(
        0, "Source_Line",
        [line_number for line_number, _ in data_rows],
    )

    for column in EXPECTED_COLUMNS:
        df[column] = df[column].astype("string").str.strip()

    # Convert declared numeric fields, retaining invalid-value counts.
    numeric_columns = EXPECTED_COLUMNS.copy()
    numeric_columns.remove("Gender")

    conversion_issues = []

    for column in numeric_columns:
        original = df[column].copy()
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()

        if invalid.any():
            conversion_issues.append({
                "column": column,
                "invalid_count": int(invalid.sum()),
                "examples": " | ".join(
                    original[invalid].head(10).astype(str)
                ),
            })

        df[column] = converted

    df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")

    # Validate the binary target.
    if not set(df["DED"].dropna().unique()).issubset({0, 1}):
        raise ValueError("DED contains values outside the expected 0/1 labels.")

    return df, conversion_issues


def missingness_analysis(df):
    result = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percent": df.isna().mean() * 100,
        "unique_non_missing": df.nunique(dropna=True),
    })
    result.index.name = "column"
    result.sort_values("missing_percent", ascending=False).to_csv(
        REPORTS / "missingness.csv"
    )

    # Missingness pattern frequencies.
    pattern = df.isna().astype(int).astype(str).agg("".join, axis=1)
    pattern.value_counts().rename_axis(
        "missingness_pattern"
    ).to_csv(REPORTS / "missingness_patterns.csv", header=["count"])

    plt.figure(figsize=(12, 5))
    result["missing_percent"].sort_values().plot(kind="barh")
    plt.xlabel("Missing values (%)")
    plt.title("Missingness by variable")
    save_plot("missingness.png")

    return result


def univariate_analysis(df):
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [
        c for c in df.columns
        if c not in numeric and c != "Source_Line"
    ]

    summary = df[numeric].describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T

    summary["variance"] = df[numeric].var()
    summary["skewness"] = df[numeric].skew()
    summary["kurtosis"] = df[numeric].kurtosis()
    summary["iqr"] = (
        df[numeric].quantile(0.75) - df[numeric].quantile(0.25)
    )
    summary.to_csv(REPORTS / "numeric_summary.csv")

    category_rows = []

    for column in categorical:
        counts = df[column].fillna("<MISSING>").value_counts(dropna=False)

        for value, count in counts.items():
            category_rows.append({
                "column": column,
                "category": str(value),
                "count": int(count),
                "percent": float(count / len(df) * 100),
            })

    pd.DataFrame(category_rows).to_csv(
        REPORTS / "categorical_value_counts.csv", index=False
    )

    for column in numeric:
        values = df[column].dropna()

        if values.empty:
            continue

        plt.figure(figsize=(7, 4))
        plt.hist(
            values,
            bins=min(20, max(5, int(np.sqrt(len(values))))),
            edgecolor="black",
        )
        plt.title(f"Distribution: {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        save_plot(f"hist_{safe_name(column)}.png")

        plt.figure(figsize=(7, 3))
        plt.boxplot(values, vert=False)
        plt.title(f"Boxplot: {column}")
        save_plot(f"box_{safe_name(column)}.png")

    for column in categorical:
        counts = (
            df[column].fillna("<MISSING>")
            .value_counts(dropna=False).head(30)
        )

        if counts.empty:
            continue

        plt.figure(figsize=(8, 4))
        counts.sort_values().plot(kind="barh")
        plt.title(f"Category counts: {column}")
        save_plot(f"category_{safe_name(column)}.png")

    return numeric, categorical, summary


def outlier_analysis(df, numeric):
    records = []

    for column in numeric:
        x = df[column].dropna()

        if len(x) < 4:
            continue

        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = x[(x < lower) | (x > upper)]

        median = x.median()
        mad = np.median(np.abs(x - median))

        robust_z = (
            0.6745 * (x - median) / mad
            if mad > 0 else pd.Series(np.nan, index=x.index)
        )

        records.append({
            "column": column,
            "q1": q1,
            "median": median,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "iqr_outlier_count": len(outliers),
            "iqr_outlier_percent": len(outliers) / len(x) * 100,
            "robust_z_abs_gt_3_5_count": int((robust_z.abs() > 3.5).sum()),
            "outlier_examples": " | ".join(
                outliers.head(10).astype(str)
            ),
        })

    result = pd.DataFrame(records)
    result.to_csv(REPORTS / "outlier_audit.csv", index=False)
    return result


def correlation_analysis(df, numeric):
    if len(numeric) < 2:
        return pd.DataFrame()

    pearson = df[numeric].corr(method="pearson")
    spearman = df[numeric].corr(method="spearman")

    pearson.to_csv(REPORTS / "pearson_correlation.csv")
    spearman.to_csv(REPORTS / "spearman_correlation.csv")

    for name, corr in [("pearson", pearson), ("spearman", spearman)]:
        plt.figure(figsize=(max(9, len(numeric) * 0.55), 8))
        plt.imshow(corr, vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(label="Correlation")
        plt.xticks(
            range(len(numeric)), numeric,
            rotation=90, fontsize=7,
        )
        plt.yticks(range(len(numeric)), numeric, fontsize=7)
        plt.title(f"{name.title()} correlation matrix")
        save_plot(f"{name}_correlation_heatmap.png")

    pairs = []

    for a, b in combinations(numeric, 2):
        pair = df[[a, b]].dropna()

        if len(pair) < 3:
            continue

        if pair[a].nunique() < 2 or pair[b].nunique() < 2:
            continue

        r, p = stats.pearsonr(pair[a], pair[b])
        rho, p_s = stats.spearmanr(pair[a], pair[b])

        pairs.append({
            "feature_1": a,
            "feature_2": b,
            "n": len(pair),
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": p_s,
        })

    pairs_df = pd.DataFrame(pairs)

    if not pairs_df.empty:
        pairs_df["pearson_p_bh"] = benjamini_hochberg(
            pairs_df["pearson_p"]
        )
        pairs_df["spearman_p_bh"] = benjamini_hochberg(
            pairs_df["spearman_p"]
        )
        pairs_df["abs_spearman_rho"] = pairs_df["spearman_rho"].abs()
        pairs_df.sort_values(
            "abs_spearman_rho", ascending=False
        ).to_csv(REPORTS / "correlation_pairs.csv", index=False)

    return pairs_df


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    output = np.full(len(p), np.nan)
    valid = np.isfinite(p)

    if not valid.any():
        return output

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    restored = np.empty(m)
    restored[order] = adjusted
    output[valid] = restored
    return output


def bivariate_analysis(df, numeric, categorical):
    # Numeric feature vs binary DED target.
    group_rows = []

    if "DED" in df.columns:
        for column in numeric:
            if column in {"DED", "ID", "Source_Line"}:
                continue

            a = df.loc[df["DED"] == 0, column].dropna()
            b = df.loc[df["DED"] == 1, column].dropna()

            if len(a) < 2 or len(b) < 2:
                continue

            try:
                test = stats.mannwhitneyu(
                    a, b, alternative="two-sided"
                )
                p_value = float(test.pvalue)
            except ValueError:
                p_value = np.nan

            pooled = np.sqrt(
                ((len(a) - 1) * a.var() + (len(b) - 1) * b.var())
                / max(len(a) + len(b) - 2, 1)
            )

            effect = (
                float((b.mean() - a.mean()) / pooled)
                if pooled > 0 else np.nan
            )

            group_rows.append({
                "feature": column,
                "control_n": len(a),
                "ded_n": len(b),
                "control_mean": a.mean(),
                "ded_mean": b.mean(),
                "control_median": a.median(),
                "ded_median": b.median(),
                "control_std": a.std(),
                "ded_std": b.std(),
                "mean_difference_ded_minus_control": b.mean() - a.mean(),
                "standardized_mean_difference": effect,
                "mann_whitney_p": p_value,
            })

            plt.figure(figsize=(6, 4))
            plt.boxplot(
                [a, b],
                tick_labels=["Control", "DED"],
            )
            plt.title(f"{column} by DED group")
            plt.ylabel(column)
            save_plot(f"target_box_{safe_name(column)}.png")

    group_df = pd.DataFrame(group_rows)

    if not group_df.empty:
        group_df["mann_whitney_p_bh"] = benjamini_hochberg(
            group_df["mann_whitney_p"]
        )
        group_df.to_csv(
            REPORTS / "ded_group_comparisons.csv", index=False
        )

    # Categorical vs categorical association.
    cat_rows = []

    for column in categorical:
        if column in {"DED", "Source_Line"}:
            continue

        contingency = pd.crosstab(df[column], df["DED"])

        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue

        try:
            chi2, p_value, dof, expected = chi2_contingency(contingency)
            n = contingency.to_numpy().sum()
            denom = min(contingency.shape[0] - 1,
                        contingency.shape[1] - 1)
            cramers_v = (
                np.sqrt(chi2 / (n * denom))
                if n > 0 and denom > 0 else np.nan
            )

            cat_rows.append({
                "feature": column,
                "chi2": chi2,
                "degrees_of_freedom": dof,
                "p_value": p_value,
                "cramers_v": cramers_v,
                "min_expected_cell_count": expected.min(),
                "warning": (
                    "Small expected cell counts; interpret chi-square cautiously"
                    if (expected < 5).any() else ""
                ),
            })
        except ValueError:
            continue

    cat_df = pd.DataFrame(cat_rows)

    if not cat_df.empty:
        cat_df["p_value_bh"] = benjamini_hochberg(cat_df["p_value"])
        cat_df.to_csv(
            REPORTS / "categorical_target_associations.csv", index=False
        )

    # Numeric vs numeric scatterplots for strongest Spearman pairs.
    numeric_pairs = []

    for a, b in combinations(numeric, 2):
        if a in {"ID", "Source_Line"} or b in {"ID", "Source_Line"}:
            continue

        pair = df[[a, b]].dropna()

        if len(pair) < 4 or pair[a].nunique() < 2 or pair[b].nunique() < 2:
            continue

        rho, p = stats.spearmanr(pair[a], pair[b])
        numeric_pairs.append((abs(rho), a, b, rho, p))

    numeric_pairs.sort(reverse=True)

    for _, a, b, rho, p in numeric_pairs[:12]:
        plt.figure(figsize=(6, 4))
        plt.scatter(df[a], df[b], alpha=0.75)
        plt.xlabel(a)
        plt.ylabel(b)
        plt.title(f"{a} vs {b}\nSpearman rho={rho:.3f}, p={p:.3g}")
        save_plot(f"scatter_{safe_name(a)}__{safe_name(b)}.png")

    return group_df, cat_df


def image_inventory():
    # Inventory any image archives already downloaded/extracted.
    raw = ROOT / "data" / "raw"
    image_extensions = {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
    }

    try:
        from PIL import Image
    except ImportError:
        Image = None

    records = []

    for path in raw.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in image_extensions:
            continue

        record = {
            "relative_path": str(path.relative_to(ROOT)),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "width": np.nan,
            "height": np.nan,
            "mode": "",
            "read_error": "",
        }

        if Image is not None:
            try:
                with Image.open(path) as im:
                    record["width"], record["height"] = im.size
                    record["mode"] = im.mode
                    im.verify()
            except Exception as exc:
                record["read_error"] = str(exc)

        records.append(record)

    result = pd.DataFrame(records)
    result.to_csv(REPORTS / "image_inventory.csv", index=False)

    if result.empty:
        print(
            "\nNo extracted image files found under data/raw/. "
            "Image EDA will run after the image archives are downloaded "
            "and extracted."
        )
    else:
        print(f"\nImage inventory: {len(result)} image files")
        print(result.groupby("extension").size().to_string())

    return result


def write_html(df, missing, summary, outliers, corr_pairs,
               group_df, cat_df, images, issues):
    def html_table(frame, rows=100):
        if frame is None or frame.empty:
            return "<p>No results available.</p>"
        return frame.head(rows).to_html(index=False, border=0)

    plot_files = sorted(PLOTS.glob("*.png"))
    gallery = "".join(
        f'<figure><img src="eda_plots/{p.name}" '
        f'style="max-width:100%"><figcaption>{p.name}</figcaption></figure>'
        for p in plot_files
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Dry Eye Dataset EDA</title>
<style>
body {{font-family:Arial,sans-serif;max-width:1250px;margin:25px auto;padding:0 20px;line-height:1.5}}
table {{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
td,th {{border:1px solid #ddd;padding:5px;text-align:left}}
th {{background:#edf2f7}}
.warning {{background:#fff4d6;padding:12px}}
.gallery {{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}}
figure {{border:1px solid #ddd;padding:10px;margin:0}}
</style></head><body>
<h1>Dry Eye Dataset: Comprehensive EDA</h1>
<p>Rows: {len(df)} | Columns: {len(df.columns)} | Plots: {len(plot_files)}</p>
<div class="warning"><b>Research caution:</b> This is exploratory analysis, not clinical validation.
Statistical associations do not establish causation. Inspect data definitions before modeling.</div>

<h2>1. Data profile</h2>
{html_table(pd.DataFrame({"column":df.columns,"dtype":[str(x) for x in df.dtypes],
                           "missing":[int(df[c].isna().sum()) for c in df.columns],
                           "unique":[int(df[c].nunique(dropna=True)) for c in df.columns]}))}
<h2>2. Missingness</h2>{html_table(missing.reset_index())}
<h2>3. Numeric summaries</h2>{html_table(summary.reset_index(names="feature"))}
<h2>4. Outlier audit</h2>{html_table(outliers)}
<h2>5. Strongest numeric correlations</h2>{html_table(corr_pairs)}
<h2>6. DED group comparisons</h2>{html_table(group_df)}
<h2>7. Categorical target associations</h2>{html_table(cat_df)}
<h2>8. Image inventory</h2>{html_table(images)}
<h2>9. Conversion issues</h2>{html_table(pd.DataFrame(issues))}
<h2>10. All plots</h2><div class="gallery">{gallery}</div>
<h2>Interpretation checklist</h2>
<ul>
<li>Check whether the dataset documentation defines every variable and its valid range.</li>
<li>Do not use participant IDs or target-derived fields as model predictors.</li>
<li>Do not automatically delete IQR outliers; review them in context.</li>
<li>Correct multiple-comparison effects using the reported adjusted p-values.</li>
<li>With a small dataset, all inferential and predictive results are uncertain.</li>
<li>Do not claim screen-time analysis unless screen-time data actually exists.</li>
<li>Do not merge image records to participants without verified filename/ID mapping.</li>
</ul>
</body></html>"""

    (REPORTS / "eda_report.html").write_text(html, encoding="utf-8")


def main():
    input_path = ROOT / "data" / "raw" / "Results.tab"

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/Results.tab")
    args = parser.parse_args()
    input_path = (ROOT / args.input).resolve()

    REPORTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {input_path}")

    df, issues = load_dataset(input_path)

    print("\nDataset loaded successfully.")
    print(f"Shape: {df.shape}")
    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    # Basic data-quality reports.
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["ID"].duplicated().sum())

    pd.DataFrame([{
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "duplicate_IDs": duplicate_ids,
        "DED_count": int((df["DED"] == 1).sum()),
        "control_count": int((df["DED"] == 0).sum()),
    }]).to_csv(REPORTS / "dataset_overview.csv", index=False)

    if issues:
        pd.DataFrame(issues).to_csv(
            REPORTS / "conversion_issues.csv", index=False
        )

    missing = missingness_analysis(df)
    numeric, categorical, summary = univariate_analysis(df)
    outliers = outlier_analysis(df, numeric)
    corr_pairs = correlation_analysis(df, numeric)
    group_df, cat_df = bivariate_analysis(df, numeric, categorical)
    images = image_inventory()

    # Save normalized, parsed table for inspection only.
    df.to_csv(
        ROOT / "data" / "processed" / "eda_parsed_data.csv",
        index=False,
    )

    write_html(
        df, missing, summary, outliers, corr_pairs,
        group_df, cat_df, images, issues,
    )

    summary_json = {
        "input": input_path.relative_to(ROOT).as_posix() if input_path.is_relative_to(ROOT) else input_path.name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": duplicate_rows,
        "duplicate_IDs": duplicate_ids,
        "DED_count": int((df["DED"] == 1).sum()),
        "control_count": int((df["DED"] == 0).sum()),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "conversion_issues": issues,
        "image_count": int(len(images)),
        "reports_directory": REPORTS.relative_to(ROOT).as_posix(),
        "caution": (
            "Exploratory analysis only. Validate data definitions and "
            "participant linkage before model training."
        ),
    }

    (REPORTS / "eda_summary.json").write_text(
        json.dumps(summary_json, indent=2, default=str),
        encoding="utf-8",
    )

    print("\nEDA complete.")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"DED: {summary_json['DED_count']} | Controls: {summary_json['control_count']}")
    print(f"Images inventoried: {len(images)}")
    print(f"HTML report: {REPORTS / 'eda_report.html'}")
    print(f"Plots: {PLOTS}")
    print("\nReview the report before proceeding to model training.")


if __name__ == "__main__":
    main()
