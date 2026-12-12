"""Nested cross-validation search for NON-LEAKY tabular, image and fused DED models.

Protocol (fixed before any result was seen)
-------------------------------------------
* Outer loop: 5 repeats x stratified 5-fold, grouped by participant
  (StratifiedGroupKFold; one clinical row per participant) -> 25 outer test folds.
* Inner loop: stratified 5-fold CV on each outer-training set. ALL selection happens here:
  the configuration (feature set + feature engineering/selection + model + hyper-parameters)
  with the highest mean inner ROC-AUC is refit on the outer-training set and scored once on
  the outer test fold. Scaling, PCA, imputation and SelectKBest are pipeline steps, so they
  are fitted on training data only.
* Headline = mean +- SD of the outer-fold ROC-AUC of the nested procedures:
    nested_tabular  : selects among the tabular configurations
    nested_image    : selects among the image configurations
    fusion_average  : averages the probabilities of the inner-selected tabular and image models
    fusion_stacked  : logistic-regression stacker trained on the inner out-of-fold
                      probabilities of those two models (outer-training data only)
* Every configuration's own outer AUC is ALSO logged (reports/experiments.csv) for transparency.
  Those per-configuration outer numbers are NOT used to choose anything.
* Paired comparisons use the Nadeau-Bengio corrected resampled t-test over the 25 outer folds.
  The ResNet-18 comparison uses the ResNet's own 5 participant folds (reports/image_cnn), on which
  the nested image procedure is re-run (inner selection inside each of those 5 folds).

Leakage: no OSDI, DEQ-5, tear osmolarity, NIKBUT or staining variable is used anywhere here.

Outputs: reports/experiments.csv, reports/nested_cv/*.csv|json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_models as cm  # noqa: E402  (feature-set definitions)
import train_clinical_baseline as clinical  # noqa: E402
import train_image_baseline as image_stats  # noqa: E402

EMB = ROOT / "data" / "processed" / "embeddings"
OUT = ROOT / "reports" / "nested_cv"
EXPERIMENTS_CSV = ROOT / "reports" / "experiments.csv"
OUTER_REPEATS, OUTER_FOLDS, INNER_FOLDS = 5, 5, 5
SEED = 2026
DEFAULT_TABPFN = Path(os.environ.get("APPDATA", "~")) / "tabpfn" / "tabpfn-v2-classifier.ckpt"

# --------------------------------------------------------------------------- data

ENGINEERED = [
    "redness_mean", "redness_bulbar_mean", "redness_limbal_mean",
    "redness_nasal_minus_temporal", "redness_bulbar_minus_limbal",
    "meibo_mean", "meibo_max", "meibo_upper_minus_lower", "tmh_x_blink",
]


def tabular_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    raw = df[cm.OTHER_CLINICAL].astype(float).copy()
    eng = raw.copy()
    rb = df[["Redness_Bulbar_Temporal", "Redness_Bulbar_Nasal"]].mean(axis=1)
    rl = df[["Redness_Limbal_Temporal", "Redness_Limbal_Nasal"]].mean(axis=1)
    nasal = df[["Redness_Bulbar_Nasal", "Redness_Limbal_Nasal"]].mean(axis=1)
    temporal = df[["Redness_Bulbar_Temporal", "Redness_Limbal_Temporal"]].mean(axis=1)
    eng["redness_mean"] = (rb + rl) / 2
    eng["redness_bulbar_mean"] = rb
    eng["redness_limbal_mean"] = rl
    eng["redness_nasal_minus_temporal"] = nasal - temporal
    eng["redness_bulbar_minus_limbal"] = rb - rl
    eng["meibo_mean"] = df[["Meiboscale_Upper", "Meiboscale_Lower"]].mean(axis=1)
    eng["meibo_max"] = df[["Meiboscale_Upper", "Meiboscale_Lower"]].max(axis=1)
    eng["meibo_upper_minus_lower"] = df["Meiboscale_Upper"] - df["Meiboscale_Lower"]
    eng["tmh_x_blink"] = df["Tear_Meniscus_Height_mm"] * df["Blinking_Frequency"]
    return {"clinical_raw11": raw, "clinical_eng20": eng}


def load_embeddings(ids: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for name in ("dinov2_small", "clip_vit_b32", "efficientnet_b0", "meibo_texture"):
        z = np.load(EMB / f"{name}.npz")
        order = {int(p): i for i, p in enumerate(z["participant_id"])}
        out[name] = z["X"][[order[int(i)] for i in ids]].astype(np.float64)
    return out


# --------------------------------------------------------------------------- models

class PerImageAverage(BaseEstimator, ClassifierMixin):
    """Train one classifier on individual images (slot one-hot appended), then average the
    per-image probabilities for each participant. X is (n, n_slots * d)."""

    def __init__(self, n_slots=4, n_components=16, C=0.1):
        self.n_slots, self.n_components, self.C = n_slots, n_components, C

    def _images(self, X):
        n = X.shape[0]
        Z = X.reshape(n, self.n_slots, -1)
        onehot = np.tile(np.eye(self.n_slots), (n, 1))
        return np.hstack([Z.reshape(n * self.n_slots, -1), onehot])

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.pipe_ = Pipeline([
            ("scale", StandardScaler()), ("pca", PCA(self.n_components, random_state=0)),
            ("lr", LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)),
        ]).fit(self._images(X), np.repeat(y, self.n_slots))
        return self

    def predict_proba(self, X):
        p = self.pipe_.predict_proba(self._images(X))[:, 1].reshape(X.shape[0], self.n_slots).mean(1)
        return np.column_stack([1 - p, p])


def lr(C, penalty="l2", l1_ratio=None):
    kw = dict(C=C, class_weight="balanced", max_iter=10000)
    if penalty == "l1":
        kw.update(penalty="l1", solver="liblinear")
    elif penalty == "elasticnet":
        kw.update(penalty="elasticnet", solver="saga", l1_ratio=l1_ratio)
    return LogisticRegression(**kw)


def scaled(model, k=None):
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if k:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    return Pipeline(steps + [("model", model)])


def tabular_configs(tabpfn_ckpt: Path | None):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    cfgs = []
    for fs in ("clinical_raw11", "clinical_eng20"):
        for C in (0.01, 0.1, 1.0):
            cfgs.append((fs, "LogReg-L2", {"C": C}, scaled(lr(C))))
        for C in (0.05, 0.2, 1.0):
            cfgs.append((fs, "LogReg-L1", {"C": C}, scaled(lr(C, "l1"))))
        for C in (0.1, 1.0):
            cfgs.append((fs, "LogReg-ElasticNet", {"C": C, "l1_ratio": 0.5}, scaled(lr(C, "elasticnet", 0.5))))
        for C in (0.3, 1.0, 3.0):
            cfgs.append((fs, "SVM-RBF", {"C": C, "gamma": "scale"},
                         scaled(SVC(C=C, gamma="scale", class_weight="balanced", probability=True, random_state=0))))
        cfgs.append((fs, "RandomForest", {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 4},
                     Pipeline([("impute", SimpleImputer(strategy="median")), ("model", RandomForestClassifier(
                         n_estimators=300, max_depth=3, min_samples_leaf=4, class_weight="balanced",
                         random_state=0, n_jobs=-1))])))
        for n in (50, 150):
            p = {"n_estimators": n, "learning_rate": 0.05, "num_leaves": 4, "max_depth": 2,
                 "min_child_samples": 10, "reg_lambda": 5.0, "subsample": 0.8, "subsample_freq": 1,
                 "colsample_bytree": 0.8}
            cfgs.append((fs, "LightGBM", p, LGBMClassifier(**p, class_weight="balanced", random_state=0,
                                                           verbose=-1, n_jobs=4)))
        for depth in (2, 4):
            p = {"iterations": 300, "depth": depth, "learning_rate": 0.03, "l2_leaf_reg": 5}
            cfgs.append((fs, "CatBoost", p, CatBoostClassifier(**p, auto_class_weights="Balanced",
                                                               random_seed=0, verbose=0, thread_count=4,
                                                               allow_writing_files=False)))
        if tabpfn_ckpt is not None:
            from tabpfn import TabPFNClassifier
            cfgs.append((fs, "TabPFN-v2", {"n_estimators": 8, "weights": "tabpfn-v2-classifier"},
                         TabPFNClassifier(device="cpu", model_path=str(tabpfn_ckpt), n_estimators=8,
                                          random_state=0)))
    for k in (5, 10):
        cfgs.append(("clinical_eng20", "SelectKBest+LogReg-L2", {"k": k, "C": 0.1}, scaled(lr(0.1), k=k)))
        cfgs.append(("clinical_eng20", "SelectKBest+SVM-RBF", {"k": k, "C": 1.0},
                     scaled(SVC(C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=0), k=k)))
    return cfgs


SLOT_SETS = {"meibo(upper+lower)": [0, 1], "redness": [2], "tear_meniscus": [3], "all4": [0, 1, 2, 3]}


def image_configs():
    cfgs = []
    for bb in ("dinov2_small", "clip_vit_b32", "efficientnet_b0"):
        for slot_name, slots in SLOT_SETS.items():
            for k in (8, 32):
                for C in (0.1, 1.0):
                    cfgs.append((f"{bb}:{slot_name}", "PCA+LogReg", {"pca": k, "C": C},
                                 Pipeline([("scale", StandardScaler()), ("pca", PCA(k, random_state=0)),
                                           ("model", lr(C))]), (bb, slots)))
        cfgs.append((f"{bb}:all4", "PerImage-PCA+LogReg->participant mean", {"pca": 16, "C": 0.1},
                     PerImageAverage(4, 16, 0.1), (bb, [0, 1, 2, 3])))
    for C in (0.1, 1.0):
        cfgs.append(("meibo_texture(16)", "LogReg-L2", {"C": C}, scaled(lr(C)), ("meibo_texture", [0, 1])))
    cfgs.append(("image_stats24 (old baseline features)", "LogReg-L2", {"C": 1.0}, scaled(lr(1.0)), ("image_stats", None)))
    return cfgs


# --------------------------------------------------------------------------- evaluation

def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def evaluate_config(model, X, y, tr, te, inner_seed):
    """Inner CV on tr (mean fold AUC + pooled OOF probs) and refit-on-tr score on te."""
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=inner_seed)
    oof = np.zeros(len(tr))
    fold_aucs = []
    for itr, ite in inner.split(X[tr], y[tr]):
        m = clone(model).fit(X[tr][itr], y[tr][itr])
        oof[ite] = m.predict_proba(X[tr][ite])[:, 1]
        fold_aucs.append(safe_auc(y[tr][ite], oof[ite]))
    m = clone(model).fit(X[tr], y[tr])
    p_te = m.predict_proba(X[te])[:, 1]
    return float(np.nanmean(fold_aucs)), oof, p_te


def corrected_ttest(diffs, test_frac):
    d = np.asarray(diffs, float)
    J = len(d)
    var = (1 / J + test_frac / (1 - test_frac)) * d.var(ddof=1)
    t = d.mean() / np.sqrt(var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), J - 1)
    half = stats.t.ppf(0.975, J - 1) * np.sqrt(var)
    return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)],
            "t": float(t), "df": J - 1, "p_value": float(p), "n_folds": J}


def run_nested(splits, y, configs, X_of, label, log_rows):
    """Return per-fold records for the nested procedures over the given outer splits."""
    nested = []
    for f, (tr, te) in enumerate(splits):
        t0 = time.time()
        res = {}
        for cid, cfg in configs.items():
            inner_auc, oof, p_te = evaluate_config(cfg["model"], X_of(cid), y, tr, te, inner_seed=SEED + f)
            res[cid] = (inner_auc, oof, p_te)
            log_rows.append({"split_set": label, "outer_fold": f, "config_id": cid, "family": cfg["family"],
                             "inner_auc": inner_auc, "outer_auc": safe_auc(y[te], p_te)})
        rec = {"outer_fold": f}
        best = {}
        for fam in ("tabular", "image"):
            ids = [c for c in res if configs[c]["family"] == fam]
            if not ids:
                continue
            b = max(ids, key=lambda c: (res[c][0], -configs[c]["order"]))
            best[fam] = b
            rec[f"nested_{fam}_auc"] = safe_auc(y[te], res[b][2])
            rec[f"nested_{fam}_choice"] = b
            rec[f"nested_{fam}_inner_auc"] = res[b][0]
        if "tabular" in best and "image" in best:
            bt, bi = best["tabular"], best["image"]
            rec["fusion_average_auc"] = safe_auc(y[te], (res[bt][2] + res[bi][2]) / 2)
            stack_X = np.column_stack([res[bt][1], res[bi][1]])
            stacker = LogisticRegression(C=1.0, class_weight="balanced").fit(stack_X, y[tr])
            rec["fusion_stacked_auc"] = safe_auc(y[te], stacker.predict_proba(
                np.column_stack([res[bt][2], res[bi][2]]))[:, 1])
            rec["fusion_stacked_weights"] = stacker.coef_[0].round(3).tolist()
        for cid in configs:  # keep per-fold test predictions of every config for paired tests
            rec[f"p::{cid}"] = res[cid][2]
        rec["test_idx"] = te
        nested.append(rec)
        print(f"[{label}] outer fold {f + 1}/{len(splits)} done in {time.time() - t0:.0f}s | "
              + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k.endswith("_auc") and not k.endswith("inner_auc")),
              flush=True)
    return nested


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabpfn-ckpt", default=str(DEFAULT_TABPFN),
                    help="Local TabPFN v2 classifier checkpoint; TabPFN configs are skipped if absent.")
    ap.add_argument("--quick", action="store_true", help="1 outer repeat, for smoke testing only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = clinical.load_dataset().copy()
    df["ID"] = df["ID"].astype(int)
    df = df.sort_values("ID").reset_index(drop=True)
    ids, y = df["ID"].to_numpy(), df["DED"].astype(int).to_numpy()
    assert len(ids) == 99 and len(set(ids)) == 99
    leaky = set(cm.DEFINITIONAL)
    tab = tabular_frames(df)
    for name, frame in tab.items():
        assert not leaky & set(frame.columns), name
    emb = load_embeddings(ids)
    img_tab, img_cols = image_stats.load_and_prepare()
    img_tab = img_tab.assign(participant_id=img_tab["participant_id"].astype(int)).set_index("participant_id").loc[ids]
    stats24 = img_tab[img_cols].to_numpy(float)

    tabpfn = Path(args.tabpfn_ckpt).expanduser()
    configs = {}
    order = 0
    for fs, model_name, params, model in tabular_configs(tabpfn if tabpfn.exists() else None):
        cid = f"T{order:03d}"
        configs[cid] = {"family": "tabular", "features": fs, "model_name": model_name, "params": params,
                        "model": model, "X": tab[fs].to_numpy(float), "n_features": tab[fs].shape[1], "order": order}
        order += 1
    for feat, model_name, params, model, (src, slots) in image_configs():
        cid = f"I{order:03d}"
        X = stats24 if src == "image_stats" else emb[src][:, slots, :].reshape(len(ids), -1)
        configs[cid] = {"family": "image", "features": feat, "model_name": model_name, "params": params,
                        "model": model, "X": X, "n_features": X.shape[1], "order": order}
        order += 1
    print(f"{len(configs)} configurations ({sum(c['family'] == 'tabular' for c in configs.values())} tabular, "
          f"{sum(c['family'] == 'image' for c in configs.values())} image); TabPFN: {'on' if tabpfn.exists() else 'off'}")

    X_of = lambda cid: configs[cid]["X"]  # noqa: E731
    repeats = 1 if args.quick else OUTER_REPEATS
    splits = []
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=SEED + r)
        splits += list(sgkf.split(np.zeros(len(y)), y, groups=ids))

    log_rows = []
    nested = run_nested(splits, y, configs, X_of, "repeated_5x5", log_rows)

    # ResNet-18 paired comparison: re-run the nested IMAGE procedure on the ResNet's own 5 folds.
    resnet = pd.read_csv(ROOT / "reports" / "image_cnn" / "out_of_fold_participant_predictions.csv")
    rfold = resnet.set_index("participant_id").loc[ids, "fold"].to_numpy()
    resnet_splits = [(np.where(rfold != k)[0], np.where(rfold == k)[0]) for k in sorted(set(rfold))]
    img_only = {c: v for c, v in configs.items() if v["family"] == "image"}
    nested_resnet_folds = run_nested(resnet_splits, y, img_only, X_of, "resnet_folds", log_rows)
    resnet_fold_auc = pd.read_csv(ROOT / "reports" / "image_cnn" / "fold_metrics.csv")["roc_auc"].to_numpy()

    # ------------------------------------------------------------------ summaries
    log = pd.DataFrame(log_rows)
    log.to_csv(OUT / "per_fold_config_auc.csv", index=False)
    main_log = log[log["split_set"] == "repeated_5x5"]
    chosen = pd.Series([r["nested_tabular_choice"] for r in nested] + [r["nested_image_choice"] for r in nested]).value_counts()
    exp_rows = []
    for cid, c in configs.items():
        g = main_log[main_log["config_id"] == cid]
        exp_rows.append({
            "config_id": cid, "family": c["family"], "features": c["features"], "n_features": c["n_features"],
            "model": c["model_name"], "params": json.dumps(c["params"], sort_keys=True),
            "inner_auc_mean": g["inner_auc"].mean(), "outer_auc_mean": g["outer_auc"].mean(),
            "outer_auc_sd": g["outer_auc"].std(ddof=1), "n_outer_folds": len(g),
            "times_selected_by_inner_loop": int(chosen.get(cid, 0)),
            "note": "per-config outer AUC is logged for transparency only; never used for selection",
        })
    nf = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("p::") and k != "test_idx"} for r in nested])
    for proc, desc in [("nested_tabular", "inner-loop selection over all tabular configs"),
                       ("nested_image", "inner-loop selection over all image configs"),
                       ("fusion_average", "mean of inner-selected tabular + image probabilities"),
                       ("fusion_stacked", "LR stacker on inner OOF probabilities of inner-selected tabular + image")]:
        exp_rows.append({"config_id": proc.upper(), "family": "nested-procedure", "features": "non-leaky",
                         "model": desc, "params": "", "inner_auc_mean": nf.get(f"{proc}_inner_auc", pd.Series(dtype=float)).mean(),
                         "outer_auc_mean": nf[f"{proc}_auc"].mean(), "outer_auc_sd": nf[f"{proc}_auc"].std(ddof=1),
                         "n_outer_folds": len(nf), "times_selected_by_inner_loop": "",
                         "note": "HEADLINE: nested estimate (selection inside inner loop only)"})
    exp = pd.DataFrame(exp_rows)
    exp.to_csv(EXPERIMENTS_CSV, index=False)
    nf.to_csv(OUT / "nested_outer_folds.csv", index=False)

    # paired tests on the 25 outer folds
    base_id = next(c for c, v in configs.items() if v["family"] == "tabular" and v["features"] == "clinical_raw11"
                   and v["model_name"] == "LogReg-L2" and v["params"] == {"C": 1.0})
    stats_base_id = next(c for c, v in configs.items() if v["features"].startswith("image_stats24"))
    base_auc = main_log[main_log["config_id"] == base_id].sort_values("outer_fold")["outer_auc"].to_numpy()
    stats_auc = main_log[main_log["config_id"] == stats_base_id].sort_values("outer_fold")["outer_auc"].to_numpy()
    test_frac = 1 / OUTER_FOLDS
    tests = {
        "baseline_definition": f"{base_id}: clinical_raw11 + LogReg-L2 C=1 (the 0.684 non-leaky baseline), on the same outer folds",
        "baseline_outer_auc_mean_sd": [float(base_auc.mean()), float(base_auc.std(ddof=1))],
        "image_stats_baseline_outer_auc_mean_sd": [float(stats_auc.mean()), float(stats_auc.std(ddof=1))],
    }
    for proc in ("nested_tabular", "fusion_average", "fusion_stacked", "nested_image"):
        tests[f"{proc}_vs_tabular_baseline"] = corrected_ttest(nf[f"{proc}_auc"].to_numpy() - base_auc, test_frac)
    tests["nested_image_vs_image_stats_baseline"] = corrected_ttest(nf["nested_image_auc"].to_numpy() - stats_auc, test_frac)
    rn = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("p::") and k != "test_idx"} for r in nested_resnet_folds])
    tests["nested_image_vs_resnet18_on_resnet_folds"] = {
        **corrected_ttest(rn["nested_image_auc"].to_numpy() - resnet_fold_auc, test_frac),
        "nested_image_fold_aucs": rn["nested_image_auc"].round(4).tolist(),
        "resnet18_fold_aucs": np.round(resnet_fold_auc, 4).tolist(),
    }
    summary = {
        "protocol": {"outer": f"{repeats} repeats x StratifiedGroupKFold({OUTER_FOLDS}) grouped by participant, seeds {SEED}..{SEED + repeats - 1}",
                     "inner": f"StratifiedKFold({INNER_FOLDS}), selection by mean inner ROC-AUC",
                     "n_participants": 99, "class_counts": {"DED": int(y.sum()), "control": int((1 - y).sum())},
                     "excluded_leaky_variables": sorted(leaky)},
        "n_configurations": len(configs),
        "n_tabular_configurations": sum(c["family"] == "tabular" for c in configs.values()),
        "n_image_configurations": sum(c["family"] == "image" for c in configs.values()),
        "tabpfn_used": tabpfn.exists(),
        "headline_outer_auc": {p: {"mean": float(nf[f"{p}_auc"].mean()), "sd": float(nf[f"{p}_auc"].std(ddof=1))}
                               for p in ("nested_tabular", "nested_image", "fusion_average", "fusion_stacked")},
        "inner_selection_counts": chosen.to_dict(),
        "paired_tests": tests,
    }
    (OUT / "nested_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary["headline_outer_auc"], indent=2))
    print(json.dumps(tests, indent=2, default=float))


if __name__ == "__main__":
    main()
