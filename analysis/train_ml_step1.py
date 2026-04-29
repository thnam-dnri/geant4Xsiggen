#!/usr/bin/env python3
"""
Step-1 ML benchmark for Cs-137 photopeak vs Compton classification.

Models:
  - XGBoost
  - LightGBM
  - RandomForest

Evaluation:
  - Stratified K-fold CV
  - ROC-AUC, PR-AUC
  - PP survival at matched Compton rejection (baseline: 46.2% rejection)
  - Compton rejection at matched PP survival (baseline: 73.1% survival)
  - Out-of-fold score export for error analysis
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


BASELINE_PP_SURVIVAL = 0.731
BASELINE_CO_REJECTION = 0.462
BASELINE_CO_SURVIVAL = 1.0 - BASELINE_CO_REJECTION

# Features normalized with a label-derived global constant from the full dataset.
# For tree models these are redundant with the unnormalized versions and can
# introduce subtle CV leakage if kept.
ALWAYS_DROP_FEATURES = frozenset({
    "ae_plateau_norm",
    "ae_trap_norm",
})

# Features that scale with deposited energy and would leak the PP label
# (label is defined by |E_dep - 661.7 keV| < 5 keV, so any energy proxy is a shortcut).
ENERGY_DEPENDENT_FEATURES = frozenset({
    "e_plateau",
    "e_trap",
    "baseline_mean",
    "q_50ns", "q_100ns", "q_200ns", "q_500ns", "q_1000ns",
    "tail_slope_per_us",
    "i_max", "i_min",
    "i_area_0_200ns", "i_area_200_600ns", "i_area_600_1400ns",
})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="output/ml_features/cs137_features.npz")
    parser.add_argument("--outdir", default="output/ml_step1_benchmark")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fp-top-frac",
        type=float,
        default=0.05,
        help="Fraction of Compton-labeled events to export as the most confident false positives per model.",
    )
    parser.add_argument(
        "--feature-set",
        choices=["all", "energy_independent"],
        default="energy_independent",
        help=(
            "'all' uses every feature in the npz (will leak the PP label via energy-"
            "proportional features). 'energy_independent' drops energy-scaling features "
            "so the classifier must learn SSE/MSE topology like the A/E baseline."
        ),
    )
    return parser.parse_args()


def interp_tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target_fpr: float) -> float:
    order = np.argsort(fpr)
    fpr_sorted = fpr[order]
    tpr_sorted = tpr[order]
    fpr_unique, idx = np.unique(fpr_sorted, return_index=True)
    tpr_unique = tpr_sorted[idx]
    return float(np.interp(target_fpr, fpr_unique, tpr_unique))


def interp_fpr_at_tpr(fpr: np.ndarray, tpr: np.ndarray, target_tpr: float) -> float:
    order = np.argsort(tpr)
    tpr_sorted = tpr[order]
    fpr_sorted = fpr[order]
    tpr_unique, idx = np.unique(tpr_sorted, return_index=True)
    fpr_unique = fpr_sorted[idx]
    return float(np.interp(target_tpr, tpr_unique, fpr_unique))


def build_models(seed: int) -> dict[str, object]:
    return {
        "xgboost": XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=220,
            max_depth=6,
            num_leaves=63,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            objective="binary",
            verbose=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=14,
            min_samples_leaf=8,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def write_oof_error_exports(
    outdir: Path,
    dataset: np.lib.npyio.NpzFile,
    model_names: list[str],
    oof_scores: dict[str, np.ndarray],
    fold_id: np.ndarray,
    fp_top_frac: float,
) -> list[str]:
    y = dataset["label"].astype(np.int32)
    event_id = dataset["event_id"].astype(np.int64) if "event_id" in dataset else np.arange(len(y), dtype=np.int64)
    raw_label = dataset["raw_label"].astype(np.int32) if "raw_label" in dataset else np.full(len(y), -1, dtype=np.int32)
    edep_kev = dataset["edep_keV"].astype(np.float32) if "edep_keV" in dataset else np.full(len(y), np.nan, dtype=np.float32)
    dataset_index = np.arange(len(y), dtype=np.int64)
    score_matrix = np.column_stack([oof_scores[name] for name in model_names]).astype(np.float32)

    np.savez_compressed(
        outdir / "oof_predictions.npz",
        dataset_index=dataset_index,
        event_id=event_id,
        raw_label=raw_label,
        label=y,
        edep_keV=edep_kev,
        fold=fold_id,
        model_names=np.asarray(model_names, dtype=object),
        scores=score_matrix,
    )

    fp_count = max(1, int(np.ceil(np.count_nonzero(y == 0) * fp_top_frac)))
    exported = ["  " + str(outdir / "oof_predictions.npz")]

    for model_col, model_name in enumerate(model_names):
        scores = score_matrix[:, model_col]
        co_idx = np.flatnonzero(y == 0)
        ranked = co_idx[np.argsort(scores[co_idx])[::-1]][:fp_count]
        path = outdir / f"confident_false_positives_{model_name}.csv"
        with path.open("w", newline="") as f:
            fieldnames = [
                "rank",
                "dataset_index",
                "event_id",
                "fold",
                "label",
                "raw_label",
                "edep_keV",
                "score_photopeak",
                "top_fraction",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, idx in enumerate(ranked, start=1):
                writer.writerow(
                    {
                        "rank": rank,
                        "dataset_index": int(idx),
                        "event_id": int(event_id[idx]),
                        "fold": int(fold_id[idx]),
                        "label": int(y[idx]),
                        "raw_label": int(raw_label[idx]),
                        "edep_keV": float(edep_kev[idx]),
                        "score_photopeak": float(scores[idx]),
                        "top_fraction": float(fp_top_frac),
                    }
                )
        exported.append("  " + str(path))

    return exported


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dataset = np.load(args.features, allow_pickle=True)
    X_full = dataset["X"].astype(np.float32)
    y = dataset["label"].astype(np.int32)
    feature_names_full = np.asarray(dataset["feature_names"])

    base_keep_mask = np.array([name not in ALWAYS_DROP_FEATURES for name in feature_names_full], dtype=bool)
    base_dropped = [n for n in feature_names_full if n in ALWAYS_DROP_FEATURES]

    if args.feature_set == "energy_independent":
        keep_mask = np.array(
            [
                (name not in ENERGY_DEPENDENT_FEATURES) and (name not in ALWAYS_DROP_FEATURES)
                for name in feature_names_full
            ],
            dtype=bool,
        )
        dropped = [n for n in feature_names_full if (n in ENERGY_DEPENDENT_FEATURES) or (n in ALWAYS_DROP_FEATURES)]
        X = X_full[:, keep_mask]
        feature_names = feature_names_full[keep_mask]
        print(f"Feature set: energy_independent ({X.shape[1]} of {X_full.shape[1]} features)")
        print(f"Dropped {len(dropped)} features (energy-dependent + label-normalized): {dropped}")
    else:
        X = X_full[:, base_keep_mask]
        feature_names = feature_names_full[base_keep_mask]
        print(f"Feature set: all ({X.shape[1]} features after dropping label-normalized variants)")
        if base_dropped:
            print(f"Dropped always-excluded features: {base_dropped}")
        print("WARNING: remaining energy features still leak the PP label")

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Loaded: {args.features}")
    print(f"X shape: {X.shape}, positive (photopeak)={int(y.sum())}, negative (compton)={int((y==0).sum())}")

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    model_names = list(build_models(args.seed).keys())
    oof_scores: dict[str, np.ndarray] = {name: np.zeros(len(y), dtype=np.float32) for name in model_names}
    fold_id = np.zeros(len(y), dtype=np.int16)
    fold_rows: list[dict[str, float | int | str]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        fold_id[va_idx] = fold_idx

        print(f"Fold {fold_idx}/{args.n_splits}: train={len(tr_idx)} val={len(va_idx)}")

        models = build_models(args.seed + fold_idx)
        for model_name, model in models.items():
            model.fit(X_tr, y_tr)
            score = model.predict_proba(X_va)[:, 1]
            oof_scores[model_name][va_idx] = score

            fpr, tpr, _ = roc_curve(y_va, score)
            roc_auc = roc_auc_score(y_va, score)
            pr_auc = average_precision_score(y_va, score)

            pp_surv_at_matched_co_rej = interp_tpr_at_fpr(fpr, tpr, BASELINE_CO_SURVIVAL)
            co_rej_at_matched_pp_surv = 1.0 - interp_fpr_at_tpr(fpr, tpr, BASELINE_PP_SURVIVAL)

            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "roc_auc": float(roc_auc),
                    "pr_auc": float(pr_auc),
                    "pp_surv_at_co_rej_46p2": float(pp_surv_at_matched_co_rej),
                    "co_rej_at_pp_surv_73p1": float(co_rej_at_matched_pp_surv),
                }
            )

    summary_rows: list[dict[str, float | str]] = []
    for model_name in model_names:
        rows = [r for r in fold_rows if r["model"] == model_name]
        roc_aucs = np.array([r["roc_auc"] for r in rows], dtype=np.float64)
        pr_aucs = np.array([r["pr_auc"] for r in rows], dtype=np.float64)
        pp_survs = np.array([r["pp_surv_at_co_rej_46p2"] for r in rows], dtype=np.float64)
        co_rejs = np.array([r["co_rej_at_pp_surv_73p1"] for r in rows], dtype=np.float64)

        summary_rows.append(
            {
                "model": model_name,
                "roc_auc_mean": float(roc_aucs.mean()),
                "roc_auc_std": float(roc_aucs.std(ddof=1)),
                "pr_auc_mean": float(pr_aucs.mean()),
                "pr_auc_std": float(pr_aucs.std(ddof=1)),
                "pp_surv_at_co_rej_46p2_mean": float(pp_survs.mean()),
                "pp_surv_at_co_rej_46p2_std": float(pp_survs.std(ddof=1)),
                "co_rej_at_pp_surv_73p1_mean": float(co_rejs.mean()),
                "co_rej_at_pp_surv_73p1_std": float(co_rejs.std(ddof=1)),
            }
        )

    with (outdir / "cv_fold_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    with (outdir / "cv_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    error_export_lines = write_oof_error_exports(
        outdir=outdir,
        dataset=dataset,
        model_names=model_names,
        oof_scores=oof_scores,
        fold_id=fold_id,
        fp_top_frac=args.fp_top_frac,
    )

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for model_name, scores in oof_scores.items():
        fpr, tpr, _ = roc_curve(y, scores)
        ax.plot(fpr, tpr, lw=2, label=model_name)
    ax.scatter(
        [BASELINE_CO_SURVIVAL],
        [BASELINE_PP_SURVIVAL],
        color="black",
        s=65,
        marker="x",
        label="A/E baseline (73.1% PP, 46.2% CO rej)",
    )
    ax.set_xlabel("Compton survival (FPR)")
    ax.set_ylabel("Photopeak survival (TPR)")
    ax.set_title("Step-1 ROC (OOF)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "roc_oof.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for model_name, scores in oof_scores.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        ax.plot(recall, precision, lw=2, label=model_name)
    ax.set_xlabel("Recall (Photopeak survival)")
    ax.set_ylabel("Precision")
    ax.set_title("Step-1 PR (OOF)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "pr_oof.png", dpi=200)
    plt.close(fig)

    # quick feature ranking via LightGBM trained on full dataset
    lgb = LGBMClassifier(
        n_estimators=220,
        max_depth=6,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=args.seed,
        n_jobs=-1,
        objective="binary",
        verbose=-1,
    )
    lgb.fit(X, y)
    importance = lgb.feature_importances_.astype(np.float64)
    order = np.argsort(importance)[::-1]
    top_k = min(15, len(order))
    top_lines = [f"  {rank+1:2d}. {feature_names[idx]}: {importance[idx]:.0f}" for rank, idx in enumerate(order[:top_k])]

    summary_txt = [
        "Step-1 ML Benchmark Summary (Cs-137, PP vs Compton)",
        "=" * 72,
        f"Feature file: {args.features}",
        f"Feature set: {args.feature_set}",
        f"Events: {len(y)} | PP={int(y.sum())} | CO={int((y==0).sum())} | Features={X.shape[1]}",
        f"CV: StratifiedKFold(n_splits={args.n_splits}, shuffle=True, seed={args.seed})",
        "",
        "Baseline target (reversed A/E cut):",
        f"  PP survival = {BASELINE_PP_SURVIVAL:.3f}",
        f"  Compton rejection = {BASELINE_CO_REJECTION:.3f}",
        "",
        "Model results (mean ± std over folds):",
    ]
    for row in summary_rows:
        summary_txt.extend(
            [
                f"- {row['model']}:",
                f"    ROC-AUC: {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}",
                f"    PR-AUC:  {row['pr_auc_mean']:.4f} ± {row['pr_auc_std']:.4f}",
                f"    PP survival @ CO rejection 46.2%: {row['pp_surv_at_co_rej_46p2_mean']:.4f} ± {row['pp_surv_at_co_rej_46p2_std']:.4f}",
                f"    CO rejection @ PP survival 73.1%: {row['co_rej_at_pp_surv_73p1_mean']:.4f} ± {row['co_rej_at_pp_surv_73p1_std']:.4f}",
            ]
        )
    summary_txt.extend(
        [
            "",
            "Top LightGBM feature importance (full dataset):",
            *top_lines,
            "",
            "Artifacts:",
            f"  {outdir / 'cv_fold_metrics.csv'}",
            f"  {outdir / 'cv_summary.csv'}",
            *error_export_lines,
            f"  {outdir / 'roc_oof.png'}",
            f"  {outdir / 'pr_oof.png'}",
        ]
    )

    summary_path = outdir / "summary.txt"
    summary_path.write_text("\n".join(summary_txt) + "\n")
    print("\n".join(summary_txt))
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
