#!/usr/bin/env python3
"""
Small 1D-CNN benchmark for energy-matched PP vs Compton waveforms.

This script expects preprocessed inputs from preprocess_cnn_waveforms.py.
It keeps the model intentionally small for a plausible FPGA path and writes
out-of-fold scores for the same error-analysis loop as the BDT benchmark.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold


TARGET_PP_SURVIVAL = 0.95


def require_torch():
    if importlib.util.find_spec("torch") is None:
        raise SystemExit(
            "PyTorch is not installed in this Python environment. "
            "Create/use a Python <=3.12 environment with torch installed, then rerun this script."
        )
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    return torch, nn, DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="output/cnn_inputs/energy_matched_661kev_prod_t50_crop512_ds2_2ch.npz")
    p.add_argument("--outdir", default="output/cnn_step1_benchmark_energy_matched_prod_660_665")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--fp-top-frac", type=float, default=0.05)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def interp_fpr_at_tpr(fpr: np.ndarray, tpr: np.ndarray, target_tpr: float) -> float:
    order = np.argsort(tpr)
    tpr_sorted = tpr[order]
    fpr_sorted = fpr[order]
    tpr_unique, idx = np.unique(tpr_sorted, return_index=True)
    fpr_unique = fpr_sorted[idx]
    return float(np.interp(target_tpr, tpr_unique, fpr_unique))


def make_model(nn, n_channels: int):
    return nn.Sequential(
        nn.Conv1d(n_channels, 8, kernel_size=7, padding=3),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.AvgPool1d(2),
        nn.Conv1d(8, 16, kernel_size=5, padding=2),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.AvgPool1d(2),
        nn.Conv1d(16, 16, kernel_size=3, padding=1),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(16, 1),
    )


def write_false_positive_csvs(
    outdir: Path,
    data: np.lib.npyio.NpzFile,
    scores: np.ndarray,
    fold_id: np.ndarray,
    fp_top_frac: float,
) -> None:
    y = data["label"].astype(np.int32)
    event_id = data["event_id"].astype(np.int64)
    raw_label = data["raw_label"].astype(np.int32)
    edep_kev = data["edep_keV"].astype(np.float32)
    dataset_index = np.arange(len(y), dtype=np.int64)

    np.savez_compressed(
        outdir / "oof_predictions.npz",
        dataset_index=dataset_index,
        event_id=event_id,
        raw_label=raw_label,
        label=y,
        edep_keV=edep_kev,
        fold=fold_id,
        score=scores.astype(np.float32),
    )

    fp_count = max(1, int(np.ceil(np.count_nonzero(y == 0) * fp_top_frac)))
    co_idx = np.flatnonzero(y == 0)
    ranked = co_idx[np.argsort(scores[co_idx])[::-1]][:fp_count]
    path = outdir / "confident_false_positives_cnn.csv"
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

    by_fold_path = outdir / "confident_false_positives_cnn_by_fold.csv"
    with by_fold_path.open("w", newline="") as f:
        fieldnames = [
            "rank",
            "fold_rank",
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
        global_rank = 1
        for fold in sorted(np.unique(fold_id)):
            fold_co_idx = np.flatnonzero((y == 0) & (fold_id == fold))
            fold_fp_count = max(1, int(np.ceil(len(fold_co_idx) * fp_top_frac)))
            fold_ranked = fold_co_idx[np.argsort(scores[fold_co_idx])[::-1]][:fold_fp_count]
            for fold_rank, idx in enumerate(fold_ranked, start=1):
                writer.writerow(
                    {
                        "rank": global_rank,
                        "fold_rank": fold_rank,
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
                global_rank += 1


def main() -> None:
    args = parse_args()
    torch, nn, DataLoader, Dataset = require_torch()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.input, mmap_mode="r", allow_pickle=True)
    x_all = data["X"]
    y = data["label"].astype(np.float32)
    n_events, n_samples, n_channels = x_all.shape
    print(f"Input: {args.input} | X={x_all.shape}, PP={int(y.sum())}, CO={int((y == 0).sum())}")
    print(f"Device: {device}")

    class WaveformDataset(Dataset):
        def __init__(self, x, y, idx, mean, std):
            self.x = x
            self.y = y
            self.idx = np.asarray(idx, dtype=np.int64)
            self.mean = mean.reshape(1, -1).astype(np.float32)
            self.std = std.reshape(1, -1).astype(np.float32)

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, item):
            i = self.idx[item]
            x = (self.x[i].astype(np.float32) - self.mean) / self.std
            x = np.transpose(x, (1, 0))
            return torch.from_numpy(x), torch.tensor(self.y[i], dtype=torch.float32)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    oof_scores = np.zeros(n_events, dtype=np.float32)
    fold_id = np.zeros(n_events, dtype=np.int16)
    fold_rows: list[dict[str, float | int]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_events), y.astype(np.int32)), start=1):
        fold_id[va_idx] = fold_idx
        x_train = x_all[tr_idx].astype(np.float32)
        mean = x_train.mean(axis=(0, 1))
        std = x_train.std(axis=(0, 1))
        std = np.where(std > 1e-6, std, 1.0).astype(np.float32)

        train_ds = WaveformDataset(x_all, y, tr_idx, mean, std)
        val_ds = WaveformDataset(x_all, y, va_idx, mean, std)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers)

        model = make_model(nn, n_channels).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        print(f"Fold {fold_idx}/{args.n_splits}: train={len(tr_idx)} val={len(va_idx)}")
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(xb).squeeze(1)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                train_loss += float(loss.detach().cpu()) * len(yb)
                seen += len(yb)
            print(f"  epoch {epoch:02d}/{args.epochs} train_loss={train_loss / seen:.5f}")

        model.eval()
        scores = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device)
                score = torch.sigmoid(model(xb).squeeze(1)).detach().cpu().numpy()
                scores.append(score)
        score = np.concatenate(scores).astype(np.float32)
        oof_scores[va_idx] = score

        y_va = y[va_idx].astype(np.int32)
        fpr, tpr, _ = roc_curve(y_va, score)
        roc_auc = roc_auc_score(y_va, score)
        pr_auc = average_precision_score(y_va, score)
        co_rej_at_pp95 = 1.0 - interp_fpr_at_tpr(fpr, tpr, TARGET_PP_SURVIVAL)
        fold_rows.append(
            {
                "fold": fold_idx,
                "roc_auc": float(roc_auc),
                "pr_auc": float(pr_auc),
                "co_rej_at_pp_surv_95": float(co_rej_at_pp95),
            }
        )
        print(f"  fold_auc={roc_auc:.5f} pr_auc={pr_auc:.5f} COrej@PP95={co_rej_at_pp95:.5f}")

    with (outdir / "cv_fold_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    aucs = np.array([r["roc_auc"] for r in fold_rows], dtype=np.float64)
    aps = np.array([r["pr_auc"] for r in fold_rows], dtype=np.float64)
    co_rejs = np.array([r["co_rej_at_pp_surv_95"] for r in fold_rows], dtype=np.float64)
    fpr, tpr, _ = roc_curve(y.astype(np.int32), oof_scores)
    oof_co_rej_at_pp95 = 1.0 - interp_fpr_at_tpr(fpr, tpr, TARGET_PP_SURVIVAL)

    write_false_positive_csvs(outdir, data, oof_scores, fold_id, args.fp_top_frac)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, lw=2, label="small_1d_cnn")
    ax.scatter([1.0 - oof_co_rej_at_pp95], [TARGET_PP_SURVIVAL], color="black", s=55, marker="x", label="PP survival 95%")
    ax.set_xlabel("Compton survival (FPR)")
    ax.set_ylabel("Photopeak survival (TPR)")
    ax.set_title("Step-1 CNN ROC (OOF)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "roc_oof.png", dpi=200)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y.astype(np.int32), oof_scores)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(recall, precision, lw=2, label="small_1d_cnn")
    ax.set_xlabel("Recall (Photopeak survival)")
    ax.set_ylabel("Precision")
    ax.set_title("Step-1 CNN PR (OOF)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "pr_oof.png", dpi=200)
    plt.close(fig)

    summary = [
        "Step-1 1D-CNN Benchmark Summary",
        "=" * 72,
        f"Input: {args.input}",
        f"Events: {n_events} | PP={int(y.sum())} | CO={int((y == 0).sum())} | shape={x_all.shape}",
        f"CV: StratifiedKFold(n_splits={args.n_splits}, shuffle=True, seed={args.seed})",
        f"Epochs: {args.epochs} | batch_size={args.batch_size} | lr={args.lr} | device={device}",
        "",
        f"ROC-AUC: {aucs.mean():.4f} +/- {aucs.std(ddof=1):.4f}",
        f"PR-AUC:  {aps.mean():.4f} +/- {aps.std(ddof=1):.4f}",
        f"CO rejection @ PP survival 95%: {co_rejs.mean():.4f} +/- {co_rejs.std(ddof=1):.4f}",
        f"OOF CO rejection @ PP survival 95%: {oof_co_rej_at_pp95:.4f}",
        "",
        "Artifacts:",
        f"  {outdir / 'cv_fold_metrics.csv'}",
        f"  {outdir / 'oof_predictions.npz'}",
        f"  {outdir / 'confident_false_positives_cnn.csv'}",
        f"  {outdir / 'confident_false_positives_cnn_by_fold.csv'}",
        f"  {outdir / 'roc_oof.png'}",
        f"  {outdir / 'pr_oof.png'}",
    ]
    (outdir / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
