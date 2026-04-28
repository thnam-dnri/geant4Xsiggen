#!/usr/bin/env python3
"""
Extract ML features from siggen charge waveforms for Cs-137 classification.

Primary target in this phase:
  photopeak (raw_label=1) vs Compton/partial (raw_label=0)

Output:
  - Compressed NPZ feature table with metadata and labels.
  - Text summary with feature ranges and class counts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d


def choose_batch_size(
    explicit_batch_size: int,
    max_work_mem_mb: int,
    n_samples: int,
    n_events: int,
) -> int:
    if explicit_batch_size > 0:
        return min(explicit_batch_size, n_events)

    if max_work_mem_mb <= 0:
        return min(1024, n_events)

    bytes_budget = int(max_work_mem_mb * 1024**2)
    bytes_per_event = 14 * n_samples * np.dtype(np.float64).itemsize
    auto_bs = bytes_budget // bytes_per_event
    auto_bs = max(64, auto_bs)
    auto_bs = (auto_bs // 64) * 64
    auto_bs = min(auto_bs, 4096, n_events)
    return max(1, auto_bs)


def compute_energy_trap_block(
    waveforms_block: np.ndarray,
    onset_samp: int,
    k: int,
    l: int,
    tau_samples: float,
) -> np.ndarray:
    alpha = float(np.exp(-1.0 / tau_samples))
    v = waveforms_block.astype(np.float64, copy=False)

    w = np.empty_like(v)
    w[:, 0] = v[:, 0]
    w[:, 1:] = v[:, 1:] - alpha * v[:, :-1]

    q = np.cumsum(w, axis=1)
    T = q.shape[1]
    cs = np.cumsum(q, axis=1)

    def delay(arr: np.ndarray, s: int) -> np.ndarray:
        r = np.zeros_like(arr)
        if 0 < s < T:
            r[:, s:] = arr[:, :T - s]
        return r

    trap = (cs - delay(cs, k)) / k - (delay(cs, k + l) - delay(cs, 2 * k + l)) / k
    return trap[:, onset_samp:].max(axis=1).astype(np.float32)


def first_crossing_times_ns(
    charge_tail: np.ndarray,
    threshold: np.ndarray,
    dt_ns: float,
) -> np.ndarray:
    cond = charge_tail >= threshold[:, None]
    has = cond.any(axis=1)
    idx = np.argmax(cond, axis=1).astype(np.float32)
    idx[~has] = np.nan
    return idx * np.float32(dt_ns)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", default="output/siggen_waveforms/waveforms.npz")
    p.add_argument("--out", default="output/ml_features/cs137_features.npz")
    p.add_argument("--pretrigger-us", type=float, default=6.0)
    p.add_argument("--dt-ns", type=float, default=4.0)
    p.add_argument("--plateau-offset", type=int, default=650)
    p.add_argument("--smooth", type=int, default=10)
    p.add_argument("--search-before", type=int, default=100)
    p.add_argument("--search-after", type=int, default=800)
    p.add_argument("--energy-feature-method", choices=["plateau", "both"], default="both")
    p.add_argument("--trap-k", type=int, default=750)
    p.add_argument("--trap-l", type=int, default=200)
    p.add_argument("--preamp-tau-us", type=float, default=150.0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--max-work-mem-mb", type=int, default=768)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    npz_path = Path(args.npz)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out_path.with_suffix(".summary.txt")

    data = np.load(npz_path)
    waveforms = data["waveforms"]
    raw_label = data["raw_label"].astype(np.int32)
    label = data["label"].astype(np.int32) if "label" in data.files else (raw_label == 1).astype(np.int32)
    event_id = data["event_id"].astype(np.int32) if "event_id" in data.files else np.arange(len(waveforms), dtype=np.int32)
    edep_keV = data["edep_keV"].astype(np.float32) if "edep_keV" in data.files else np.full(len(waveforms), np.nan, dtype=np.float32)

    N, T = waveforms.shape
    onset_samp = int(round(args.pretrigger_us * 1e3 / args.dt_ns))
    plateau_start = onset_samp + args.plateau_offset
    s0 = max(0, onset_samp - args.search_before)
    s1 = min(T, onset_samp + args.search_after)

    if onset_samp < 1 or onset_samp >= T:
        raise ValueError(f"Invalid onset_samp={onset_samp} for waveform length {T}.")
    if plateau_start >= T:
        raise ValueError(f"Invalid plateau_start={plateau_start} for waveform length {T}.")
    if s1 <= s0:
        raise ValueError(f"Invalid current search window: [{s0}, {s1}).")

    if args.energy_feature_method == "both":
        if args.trap_k <= 0:
            raise ValueError("--trap-k must be > 0.")
        if args.trap_l < 0:
            raise ValueError("--trap-l must be >= 0.")
        if 2 * args.trap_k + args.trap_l >= T:
            raise ValueError(f"Invalid trap parameters: 2*k+l={2 * args.trap_k + args.trap_l} must be < {T}.")

    batch_size = choose_batch_size(
        explicit_batch_size=args.batch_size,
        max_work_mem_mb=args.max_work_mem_mb,
        n_samples=T,
        n_events=N,
    )

    print(
        f"Dataset: {npz_path} | N={N}, T={T}, input={waveforms.nbytes / 1024**3:.2f} GiB\n"
        f"Feature extraction batch_size={batch_size}, energy_feature_method={args.energy_feature_method}"
    )

    feature_names: list[str] = [
        "e_plateau",
        "baseline_mean",
        "baseline_std",
        "tail_slope_per_us",
        "q_50ns",
        "q_100ns",
        "q_200ns",
        "q_500ns",
        "q_1000ns",
        "q_50ns_frac",
        "q_100ns_frac",
        "q_200ns_frac",
        "q_500ns_frac",
        "q_1000ns_frac",
        "t10_ns",
        "t30_ns",
        "t50_ns",
        "t90_ns",
        "rise_30_10_ns",
        "rise_50_10_ns",
        "rise_90_10_ns",
        "rise_90_50_ns",
        "i_max",
        "i_min",
        "i_max_time_ns",
        "i_fwhm_ns",
        "i_centroid_ns",
        "i_area_0_200ns",
        "i_area_200_600ns",
        "i_area_600_1400ns",
        "i_prompt_frac_0_200",
        "i_mid_frac_200_600",
        "i_late_frac_600_1400",
        "ae_plateau",
    ]
    if args.energy_feature_method == "both":
        feature_names.extend(["e_trap", "ae_trap"])
    feature_names.extend(["ae_plateau_norm"])
    if args.energy_feature_method == "both":
        feature_names.extend(["ae_trap_norm"])

    feat: dict[str, np.ndarray] = {name: np.empty(N, dtype=np.float32) for name in feature_names}

    offsets_ns = [50.0, 100.0, 200.0, 500.0, 1000.0]
    offset_samples = [int(round(v / args.dt_ns)) for v in offsets_ns]

    w0 = onset_samp
    w1 = min(T, onset_samp + int(round(200.0 / args.dt_ns)))
    w2 = min(T, onset_samp + int(round(600.0 / args.dt_ns)))
    w3 = min(T, onset_samp + int(round(1400.0 / args.dt_ns)))
    tau_samples = args.preamp_tau_us * 1e3 / args.dt_ns

    for start in range(0, N, batch_size):
        stop = min(start + batch_size, N)
        wf = waveforms[start:stop].astype(np.float64, copy=False)

        e_plateau = wf[:, plateau_start:].mean(axis=1).astype(np.float32)
        feat["e_plateau"][start:stop] = e_plateau

        baseline = wf[:, :max(1, onset_samp - 50)]
        feat["baseline_mean"][start:stop] = baseline.mean(axis=1).astype(np.float32)
        feat["baseline_std"][start:stop] = baseline.std(axis=1).astype(np.float32)

        tail_0 = wf[:, -200:-100].mean(axis=1)
        tail_1 = wf[:, -100:].mean(axis=1)
        denom_us = np.float32((100 * args.dt_ns) / 1e3)
        feat["tail_slope_per_us"][start:stop] = ((tail_1 - tail_0) / denom_us).astype(np.float32)

        for ns, offs in zip(offsets_ns, offset_samples, strict=True):
            idx = min(T - 1, onset_samp + offs)
            q = wf[:, idx].astype(np.float32)
            name = f"q_{int(ns)}ns"
            feat[name][start:stop] = q
            with np.errstate(divide="ignore", invalid="ignore"):
                q_frac = np.where(e_plateau > 0, q / e_plateau, np.nan).astype(np.float32)
            feat[f"{name}_frac"][start:stop] = q_frac

        charge_tail = wf[:, onset_samp:]
        t10 = first_crossing_times_ns(charge_tail, e_plateau * 0.10, args.dt_ns)
        t30 = first_crossing_times_ns(charge_tail, e_plateau * 0.30, args.dt_ns)
        t50 = first_crossing_times_ns(charge_tail, e_plateau * 0.50, args.dt_ns)
        t90 = first_crossing_times_ns(charge_tail, e_plateau * 0.90, args.dt_ns)
        feat["t10_ns"][start:stop] = t10
        feat["t30_ns"][start:stop] = t30
        feat["t50_ns"][start:stop] = t50
        feat["t90_ns"][start:stop] = t90
        feat["rise_30_10_ns"][start:stop] = (t30 - t10).astype(np.float32)
        feat["rise_50_10_ns"][start:stop] = (t50 - t10).astype(np.float32)
        feat["rise_90_10_ns"][start:stop] = (t90 - t10).astype(np.float32)
        feat["rise_90_50_ns"][start:stop] = (t90 - t50).astype(np.float32)

        curr = np.diff(wf, axis=1, prepend=wf[:, :1])
        if args.smooth > 1:
            curr = uniform_filter1d(curr, size=args.smooth, axis=1)

        iwin = curr[:, s0:s1]
        i_max = iwin.max(axis=1)
        i_min = iwin.min(axis=1)
        i_argmax = np.argmax(iwin, axis=1).astype(np.float32)

        feat["i_max"][start:stop] = i_max.astype(np.float32)
        feat["i_min"][start:stop] = i_min.astype(np.float32)
        feat["i_max_time_ns"][start:stop] = ((s0 + i_argmax - onset_samp) * args.dt_ns).astype(np.float32)

        half = (i_max * 0.5)[:, None]
        hmask = iwin >= half
        has_hmask = hmask.any(axis=1)
        first = np.argmax(hmask, axis=1)
        last = hmask.shape[1] - 1 - np.argmax(hmask[:, ::-1], axis=1)
        i_fwhm = np.where(has_hmask, (last - first + 1) * args.dt_ns, np.nan)
        feat["i_fwhm_ns"][start:stop] = i_fwhm.astype(np.float32)

        ipos = np.clip(iwin, a_min=0.0, a_max=None)
        wsum = ipos.sum(axis=1)
        idx = np.arange(iwin.shape[1], dtype=np.float64)
        centroid_idx = np.where(wsum > 0, (ipos * idx).sum(axis=1) / wsum, np.nan)
        feat["i_centroid_ns"][start:stop] = ((s0 + centroid_idx - onset_samp) * args.dt_ns).astype(np.float32)

        i_area_0_200 = curr[:, w0:w1].sum(axis=1).astype(np.float32)
        i_area_200_600 = curr[:, w1:w2].sum(axis=1).astype(np.float32)
        i_area_600_1400 = curr[:, w2:w3].sum(axis=1).astype(np.float32)
        feat["i_area_0_200ns"][start:stop] = i_area_0_200
        feat["i_area_200_600ns"][start:stop] = i_area_200_600
        feat["i_area_600_1400ns"][start:stop] = i_area_600_1400

        i_area_total = i_area_0_200 + i_area_200_600 + i_area_600_1400
        with np.errstate(divide="ignore", invalid="ignore"):
            feat["i_prompt_frac_0_200"][start:stop] = np.where(i_area_total != 0, i_area_0_200 / i_area_total, np.nan)
            feat["i_mid_frac_200_600"][start:stop] = np.where(i_area_total != 0, i_area_200_600 / i_area_total, np.nan)
            feat["i_late_frac_600_1400"][start:stop] = np.where(i_area_total != 0, i_area_600_1400 / i_area_total, np.nan)
            feat["ae_plateau"][start:stop] = np.where(e_plateau > 0, i_max / e_plateau, np.nan).astype(np.float32)

        if args.energy_feature_method == "both":
            e_trap = compute_energy_trap_block(
                waveforms_block=wf,
                onset_samp=onset_samp,
                k=args.trap_k,
                l=args.trap_l,
                tau_samples=tau_samples,
            )
            feat["e_trap"][start:stop] = e_trap
            with np.errstate(divide="ignore", invalid="ignore"):
                feat["ae_trap"][start:stop] = np.where(e_trap > 0, i_max / e_trap, np.nan).astype(np.float32)

        if start == 0 or stop == N or ((start // batch_size) % 10 == 0):
            print(f"Processed events {start}:{stop} / {N}")

    pp_mask = raw_label == 1
    ae_plateau_median_pp = float(np.nanmedian(feat["ae_plateau"][pp_mask]))
    with np.errstate(divide="ignore", invalid="ignore"):
        feat["ae_plateau_norm"] = np.where(
            np.isfinite(feat["ae_plateau"]) & (ae_plateau_median_pp != 0.0),
            feat["ae_plateau"] / ae_plateau_median_pp,
            np.nan,
        ).astype(np.float32)

    ae_trap_median_pp = float("nan")
    if args.energy_feature_method == "both":
        ae_trap_median_pp = float(np.nanmedian(feat["ae_trap"][pp_mask]))
        with np.errstate(divide="ignore", invalid="ignore"):
            feat["ae_trap_norm"] = np.where(
                np.isfinite(feat["ae_trap"]) & (ae_trap_median_pp != 0.0),
                feat["ae_trap"] / ae_trap_median_pp,
                np.nan,
            ).astype(np.float32)

    feature_matrix = np.column_stack([feat[name] for name in feature_names]).astype(np.float32)
    np.savez_compressed(
        out_path,
        X=feature_matrix,
        feature_names=np.array(feature_names, dtype=object),
        raw_label=raw_label,
        label=label,
        event_id=event_id,
        edep_keV=edep_keV,
        metadata=np.array(
            [
                f"source_npz={npz_path}",
                f"N={N}",
                f"T={T}",
                f"dt_ns={args.dt_ns}",
                f"pretrigger_us={args.pretrigger_us}",
                f"energy_feature_method={args.energy_feature_method}",
                f"plateau_offset={args.plateau_offset}",
                f"smooth={args.smooth}",
                f"search_before={args.search_before}",
                f"search_after={args.search_after}",
                f"ae_plateau_median_pp={ae_plateau_median_pp:.8g}",
                f"ae_trap_median_pp={ae_trap_median_pp:.8g}",
            ],
            dtype=object,
        ),
    )

    pp_n = int((raw_label == 1).sum())
    co_n = int((raw_label == 0).sum())
    finite_ratio = float(np.isfinite(feature_matrix).sum() / feature_matrix.size)
    lines = [
        "ML Feature Extraction Summary",
        "=" * 60,
        f"Input dataset: {npz_path}",
        f"Output features: {out_path}",
        f"Events: {N}",
        f"Waveform shape: ({N}, {T})",
        f"Photopeak (raw_label=1): {pp_n}",
        f"Compton   (raw_label=0): {co_n}",
        f"Feature count: {len(feature_names)}",
        f"Finite-value ratio in X: {finite_ratio:.6%}",
        f"A/E plateau median on photopeak: {ae_plateau_median_pp:.8g}",
    ]
    if args.energy_feature_method == "both":
        lines.append(f"A/E trap median on photopeak: {ae_trap_median_pp:.8g}")
    lines.extend(
        [
            "",
            "Feature ranges (min / median / max):",
        ]
    )
    for idx, name in enumerate(feature_names):
        col = feature_matrix[:, idx]
        lines.append(
            f"  {name:24s} {np.nanmin(col): .6g} / {np.nanmedian(col): .6g} / {np.nanmax(col): .6g}"
        )

    summary_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote: {out_path}")
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
