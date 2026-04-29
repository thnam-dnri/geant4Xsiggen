#!/usr/bin/env python3
"""
Preprocess siggen charge waveforms into compact 1D-CNN inputs.

The transformation is intentionally deployment-minded:
  - event-by-event baseline subtraction
  - amplitude normalization by plateau charge
  - integer-sample alignment on t50 from the extracted feature table
  - fixed crop around the rising edge
  - average-pool downsampling
  - optional current channel from the normalized charge crop
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--waveforms",
        default="output/energy_matched_661kev_prod/waveforms_cs137_300k_co60_70m_balanced_660_665.npz",
    )
    p.add_argument(
        "--features",
        default="output/ml_features/energy_matched_661kev_prod_660_665_features.npz",
    )
    p.add_argument("--out", default="output/cnn_inputs/energy_matched_661kev_prod_t50_crop512_ds2_2ch.npz")
    p.add_argument("--dt-ns", type=float, default=4.0)
    p.add_argument("--pretrigger-us", type=float, default=6.0)
    p.add_argument("--baseline-samples", type=int, default=1200)
    p.add_argument("--plateau-offset", type=int, default=650)
    p.add_argument("--crop-pre", type=int, default=160, help="Samples before t50 at the original sampling rate.")
    p.add_argument("--crop-post", type=int, default=352, help="Samples after t50 at the original sampling rate.")
    p.add_argument("--downsample", type=int, default=2)
    p.add_argument("--channels", choices=["charge", "charge_current"], default="charge_current")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--clip-low", type=float, default=-0.05)
    p.add_argument("--clip-high", type=float, default=1.20)
    return p.parse_args()


def feature_column(features: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    names = np.asarray(features["feature_names"]).astype(str)
    matches = np.flatnonzero(names == name)
    if len(matches) != 1:
        raise KeyError(f"Expected exactly one feature named {name!r}, found {len(matches)}.")
    return features["X"][:, int(matches[0])]


def crop_with_zero_padding(wf: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    n, total = wf.shape
    out = np.zeros((n, length), dtype=np.float32)
    for row, start in enumerate(starts):
        src0 = max(0, int(start))
        src1 = min(total, int(start) + length)
        if src1 <= src0:
            continue
        dst0 = src0 - int(start)
        dst1 = dst0 + (src1 - src0)
        out[row, dst0:dst1] = wf[row, src0:src1]
    return out


def average_pool_1d(x: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return x
    usable = (x.shape[1] // factor) * factor
    return x[:, :usable].reshape(x.shape[0], usable // factor, factor).mean(axis=2)


def main() -> None:
    args = parse_args()
    if args.crop_pre <= 0 or args.crop_post <= 0:
        raise ValueError("--crop-pre and --crop-post must be positive.")
    if args.downsample <= 0:
        raise ValueError("--downsample must be positive.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wf_data = np.load(args.waveforms, mmap_mode="r")
    feat_data = np.load(args.features, allow_pickle=True)
    waveforms = wf_data["waveforms"]
    labels = wf_data["label"].astype(np.int32)
    raw_label = wf_data["raw_label"].astype(np.int32)
    event_id = wf_data["event_id"].astype(np.int64)
    edep_kev = wf_data["edep_keV"].astype(np.float32)

    if len(waveforms) != len(labels) or len(waveforms) != len(feat_data["X"]):
        raise ValueError("Waveform and feature tables have different event counts.")
    if "event_id" in feat_data and not np.array_equal(event_id, feat_data["event_id"].astype(np.int64)):
        raise ValueError("Waveform and feature event_id arrays are not aligned.")

    n_events, n_samples = waveforms.shape
    onset = int(round(args.pretrigger_us * 1e3 / args.dt_ns))
    crop_len = args.crop_pre + args.crop_post
    out_len = crop_len // args.downsample
    if crop_len % args.downsample != 0:
        raise ValueError("Crop length must be divisible by --downsample.")
    n_channels = 2 if args.channels == "charge_current" else 1

    t50_ns = feature_column(feat_data, "t50_ns").astype(np.float32)
    x = np.empty((n_events, out_len, n_channels), dtype=np.float32)
    t50_sample = np.rint(onset + t50_ns / args.dt_ns).astype(np.int32)

    print(
        f"Input: {args.waveforms} | waveforms={waveforms.shape}\n"
        f"Output: {out_path} | X=({n_events}, {out_len}, {n_channels})\n"
        f"Align=t50, crop={crop_len} samples, downsample={args.downsample}, channels={args.channels}"
    )

    for start in range(0, n_events, args.batch_size):
        stop = min(start + args.batch_size, n_events)
        wf = waveforms[start:stop].astype(np.float32, copy=True)

        baseline_end = min(args.baseline_samples, max(1, onset - 50), n_samples)
        baseline = wf[:, :baseline_end].mean(axis=1, keepdims=True)
        wf -= baseline

        plateau_start = min(n_samples - 1, onset + args.plateau_offset)
        amp = wf[:, plateau_start:].mean(axis=1)
        good_amp = np.isfinite(amp) & (amp > 0)
        amp = np.where(good_amp, amp, np.nan).astype(np.float32)
        wf = wf / amp[:, None]
        wf = np.nan_to_num(wf, nan=0.0, posinf=0.0, neginf=0.0)

        starts = t50_sample[start:stop] - args.crop_pre
        charge = crop_with_zero_padding(wf, starts, crop_len)
        charge = np.clip(charge, args.clip_low, args.clip_high)
        charge_ds = average_pool_1d(charge, args.downsample)
        x[start:stop, :, 0] = charge_ds

        if args.channels == "charge_current":
            current = np.diff(charge, axis=1, prepend=charge[:, :1])
            current_ds = average_pool_1d(current, args.downsample)
            x[start:stop, :, 1] = current_ds

        if start == 0 or stop == n_events or (start // args.batch_size) % 10 == 0:
            print(f"  processed {stop}/{n_events}")

    metadata = np.asarray(
        [
            f"waveforms={args.waveforms}",
            f"features={args.features}",
            f"dt_ns={args.dt_ns}",
            f"align=t50_ns",
            f"crop_pre_samples={args.crop_pre}",
            f"crop_post_samples={args.crop_post}",
            f"downsample={args.downsample}",
            f"channels={args.channels}",
            f"clip=[{args.clip_low},{args.clip_high}]",
        ],
        dtype=object,
    )
    np.savez_compressed(
        out_path,
        X=x,
        label=labels,
        raw_label=raw_label,
        event_id=event_id,
        edep_keV=edep_kev,
        t50_ns=t50_ns,
        metadata=metadata,
    )
    print(f"Wrote: {out_path} ({out_path.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
