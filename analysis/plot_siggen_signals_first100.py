#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import lfilter, resample_poly

try:
    import uproot
except ImportError:
    uproot = None

# Must match step_time_out in the siggen config file.
_SIGGEN_DT_NS = 5.0


@dataclass(frozen=True)
class Geometry:
    xtal_length_mm: float = 57.0
    bore_length_mm: float = 46.0

    @property
    def xtal_halfz_mm(self) -> float:
        return 0.5 * self.xtal_length_mm

    def z_g4_to_siggen(self, z_g4_mm: float) -> float:
        # Geant4 crystal is centered at z=0 with top surface at +L/2.
        # Siggen expects z in [0, L] with z=0 at the top surface.
        return self.xtal_halfz_mm - float(z_g4_mm)


def run_mjd_siggen(
    siggen_bin: Path,
    config_path: Path,
    x_mm: float,
    y_mm: float,
    z_mm: float,
    edep_keV: float,
) -> np.ndarray | None:
    payload = f"{x_mm:.6f} {y_mm:.6f} {z_mm:.6f} {edep_keV:.6f}\n"
    res = subprocess.run(
        [str(siggen_bin), str(config_path)],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    s = res.stdout.strip().split()
    if not s:
        return None
    return np.asarray([float(v) for v in s], dtype=np.float32)


def run_mjd_siggen_event(
    siggen_bin: Path,
    config_path: Path,
    hit_rows: list[tuple[float, float, float, float]],
    geom: Geometry,
) -> tuple[np.ndarray | None, int]:
    if not hit_rows:
        return None, 0
    payload = "".join(
        f"{x_mm:.6f} {y_mm:.6f} {geom.z_g4_to_siggen(z_mm):.6f} {edep_keV:.6f}\n"
        for x_mm, y_mm, z_mm, edep_keV in hit_rows
    )
    res = subprocess.run(
        [str(siggen_bin), str(config_path)],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return run_mjd_siggen_event_fallback(siggen_bin, config_path, hit_rows, geom)
    values = np.fromstring(res.stdout, sep=" ", dtype=np.float32)
    if values.size == 0 or values.size % len(hit_rows) != 0:
        return run_mjd_siggen_event_fallback(siggen_bin, config_path, hit_rows, geom)
    return values.reshape(len(hit_rows), -1).sum(axis=0, dtype=np.float32), 0


def run_mjd_siggen_event_fallback(
    siggen_bin: Path,
    config_path: Path,
    hit_rows: list[tuple[float, float, float, float]],
    geom: Geometry,
) -> tuple[np.ndarray | None, int]:
    wf_sum: np.ndarray | None = None
    n_fail = 0
    for x_g4, y_g4, z_g4, edep_keV in hit_rows:
        z_sig = geom.z_g4_to_siggen(z_g4)
        wf = run_mjd_siggen(siggen_bin, config_path, x_g4, y_g4, z_sig, edep_keV)
        if wf is None:
            n_fail += 1
            continue
        wf_sum = wf if wf_sum is None else (wf_sum + wf)
    return wf_sum, n_fail


def apply_preamp(wf_charge: np.ndarray, dt_ns: float, tau_us: float) -> np.ndarray:
    """Simulate charge-sensitive preamp output from a siggen charge signal.

    Steps:
      1. Differentiate Q(t) → I(t) (detector current).
      2. Apply first-order IIR decay with time constant tau_us:
           V[n] = I[n] + exp(-dt/tau) * V[n-1]
    This gives: flat baseline → rising edge → exponential tail.
    """
    I = np.diff(wf_charge.astype(np.float64), prepend=0.0)
    tau_samples = tau_us * 1e3 / dt_ns  # μs → ns → samples
    alpha = float(np.exp(-1.0 / tau_samples))
    # IIR: b=[1], a=[1, -alpha]  →  V[n] = I[n] + alpha*V[n-1]
    return lfilter([1.0], [1.0, -alpha], I).astype(np.float32)


def read_root_arrays(root_path: Path, entry_stop: int | None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if uproot is not None:
        with uproot.open(root_path) as f:
            events = f["events"].arrays(
                ["event_id", "E_dep_truth", "raw_label"],
                entry_start=0,
                entry_stop=entry_stop,
                library="np",
            )
            hits = f["hits"].arrays(
                ["event_id", "x_mm", "y_mm", "z_mm", "edep_keV"],
                library="np",
            )
        return events, hits

    import ROOT

    f = ROOT.TFile.Open(str(root_path))
    if not f or f.IsZombie():
        raise SystemExit(f"Could not open ROOT file: {root_path}")

    events_tree = f.Get("events")
    hits_tree = f.Get("hits")
    if not events_tree or not hits_tree:
        raise SystemExit(f"Missing events or hits tree in: {root_path}")

    n_events = events_tree.GetEntries() if entry_stop is None else min(entry_stop, events_tree.GetEntries())
    event_id: list[int] = []
    edep_truth: list[float] = []
    raw_label: list[int] = []
    for i, row in enumerate(events_tree):
        if i >= n_events:
            break
        event_id.append(int(row.event_id))
        edep_truth.append(float(row.E_dep_truth))
        raw_label.append(int(row.raw_label))

    hit_event_id: list[int] = []
    x_mm: list[float] = []
    y_mm: list[float] = []
    z_mm: list[float] = []
    edep_keV: list[float] = []
    for row in hits_tree:
        hit_event_id.append(int(row.event_id))
        x_mm.append(float(row.x_mm))
        y_mm.append(float(row.y_mm))
        z_mm.append(float(row.z_mm))
        edep_keV.append(float(row.edep_keV))

    f.Close()
    return (
        {
            "event_id": np.asarray(event_id, dtype=np.int32),
            "E_dep_truth": np.asarray(edep_truth, dtype=np.float32),
            "raw_label": np.asarray(raw_label, dtype=np.int32),
        },
        {
            "event_id": np.asarray(hit_event_id, dtype=np.int32),
            "x_mm": np.asarray(x_mm, dtype=np.float32),
            "y_mm": np.asarray(y_mm, dtype=np.float32),
            "z_mm": np.asarray(z_mm, dtype=np.float32),
            "edep_keV": np.asarray(edep_keV, dtype=np.float32),
        },
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="output/sim.root", help="Input Geant4 ROOT file (events + hits trees).")
    p.add_argument("--n-events", type=int, default=-1, help="Number of events to process. -1 = all (default).")
    p.add_argument("--outdir", default="output/siggen_waveforms", help="Directory for outputs (PNGs + waveforms.npz).")
    p.add_argument("--edep-min-kev", type=float, default=None, help="Keep only events with E_dep_truth >= this value.")
    p.add_argument("--edep-max-kev", type=float, default=None, help="Keep only events with E_dep_truth <= this value.")
    p.add_argument(
        "--force-label",
        type=int,
        choices=[0, 1],
        default=None,
        help="Override binary labels in the output NPZ. Useful for source-matched datasets.",
    )
    p.add_argument("--source-name", default="", help="Optional source name stored in the output NPZ.")
    p.add_argument("--siggen-bin", default="siggen/icpc_siggen/mjd_siggen", help="Path to mjd_siggen binary.")
    p.add_argument("--siggen-config", default="siggen/GC5019_coax_20us.config", help="Siggen config file.")
    p.add_argument("--dt-ns", type=float, default=4.0, help="Output sample spacing (ns). Siggen native is 5 ns; resampling is applied automatically (default: 4 = 250 MSPS).")
    p.add_argument(
        "--baseline-bins",
        type=int,
        default=50,
        help="Ignored (baseline is forced to 0 for siggen charge signals).",
    )
    p.add_argument("--min-step-edep-kev", type=float, default=0.0, help="Ignore hit-steps below this edep (keV).")
    p.add_argument(
        "--preamp-tau-us",
        type=float,
        default=150.0,
        help="Charge-sensitive preamp feedback RC decay constant (μs). Set 0 to disable preamp filter.",
    )
    p.add_argument(
        "--onset-threshold",
        type=float,
        default=20.0,
        help="Amplitude threshold (arb.) on the preamp output for onset detection (default: 20).",
    )
    p.add_argument(
        "--pretrigger-us",
        type=float,
        default=6.0,
        help="Pre-trigger flat baseline duration kept before onset (μs, default: 6).",
    )
    p.add_argument(
        "--post-onset-us",
        type=float,
        default=5.0,
        help="Duration of tail to keep after onset (μs, default: 5).",
    )
    p.add_argument(
        "--total-window-us",
        type=float,
        default=35.0,
        help="Total preamp-input window (μs) before onset windowing. Pads siggen output so "
             "enough signal is available for onset + post_onset_us. 0 = raw siggen length only.",
    )
    p.add_argument(
        "--noise-sigma",
        type=float,
        default=2.0,
        help="Gaussian noise std added to the full waveform (baseline + rising edge + tail). "
             "Set 0 to disable (default: 2.0).",
    )
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible noise (default: None).")
    p.add_argument(
        "--write-individual",
        action="store_true",
        help="Write one PNG per event (recommended for inspection).",
    )
    p.add_argument(
        "--uncompressed",
        action="store_true",
        help="Write NPZ without compression. This is much more memory-safe for large production datasets.",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print progress every N selected events. 0 disables progress prints.",
    )
    p.add_argument(
        "--max-plot-waveforms",
        type=int,
        default=1000,
        help="Maximum number of waveforms used in the overlay diagnostic plot.",
    )
    return p.parse_args()


def estimate_baseline(wf: np.ndarray, baseline_bins: int) -> tuple[float, float]:
    # For siggen charge signals, the waveform starts at 0 by construction, so use a fixed baseline.
    _ = wf
    _ = baseline_bins
    return 0.0, 0.0


def main() -> None:
    args = parse_args()
    root_path = Path(args.root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    proj = Path(__file__).resolve().parents[1]
    siggen_bin = (proj / args.siggen_bin).resolve()
    siggen_cfg = (proj / args.siggen_config).resolve()
    if not siggen_bin.exists():
        raise SystemExit(f"Missing mjd_siggen binary: {siggen_bin}")
    if not siggen_cfg.exists():
        raise SystemExit(f"Missing siggen config: {siggen_cfg}")

    rng = np.random.default_rng(args.seed)
    geom = Geometry()

    entry_stop = None if args.n_events < 0 else int(args.n_events)
    ev, h = read_root_arrays(root_path, entry_stop)
    event_ids = np.asarray(ev["event_id"], dtype=np.int32)
    edeps = np.asarray(ev["E_dep_truth"], dtype=np.float32)
    raw_labels = np.asarray(ev["raw_label"], dtype=np.int32)
    keep = np.ones(len(event_ids), dtype=bool)
    if args.edep_min_kev is not None:
        keep &= edeps >= float(args.edep_min_kev)
    if args.edep_max_kev is not None:
        keep &= edeps <= float(args.edep_max_kev)
    event_ids = event_ids[keep]
    edeps = edeps[keep]
    raw_labels = raw_labels[keep]
    if len(event_ids) == 0:
        raise SystemExit("No events found (is the file empty or filtered too hard?)")

    h_eid = np.asarray(h["event_id"], dtype=np.int32)
    mask = np.isin(h_eid, event_ids)
    if args.min_step_edep_kev > 0:
        mask &= np.asarray(h["edep_keV"], dtype=np.float32) >= float(args.min_step_edep_kev)

    hx = np.asarray(h["x_mm"], dtype=np.float32)[mask]
    hy = np.asarray(h["y_mm"], dtype=np.float32)[mask]
    hz = np.asarray(h["z_mm"], dtype=np.float32)[mask]
    he = np.asarray(h["edep_keV"], dtype=np.float32)[mask]
    heid = h_eid[mask]

    # Group hits by event_id (simple Python grouping; small n-events).
    hits_by_event: dict[int, list[tuple[float, float, float, float]]] = {int(eid): [] for eid in event_ids.tolist()}
    for x, y, z, e, eid in zip(hx, hy, hz, he, heid):
        hits_by_event[int(eid)].append((float(x), float(y), float(z), float(e)))

    _RAW_LABEL_NAMES = {0: "Compton", 1: "Photopeak", 2: "SingleEscape", 3: "DoubleEscape"}

    dt_ns = float(args.dt_ns)
    pre_samps = int(round(args.pretrigger_us * 1e3 / dt_ns))
    post_samps = int(round(args.post_onset_us * 1e3 / dt_ns))
    n_samples = pre_samps + post_samps

    max_events = len(event_ids)
    waveforms_arr = np.empty((max_events, n_samples), dtype=np.float32)
    wave_event_ids = np.empty(max_events, dtype=np.int32)
    wave_edep_truth = np.empty(max_events, dtype=np.float32)
    wave_nhits = np.empty(max_events, dtype=np.int32)
    wave_fail = np.empty(max_events, dtype=np.int32)
    wave_raw_labels = np.empty(max_events, dtype=np.int32)
    plot_waveforms: list[np.ndarray] = []
    plot_event_ids: list[int] = []
    plot_edep_truth: list[float] = []
    plot_nhits: list[int] = []
    plot_fail: list[int] = []
    plot_labels: list[str] = []
    n_written = 0
    summary_path = outdir / "summary.txt"

    with summary_path.open("w", encoding="utf-8") as summary_f:
        for i, (eid, edep_truth, raw_lbl) in enumerate(zip(event_ids, edeps, raw_labels)):
            if args.progress_every > 0 and i > 0 and i % args.progress_every == 0:
                print(f"processed selected events: {i}/{max_events}; waveforms written: {n_written}", flush=True)

            eid_i = int(eid)
            rows = hits_by_event.get(eid_i, [])
            if not rows:
                continue

            wf_sum, n_fail = run_mjd_siggen_event(siggen_bin, siggen_cfg, rows, geom)
            if wf_sum is None:
                continue

            # --- Resample from siggen native dt to target dt_ns ---
            if dt_ns != _SIGGEN_DT_NS:
                ratio = Fraction(_SIGGEN_DT_NS / dt_ns).limit_denominator(1000)
                wf_sum = resample_poly(wf_sum, ratio.numerator, ratio.denominator).astype(np.float32)

            # --- Pre-trigger padding + optional zero-extension for decay tail ---
            wf_padded = np.concatenate([np.zeros(pre_samps, dtype=np.float32), wf_sum])

            if args.total_window_us > 0.0:
                total_samps = int(round(args.total_window_us * 1e3 / dt_ns)) + pre_samps
                if total_samps > len(wf_padded):
                    wf_padded = np.concatenate(
                        [wf_padded, np.full(total_samps - len(wf_padded), wf_padded[-1], dtype=np.float32)]
                    )

            # --- Preamp filter ---
            if args.preamp_tau_us > 0.0:
                wf_out = apply_preamp(wf_padded, dt_ns, args.preamp_tau_us)
            else:
                wf_out = wf_padded

            # --- Onset detection and windowing ---
            # Output layout: [pretrigger_us flat baseline | rising edge (onset at threshold) | post_onset_us tail]
            onset_idxs = np.where(wf_out >= args.onset_threshold)[0]
            if len(onset_idxs) == 0:
                continue
            onset_idx = int(onset_idxs[0])
            w_start = onset_idx - pre_samps
            w_stop = onset_idx + post_samps
            if w_start < 0:
                wf_win = np.concatenate([np.zeros(-w_start, dtype=np.float32), wf_out[:w_stop]])
            elif w_stop > len(wf_out):
                wf_win = np.concatenate([wf_out[w_start:], np.zeros(w_stop - len(wf_out), dtype=np.float32)])
            else:
                wf_win = wf_out[w_start:w_stop]
            if len(wf_win) != n_samples:
                wf_fixed = np.zeros(n_samples, dtype=np.float32)
                n_copy = min(n_samples, len(wf_win))
                wf_fixed[:n_copy] = wf_win[:n_copy]
                wf_win = wf_fixed

            if args.noise_sigma > 0.0:
                wf_win = wf_win + rng.normal(0.0, args.noise_sigma, size=wf_win.shape).astype(np.float32)

            lbl_str = _RAW_LABEL_NAMES.get(int(raw_lbl), f"unknown({raw_lbl})")
            waveforms_arr[n_written] = wf_win
            wave_event_ids[n_written] = eid_i
            wave_edep_truth[n_written] = float(edep_truth)
            wave_nhits[n_written] = len(rows)
            wave_fail[n_written] = n_fail
            wave_raw_labels[n_written] = int(raw_lbl)
            if len(plot_waveforms) < max(0, args.max_plot_waveforms):
                plot_waveforms.append(wf_win.copy())
                plot_event_ids.append(eid_i)
                plot_edep_truth.append(float(edep_truth))
                plot_nhits.append(len(rows))
                plot_fail.append(n_fail)
                plot_labels.append(lbl_str)
            summary_f.write(
                f"i={i:03d} event_id={eid_i} label={lbl_str} nhits={len(rows)} n_siggen_fail={n_fail} "
                f"E_dep_truth_keV={float(edep_truth):.3f} onset_ns={onset_idx * dt_ns:.1f} "
                f"wf_max={float(np.max(wf_win)):.3f}\n"
            )
            n_written += 1

    if n_written == 0:
        raise SystemExit("No waveforms generated (no hits reached onset threshold?)")
    print(f"finished conversion: waveforms written {n_written}/{max_events}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Onset is always at pretrigger_us into the windowed waveform.
    n = n_written
    onset_us = args.pretrigger_us
    t_us = np.arange(n_samples, dtype=np.float32) * dt_ns / 1e3

    # Overlay plot (all waveforms)
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(1, 1, 1)
    for wf in plot_waveforms:
        ax.plot(t_us[: len(wf)], wf, lw=0.7, alpha=0.25, color="tab:blue")
    ax.axvline(onset_us, color="tab:red", lw=1.2, ls="--", alpha=0.7, label=f"onset ({onset_us:.0f} μs)")
    preamp_label = f"  +preamp τ={args.preamp_tau_us:.0f} μs" if args.preamp_tau_us > 0 else ""
    ax.set_title(
        f"Siggen Signals (Summed Hits){preamp_label} — "
        f"window: {args.pretrigger_us:.0f} μs baseline + {args.post_onset_us:.0f} μs tail  "
        f"(n={n}, plotted={len(plot_waveforms)})"
    )
    ax.set_xlabel("Time (μs)")
    ax.set_ylabel("Amplitude (arb.)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "siggen_first100_overlay.png", dpi=200)
    plt.close(fig)

    # Grid plot — small thumbnails; keep it for at-a-glance checks.
    n_grid = min(100, len(plot_waveforms))
    ncol = 10
    nrow = int(np.ceil(n_grid / ncol))
    fig = plt.figure(figsize=(18, 2.0 * nrow))
    for k in range(n_grid):
        ax = fig.add_subplot(nrow, ncol, k + 1)
        wf = plot_waveforms[k]
        ax.plot(t_us[: len(wf)], wf, lw=0.8, color="black")
        ax.axvline(onset_us, color="tab:red", lw=0.6, ls="--", alpha=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{plot_event_ids[k]}\n{plot_labels[k]}", fontsize=7)
    fig.suptitle(
        f"Siggen Signals — {args.pretrigger_us:.0f} μs baseline + {args.post_onset_us:.0f} μs tail",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(outdir / "siggen_first100_grid.png", dpi=200)
    plt.close(fig)

    if args.write_individual:
        ind_dir = outdir / "individual"
        ind_dir.mkdir(parents=True, exist_ok=True)
        for k in range(n_grid):
            wf = plot_waveforms[k]
            t_wf = np.arange(len(wf), dtype=np.float32) * dt_ns / 1e3  # μs

            fig, ax = plt.subplots(figsize=(11.5, 4.5))
            ax.plot(t_wf, wf, lw=1.2, color="tab:blue", label="preamp signal")
            ax.axvline(onset_us, color="tab:red", lw=1.2, ls="--", alpha=0.85,
                       label=f"onset ({onset_us:.0f} μs)")
            ax.axhline(0.0, color="gray", lw=0.7, ls="--")
            ax.set_title(
                f"event_id={plot_event_ids[k]}  [{plot_labels[k]}]  "
                f"E_dep_truth={plot_edep_truth[k]:.1f} keV  "
                f"nhits={plot_nhits[k]}  siggen_fail={plot_fail[k]}\n"
                f"window: {args.pretrigger_us:.0f} μs baseline + {args.post_onset_us:.0f} μs tail"
            )
            ax.set_xlabel("Time (μs)")
            ax.set_ylabel("Amplitude (arb.)")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right", fontsize=9)
            fig.tight_layout()
            fig.savefig(ind_dir / f"siggen_event_{plot_event_ids[k]:06d}.png", dpi=180)
            plt.close(fig)

    # Save waveform dataset.
    # waveforms : float32 (N, n_samples)  — 4 ns/sample, 6 μs baseline + rising edge + 5 μs tail
    #                                       Gaussian noise σ=noise_sigma added to full waveform
    # raw_label : int32  (N,)             — 0=Compton, 1=Photopeak, 2=SingleEscape, 3=DoubleEscape
    # label     : int32  (N,)             — binary: 1=Photopeak, 0=other
    # event_id  : int32  (N,)
    # edep_keV  : float32 (N,)
    npz_path = outdir / "waveforms.npz"
    wf_arr = waveforms_arr[:n_written]
    raw_lbl_arr = wave_raw_labels[:n_written]
    save_npz = np.savez if args.uncompressed else np.savez_compressed
    save_npz(
        npz_path,
        waveforms=wf_arr,
        raw_label=raw_lbl_arr,
        label=(
            np.full(len(raw_lbl_arr), int(args.force_label), dtype=np.int32)
            if args.force_label is not None
            else (raw_lbl_arr == 1).astype(np.int32)
        ),
        event_id=wave_event_ids[:n_written],
        edep_keV=wave_edep_truth[:n_written],
        source=np.full(len(raw_lbl_arr), args.source_name, dtype="U16"),
    )

    print(f"Wrote: {outdir/'siggen_first100_overlay.png'}")
    print(f"Wrote: {outdir/'siggen_first100_grid.png'}")
    print(f"Wrote: {outdir/'summary.txt'}")
    print(f"Wrote: {npz_path}  shape={wf_arr.shape}  dtype=float32")
    if args.write_individual:
        print(f"Wrote individual PNGs under: {outdir/'individual'}")


if __name__ == "__main__":
    main()
