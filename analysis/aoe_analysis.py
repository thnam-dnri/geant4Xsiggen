#!/usr/bin/env python3
"""
A/E pulse-shape discrimination analysis on siggen waveforms.

Two independent signal-processing paths:

  ENERGY PATH (selectable):
    1) plateau (default):
       Siggen charge signals plateau after the rising-edge overshoot settles.
       E_reco = mean(wf[onset + plateau_offset:])
    2) trap:
       PZC + trapezoidal filter energy estimator.

  A/E PATH (raw waveform, no filter):
    Same charge waveform → derivative (current) → short smoothing → peak in rising-edge window → A.

  A/E = A / E_reco  discriminates SSE (high A/E) from MSE (low A/E).

For Cs-137 in Ge:
  - Compton continuum events are mostly SSE → high A/E.
  - Photopeak events are mostly MSE (multiple Compton scatters) → lower A/E.

Outputs (all in --outdir):
  aoe_scatter.png       — A/E vs E_reco scatter, colored by true label
  aoe_distribution.png  — normalized A/E histograms (photopeak vs Compton)
  aoe_distribution_methods.png — plateau-vs-trap A/E distributions (when --energy-method=both)
  energy_spectrum.png   — energy spectrum before and after A/E cut
  aoe_efficiency.png    — survival vs cut + ROC curve
  aoe_summary.txt       — cut efficiency table
  energy_method_compare.txt — method-by-method A/E comparison (when --energy-method=both)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d


# ── ENERGY PATH: plateau mean ─────────────────────────────────────────────────

def compute_energy_plateau(
    waveforms: np.ndarray,
    plateau_start: int,
    batch_size: int,
) -> np.ndarray:
    """Energy path: mean of the plateau tail after the rising-edge overshoot settles.

    plateau_start = onset_samp + plateau_offset  (caller computes this).
    Returns E_reco (N,) float32.
    """
    n_events = waveforms.shape[0]
    e_reco = np.empty(n_events, dtype=np.float32)

    for start in range(0, n_events, batch_size):
        stop = min(start + batch_size, n_events)
        e_reco[start:stop] = waveforms[start:stop, plateau_start:].mean(axis=1)

    return e_reco


def compute_energy_trap(
    waveforms: np.ndarray,
    onset_samp: int,
    k: int,
    l: int,
    tau_samples: float,
    batch_size: int,
) -> np.ndarray:
    """Energy path: PZC + trapezoidal filter, then take post-onset maximum."""
    n_events = waveforms.shape[0]
    e_reco = np.empty(n_events, dtype=np.float32)
    alpha = float(np.exp(-1.0 / tau_samples))

    for start in range(0, n_events, batch_size):
        stop = min(start + batch_size, n_events)
        v = waveforms[start:stop].astype(np.float64, copy=False)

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
        e_reco[start:stop] = trap[:, onset_samp:].max(axis=1).astype(np.float32)

    return e_reco


# ── A/E PATH: raw waveform, no filter ────────────────────────────────────────

def compute_amplitude(
    waveforms: np.ndarray,
    onset_samp: int,
    current_smooth: int,
    search_before: int,
    search_after: int,
    batch_size: int,
) -> np.ndarray:
    """A/E path: raw preamp waveform → derivative (current) → smoothing → peak → A.

    No trapezoidal filter is applied. Uses the same raw waveform as the energy path.

    Returns A (N,) float32.
    """
    n_events = waveforms.shape[0]
    amplitude = np.empty(n_events, dtype=np.float32)
    s0 = max(0, onset_samp - search_before)
    s1 = min(waveforms.shape[1], onset_samp + search_after)

    for start in range(0, n_events, batch_size):
        stop = min(start + batch_size, n_events)
        wf = waveforms[start:stop]
        curr = np.diff(wf.astype(np.float64, copy=False), axis=1, prepend=wf[:, :1])
        if current_smooth > 1:
            curr = uniform_filter1d(curr, size=current_smooth, axis=1)
        amplitude[start:stop] = curr[:, s0:s1].max(axis=1).astype(np.float32)

    return amplitude


def compute_aoe_metrics(
    amplitude: np.ndarray,
    energy: np.ndarray,
    pp_mask: np.ndarray,
    co_mask: np.ndarray,
    forced_cut: float | None,
) -> dict[str, np.ndarray | float]:
    with np.errstate(divide="ignore", invalid="ignore"):
        aoe = np.where(energy > 0, amplitude / energy, 0.0).astype(np.float32)

    aoe_pp_median = float(np.median(aoe[pp_mask]))
    if not np.isfinite(aoe_pp_median) or aoe_pp_median == 0.0:
        raise ValueError("Invalid photopeak A/E median (non-finite or zero), cannot normalize A/E.")

    aoe_norm = aoe / aoe_pp_median
    cut = float(forced_cut) if forced_cut is not None else float(np.percentile(aoe_norm[pp_mask], 10.0))
    sse_mask = aoe_norm > cut

    pp_eff = float(pp_mask[sse_mask].sum() / pp_mask.sum())
    co_surv = float(co_mask[sse_mask].sum() / co_mask.sum())

    return {
        "AoE": aoe,
        "AoE_norm": aoe_norm,
        "cut": cut,
        "aoe_pp_median": aoe_pp_median,
        "sse_mask": sse_mask,
        "pp_eff": pp_eff,
        "co_surv": co_surv,
        "pp_rej": 1.0 - pp_eff,
        "co_rej": 1.0 - co_surv,
    }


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
    bytes_per_event = 10 * n_samples * np.dtype(np.float64).itemsize
    auto_bs = bytes_budget // bytes_per_event
    auto_bs = max(64, auto_bs)
    auto_bs = (auto_bs // 64) * 64
    auto_bs = min(auto_bs, 4096, n_events)
    return max(1, auto_bs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz",      default="output/siggen_waveforms/waveforms.npz")
    p.add_argument("--outdir",   default="output/aoe_analysis")
    p.add_argument("--pretrigger-us", type=float, default=6.0,
                   help="Pre-trigger flat-baseline duration (μs), must match waveform generation.")
    p.add_argument("--dt-ns",    type=float, default=4.0)
    p.add_argument("--smooth",   type=int,   default=10,
                   help="Uniform-filter half-width (samples) applied to current before peak search.")
    p.add_argument("--search-before", type=int, default=100,
                   help="Samples before onset to include in current-peak search.")
    p.add_argument("--search-after",  type=int, default=800,
                   help="Samples after onset to include in current-peak search.")
    p.add_argument("--energy-method", choices=["plateau", "trap", "both"], default="plateau",
                   help="Energy estimator for A/E: plateau (default), trap, or both (writes comparison file).")
    p.add_argument("--plateau-offset", type=int, default=650,
                   help="Samples after onset to start the plateau mean (default 650 = 2.6 μs at 4 ns/sample).")
    p.add_argument("--trap-k", type=int, default=750,
                   help="Trapezoidal filter rise/pulse-shaping time (samples, default 750 = 3 μs at 4 ns/sample).")
    p.add_argument("--trap-l", type=int, default=200,
                   help="Trapezoidal filter flat-top (samples, default 200 = 0.8 μs at 4 ns/sample).")
    p.add_argument("--preamp-tau-us", type=float, default=150.0,
                   help="Preamp decay constant (μs) used in trap PZC path.")
    p.add_argument("--batch-size", type=int, default=0,
                   help="Number of waveforms processed per batch. 0 = auto-size from --max-work-mem-mb.")
    p.add_argument("--max-work-mem-mb", type=int, default=768,
                   help="Approximate memory budget for intermediate working arrays (MB) when --batch-size=0.")
    p.add_argument("--aoe-cut",  type=float, default=None,
                   help="Normalized A/E lower-cut value. Default: auto (90%% photopeak efficiency).")
    p.add_argument("--upper-cut", type=float, default=1.2,
                   help="Normalized A/E upper-cut value: reject events with A/E_norm > this (default 1.2).")
    p.add_argument("--ebins",    type=int,   default=400,
                   help="Number of bins for the energy-spectrum histogram.")
    p.add_argument("--emin",     type=float, default=0.0)
    p.add_argument("--emax",     type=float, default=700.0)
    return p.parse_args()


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    npz    = Path(args.npz)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ── load data ─────────────────────────────────────────────────────────────
    data       = np.load(npz)
    waveforms  = data["waveforms"]          # (N, T) float32
    raw_label  = data["raw_label"]          # int32
    edep_truth = data["edep_keV"]           # float32 (truth, for reference)

    pp_mask = raw_label == 1
    co_mask = raw_label == 0
    N       = len(waveforms)

    onset_samp = int(round(args.pretrigger_us * 1e3 / args.dt_ns))
    if onset_samp < 0 or onset_samp >= waveforms.shape[1]:
        raise ValueError(
            f"Invalid onset sample {onset_samp} for waveform length {waveforms.shape[1]}. "
            "Check --pretrigger-us and --dt-ns."
        )

    if args.search_after <= 0:
        raise ValueError("--search-after must be > 0.")
    if args.energy_method in ("plateau", "both"):
        plateau_start = onset_samp + args.plateau_offset
        if plateau_start >= waveforms.shape[1]:
            raise ValueError(
                f"plateau_start={plateau_start} (onset {onset_samp} + offset {args.plateau_offset}) "
                f">= waveform length {waveforms.shape[1]}. Reduce --plateau-offset."
            )
    else:
        plateau_start = None
    if args.energy_method in ("trap", "both"):
        if args.trap_k <= 0:
            raise ValueError("--trap-k must be > 0.")
        if args.trap_l < 0:
            raise ValueError("--trap-l must be >= 0.")
        if 2 * args.trap_k + args.trap_l >= waveforms.shape[1]:
            raise ValueError(
                f"Invalid trapezoid params: 2*k+l={2 * args.trap_k + args.trap_l} must be "
                f"< waveform length {waveforms.shape[1]}."
            )
    if pp_mask.sum() == 0 or co_mask.sum() == 0:
        raise ValueError("Dataset must contain both photopeak (raw_label=1) and Compton (raw_label=0) events.")

    batch_size = choose_batch_size(
        explicit_batch_size=args.batch_size,
        max_work_mem_mb=args.max_work_mem_mb,
        n_samples=waveforms.shape[1],
        n_events=N,
    )
    print(
        "Batch processing: "
        f"batch_size={batch_size} events "
        f"(input waveforms: {waveforms.nbytes / 1024**3:.2f} GiB)"
    )

    # ── A/E PATH: raw waveform, no filter ────────────────────────────────────
    print(f"A/E path — raw waveform derivative: "
          f"smooth={args.smooth} samp, "
          f"window=[onset-{args.search_before}, onset+{args.search_after}] samp")
    A = compute_amplitude(
        waveforms, onset_samp,
        current_smooth=args.smooth,
        search_before=args.search_before,
        search_after=args.search_after,
        batch_size=batch_size,
    )

    energy_results: dict[str, np.ndarray] = {}
    if args.energy_method in ("plateau", "both"):
        assert plateau_start is not None
        print(f"Energy path (plateau) — averaging wf[{plateau_start}:] "
              f"(onset+{args.plateau_offset} = onset + {args.plateau_offset*args.dt_ns/1e3:.2f} μs)")
        energy_results["plateau"] = compute_energy_plateau(waveforms, plateau_start, batch_size=batch_size)

    if args.energy_method in ("trap", "both"):
        tau_samples = args.preamp_tau_us * 1e3 / args.dt_ns
        print(f"Energy path (trap) — k={args.trap_k} samp ({args.trap_k*args.dt_ns/1e3:.2f} μs), "
              f"l={args.trap_l} samp ({args.trap_l*args.dt_ns/1e3:.2f} μs), τ_PZC={args.preamp_tau_us} μs")
        energy_results["trap"] = compute_energy_trap(
            waveforms=waveforms,
            onset_samp=onset_samp,
            k=args.trap_k,
            l=args.trap_l,
            tau_samples=tau_samples,
            batch_size=batch_size,
        )

    primary_method = args.energy_method if args.energy_method in ("plateau", "trap") else "plateau"
    E_reco = energy_results[primary_method]
    primary_metrics = compute_aoe_metrics(A, E_reco, pp_mask, co_mask, args.aoe_cut)
    AoE = primary_metrics["AoE"]
    AoE_norm = primary_metrics["AoE_norm"]
    aoe_pp_median = float(primary_metrics["aoe_pp_median"])
    cut = float(primary_metrics["cut"])
    sse_mask = primary_metrics["sse_mask"]
    pp_eff = float(primary_metrics["pp_eff"])
    co_surv = float(primary_metrics["co_surv"])
    pp_rej = float(primary_metrics["pp_rej"])
    co_rej = float(primary_metrics["co_rej"])

    comparison_note = ""
    secondary_metrics: dict[str, np.ndarray | float] | None = None
    if args.energy_method == "both":
        secondary_method = "trap"
        secondary_metrics = compute_aoe_metrics(A, energy_results[secondary_method], pp_mask, co_mask, args.aoe_cut)
        e_plateau = energy_results["plateau"]
        e_trap = energy_results["trap"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_e_delta = np.where(e_plateau != 0.0, (e_trap - e_plateau) / e_plateau, np.nan)
        valid_rel = np.isfinite(rel_e_delta)
        if valid_rel.any():
            rel_med = float(np.nanmedian(rel_e_delta[valid_rel]))
            rel_p16 = float(np.nanpercentile(rel_e_delta[valid_rel], 16.0))
            rel_p84 = float(np.nanpercentile(rel_e_delta[valid_rel], 84.0))
        else:
            rel_med = float("nan")
            rel_p16 = float("nan")
            rel_p84 = float("nan")

        sse_plateau = primary_metrics["sse_mask"]
        sse_trap = secondary_metrics["sse_mask"]
        selection_disagree = float(np.mean(sse_plateau != sse_trap))

        compare_lines = [
            "Energy Method Comparison",
            "=" * 50,
            f"Dataset: {npz}  ({N} events)",
            "",
            "Method: plateau",
            f"  A/E median on photopeak: {float(primary_metrics['aoe_pp_median']):.6f}",
            f"  Cut (A/E_norm): {float(primary_metrics['cut']):.6f}",
            f"  Photopeak survival: {float(primary_metrics['pp_eff']):.2%}",
            f"  Compton survival:   {float(primary_metrics['co_surv']):.2%}",
            "",
            "Method: trap",
            f"  A/E median on photopeak: {float(secondary_metrics['aoe_pp_median']):.6f}",
            f"  Cut (A/E_norm): {float(secondary_metrics['cut']):.6f}",
            f"  Photopeak survival: {float(secondary_metrics['pp_eff']):.2%}",
            f"  Compton survival:   {float(secondary_metrics['co_surv']):.2%}",
            "",
            "Cross-method deltas",
            f"  median((E_trap-E_plateau)/E_plateau): {rel_med:.4%}",
            f"  p16((E_trap-E_plateau)/E_plateau):    {rel_p16:.4%}",
            f"  p84((E_trap-E_plateau)/E_plateau):    {rel_p84:.4%}",
            f"  corr(E_plateau, E_trap):              {float(np.corrcoef(e_plateau, e_trap)[0,1]):.6f}",
            f"  SSE-selection disagreement rate:      {selection_disagree:.2%}",
        ]
        compare_path = outdir / "energy_method_compare.txt"
        compare_path.write_text("\n".join(compare_lines) + "\n")
        print(f"Wrote: {compare_path}")
        comparison_note = f"Energy-method comparison written to {compare_path}."

    # ── text summary ─────────────────────────────────────────────────────────
    lines = [
        "A/E Analysis Summary",
        "=" * 50,
        f"Dataset:  {npz}  ({N} events)",
        f"Energy method used for plots/cuts: {primary_method}",
        f"  Photopeak (label=1): {pp_mask.sum()}",
        f"  Compton   (label=0): {co_mask.sum()}",
        "",
        f"A/E normalization: median(A/E [photopeak]) = {aoe_pp_median:.5f}",
        "",
        f"Lower A/E cut: A/E_norm > {cut:.4f}",
        f"  Photopeak survival:  {pp_eff:.1%}  ({pp_mask[sse_mask].sum()} / {pp_mask.sum()})",
        f"  Compton   survival:  {co_surv:.1%}  ({co_mask[sse_mask].sum()} / {co_mask.sum()})",
        f"  Photopeak rejection: {pp_rej:.1%}",
        f"  Compton   rejection: {co_rej:.1%}",
        "",
        "Note: Cs-137 photopeak events in Ge are mostly MSE (multiple Compton scatters",
        "      before full-energy deposit) → lower A/E → rejected by SSE cut.",
        "      Compton continuum events are mostly SSE → higher A/E → pass the cut.",
    ]
    if comparison_note:
        lines.extend(["", comparison_note])
    summary_path = outdir / "aoe_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ── color palette ─────────────────────────────────────────────────────────
    C_PP  = "#2166ac"   # blue  — photopeak
    C_CO  = "#d6604d"   # red   — Compton
    C_CUT = "#1a9850"   # green — cut line
    ALPHA = 0.35

    # ═════════════════════════════════════════════════════════════════════════
    # Figure 1: A/E vs E_reco scatter (2-D density via hexbin)
    # ═════════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for ax, mask, label, color in [
        (axes[0], pp_mask, "Photopeak (label=1)", C_PP),
        (axes[1], co_mask, "Compton (label=0)",   C_CO),
    ]:
        hb = ax.hexbin(
            E_reco[mask], AoE_norm[mask],
            gridsize=80, cmap="Blues" if mask is pp_mask else "Reds",
            mincnt=1, linewidths=0.2,
            extent=[args.emin, args.emax, 0.0, 3.0],
        )
        plt.colorbar(hb, ax=ax, label="Counts per bin")
        ax.axhline(cut, color=C_CUT, lw=1.5, ls="--",
                   label=f"A/E cut = {cut:.3f}")
        ax.set_xlabel("E_reco (keV)", fontsize=11)
        ax.set_ylabel("Normalized A/E", fontsize=11)
        ax.set_title(f"{label}  (n={mask.sum():,})", fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xlim(args.emin, args.emax)
        ax.set_ylim(0.0, 3.0)
        ax.grid(True, alpha=0.25)

    energy_title = "Plateau-Mean Energy" if primary_method == "plateau" else "Trapezoidal-Filter Energy"
    fig.suptitle(f"A/E vs {energy_title}  (Cs-137 simulation, GC5019)", fontsize=13)
    fig.tight_layout()
    fig.savefig(outdir / "aoe_scatter.png", dpi=200)
    plt.close(fig)
    print(f"Wrote: {outdir/'aoe_scatter.png'}")

    # ═════════════════════════════════════════════════════════════════════════
    # Figure 2: A/E distribution histograms
    # ═════════════════════════════════════════════════════════════════════════
    bins_aoe = np.linspace(0.0, 3.0, 200)

    fig, ax = plt.subplots(figsize=(9, 5))
    for mask, label, color in [
        (pp_mask, "Photopeak (MSE-dominated, label=1)", C_PP),
        (co_mask, "Compton   (SSE-dominated, label=0)", C_CO),
    ]:
        h, _ = np.histogram(AoE_norm[mask], bins=bins_aoe)
        h = h / h.max()   # normalize peak to 1 for shape comparison
        ax.step(bins_aoe[:-1], h, where="post", color=color, lw=1.4, label=label)
        ax.fill_between(bins_aoe[:-1], h, step="post", color=color, alpha=ALPHA)

    ax.axvline(cut, color=C_CUT, lw=2.0, ls="--",
               label=f"Lower cut = {cut:.3f}  (PP eff {pp_eff:.0%}, CO surv {co_surv:.0%})")
    ax.set_xlabel("Normalized A/E  (A/E) / median(A/E)$_\\mathrm{photopeak}$", fontsize=11)
    ax.set_ylabel("Normalized counts (peak = 1)", fontsize=11)
    ax.set_title(
        "A/E Distribution  —  Photopeak vs Compton\n"
        "Compton (SSE) peaks at higher A/E than Photopeak (MSE) for Cs-137 in Ge",
        fontsize=11,
    )
    ax.legend(fontsize=10)
    ax.set_xlim(0.0, 3.0)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "aoe_distribution.png", dpi=200)
    plt.close(fig)
    print(f"Wrote: {outdir/'aoe_distribution.png'}")

    if secondary_metrics is not None:
        aoe_norm_trap = secondary_metrics["AoE_norm"]
        cut_trap = float(secondary_metrics["cut"])
        pp_eff_trap = float(secondary_metrics["pp_eff"])
        co_surv_trap = float(secondary_metrics["co_surv"])

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, mask, panel_title, base_color in [
            (axes[0], pp_mask, "Photopeak (label=1)", C_PP),
            (axes[1], co_mask, "Compton (label=0)", C_CO),
        ]:
            h_plateau, _ = np.histogram(AoE_norm[mask], bins=bins_aoe)
            h_trap, _ = np.histogram(aoe_norm_trap[mask], bins=bins_aoe)
            h_plateau = h_plateau.astype(np.float64)
            h_trap = h_trap.astype(np.float64)
            if h_plateau.max() > 0:
                h_plateau /= h_plateau.max()
            if h_trap.max() > 0:
                h_trap /= h_trap.max()

            ax.step(bins_aoe[:-1], h_plateau, where="post", color=base_color, lw=1.6, label="plateau energy")
            ax.fill_between(bins_aoe[:-1], h_plateau, step="post", color=base_color, alpha=0.18)
            ax.step(bins_aoe[:-1], h_trap, where="post", color="#7f3b08", lw=1.6, ls="--", label="trap energy")
            ax.axvline(cut, color=base_color, lw=1.2, ls="-", alpha=0.9,
                       label=f"cut plateau={cut:.3f}")
            ax.axvline(cut_trap, color="#7f3b08", lw=1.2, ls="--", alpha=0.9,
                       label=f"cut trap={cut_trap:.3f}")
            ax.set_title(panel_title, fontsize=11)
            ax.set_xlabel("Normalized A/E", fontsize=11)
            ax.set_ylabel("Normalized counts (peak = 1)", fontsize=11)
            ax.set_xlim(0.0, 3.0)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8.5)

        fig.suptitle(
            "A/E Distribution Comparison — Plateau vs Trap Energy\n"
            f"PP surv: plateau {pp_eff:.0%}, trap {pp_eff_trap:.0%} | "
            f"CO surv: plateau {co_surv:.0%}, trap {co_surv_trap:.0%}",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(outdir / "aoe_distribution_methods.png", dpi=200)
        plt.close(fig)
        print(f"Wrote: {outdir/'aoe_distribution_methods.png'}")

    # ═════════════════════════════════════════════════════════════════════════
    # Figure 3: Energy spectrum — before and after A/E cut
    # ═════════════════════════════════════════════════════════════════════════
    bins_e = np.linspace(args.emin, args.emax, args.ebins + 1)
    bc     = 0.5 * (bins_e[:-1] + bins_e[1:])

    h_all,  _ = np.histogram(E_reco,           bins=bins_e)
    h_pass, _ = np.histogram(E_reco[sse_mask],  bins=bins_e)
    h_fail, _ = np.histogram(E_reco[~sse_mask], bins=bins_e)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9),
                             gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    ax.step(bc, h_all,  where="mid", color="black",  lw=1.5,  label="Before cut (all events)")
    ax.step(bc, h_pass, where="mid", color=C_CUT,    lw=1.5,  label=f"After cut  (A/E_norm > {cut:.3f}, SSE selected)")
    ax.step(bc, h_fail, where="mid", color="#b2182b", lw=1.0,
            ls="--", alpha=0.7, label="Rejected  (MSE, low A/E)")
    ax.fill_between(bc, h_pass, step="mid", color=C_CUT, alpha=0.15)

    # Photopeak label
    ax.axvline(661.7, color="gray", lw=1.0, ls=":", alpha=0.8)
    ax.text(661.7 + 4, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1,
            "661.7 keV", va="top", fontsize=9, color="gray")

    ax.set_ylabel("Counts / bin", fontsize=11)
    ax.set_title(
        f"Energy Spectrum — Before vs After A/E Cut  (A/E_norm > {cut:.3f})\n"
        f"Photopeak survival {pp_eff:.0%} (MSE-dominated peak),  "
        f"Compton survival {co_surv:.0%}",
        fontsize=11,
    )
    ax.legend(fontsize=10)
    ax.set_xlim(args.emin, args.emax)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.2)

    # Ratio panel
    ax2 = axes[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(h_all > 0, h_pass / h_all, np.nan)
    ax2.step(bc, ratio, where="mid", color=C_CUT, lw=1.3)
    ax2.axhline(pp_eff,  color=C_PP,   lw=1.0, ls="--", alpha=0.8,
                label=f"PP  survival {pp_eff:.0%}")
    ax2.axhline(co_surv, color=C_CO,   lw=1.0, ls="--", alpha=0.8,
                label=f"CO  survival {co_surv:.0%}")
    ax2.set_xlabel("E_reco (keV)", fontsize=11)
    ax2.set_ylabel("Pass / Total", fontsize=11)
    ax2.set_xlim(args.emin, args.emax)
    ax2.set_ylim(0.0, 1.1)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(outdir / "energy_spectrum.png", dpi=200)
    plt.close(fig)
    print(f"Wrote: {outdir/'energy_spectrum.png'}")

    # ═════════════════════════════════════════════════════════════════════════
    # Figure 4: Energy spectrum — upper A/E cut (reject SSE, keep MSE/photopeak)
    # ═════════════════════════════════════════════════════════════════════════
    uc = args.upper_cut
    keep_mask  = AoE_norm <= uc
    uc_pp_surv = pp_mask[keep_mask].sum() / pp_mask.sum()
    uc_co_surv = co_mask[keep_mask].sum() / co_mask.sum()
    uc_pp_rej  = 1.0 - uc_pp_surv
    uc_co_rej  = 1.0 - uc_co_surv

    h_keep, _ = np.histogram(E_reco[keep_mask],  bins=bins_e)
    h_cut,  _ = np.histogram(E_reco[~keep_mask], bins=bins_e)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9),
                             gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    ax.step(bc, h_all,  where="mid", color="black",   lw=1.5, label="No cut (all events)")
    ax.step(bc, h_keep, where="mid", color=C_PP,      lw=1.5,
            label=f"After cut  (A/E_norm ≤ {uc:.2f}, MSE kept)\n"
                  f"  PP survival {uc_pp_surv:.1%}  |  PP rejection {uc_pp_rej:.1%}")
    ax.step(bc, h_cut,  where="mid", color=C_CO, lw=1.0,
            ls="--", alpha=0.7,
            label=f"Rejected  (A/E_norm > {uc:.2f}, SSE removed)\n"
                  f"  CO survival {uc_co_surv:.1%}  |  CO rejection {uc_co_rej:.1%}")
    ax.fill_between(bc, h_keep, step="mid", color=C_PP, alpha=0.15)

    ax.axvline(661.7, color="gray", lw=1.0, ls=":", alpha=0.8)
    ax.text(661.7 + 4, h_all.max() * 0.5, "661.7 keV", va="top", fontsize=9, color="gray")

    ax.set_yscale("log")
    ax.set_ylabel("Counts / bin (log scale)", fontsize=11)
    ax.set_title(
        f"Energy Spectrum — Upper A/E Cut  (reject A/E_norm > {uc:.2f})",
        fontsize=12,
    )
    ax.legend(fontsize=9.5)
    ax.set_xlim(args.emin, args.emax)
    ax.set_ylim(bottom=0.5)
    ax.grid(True, alpha=0.2, which="both")

    ax2 = axes[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_uc = np.where(h_all > 0, h_keep / h_all, np.nan)
    ax2.step(bc, ratio_uc, where="mid", color=C_PP, lw=1.3)
    ax2.axhline(uc_pp_surv, color=C_PP, lw=1.0, ls="--", alpha=0.8,
                label=f"PP  surv {uc_pp_surv:.1%}  (rej {uc_pp_rej:.1%})")
    ax2.axhline(uc_co_surv, color=C_CO, lw=1.0, ls="--", alpha=0.8,
                label=f"CO  surv {uc_co_surv:.1%}  (rej {uc_co_rej:.1%})")
    ax2.set_xlabel("E_reco (keV)", fontsize=11)
    ax2.set_ylabel("Pass / Total", fontsize=11)
    ax2.set_xlim(args.emin, args.emax)
    ax2.set_ylim(0.0, 1.1)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(outdir / "energy_spectrum_upper_cut.png", dpi=200)
    plt.close(fig)
    print(f"Wrote: {outdir/'energy_spectrum_upper_cut.png'}")
    print(f"  Upper cut A/E_norm <= {uc:.2f}: PP survival {uc_pp_surv:.1%}, CO survival {uc_co_surv:.1%}, CO rejection {uc_co_rej:.1%}")

    # ═════════════════════════════════════════════════════════════════════════
    # Figure 5: Efficiency curve — photopeak survival vs Compton survival
    # as cut threshold varies (ROC-style)
    # ═════════════════════════════════════════════════════════════════════════
    cuts     = np.linspace(0.0, 2.5, 300)
    pp_effs  = np.array([(AoE_norm[pp_mask] > c).mean() for c in cuts])
    co_survs = np.array([(AoE_norm[co_mask] > c).mean() for c in cuts])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(cuts, pp_effs,  color=C_PP, lw=1.8, label="Photopeak (MSE) survival")
    ax.plot(cuts, co_survs, color=C_CO, lw=1.8, label="Compton (SSE) survival")
    ax.axvline(cut, color=C_CUT, lw=1.5, ls="--", label=f"Chosen cut = {cut:.3f}")
    ax.set_xlabel("A/E cut (normalized)", fontsize=11)
    ax.set_ylabel("Fraction surviving cut", fontsize=11)
    ax.set_title("Survival fraction vs A/E lower cut", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.plot(1.0 - co_survs, pp_effs, color="#4d9221", lw=2.0)
    idx = np.argmin(np.abs(cuts - cut))
    ax.scatter([1.0 - co_survs[idx]], [pp_effs[idx]],
               color=C_CUT, zorder=5, s=80,
               label=f"Chosen cut  (PP eff {pp_effs[idx]:.0%}, CO rej {1-co_survs[idx]:.0%})")
    ax.set_xlabel("Compton rejection (1 − survival)", fontsize=11)
    ax.set_ylabel("Photopeak (MSE) survival", fontsize=11)
    ax.set_title("ROC: Photopeak MSE survival vs Compton rejection\n"
                 "(high CO rej comes at cost of rejecting MSE photopeak events)", fontsize=10)
    ax.legend(fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)

    fig.suptitle("A/E Cut Performance  (Cs-137, GC5019)", fontsize=13)
    fig.tight_layout()
    fig.savefig(outdir / "aoe_efficiency.png", dpi=200)
    plt.close(fig)
    print(f"Wrote: {outdir/'aoe_efficiency.png'}")

    print(f"\nAll outputs in: {outdir}/")


if __name__ == "__main__":
    main()
