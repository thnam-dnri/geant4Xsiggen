#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a balanced 661 keV Cs-137 photopeak vs Co-60 Compton waveform NPZ."
    )
    p.add_argument("--cs137", default="output/siggen_waveforms/waveforms.npz")
    p.add_argument("--co60", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--emin-kev", type=float, default=656.7)
    p.add_argument("--emax-kev", type=float, default=666.7)
    p.add_argument("--n-per-class", type=int, default=0, help="0 = use the smaller available class size.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--uncompressed", action="store_true", help="Write NPZ without compression for large datasets.")
    return p.parse_args()


def select_indices(data: np.lib.npyio.NpzFile, label: int, emin: float, emax: float) -> np.ndarray:
    labels = data["label"].astype(np.int32)
    edep = data["edep_keV"].astype(np.float32)
    return np.flatnonzero((labels == label) & (edep >= emin) & (edep <= emax))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    cs = np.load(args.cs137)
    co = np.load(args.co60)

    cs_idx = select_indices(cs, label=1, emin=args.emin_kev, emax=args.emax_kev)
    co_idx = select_indices(co, label=0, emin=args.emin_kev, emax=args.emax_kev)
    if len(cs_idx) == 0 or len(co_idx) == 0:
        raise SystemExit(f"Empty class after selection: Cs137={len(cs_idx)}, Co60={len(co_idx)}")

    n = min(len(cs_idx), len(co_idx)) if args.n_per_class <= 0 else int(args.n_per_class)
    if n > len(cs_idx) or n > len(co_idx):
        raise SystemExit(f"Requested n_per_class={n}, available Cs137={len(cs_idx)}, Co60={len(co_idx)}")

    cs_take = rng.choice(cs_idx, size=n, replace=False)
    co_take = rng.choice(co_idx, size=n, replace=False)

    waveforms = np.concatenate([cs["waveforms"][cs_take], co["waveforms"][co_take]], axis=0).astype(np.float32)
    raw_label = np.concatenate([cs["raw_label"][cs_take], co["raw_label"][co_take]]).astype(np.int32)
    label = np.concatenate([np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)])
    event_id = np.concatenate([cs["event_id"][cs_take], co["event_id"][co_take]]).astype(np.int32)
    edep_keV = np.concatenate([cs["edep_keV"][cs_take], co["edep_keV"][co_take]]).astype(np.float32)
    source = np.concatenate([np.full(n, "Cs137", dtype="U16"), np.full(n, "Co60", dtype="U16")])

    order = rng.permutation(2 * n)
    metadata = {
        "emin_keV": args.emin_kev,
        "emax_keV": args.emax_kev,
        "n_per_class": n,
        "cs137_input": args.cs137,
        "co60_input": args.co60,
        "seed": args.seed,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_npz = np.savez if args.uncompressed else np.savez_compressed
    save_npz(
        out,
        waveforms=waveforms[order],
        raw_label=raw_label[order],
        label=label[order],
        event_id=event_id[order],
        edep_keV=edep_keV[order],
        source=source[order],
        metadata=json.dumps(metadata),
    )
    print(f"Wrote: {out}")
    print(f"shape={waveforms.shape} n_per_class={n}")
    print(f"Cs137 available={len(cs_idx)} Co60 available={len(co_idx)}")


if __name__ == "__main__":
    main()
