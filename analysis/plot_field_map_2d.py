#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot 2D (r,z) maps from siggen field/WP text dumps.")
    p.add_argument("--field", default="siggen/GC5019_coax_field.dat", help="Input field file (r,z,V,E,Er,Ez).")
    p.add_argument("--outdir", default="output/field_maps", help="Directory to write PNGs.")
    p.add_argument("--mask-zeros", action="store_true", help="Mask cells where the selected quantity is 0.")
    p.add_argument("--dpi", type=int, default=200, help="PNG dpi.")
    p.add_argument("--logE", action="store_true", help="Use log10 scaling for |E| plot (adds small epsilon).")
    p.add_argument("--emax", type=float, default=0.0, help="If >0, cap |E| color scale at this (V/cm).")
    return p.parse_args()


def load_field_table(path: Path) -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"Missing input file: {path}")
    try:
        arr = np.loadtxt(path, comments="#", dtype=np.float64)
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"Failed to parse {path}: {e}") from e
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise SystemExit(f"Unexpected format in {path}: expected >=6 columns, got {arr.shape}")
    return arr[:, :6]


def pivot_to_grid(r: np.ndarray, z: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_u = np.unique(r)
    z_u = np.unique(z)
    nr = len(r_u)
    nz = len(z_u)

    r_idx = np.searchsorted(r_u, r)
    z_idx = np.searchsorted(z_u, z)

    grid = np.full((nr, nz), np.nan, dtype=np.float64)
    grid[r_idx, z_idx] = values
    return r_u, z_u, grid


def edges_from_centers(x: np.ndarray) -> np.ndarray:
    if len(x) < 2:
        return np.array([x[0] - 0.5, x[0] + 0.5], dtype=np.float64)
    dx = np.diff(x)
    if not np.allclose(dx, dx[0], rtol=0, atol=1e-12):
        mid = 0.5 * (x[1:] + x[:-1])
        return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])
    step = float(dx[0])
    return np.concatenate([[x[0] - 0.5 * step], x + 0.5 * step])


def save_map(
    outpath: Path,
    r_centers: np.ndarray,
    z_centers: np.ndarray,
    grid: np.ndarray,
    title: str,
    cbar_label: str,
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    mask_zeros: bool = False,
    dpi: int = 200,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = grid.copy()
    if mask_zeros:
        data[np.isclose(data, 0.0)] = np.nan

    r_edges = edges_from_centers(r_centers)
    z_edges = edges_from_centers(z_centers)

    fig = plt.figure(figsize=(10.5, 6.2))
    ax = fig.add_subplot(1, 1, 1)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="white")
    mesh = ax.pcolormesh(r_edges, z_edges, data.T, shading="auto", cmap=cm, vmin=vmin, vmax=vmax)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(title)
    ax.set_aspect("equal")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(outpath, dpi=int(dpi))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    field_path = Path(args.field)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    arr = load_field_table(field_path)
    r_mm = arr[:, 0]
    z_mm = arr[:, 1]
    V = arr[:, 2]
    E = arr[:, 3]
    Er = arr[:, 4]
    Ez = arr[:, 5]

    r_u, z_u, Vg = pivot_to_grid(r_mm, z_mm, V)
    _, _, Eg = pivot_to_grid(r_mm, z_mm, E)
    _, _, Erg = pivot_to_grid(r_mm, z_mm, Er)
    _, _, Ezg = pivot_to_grid(r_mm, z_mm, Ez)

    save_map(
        outdir / "field_potential_V.png",
        r_u,
        z_u,
        Vg,
        title=f"Electric Potential V(r,z) — {field_path.name}",
        cbar_label="V [V]",
        cmap="viridis",
        mask_zeros=args.mask_zeros,
        dpi=args.dpi,
    )

    E_plot = Eg
    e_label = "E [V/cm]"
    e_title = f"|E|(r,z) — {field_path.name}"
    if args.logE:
        eps = 1e-3
        E_plot = np.log10(np.maximum(E_plot, eps))
        e_label = "log10(|E| [V/cm])"
        e_title = f"log10(|E|)(r,z) — {field_path.name}"

    e_vmax = float(args.emax) if float(args.emax) > 0.0 and not args.logE else None
    save_map(
        outdir / ("field_E_mag_log10.png" if args.logE else "field_E_mag.png"),
        r_u,
        z_u,
        E_plot,
        title=e_title,
        cbar_label=e_label,
        cmap="magma",
        vmin=None,
        vmax=e_vmax,
        mask_zeros=args.mask_zeros,
        dpi=args.dpi,
    )

    # Components: diverging colormap centered around 0.
    comp_vmax = float(np.nanmax(np.abs(np.concatenate([Erg.ravel(), Ezg.ravel()]))))
    if not np.isfinite(comp_vmax) or comp_vmax <= 0:
        comp_vmax = None

    save_map(
        outdir / "field_Er.png",
        r_u,
        z_u,
        Erg,
        title=f"E_r(r,z) — {field_path.name}",
        cbar_label="E_r [V/cm]",
        cmap="RdBu_r",
        vmin=(-comp_vmax if comp_vmax is not None else None),
        vmax=(+comp_vmax if comp_vmax is not None else None),
        mask_zeros=args.mask_zeros,
        dpi=args.dpi,
    )
    save_map(
        outdir / "field_Ez.png",
        r_u,
        z_u,
        Ezg,
        title=f"E_z(r,z) — {field_path.name}",
        cbar_label="E_z [V/cm]",
        cmap="RdBu_r",
        vmin=(-comp_vmax if comp_vmax is not None else None),
        vmax=(+comp_vmax if comp_vmax is not None else None),
        mask_zeros=args.mask_zeros,
        dpi=args.dpi,
    )

    print(f"Wrote PNGs under: {outdir}")


if __name__ == "__main__":
    main()

