# geant4Xsiggen

Local-first pipeline for HPGe pulse-shape studies:

1. Geant4 simulates energy deposits in a GC5019 coaxial HPGe detector.
2. `siggen` converts Geant4 hit positions and deposited energies into charge waveforms.
3. Python scripts extract A/E and engineered ML features from the waveform NPZ files.

Generated outputs are intentionally not tracked. The repository contains only source,
macros, detector/siggen configs, field maps, and analysis scripts needed to reproduce
the working pipeline.

## Requirements

- Geant4 11.3.x
- CMake >= 3.20
- C++17 compiler
- ROOT with Python bindings, or `uproot` if you prefer to adapt the reader path
- Python packages in `requirements.txt`
- GCC for the vendored `siggen` tools

On the local development machine used for this project:

```bash
source /home/thnam/Geant4/bin/geant4.sh
```

## Build

```bash
cmake -S . -B build -DGeant4_DIR=/home/thnam/Geant4/lib/cmake/Geant4
cmake --build build -j
```

Build the vendored siggen tools:

```bash
make -C siggen/icpc_siggen mjd_siggen mjd_fieldgen
```

## Geant4 Simulation

Small Cs-137 sanity run:

```bash
./build/geant4Xsiggen macros/run_cs137.mac
```

Small Co-60 timing/yield run:

```bash
./build/geant4Xsiggen macros/run_co60_20k.mac
```

Useful macro controls:

```text
/siggen/source/type cs137
/siggen/source/type co60
/siggen/run/output output/sim_co60_20k
```

## Siggen Waveforms

Generate Co-60 waveforms in the 661 keV matching window:

```bash
python analysis/plot_siggen_signals_first100.py \
  --root output/sim_co60_20k.root \
  --outdir output/siggen_waveforms_co60_20k_661kev \
  --edep-min-kev 656.7 \
  --edep-max-kev 666.7 \
  --force-label 0 \
  --source-name Co60 \
  --seed 123
```

Generate Cs-137 waveforms from a Cs-137 ROOT file with the same script. Existing
Cs-137 photopeak labels are preserved unless `--force-label` is supplied.

## Energy-Matched Dataset

Build a balanced waveform NPZ from Cs-137 photopeak and Co-60 Compton waveforms:

```bash
python analysis/build_energy_matched_npz.py \
  --cs137 output/siggen_waveforms/waveforms.npz \
  --co60 output/siggen_waveforms_co60_20k_661kev/waveforms.npz \
  --out output/energy_matched_661kev_small/waveforms_661kev_20k_co60_balanced.npz
```

## Feature Extraction

```bash
python analysis/extract_ml_features.py \
  --npz output/energy_matched_661kev_small/waveforms_661kev_20k_co60_balanced.npz \
  --out output/ml_features/energy_matched_661kev_features.npz \
  --energy-feature-method both
```

ML training scripts are included for later benchmark work, but large production
runs should first establish Co-60 yield and siggen runtime on the target server.
