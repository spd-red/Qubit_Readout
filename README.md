
# Readout — Semiconductor Qubit Readout

Numerical and analytical study of QPC-based readout for semiconductor qubits:
a double-quantum-dot **charge qubit** and a micromagnet DQD **spin qubit**, including
detector/amplifier noise, charge noise, leakage and electrostatic displacement (ESD) of the dots.

```
Readout/
├── ChargeQubit/                    # started 2026-01-11
│   ├── Codes/
│   │   ├── ChargeQ_Lib.py                  # library: Hamiltonians, ProbaDens, Infidelity
│   │   ├── ChargeQ_Run.py                  # parameter grid -> calls ChargeQ_Lib -> writes .dat
│   │   ├── ChargeQ_AmpNoise_Plots.ipynb    # detector/amplifier noise (sigma_DA) figure
│   │   └── ChargeQ_ChargeNoise_Plots.ipynb # charge-fluctuator noise (sigma_CH) figure
│   ├── Data_ChargeQ/               # output data (.dat)
│   └── Data_ImgResults/            # output figures (pdf / svg / png)
└── SpinQubit/                      # started 2026-02-24 (micromagnet DQD)
    ├── Codes/
    │   ├── SpinQ_Lib.py                     # library: Hamiltonians, Infidelity, QND infidelity, Leakage
    │   ├── SpinQ_Run.py                     # parameter grid -> calls SpinQ_Lib -> writes .dat
    │   ├── SpinQ_Plots.ipynb                # all spin-qubit manuscript figures
    │   ├── SpinQ_MagneticField_Values.ipynb # final magnetic-field values for the manuscript
    │   └── SpinQ_QD_Displacement.ipynb      # Coulomb-induced dot displacement (ESD)
    ├── Data_SpinQ/                 # output data (.dat)
    └── Data_ImgResults/            # figures; SpinQ_Schematic_* are hand-drawn inputs
```

## Workflow
1. **Simulate:** `*_Run.py` loops over a parameter grid, calls the `*_Lib.py` functions and writes `.dat` files to `Data_*/`.
2. **Plot:** the `*_Plots.ipynb` notebooks read those files, add the analytic curves and assemble the figures.
   Each plotting notebook is organised as *Setup → (analytic model / shared panel functions) → one section per figure*
   and runs top to bottom.
3. **Export:** figures go to `Data_ImgResults/`. The `plt.savefig(...)` lines in each figure's *Export* block are
   **commented out by default** — uncomment them to regenerate the files.

## Figures
| Notebook | Output (`Data_ImgResults/`) | Content |
|---|---|---|
| `ChargeQ_AmpNoise_Plots` | `ChargeQ_AmpNoise_Results.{pdf,svg}` | 1×4: (a) PDF of $N_t/N$, (b) infidelity vs. $\tau_{int}$, (c) optimal $\tau_{int}$, (d) minimum infidelity vs. $(t_c, \sigma_{DA})$ |
| `ChargeQ_ChargeNoise_Plots` | `ChargeQ_ChargeNoise_Results.{pdf,svg}` | same 1×4 layout vs. charge noise $\sigma_c$ |
| `SpinQ_Plots` §3 | `SpinQ_Readout_Tun.{svg,pdf}` | 2×2: leakage out of $S(0,2)$ and $\downarrow\downarrow$, infidelity, leakage-channel schematic (no ESD) |
| `SpinQ_Plots` §4 | `SpinQ_Readout_ESD.{svg,pdf}` | 1×2: ESD-induced leakage + infidelity inset, ESD schematic |
| `SpinQ_Plots` §5 | `SpinQ_Infidelity_Noise.{pdf,svg}` | 1×2: infidelity under amplifier noise and charge noise |
| `SpinQ_Plots` §6 | `SpinQ_TransitionRates_vs_Angle.pdf` | transition rates $\nu_{ij}$ vs. field angle $\theta_{LR}$ |
| `SpinQ_Plots` §7 | `SpinQ_EnergySpectrum.svg` | DQD spectrum vs. detuning with zoom insets |
| `SpinQ_QD_Displacement` | `SpinQ_QD_Displacement_0.19me.{pdf,svg}` | Coulomb-induced dot displacement |

`SpinQ_Plots` reads the hand-drawn `SpinQ_Schematic_LeakageChannels_{Tun,ESD}.pdf` as panel inputs.
`ChargeQ_PDF_Analytic.*`, `SpinQ_DQD_EnergySpectrum.*`, `SpinQ_Schematic_ESD.png` and `SpinQ_Schematic_QMQ.pdf`
are not written or read by the current code (earlier outputs / standalone schematics).

## Conventions
- Code reads/writes with **relative paths** (`../Data_...`, `../Data_ImgResults`), so run scripts/notebooks from inside `Codes/`.
- Notebooks define `DATA_DIR` / `FIG_DIR` in their first code cell; no `os.chdir`.
- Data file names encode the parameters, e.g.
  `ChargeQ_Infidelity_t0.5_eps10_sigmaDA0.7_sigmaCH0.0_N10000_seed0.dat`,
  `SpinQ_Infidelity_B0.2_t0.5_eps1050_esd0_sigmaDA0.0_sigmaCH0.1_N10000_seed1.dat`,
  `SpinQ_Leakage_B0.2_t0.5_eps1050_esd0_sigmaCH0.0_N100000_seed0_stategs.dat`.
  `sigmaDA` = detector/amplifier noise, `sigmaCH` = charge-noise std, `seed` = charge-noise realisation,
  `esd` = electrostatic displacement on/off, `state` = initial state (`gs` / `ex`).
- Units (spin qubit): energies in μeV, magnetic fields in mT, times in μs.
- No dates or version numbers in file names — git keeps the history.
- **Only code is in git** (`Codes/`, plus this README, `requirements.txt`, `.gitignore`). The `Data_*/` folders
  (simulation data, figures and the hand-drawn `SpinQ_Schematic_*` inputs) are kept on local disk only; in a fresh
  clone, regenerate data with `*_Run.py` and supply the schematics before running `SpinQ_Plots`.
- `dump/` or `Dump/` folders (anywhere) are for old or redundant code, data and figures. They are **ignored by git**
  (see `.gitignore`), so they exist only on local disk.

## Archived material
Old runs, figures and retired code (previously in `dump/`/`Dump/` folders, ~1.3 GB, incl. `SpinQ_Hamiltonian_Analysis.ipynb`)
were moved out of the project on 2026-11-18 to `~/Archive/Readout_dump_2026-11-18/`, keeping their relative paths
(see the `README.txt` there). They are not needed by any current code.

## Setup
Python 3.13; pinned packages in `requirements.txt` (numpy, scipy, sympy, pandas, matplotlib, seaborn, cmasher,
threadpoolctl, ipykernel, nbconvert).

```bash
python3 -m venv SpinQubit/.venv
SpinQubit/.venv/bin/pip install -r requirements.txt
```

- PDF schematic panels in `SpinQ_Plots` are rasterised with PyMuPDF (`pymupdf`) if installed, otherwise with the
  system tool `pdftoppm` (poppler-utils). `CairoSVG` is only needed for SVG schematics (both optional, commented in
  `requirements.txt`).

## Typical run
```bash
cd ChargeQubit/Codes
nohup python3 ChargeQ_Run.py &

cd ../../SpinQubit/Codes
nohup python3 SpinQ_Run.py &
```
Then open the matching `*_Plots.ipynb` (from inside `Codes/`) and run all cells.
