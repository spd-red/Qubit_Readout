
# Readout — Semiconductor Qubit Readout

Numerical and analytical study of QPC-based readout for semiconductor qubits:
a double-quantum-dot **charge qubit** and a micromagnet DQD **spin qubit**, including
detector/amplifier noise, charge noise, leakage and electrostatic displacement (ESD) of the dots.

```
Readout/
├── README.md
├── requirements.txt
├── .gitignore
├── ChargeQubit/                    
│   ├── Codes/                      # in git
│   │   ├── ChargeQ_Lib.py                          # library: Hamiltonians, ProbaDens, Infidelity
│   │   ├── ChargeQ_Run.py                          # parameter grid -> calls ChargeQ_Lib -> writes .dat
│   │   ├── ChargeQ_InstrumentalNoise_Plots.ipynb   # detector/amplifier noise (sigma_DA) figure
│   │   └── ChargeQ_ChargeNoise_Plots.ipynb         # charge-noise (sigma_CH) figures
│   ├── Data_ChargeQ/               # local only: output data (.dat)
│   └── Data_ImgResults/            # local only: output figures
└── SpinQubit/                      # (micromagnet DQD)
    ├── Codes/                      # in git
    │   ├── SpinQ_Lib.py                            # library: Hamiltonians, Infidelity, QND infidelity, Leakage
    │   ├── SpinQ_Run.py                            # parameter grid -> calls SpinQ_Lib -> writes .dat
    │   ├── SpinQ_Plots.ipynb                       # all spin-qubit manuscript figures
    │   └── SpinQ_QD_Shifts_Kappa_MagFields.ipynb   # dot displacements data + figure, kappa, magnetic fields
    ├── Data_SpinQ/                 # local only: output data (.dat)
    └── Data_ImgResults/            # local only: output figures
```

## Workflow
1. **Simulate:** `*_Run.py` loops over a parameter grid, calls the `*_Lib.py` functions and writes `.dat` files to `Data_*/`.
2. **Plot:** the `*_Plots.ipynb` notebooks read those files, add the analytic curves and assemble the figures.
   Each plotting notebook is organised as *Setup → (analytic model / shared panel functions) → one section per figure*
   and runs top to bottom.
3. **Export:** figures go to `Data_ImgResults/`. The `plt.savefig(...)` lines in the `*.ipynb` notebooks are
   **commented out by default**; uncomment them to regenerate the files.

## Figures
| Notebook | Output (`Data_ImgResults/`) | Content |
|---|---|---|
| `ChargeQ_InstrumentalNoise_Plots` | `ChargeQ_AmpNoise_Results.pdf` | 1×4: (a) PDF of $N_t/N$ (numeric + analytic), (b) infidelity vs. $\tau_{int}$, (c) optimal $\tau_{int}$, (d) minimum infidelity vs. $(t_c, \sigma_{DA})$ |
| `ChargeQ_ChargeNoise_Plots` §2–4 | `ChargeQ_ChargeNoise_Results.pdf` | Figure 1, same 1×4 layout vs. charge noise $\sigma_c$; (b) is averaged over 100 noise seeds |
| `ChargeQ_ChargeNoise_Plots` §5 | `ChargeQ_ChargeNoise_Floor_Crossing_Results.pdf` | Figure 2 (analytic): (a, b) noiseless infidelity vs. $\tau_{int}$ with the charge-noise floor, charge-noise-limited ($t_c = 0.3$ μeV) and relaxation-limited ($t_c = 1.7$ μeV); (c) map over $(t_c, \sigma_c)$ of floor minus noiseless minimum infidelity |
| `SpinQ_Plots` §3 | `SpinQ_Readout_Tun.pdf` | 2×2: leakage out of $S(0,2)$ and $\downarrow\downarrow$, infidelity, leakage-channel schematic (no ESD) |
| `SpinQ_Plots` §4 | `SpinQ_Readout_ESD.pdf` | 1×2: ESD-induced leakage + infidelity inset, ESD schematic |
| `SpinQ_Plots` §5 | `SpinQ_Infidelity_Noise.pdf` | 1×2: infidelity under amplifier noise and charge noise |
| `SpinQ_Plots` §6 | `SpinQ_TransitionRates_vs_Angle.pdf` | transition rates $\nu_{ij}$ vs. field angle $\theta_{LR}$ |
| `SpinQ_Plots` §7 | `SpinQ_EnergySpectrum.pdf` | DQD spectrum vs. detuning with zoom insets |
| `SpinQ_QD_Shifts_Kappa_MagFields` §1 | `SpinQ_QD_Displacement.pdf` | sensor-induced dot displacements $\delta x_L$, $\delta x_R$ vs. gate height $h$ |

`SpinQ_QD_Shifts_Kappa_MagFields` also prints  $\kappa = -\delta\gamma / U_{dg}$ from the relaxed
$(1,1)$ / $S(0,2)$ energies (§2) and the micromagnet fields at the dots in the lab and rotated frames, with the
corrections from the displacements (§3). `SpinQ_Plots` uses these fields and $\kappa$.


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
