# -*- coding: utf-8 -*-
"""
ChargeQ_Run.py — run charge-qubit readout simulations

Calls the functions in ChargeQ_Lib.py over a parameter grid and writes the
output .dat files to ../Data_ChargeQ.  Run from inside Codes/:

    cd ChargeQubit/Codes
    nohup python3 ChargeQ_Run.py &

@author: Sudipto Das
History: 2026.02.25 first version
         2026.07.31 adapted from SpinQubit run script
         2026.11.18 renamed to ChargeQ_Run.py; seed now passed to the library
"""

import os

from ChargeQ_Lib import ChargeQubitInfidelity, ChargeQubitProbaDens

# Output directory (relative to Codes/)
os.chdir("../Data_ChargeQ")

if __name__ == "__main__":
    print("Starting Charge Qubit Simulation ...")
    print("=" * 60)

    # ---------------- Parameters ----------------
    # Data for the charge-noise figure (ChargeQ_ChargeNoise_Plots.ipynb) was made with
    #   ChargeQubitInfidelity, n=10000, t_val=[0.5, 0.0], sigma_DA_val=[0.0], sigma_CH=0.1, seed_max=100
    n = 5000  # number of measurement shots
    eps = 10  # energy detuning
    t_val = [0.5, 0.0]  # interdot tunnelling

    sigma_DA_val = [0.0, 0.7]  # detector + amplifier noise std
    sigma_CH = 0.0  # charge-noise std
    seed_max = 1  # number of charge-noise realisations (seeds)

    # ---------------- Run ----------------
    for sigma_DA in sigma_DA_val:
        for t in t_val:
            for seed in range(seed_max):
                ChargeQubitProbaDens(t=t, eps=eps, sigma_DA=sigma_DA, sigma_CH=sigma_CH, n=n, seed=seed)
                # ChargeQubitInfidelity(t=t, eps=eps, sigma_DA=sigma_DA, sigma_CH=sigma_CH, n=n, seed=seed)

                print(f"\n sigma_DA: {sigma_DA}, t: {t}, sigma_CH: {sigma_CH}, seed: {seed}")

    print("\n Computation Done!")
    print("=" * 60)
