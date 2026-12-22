# -*- coding: utf-8 -*-
"""
ChargeQ_Run.py — run charge-qubit readout simulations

Calls the functions in ChargeQ_Lib.py over a parameter grid and writes the
output .dat files to ../Data_ChargeQ.  Run from inside Codes/:

    cd ChargeQubit/Codes
    nohup python3 ChargeQ_Run.py &

Data used by the plotting notebooks (eps = 10 throughout):

  ChargeQ_InstrumentalNoise_Plots.ipynb
    (a) ChargeQubitProbaDens   n=5000,  t=0.0,      sigma_DA in {0.0, 0.7}, sigma_CH=0.0, seed=0
    (b) ChargeQubitInfidelity  n=10000, t in {0.0, 0.5}, sigma_DA in {0.0, 0.7}, sigma_CH=0.0, seed=0
  ChargeQ_ChargeNoise_Plots.ipynb
    (b) ChargeQubitInfidelity  n=10000, t in {0.0, 0.5}, sigma_DA=0.0,
                               sigma_CH=0.0 (seed 0) and sigma_CH=0.1 (seeds 0..99)
  All other panels in both notebooks are analytic.

The parameter block below is the last setting used, not all of these runs.

@author: Sudipto Das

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
                ChargeQubitProbaDens(
                    t=t, eps=eps, sigma_DA=sigma_DA, sigma_CH=sigma_CH, n=n, seed=seed
                )
                # ChargeQubitInfidelity(t=t, eps=eps, sigma_DA=sigma_DA, sigma_CH=sigma_CH, n=n, seed=seed)

                print(
                    f"\n sigma_DA: {sigma_DA}, t: {t}, sigma_CH: {sigma_CH}, seed: {seed}"
                )

    print("\n Computation Done!")
    print("=" * 60)
