# -*- coding: utf-8 -*-
"""
SpinQ_Run.py — run spin-qubit readout simulations

Calls the functions in SpinQ_Lib.py over a parameter grid and writes the
output .dat files to ../Data_SpinQ.  Run from inside Codes/:

    cd SpinQubit/Codes
    nohup python3 SpinQ_Run.py &

@author: Sudipto Das

"""

import os
from datetime import datetime

from SpinQ_Lib import SpinQubitInfidelity, SpinQubitLeakage, SpinQubitQNDInfidelity

# Output directory (relative to Codes/)
os.chdir("../Data_SpinQ")

if __name__ == "__main__":
    print("Starting Spin Qubit Simulation ...")
    print("=" * 60)

    # ---------------- Parameters ----------------
    esd = True  # include electrostatic displacement (ESD) of the dots
    n = 10000  # number of measurement shots
    eps = 1050  # detuning (ueV)
    Bext_val = [0.2]  # external field (T)
    t_val = [0.0]  # interdot tunnelling (ueV); e.g. [2.0, 0.5, 0.1, 0.0]

    sigma_DA_val = [0.0]  # detector + amplifier noise std; e.g. [0.0, 0.7]
    sigma_CH = 0.0  # charge-noise std [0.0, 0.1] mueV
    seed_max = 1  # number of charge-noise realisations (seeds)

    n_cores = 10

    # ---------------- Run ----------------
    print(f"Start Time Stamp: {datetime.now().strftime('%H.%M.%S')}")
    for Bext in Bext_val:
        for sigma_DA in sigma_DA_val:
            for t in t_val:
                for seed in range(seed_max):
                    print(
                        f"\nBext: {Bext}, sigma_DA: {sigma_DA}, t: {t}, sigma_CH: {sigma_CH}, seed: {seed}"
                    )

                    SpinQubitInfidelity(
                        Bext=Bext,
                        t=t,
                        eps=eps,
                        sigma_DA=sigma_DA,
                        sigma_CH=sigma_CH,
                        n=n,
                        seed=seed,
                        esd=esd,
                        n_cores=n_cores,
                    )

                    # SpinQubitQNDInfidelity(
                    #     Bext=Bext,
                    #     t=t,
                    #     eps=eps,
                    #     sigma_DA=sigma_DA,
                    #     sigma_CH=sigma_CH,
                    #     n=n,
                    #     seed=seed,
                    #     esd=esd,
                    #     n_cores=n_cores,
                    # )

                    # SpinQubitLeakage(
                    #     Bext=Bext,
                    #     t=t,
                    #     eps=eps,
                    #     sigma_CH=sigma_CH,
                    #     n=n,
                    #     init_state="ex",
                    #     seed=seed,
                    #     esd=esd,
                    #     n_cores=n_cores,
                    # )

                    print(f"End Time Stamp: {datetime.now().strftime('%H.%M.%S')}")

    print("\n Computation Done!")
    print("=" * 60)
