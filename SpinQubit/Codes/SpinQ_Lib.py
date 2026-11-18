# -*- coding: utf-8 -*-
"""
SpinQ_Lib.py — Spin-qubit (DQD with micromagnet) readout through a QPC (function library)

Contents
--------
  Ham_Spin_prod           6x6 two-spin DQD Hamiltonian, product basis (used by Hsys)
  Ham_Spin_ST             same, singlet-triplet basis            (alternative, not used by default)
  Ham_Spin_prod_rot       same, rotated local-spin basis         (alternative, no ESD support)
  Hsys                    system Hamiltonian at the calibrated fields (Bext = 0.2 T)
  SpinQubitFullHam        12x12 system + meter (QPC) evolution operator U
  draw_xi                 charge-fluctuator noise realisation xi ~ N(0, sigma_CH)
  SpinQubitInfidelity     readout infidelity 1 - F vs. integration time          -> .dat
  SpinQubitQNDInfidelity  state-resolved QND infidelity vs. integration time     -> .dat
  SpinQubitLeakage        leakage out of the {gs, ex} qubit subspace vs. time    -> .dat

Noise models / switches
-----------------------
  sigma_DA : detector + amplifier noise (Gaussian, per measurement)
  sigma_CH : charge-fluctuator noise; shifts the meter coupling gamma -> gamma + xi
  esd      : include electrostatic displacement (ESD) of the dots in the interaction

Output files are written to the current working directory (SpinQ_Run.py changes
into ../Data_SpinQ) and are named

  SpinQ_<Metric>_B{Bext}_t{t}_eps{eps}_esd{0|1}_sigmaDA{sigma_DA}_sigmaCH{sigma_CH}_N{n}_seed{seed}.dat
  SpinQ_Leakage_B{Bext}_t{t}_eps{eps}_esd{0|1}_sigmaCH{sigma_CH}_N{n}_seed{seed}_state{gs|ex}.dat

@author: Sudipto Das
History: 2026.02.24 adapted from the charge-qubit code (superoperator + BLAS parallelisation)
         2026.02.28 micromagnet field gradients in Hsp & Hint
         2026.03.18 electrostatic shift along x, Bext along y, qubit in x-y plane
         2026.04.10 singlet-triplet basis for leakage modelling
         2026.10.13 Infidelity and QND infidelity with detector-amplifier noise sigma_DA (v07)
         2026.11.18 renamed to SpinQ_Lib.py; explicit esd/sigma_CH/seed arguments, unified file names
"""

import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr

warnings.filterwarnings("ignore")

# ============================================================
# Model constants
# ============================================================
g = 2.0  # electron g-factor
mu = 57.88  # Bohr magneton (ueV / T)

U_CHARGING = 1000  # on-site charging energy (ueV)

# Calibrated dot fields at Bext = 0.2 T (mT)
BL_CALIB = np.array([27.169, 0.0, 337.494])
BR_CALIB = np.array([0.0, 0.0, 344.625])

# Field change from electrostatic displacement of the dots (mT)
DBL_ESD = np.array([0.135, 0.009, -0.048])
DBR_ESD = np.array([0.404, -0.028, -0.068])

GAMMA = 5.0  # base meter coupling strength
DEL_GAMMA = 0.5  # system-meter interaction strength
DELTA_TAU = np.pi / (4 * (GAMMA - (DEL_GAMMA / 2)))  # interaction time per QPC electron
N_TO_TIME = DELTA_TAU * (6.58e-10 / 1e-6)  # converts QMQ step number -> time (us)


def _out_name(metric, Bext, t, eps, esd, sigma_DA, sigma_CH, n, seed):
    """Common output file stem for Infidelity / QNDInfidelity."""
    return (
        f"SpinQ_{metric}"
        f"_B{Bext}"
        f"_t{t}"
        f"_eps{eps}"
        f"_esd{int(esd)}"
        f"_sigmaDA{sigma_DA}"
        f"_sigmaCH{sigma_CH}"
        f"_N{n}"
        f"_seed{seed}"
    )


def draw_xi(sigma_CH, seed):
    """
    Charge-fluctuator noise realisation xi ~ N(0, sigma_CH) for a given seed.
    Returns 0.0 for the noiseless case sigma_CH = 0.
    """
    if sigma_CH == 0.0:
        return 0.0
    np.random.seed(seed)
    return np.random.normal(loc=0, scale=sigma_CH)


# ============================================================
# Spin Hamiltonians (6x6)
# ============================================================
def Ham_Spin_prod(U, eps, t, Bl, Br, g=2.0, mu=57.88):
    """
    Two-spin DQD Hamiltonian in the product basis
        { |ud,0>, |u,u>, |u,d>, |d,u>, |d,d>, |0,ud> }
    Bl, Br : local fields of the left / right dot in mT.
    """
    Blx, Bly, Blz = Bl / 1000  # mT -> T
    Brx, Bry, Brz = Br / 1000  # mT -> T

    return np.array(
        [
            [eps + U, 0, t, -t, 0, 0],
            [
                0,
                (Blz + Brz) * g * mu / 2,
                (Brx - 1j * Bry) * g * mu / 2,
                (Blx - 1j * Bly) * g * mu / 2,
                0,
                0,
            ],
            [
                t,
                (Brx + 1j * Bry) * g * mu / 2,
                (Blz - Brz) * g * mu / 2,
                0,
                (Blx - 1j * Bly) * g * mu / 2,
                t,
            ],
            [
                -t,
                (Blx + 1j * Bly) * g * mu / 2,
                0,
                (-Blz + Brz) * g * mu / 2,
                (Brx - 1j * Bry) * g * mu / 2,
                -t,
            ],
            [
                0,
                0,
                (Blx + 1j * Bly) * g * mu / 2,
                (Brx + 1j * Bry) * g * mu / 2,
                -(Blz + Brz) * g * mu / 2,
                0,
            ],
            [0, 0, t, -t, 0, -eps + U],
        ]
    )


def Ham_Spin_ST(U, eps, t, Bs, Ba, g=2.0, mu=57.88):
    """
    Two-spin DQD Hamiltonian in the singlet-triplet basis
        { |ud,0>, T+, T0, S0, T-, |0,ud> }
    Bs, Ba : sum / difference fields in mT.  (Alternative; not used by Hsys.)
    """
    Bsx, Bsy, Bsz = Bs / 1000  # mT -> T
    Bax, Bay, Baz = Ba / 1000  # mT -> T

    e_Bsz = (Bsz) * g * mu
    e_Baz = (Baz) * g * mu
    e_Bsxy = (Bsx + 1j * Bsy) * g * mu / math.sqrt(2)
    e_Baxy = (Bax + 1j * Bay) * g * mu / math.sqrt(2)

    sq2 = math.sqrt(2)
    return np.array(
        [
            [eps + U, 0, 0, sq2 * t, 0, 0],
            [0, e_Bsz, e_Bsxy.conjugate(), -e_Baxy, 0, 0],
            [0, e_Bsxy, 0, e_Baz, e_Bsxy.conjugate(), 0],
            [sq2 * t, -e_Baxy.conjugate(), e_Baz, 0, e_Baxy.conjugate(), sq2 * t],
            [0, 0, e_Bsxy, e_Baxy, -e_Bsz, 0],
            [0, 0, 0, sq2 * t, 0, -eps + U],
        ]
    )


def Ham_Spin_prod_rot(U, epsilon, t, Bl, Br, g=2.0, mu=57.88):
    """
    Two-spin DQD Hamiltonian in the basis rotated to the local left-dot field.
    (Alternative; not used by Hsys — ESD cannot be added in this form.)
    """
    scale = 0.5 * g * mu / 1000.0
    BLx, BLy, BLz = scale * np.array(Bl)
    BRx, BRy, BRz = scale * np.array(Br)

    BL = np.sqrt(BLx**2 + BLz**2)  # magnitude of the left-dot field

    denom1 = np.sqrt(2.0 + (2.0 * BLz * (BL + BLz)) / (BLx**2))
    denom2 = np.sqrt(2.0 + (2.0 * BLz * (-BL + BLz)) / (BLx**2))

    f1 = t / denom1
    f2 = t / denom2

    return np.array(
        [
            [U + epsilon, -f1, -f2, f2, -f1, 0],
            [-f1, BL + BRz, 0, 0, 0, -f1],
            [-f2, 0, -BL + BRz, 0, 0, -f2],
            [f2, 0, 0, BL - BRz, 0, f2],
            [-f1, 0, 0, 0, -BL - BRz, -f1],
            [0, -f1, -f2, f2, -f1, U - epsilon],
        ]
    )


# ============================================================
# System Hamiltonian
# ============================================================
def Hsys(Bext=0.0, t=0.0, eps=1050):
    """
    6x6 spin-qubit Hamiltonian at the calibrated dot fields BL_CALIB, BR_CALIB.

    Parameters
    ----------
    Bext : float  external field (T). NOTE: currently only a label — the dot
                  fields are the fixed calibration at Bext = 0.2 T.
    t    : float  interdot tunnelling (ueV)
    eps  : float  detuning (ueV, default 1050)
    """
    return Ham_Spin_prod(U_CHARGING, eps, t, BL_CALIB, BR_CALIB)


# ============================================================
# Full Hamiltonian with measurement operators
# ============================================================
def SpinQubitFullHam(Bext=0.0, t=0.0, eps=1050, xi=0.0, esd=False):
    """
    Full 12x12 system-meter Hamiltonian and its evolution operator over DELTA_TAU.

    Parameters
    ----------
    Bext, t, eps : as in Hsys
    xi  : float  charge-noise shift of the meter coupling (gamma -> gamma + xi)
    esd : bool   include the electrostatic-displacement field change in Hint

    Returns
    -------
    U : ndarray (12x12)  time-evolution operator exp(-i H DELTA_TAU)
    """
    gamma_new = GAMMA + xi  # meter coupling strength incl. charge noise

    # System Hamiltonian extended to system (x) meter space
    Hq = np.kron(Hsys(Bext, t, eps), np.eye(2))

    # Meter Hamiltonian
    tau_X = np.array([[0, 1], [1, 0]])
    Hm = gamma_new * np.kron(np.eye(6), tau_X)

    # Singlet S(0,2) projector: the meter couples to the (0,2) charge state
    s02 = np.array([[0, 0, 0, 0, 0, 1]]).T
    s02_prod = s02 @ s02.T

    # Interaction Hamiltonian (+ electrostatic displacement of both dots)
    Hint = -np.kron(DEL_GAMMA * s02_prod, tau_X)
    if esd:
        Hint_ESD = np.kron(Ham_Spin_prod(0, 0, 0, DBL_ESD, DBR_ESD), tau_X)
        Hint = Hint - Hint_ESD

    H = Hq + Hm + Hint

    # Diagonalise and build evolution operator
    eigenvalues, eigenvectors = eigh(H)
    exp_Hd = np.diag(np.exp(-1j * eigenvalues * DELTA_TAU))
    U = eigenvectors @ exp_Hd @ np.linalg.inv(eigenvectors)

    return U


# ============================================================
# Shared helpers for the measurement-tree metrics
# ============================================================
def _measurement_superops(U):
    """QMQ measurement operators M0, M1 and their (transposed) superoperators."""
    M0 = U[1::2, 1::2]
    M1 = U[0::2, 1::2]

    # vec(L @ rho @ R) = kron(R.T, L) @ vec(rho)
    SA = np.kron(M0.conj(), M0)  # M0 rho M0^dagger   (R = M0^dagger -> R.T = M0^*)
    SB = np.kron(M1.conj(), M1)  # M1 rho M1^dagger

    # Transposed once — reused every iteration inside threads
    return np.ascontiguousarray(SA.T), np.ascontiguousarray(SB.T)


def _blas_setup(n_cores):
    """Return a factory for per-thread BLAS limits (threadpoolctl if available)."""
    blas_cores = max(1, n_cores // 2)
    try:
        from threadpoolctl import threadpool_limits

        return lambda: threadpool_limits(limits=blas_cores, user_api="blas")
    except ImportError:
        os.environ["OMP_NUM_THREADS"] = str(blas_cores)
        os.environ["OPENBLAS_NUM_THREADS"] = str(blas_cores)
        os.environ["MKL_NUM_THREADS"] = str(blas_cores)
        print(
            f"threadpoolctl not found — set BLAS threads globally to {blas_cores}. "
            f"Install via: pip install threadpoolctl"
        )
        return nullcontext


# Diagonal of a column-major vec(rho) for a 6x6 rho: vec[0], vec[7], ..., vec[35]
_DIAG_IDX = [0, 7, 14, 21, 28, 35]


# ============================================================
# Infidelity
# ============================================================
def SpinQubitInfidelity(
    Bext=0.0, t=0.0, eps=1050, sigma_DA=0.0, sigma_CH=0.0, n=100, seed=0, esd=False, n_cores=10
):
    """
    Readout infidelity 1 - F as a function of integration time.

    sigma_DA enters when the QMQ distribution is converted into a binary result
    with threshold k = i/2: the measured count is  k + N(0, sigma_DA * sqrt(i)),
    so P(correct | k) is a Gaussian CDF (sigma_DA = 0 -> hard threshold).

    Output: SpinQ_Infidelity_....dat, columns [tau_int (us), 1 - F]
    """
    xi = draw_xi(sigma_CH, seed)

    Hsp = Hsys(Bext, t, eps)
    U = SpinQubitFullHam(Bext, t, eps, xi, esd)
    SA_T, SB_T = _measurement_superops(U)

    eigenvalues, eigenvectors = eigh(Hsp)

    step_size = 200
    # Samples occur at i=1 and i=9, 209, ...; count them exactly.
    out_len = int(n > 0) + len(range(9, n + 1, step_size))
    threshold = 0.5  # decision threshold in transmission-ratio space

    blas_ctx = _blas_setup(n_cores)

    def run_state(state):
        """Full i-loop for one initial state (n_cores // 2 BLAS threads)."""
        rho_trace = np.zeros(out_len)
        tau_seq_loc = np.zeros(out_len)  # only state == 0 fills this

        psi_S = eigenvectors[:, state][:, None]
        rho_Q0 = psi_S @ psi_S.conj().T

        # Preallocated stack of vec(rho_j) — no reallocation in hot loop
        rho_vec_stack = np.zeros((n + 1, 36), dtype=complex)
        rho_vec_stack[0] = rho_Q0.ravel(order="F")

        seq_data = 0

        with blas_ctx():
            for i in range(1, n + 1):
                cur = rho_vec_stack[:i]  # view, shape (i, 36)
                rho_Qn_vec = np.empty((i + 1, 36), dtype=complex)

                # Boundaries
                rho_Qn_vec[0] = cur[0] @ SA_T
                rho_Qn_vec[i] = cur[-1] @ SB_T

                # Interior: rho_j = M1 rho_{j-1} M1^dag + M0 rho_j M0^dag
                if i > 1:
                    rho_Qn_vec[1:i] = cur[: i - 1] @ SB_T + cur[1:i] @ SA_T

                # Sample at required steps
                if i == 1 or i % step_size == 9:
                    half_floor = math.floor(i / 2)
                    half_ceil = math.ceil(i / 2)

                    traces = np.real(rho_Qn_vec[:, _DIAG_IDX].sum(axis=1))

                    if sigma_DA > 0.0:
                        k_vals = np.arange(i + 1, dtype=float)

                        if state == 0:
                            # correct: k_meas <= i/2
                            correct_weights = ndtr((threshold * i - k_vals) / (sigma_DA * np.sqrt(i)))
                            rho_trace[seq_data] = np.dot(traces, correct_weights)
                            tau_seq_loc[seq_data] = N_TO_TIME * i
                        else:
                            # correct: k_meas >= i/2
                            correct_weights = ndtr((k_vals - threshold * i) / (sigma_DA * np.sqrt(i)))
                            rho_trace[seq_data] = np.dot(traces, correct_weights)

                    else:
                        # sigma_DA = 0: hard threshold
                        if state == 0:
                            rho_trace[seq_data] = traces[: half_floor + 1].sum()
                            tau_seq_loc[seq_data] = N_TO_TIME * i
                        else:
                            rho_trace[seq_data] = traces[half_ceil : i + 1].sum()

                    seq_data += 1

                # Advance stack in place
                rho_vec_stack[: i + 1] = rho_Qn_vec

        return state, rho_trace, tau_seq_loc

    # Threads (not processes): numpy/BLAS releases the GIL and the
    # superoperators are shared read-only without pickling.
    print(f"Computing Infidelity: Launching 2 state-threads, each with {max(1, n_cores // 2)} BLAS cores")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [f.result() for f in [executor.submit(run_state, s) for s in [0, 1]]]

    rho_trace_R = rho_trace_L = tau_seq = np.zeros(out_len)
    for state, rho_trace, tau_seq_loc in results:
        if state == 0:
            rho_trace_R, tau_seq = rho_trace, tau_seq_loc
        else:
            rho_trace_L = rho_trace

    # Infidelity: 1 - F,  F = (F_state0 + F_state1) / 2
    infidelity = np.array(
        [[tau_seq[tt], 1 - 0.5 * (rho_trace_L[tt] + rho_trace_R[tt])] for tt in range(out_len)]
    )

    save_name = _out_name("Infidelity", Bext, t, eps, esd, sigma_DA, sigma_CH, n, seed)
    np.savetxt(save_name + ".dat", infidelity)

    return infidelity


# ============================================================
# QND Infidelity
# ============================================================
def SpinQubitQNDInfidelity(
    Bext=0.0, t=0.0, eps=1050, sigma_DA=0.0, sigma_CH=0.0, n=100, seed=0, esd=False, n_cores=10
):
    """
    State-resolved QND infidelity with detector-amplifier noise.

    Gaussian decision weights (as in SpinQubitInfidelity) select the correct
    readout; projection onto the initial state then gives the joint probability
    of correct readout AND state preservation. sigma_DA = 0 uses the hard threshold.

    Output: SpinQ_QNDInfidelity_....dat, columns
            [tau_int (us), 1 - F_QND(S(0,2) / ground), 1 - F_QND(down-down / excited)]
    """
    xi = draw_xi(sigma_CH, seed)

    Hsp = Hsys(Bext, t, eps)
    U = SpinQubitFullHam(Bext, t, eps, xi, esd)
    SA_T, SB_T = _measurement_superops(U)

    eigenvalues, eigenvectors = eigh(Hsp)

    step_size = 200
    out_len = int(n > 0) + len(range(9, n + 1, step_size))
    threshold = 0.5

    blas_ctx = _blas_setup(n_cores)

    def run_state(state):
        """Full i-loop for one initial state (n_cores // 2 BLAS threads)."""
        rho_trace = np.zeros(out_len)
        tau_seq_loc = np.zeros(out_len)  # only state == 0 fills this

        psi_S = eigenvectors[:, state][:, None]
        rho_Q0 = psi_S @ psi_S.conj().T

        # Projector onto the initially prepared state (vectorised)
        P_initial_vec = rho_Q0.ravel(order="F")

        rho_vec_stack = np.zeros((n + 1, 36), dtype=complex)
        rho_vec_stack[0] = rho_Q0.ravel(order="F")

        seq_data = 0

        with blas_ctx():
            for i in range(1, n + 1):
                cur = rho_vec_stack[:i]
                rho_Qn_vec = np.empty((i + 1, 36), dtype=complex)

                rho_Qn_vec[0] = cur[0] @ SA_T
                rho_Qn_vec[i] = cur[-1] @ SB_T
                if i > 1:
                    rho_Qn_vec[1:i] = cur[: i - 1] @ SB_T + cur[1:i] @ SA_T

                if i == 1 or i % step_size == 9:
                    if sigma_DA > 0.0:
                        k_vals = np.arange(i + 1, dtype=float)
                        count_std = sigma_DA * np.sqrt(i)

                        if state == 0:
                            correct_weights = ndtr((threshold * i - k_vals) / count_std)
                        else:
                            correct_weights = ndtr((k_vals - threshold * i) / count_std)

                        # Weight the unnormalised branch density matrices so
                        # readout errors retain their correlation with the state.
                        accepted_vec = correct_weights @ rho_Qn_vec
                    else:
                        # Noiseless rule: state 0 for k/i <= 1/2, state 1 for k/i > 1/2
                        first_high = i // 2 + 1
                        if state == 0:
                            accepted_vec = rho_Qn_vec[:first_high].sum(axis=0)
                        else:
                            accepted_vec = rho_Qn_vec[first_high : i + 1].sum(axis=0)

                    # Joint success probability <s|rho_correct|s>
                    rho_trace[seq_data] = np.real(np.vdot(P_initial_vec, accepted_vec))

                    if state == 0:
                        tau_seq_loc[seq_data] = N_TO_TIME * i

                    seq_data += 1

                rho_vec_stack[: i + 1] = rho_Qn_vec

        return state, rho_trace, tau_seq_loc

    print(f"Computing QND Infidelity: Launching 2 state-threads, each with {max(1, n_cores // 2)} BLAS cores")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [f.result() for f in [executor.submit(run_state, s) for s in [0, 1]]]

    rho_trace_R = rho_trace_L = tau_seq = np.zeros(out_len)
    for state, rho_trace, tau_seq_loc in results:
        if state == 0:
            rho_trace_R, tau_seq = rho_trace, tau_seq_loc
        else:
            rho_trace_L = rho_trace

    qnd_infidelity = np.array(
        [
            [tau_seq[tt], 1.0 - rho_trace_R[tt], 1.0 - rho_trace_L[tt]]  # S(0,2) | down-down
            for tt in range(out_len)
        ]
    )

    save_name = _out_name("QNDInfidelity", Bext, t, eps, esd, sigma_DA, sigma_CH, n, seed)
    np.savetxt(save_name + ".dat", qnd_infidelity)

    return qnd_infidelity


# ============================================================
# Leakage
# ============================================================
def SpinQubitLeakage(
    Bext=0.0, t=0.0, eps=1050, sigma_CH=0.0, n=1000, init_state="ex", seed=0, esd=False, n_cores=10
):
    """
    Leakage out of the qubit subspace {gs, ex} during continuous QPC measurement.

    Both measurement outcomes are summed each step (no measurement tree), so
        vec(rho_i) = S_total @ vec(rho_{i-1}),  S_total = kron(M0^*, M0) + kron(M1^*, M1)
    and  leakage_i = Re( vec(Pleak^dag) . vec(rho_i) ),  Pleak = 1 - |gs><gs| - |ex><ex|.

    Parameters
    ----------
    Bext, t, eps, sigma_CH, seed, esd : as in SpinQubitInfidelity
    n          : int  number of QMQ steps
    init_state : "gs" or "ex"  initial qubit state
    n_cores    : int  BLAS threads

    Output
    ------
    SpinQ_Leakage_..._seed{seed}_state{gs|ex}.dat, columns [tau_int (us), leakage]
    (every 100th step)
    """
    if init_state not in ("gs", "ex"):
        raise ValueError(f"Invalid init_state: {init_state}. Must be 'ex' or 'gs'.")

    xi = draw_xi(sigma_CH, seed)

    Hsp = Hsys(Bext, t, eps)  # 6 x 6
    U = SpinQubitFullHam(Bext, t, eps, xi, esd)  # 12 x 12

    M0 = U[1::2, 1::2]
    M1 = U[0::2, 1::2]
    M0d = M0.conj().T
    M1d = M1.conj().T

    # Eigenstates (eigh: ascending eigenvalues)
    eigenvalues, eigenvectors = eigh(Hsp)
    gs_vec = eigenvectors[:, 0]
    ex_vec = eigenvectors[:, 1]

    rho_gs = gs_vec[:, None] @ gs_vec[None, :].conj()
    rho_ex = ex_vec[:, None] @ ex_vec[None, :].conj()

    Pleak = np.eye(6, dtype=complex) - rho_gs - rho_ex
    rho0 = rho_ex.copy() if init_state == "ex" else rho_gs.copy()

    S_total = np.kron(M0d.T, M0) + np.kron(M1d.T, M1)  # (36, 36), computed once
    pleak_vec = Pleak.conj().ravel(order="F")  # (36,)

    step_size = 100

    try:
        from threadpoolctl import threadpool_limits

        blas_ctx = threadpool_limits(limits=n_cores, user_api="blas")
    except ImportError:
        blas_ctx = nullcontext()
        os.environ["OMP_NUM_THREADS"] = str(n_cores)
        os.environ["OPENBLAS_NUM_THREADS"] = str(n_cores)
        os.environ["MKL_NUM_THREADS"] = str(n_cores)

    print(f"Computing Leakage: t={t}, Bext={Bext}, N={n}, BLAS cores={n_cores}")

    with blas_ctx:
        rho0_vec = rho0.ravel(order="F")

        # Trajectory rho_traj[i] = S_total^(i+1) @ rho0_vec  (sequential matvecs)
        rho_traj = np.empty((n, 36), dtype=complex)
        rho_traj[0] = S_total @ rho0_vec
        for i in range(1, n):
            rho_traj[i] = S_total @ rho_traj[i - 1]

        # All leakage values in one (n,36)@(36,) product
        leakage = np.real(rho_traj @ pleak_vec)
        tau_axis = N_TO_TIME * np.arange(1, n + 1)

    dataleak = np.column_stack([tau_axis[::step_size], leakage[::step_size]])

    save_name = (
        f"SpinQ_Leakage_B{Bext}_t{t}_eps{eps}_esd{int(esd)}"
        f"_sigmaCH{sigma_CH}_N{n}_seed{seed}_state{init_state}"
    )
    np.savetxt(save_name + ".dat", dataleak)

    return dataleak
