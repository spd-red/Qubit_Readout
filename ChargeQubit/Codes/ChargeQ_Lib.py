# -*- coding: utf-8 -*-
"""
ChargeQ_Lib.py — Charge-qubit readout through a QPC (function library)

A double-quantum-dot charge qubit is read out by a quantum point contact
(QPC) treated as a sequence of single-electron measurements (repeated quantum
measurement, QMQ). After N attempted QPC electrons the outcome is the
transmission ratio k = N_t / N.

Energies (t, eps, gamma, sigma_CH) are in ueV; times are in us.

Contents
--------
  Hsys                   2x2 double-quantum-dot (system) Hamiltonian
  ChargeQubitFullHam     4x4 system + meter (QPC) evolution operator U
  draw_xi                charge-fluctuator noise realisation xi ~ N(0, sigma_CH)
  ChargeQubitProbaDens   readout probability density P(k)        -> .dat
  ChargeQubitInfidelity  readout infidelity 1 - F vs. int. time  -> .dat

Noise models
------------
  sigma_DA : detector + amplifier noise, Gaussian and dimensionless. It is
             a std per attempted QPC electron, on the same scale as the QPC
             shot noise sqrt(p(1-p)) ~ 0.5: after N electrons it adds noise of
             std sigma_DA * sqrt(N) to N_t, i.e. sigma_DA / sqrt(N) to k.
  sigma_CH : charge-fluctuator (quasi-static) noise; one realisation per seed
             shifts the meter coupling gamma -> gamma + xi. Average over seeds
             to get the ensemble result.

Output files are written to the current working directory (ChargeQ_Run.py
changes into ../Data_ChargeQ) and are named

  ChargeQ_<Metric>_t{t}_eps{eps}_sigmaDA{sigma_DA}_sigmaCH{sigma_CH}_N{n}_seed{seed}[_state{s}].dat

@author: Sudipto Das

"""

import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

warnings.filterwarnings("ignore")

# ============================================================
# Model constants
# ============================================================
GAMMA = 5.0  # base meter coupling strength
DEL_GAMMA = 0.5  # system-meter interaction strength
DELTA_TAU = np.pi / (4 * (GAMMA - (DEL_GAMMA / 2)))  # interaction time per QPC electron
N_TO_TIME = DELTA_TAU * (6.58e-10 / 1e-6)  # converts QMQ step number -> time (us)


def _out_name(metric, t, eps, sigma_DA, sigma_CH, n, seed):
    """Common output file stem for all metrics."""
    return (
        f"ChargeQ_{metric}"
        f"_t{t}"
        f"_eps{eps}"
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
# System Hamiltonian
# ============================================================
def Hsys(t, eps=10):
    """
    2x2 charge-qubit Hamiltonian  H = eps * sigma_Z + t * sigma_X

    Parameters
    ----------
    t   : float  interdot tunnelling
    eps : float  energy detuning (default 10)
    """
    sigma_X = np.array([[0, 1], [1, 0]])
    sigma_Z = np.array([[1, 0], [0, -1]])

    return eps * sigma_Z + t * sigma_X


# ============================================================
# Full Hamiltonian with measurement operators
# ============================================================
def ChargeQubitFullHam(t=0.0, eps=10, xi=0.0):
    """
    Full 4x4 system-meter Hamiltonian and its evolution operator over DELTA_TAU.

    Parameters
    ----------
    t   : float  interdot tunnelling
    eps : float  energy detuning
    xi  : float  charge-noise shift of the meter coupling (gamma -> gamma + xi)

    Returns
    -------
    U : ndarray (4x4)  time-evolution operator exp(-i H DELTA_TAU)
    """
    gamma_new = GAMMA + xi  # meter coupling strength incl. charge noise

    # System Hamiltonian extended to system (x) meter space
    Hq = np.kron(Hsys(t, eps), np.eye(2))

    # Meter Hamiltonian
    tau_X = np.array([[0, 1], [1, 0]])
    Hm = gamma_new * np.kron(np.eye(2), tau_X)

    # Interaction Hamiltonian
    sigma_R = np.array([[0, 0], [0, 1]])
    Hint = -DEL_GAMMA * np.kron(sigma_R, tau_X)

    H = Hq + Hm + Hint

    # Diagonalise and build evolution operator
    eigenvalues, eigenvectors = eigh(H)
    exp_Hd = np.diag(np.exp(-1j * eigenvalues * DELTA_TAU))
    U = eigenvectors @ exp_Hd @ np.linalg.inv(eigenvectors)

    return U


# ============================================================
# Probability Density
# ============================================================
def ChargeQubitProbaDens(t=0.0, eps=10, sigma_DA=0.0, sigma_CH=0.0, n=1000, seed=0):
    """
    Readout probability density for the ground (state 0) and excited (state 1)
    charge-qubit states. The intrinsic QMQ distribution already contains the
    QPC shot-noise broadening; detector/amplifier noise is added as a Gaussian
    convolution of the final transmission-ratio distribution.

    Parameters
    ----------
    t        : float  interdot tunnelling
    eps      : float  energy detuning
    sigma_DA : float  detector + amplifier noise std per attempted electron
                      (0 -> noiseless QMQ); adds sigma_DA / sqrt(n) RMS noise on k
    sigma_CH : float  charge-fluctuator noise std (0 -> no charge noise)
    n        : int    number of QMQ steps / attempted QPC electrons
    seed     : int    seed of the charge-noise realisation xi

    Output
    ------
    One file per state, columns [k, P(k)]:
        ChargeQ_ProbaDens_..._seed{seed}_state{0|1}.dat

    Returns
    -------
    proba_dens : ndarray, columns [k, P(k)] of the last state (state 1)
    """
    xi = draw_xi(sigma_CH, seed)

    Hsp = Hsys(t, eps)
    U = ChargeQubitFullHam(t, eps, xi)

    # QMQ measurement operators
    M0 = U[1::2, 1::2]
    M1 = U[0::2, 1::2]

    # Energy eigenstates of the charge qubit
    eigenvalues, eigenvectors = eigh(Hsp)

    for state in [0, 1]:  # 0 -> ground, 1 -> excited

        psi_S = eigenvectors[:, state][:, None]
        rho_Q0 = psi_S @ psi_S.conj().T

        # Density-matrix tree: rho_Q[j] = unnormalised density matrix
        # associated with j transmitted electrons.
        rho_Q = [np.zeros((2, 2), dtype=complex) for _ in range(n + 1)]
        rho_Qn = [np.zeros((2, 2), dtype=complex) for _ in range(n + 1)]
        rho_Q[0] = rho_Q0.copy()

        # ---------------- QMQ iterations ----------------
        for i in range(1, n + 1):

            # Nt = 0
            rho_Qn[0] = M0 @ rho_Q[0] @ M0.conj().T

            # 1 <= Nt <= i-1
            for j in range(1, i):
                rho_Qn[j] = (
                    M1 @ rho_Q[j - 1] @ M1.conj().T + M0 @ rho_Q[j] @ M0.conj().T
                )

            # Nt = i
            rho_Qn[i] = M1 @ rho_Q[i - 1] @ M1.conj().T

            rho_Q = [r.copy() for r in rho_Qn]
            rho_Qn = [np.zeros((2, 2), dtype=complex) for _ in range(n + 1)]

        # QMQ probability mass function over Nt = 0..N
        pmf = np.array([np.real(np.trace(rho_Q[j])) for j in range(n + 1)])
        pmf = np.clip(pmf, 0.0, None)  # remove tiny negative round-off

        # ---------------- Detector + amplifier noise ----------------
        #   P_DA(k) = integral dk' P_QMQ(k') G(k - k'; sigma_DA)
        # On the discrete Nt grid the Gaussian width in index units is
        #   sigma = sqrt(N) * sigma_DA
        if sigma_DA > 0.0:
            pmf_DA = gaussian_filter1d(
                pmf,
                sigma=sigma_DA * np.sqrt(n),
                mode="constant",
                cval=0.0,
                truncate=5.0,
            )
            pmf_DA /= np.sum(pmf_DA)  # renormalise on finite interval 0 <= k <= 1
        else:
            pmf /= np.sum(pmf)
            pmf_DA = pmf.copy()

        # Probability mass -> density:  P(k) = N * P_mass(k)
        probability_density = pmf_DA * n
        k = np.arange(n + 1, dtype=float) / n

        proba_dens = np.column_stack((np.round(k, 6), probability_density))

        save_name = _out_name("ProbaDens", t, eps, sigma_DA, sigma_CH, n, seed)
        np.savetxt(save_name + f"_state{state}.dat", proba_dens, comments="")

    return proba_dens


# ============================================================
# Infidelity
# ============================================================
def ChargeQubitInfidelity(
    t=0.0, eps=10, sigma_DA=0.0, sigma_CH=0.0, n=100, seed=0, n_cores=6
):
    """
    Readout infidelity 1 - F as a function of integration time.

    The two initial states run in parallel threads; the QMQ tree is propagated
    with 4x4 superoperators so each step is two BLAS matrix products.

    Parameters
    ----------
    t, eps, sigma_DA, sigma_CH, n, seed : as in ChargeQubitProbaDens
    n_cores : int  total cores; each state-thread gets n_cores // 2 BLAS threads

    Output
    ------
    ChargeQ_Infidelity_..._seed{seed}.dat, columns [tau_int (us), 1 - F]
    """
    if sigma_DA < 0:
        raise ValueError("sigma_DA must be >= 0.")

    xi = draw_xi(sigma_CH, seed)

    Hsp = Hsys(t, eps)
    U = ChargeQubitFullHam(t, eps, xi)

    M0 = U[1::2, 1::2]
    M1 = U[0::2, 1::2]
    M0d = M0.conj().T
    M1d = M1.conj().T

    # Superoperators: vec(L @ rho @ R) = kron(R.T, L) @ vec(rho)
    def make_superop(L, R):
        return np.kron(R.T, L)

    SA = make_superop(M0, M0d)  # M0 rho M0^dagger
    SB = make_superop(M1, M1d)  # M1 rho M1^dagger

    # Transpose once — reused every iteration inside threads
    SA_T = np.ascontiguousarray(SA.T)
    SB_T = np.ascontiguousarray(SB.T)

    eigenvalues, eigenvectors = eigh(Hsp)

    step_size = 100
    out_len = n // step_size + 1
    threshold = 0.5  # decision threshold in transmission-ratio space

    # ── BLAS thread control ──
    try:
        from threadpoolctl import threadpool_limits

        use_threadpoolctl = True
    except ImportError:
        use_threadpoolctl = False
        blas_cores = max(1, n_cores // 2)
        os.environ["OMP_NUM_THREADS"] = str(blas_cores)
        os.environ["OPENBLAS_NUM_THREADS"] = str(blas_cores)
        os.environ["MKL_NUM_THREADS"] = str(blas_cores)
        print(
            f"threadpoolctl not found — set BLAS threads globally to {blas_cores}. "
            f"Install via: pip install threadpoolctl"
        )

    # ── Per-state worker ──
    def run_state(state):
        """
        Full i-loop for one initial state.

        sigma_DA enters only when the QMQ distribution is converted into a
        binary result with threshold k = 0.5: for outcome j at step i the
        measured value is  k_meas = j + N(0, sigma_DA * sqrt(i))  (unnormalised,
        i.e. in Nt units), so the probability of landing on the correct side
        of the threshold is a Gaussian CDF. This is equivalent to convolving
        the PDF with a Gaussian and integrating, but much faster.
        """
        blas_cores = max(1, n_cores // 2)
        ctx = (
            threadpool_limits(limits=blas_cores, user_api="blas")
            if use_threadpoolctl
            else nullcontext()
        )

        rho_trace = np.zeros(out_len)
        tau_seq_loc = np.zeros(out_len)  # only state == 0 fills this

        psi_S = eigenvectors[:, state][:, None]
        rho_Q0 = psi_S @ psi_S.conj().T

        # Preallocated stack of vec(rho_j) — no reallocation in hot loop
        rho_vec_stack = np.zeros((n + 1, 4), dtype=complex)
        rho_vec_stack[0] = rho_Q0.ravel(order="F")

        seq_data = 0

        with ctx:
            for i in range(1, n + 1):

                cur = rho_vec_stack[:i]  # view, shape (i, 4)
                rho_Qn_vec = np.empty((i + 1, 4), dtype=complex)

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

                    # Trace = vec[0] + vec[3] for column-major vec(rho)
                    traces = np.real(rho_Qn_vec[:, 0] + rho_Qn_vec[:, 3])

                    if sigma_DA > 0.0:
                        k_vals = np.arange(i + 1, dtype=float)

                        if state == 0:
                            # correct: k_meas <= 0.5 i
                            correct_weights = ndtr(
                                (threshold * i - k_vals) / (sigma_DA * np.sqrt(i))
                            )
                            rho_trace[seq_data] = np.dot(traces, correct_weights)
                            tau_seq_loc[seq_data] = N_TO_TIME * i
                        else:
                            # correct: k_meas >= 0.5 i
                            correct_weights = ndtr(
                                (k_vals - threshold * i) / (sigma_DA * np.sqrt(i))
                            )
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

    # ── Launch both states in parallel ──
    # Threads (not processes): numpy/BLAS releases the GIL and the
    # superoperators are shared read-only without pickling.
    print(f"Launching 2 state-threads, each with {max(1, n_cores // 2)} BLAS cores")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_state, s) for s in [0, 1]]
        results = [f.result() for f in futures]

    # ── Assemble output ──
    rho_trace_R = np.zeros(out_len)
    rho_trace_L = np.zeros(out_len)
    tau_seq = np.zeros(out_len)

    for state, rho_trace, tau_seq_loc in results:
        if state == 0:
            rho_trace_R = rho_trace
            tau_seq = tau_seq_loc
        else:
            rho_trace_L = rho_trace

    # Infidelity: 1 - F,  F = (F_state0 + F_state1) / 2
    infidelity = np.array(
        [
            [tau_seq[tt], 1 - 0.5 * (rho_trace_L[tt] + rho_trace_R[tt])]
            for tt in range(out_len)
        ]
    )

    save_name = _out_name("Infidelity", t, eps, sigma_DA, sigma_CH, n, seed)
    np.savetxt(save_name + ".dat", infidelity)

    return infidelity
