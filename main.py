import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import interp1d, PchipInterpolator
from scipy.optimize import brentq

parameters_file = 'simulate.json'
data = 'All_pairs_sequential.csv'

X_COL, U_COL = "sto", "p"
OCP_FILES = {"si_c": "Silicon_OCP_Lithiation_verbrugge.xlsx",
             "si_d": "Silicon_OCP_Delithiation_verbrugge.xlsx",
             "gr_c": "Graphite_OCP_Lithiation.xlsx",
             "gr_d": "Graphite_OCP_Delithiation.xlsx",
             "ps_c": "NMC622_OCP_Delithiation.xlsx",
             "ps_d": "NMC622_OCP_Lithiation.xlsx"}

DX = 0.0005                                    # stoichiometry interval
X_GRID = np.linspace(0.0, 1.0, int(round(1.0 / DX)) + 1)   # 0, 0.0005, ..., 1 (2001 points)
I_REST = 1e-3                                  # |I| below this counts as rest

# ---- hysteresis (single-state Plett: h <- h* + (h - h*) exp(-kappa |dx|)) ----
KAPPA_SI = 12.0          # Si, per unit of Si stoichiometry
KAPPA_GR = 150.0         # Gr, per unit of Gr stoichiometry
GAMMA = 50.0             # cathode, per fraction of Cn: kappa_p = GAMMA * Cp / Cn

# ---- options ----
SMOOTH_OCP = True        # smooth the OCPs before use (needed for the slopes dx/dU:
                         # the noisy Gr delithiation file leaves flat grid segments)
N_KNOTS = 120            # knots of the smoothing
REEQUILIBRATE = True     # True: re-solve the lithium balance at the start of every
                         # step, so U_si = U_gr = U_n is restored each step.
                         # False: x_si, x_gr are only integrated; on this data U_si and
                         # U_gr then drift up to 306 mV apart and the split goes wrong
OUT_CSV = "two_particle_results.csv"
OUT_PNG = "two_particle_results.png"


# ----------------------------- OCP handling -------------------------------
def load_ocp_raw(f, n=1000):
    """(sto, p) as in simulate.py: orientation fix + isotonic monotone."""
    d = pd.read_excel(f)
    x = pd.to_numeric(d[X_COL], errors="coerce").to_numpy(float)
    U = pd.to_numeric(d[U_COL], errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(U)
    x, U = x[ok], U[ok]
    o = np.argsort(x); x, U = x[o], U[o]
    if np.polyfit(x, U, 1)[0] > 0:
        x, U = (1 - x)[::-1], U[::-1]
    return x, IsotonicRegression(increasing=False).fit_transform(x, U)


def interpolate_ocp(x, U, x_grid=X_GRID):
    """Linear interpolation onto x_grid, then made strictly falling so that
    the inverse x(U) is single-valued (isotonic output has flat steps)."""
    Ug = np.interp(x_grid, x, U)
    return np.minimum.accumulate(Ug - 1e-9 * np.arange(len(x_grid)))


def smooth_ocp(x, U, x_grid=X_GRID):
    """Isotonic staircase -> N_KNOTS bin means -> monotone PCHIP on x_grid.
    Removes the flat steps of noisy files, so dx/dU stays finite."""
    edges = np.linspace(x.min(), x.max(), N_KNOTS + 1)
    k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, N_KNOTS - 1)
    c = np.bincount(k, minlength=N_KNOTS); m = c > 0
    xk = np.bincount(k, weights=x, minlength=N_KNOTS)[m] / c[m]
    Uk = np.bincount(k, weights=U, minlength=N_KNOTS)[m] / c[m]
    Uk = np.minimum.accumulate(Uk - 1e-6 * np.arange(len(Uk)))
    Ug = PchipInterpolator(xk, Uk, extrapolate=False)(x_grid)
    Ug = np.where(x_grid < xk[0], Uk[0], np.where(x_grid > xk[-1], Uk[-1], Ug))
    return np.minimum.accumulate(Ug - 1e-9 * np.arange(len(x_grid)))


def read_profile(path):
    df = pd.read_csv(path)
    t = df["Time(S)"].to_numpy()
    I = df["Current(A)"].to_numpy()
    V = df["Voltage(V)"].to_numpy()
    cumulative_capacity = df["Cumulative_Capacity(Ah)"].to_numpy()
    return t, I, V, cumulative_capacity


# ----------------------------- initial state ------------------------------
def start_direction(I):
    """Direction of the first non-zero current, and the branch the cell sits on
    before it: before a charge the cell came from a discharge (h = 1,
    delithiation branch); before a discharge it came from a charge (h = 0)."""
    active = np.flatnonzero(np.abs(I) > I_REST)
    if len(active) == 0:
        return None, None
    if I[active[0]] > 0:
        return "ch", 1.0
    return "dch", 0.0


def branch_keys(h):
    """OCP keys for a pure branch. h = 1: discharge direction
    (anode delithiation, cathode lithiation); h = 0: charge direction."""
    if h == 1.0:
        return "si_d1", "gr_d", "ps_d"
    return "si_c1", "gr_c", "ps_c"


def make_inverse(U_curve):
    """x(U) for a falling OCP on X_GRID; below the range x = 1, above x = 0."""
    return interp1d(U_curve[::-1], X_GRID[::-1], kind="linear",
                    bounds_error=False, fill_value=(1.0, 0.0))


def anode_potential(x_n, xsi_of_U, xgr_of_U, U_lo, U_hi, C_si, C_gr):
    """Common anode potential from C_si*x_si(U) + C_gr*x_gr(U) = C_n*x_n."""
    C_n = C_si + C_gr
    f = lambda U: C_si * float(xsi_of_U(U)) + C_gr * float(xgr_of_U(U)) - C_n * x_n
    U_n = brentq(f, U_lo, U_hi, xtol=1e-12)
    return U_n, float(xsi_of_U(U_n)), float(xgr_of_U(U_n))


def initial_state(I, V, param, ocp):
    """d0 from the first measured voltage: V[0] = U_p(x_p(d0)) - U_n(x_n(d0))."""
    C_si, C_gr, C_p = param["Csi"], param["Cgr"], param["Cp"]
    C_n = C_si + C_gr

    direction, h_i = start_direction(I)
    if direction is None:
        raise ValueError("the profile has no current: nothing to simulate")
    si_key, gr_key, ps_key = branch_keys(h_i)
    print(f"first current: {'charge' if direction == 'ch' else 'discharge'};  "
          f"start branch h = {h_i:g} ({si_key}, {gr_key}, {ps_key})")
    if abs(I[0]) > I_REST:
        print(f"note: I[0] = {I[0]:+.4f} A, so V[0] = {V[0]:.4f} V includes overpotential")

    Up_of_x = interp1d(X_GRID, ocp[ps_key], kind="linear", bounds_error=False,
                       fill_value=(ocp[ps_key][0], ocp[ps_key][-1]))
    xsi_of_U = make_inverse(ocp[si_key])
    xgr_of_U = make_inverse(ocp[gr_key])
    U_lo = min(ocp[si_key].min(), ocp[gr_key].min()) - 1e-6
    U_hi = max(ocp[si_key].max(), ocp[gr_key].max()) + 1e-6

    def stoich(d0):
        return param["y100"] + d0 / C_p, param["x100"] - d0 / C_n

    def V_ocv(d0):
        x_p, x_n = stoich(d0)
        U_n = anode_potential(x_n, xsi_of_U, xgr_of_U, U_lo, U_hi, C_si, C_gr)[0]
        return float(Up_of_x(x_p)) - U_n

    d_max = min(param["x100"] * C_n, (1.0 - param["y100"]) * C_p)   # x_n >= 0, x_p <= 1
    V_full, V_empty = V_ocv(0.0), V_ocv(d_max)
    if not (V_empty <= V[0] <= V_full):
        raise ValueError(f"V[0] = {V[0]:.4f} V is outside the model OCV range "
                         f"{V_empty:.4f}-{V_full:.4f} V on this branch")
    d0 = brentq(lambda d: V_ocv(d) - V[0], 0.0, d_max, xtol=1e-10)

    x_p, x_n = stoich(d0)
    U_p = float(Up_of_x(x_p))
    U_n, x_si, x_gr = anode_potential(x_n, xsi_of_U, xgr_of_U, U_lo, U_hi, C_si, C_gr)
    return dict(direction=direction, h_si=h_i, h_gr=h_i, h_p=h_i, d0=d0,
                x_p=x_p, x_n=x_n, U_p=U_p, U_n=U_n, x_si=x_si, x_gr=x_gr)


# ------------------------------ time loop ---------------------------------
N_PTS = len(X_GRID)


def U_and_slope(x, h, L, D):
    """U(x, h) = (1-h) U_lith(x) + h U_delith(x) on the grid, and the slope
    dU/dx between the two grid points around x (x clamped to [0, 1])."""
    x = min(max(x, 0.0), 1.0)
    j = min(int(x / DX), N_PTS - 2)
    w = (x - X_GRID[j]) / DX
    M0 = (1.0 - h) * L[j] + h * D[j]
    M1 = (1.0 - h) * L[j + 1] + h * D[j + 1]
    return M0 + w * (M1 - M0), (M1 - M0) / DX


def plett(h, dx, kappa, target):
    """Single-state Plett update: h* + (h - h*) exp(-kappa |dx|)."""
    if abs(dx) <= 1e-12:
        return h
    return target + (h - target) * np.exp(-kappa * abs(dx))


def run_drive(t, I, s0, param, ocp):
    C_si, C_gr, C_p = param["Csi"], param["Cgr"], param["Cp"]
    C_n = C_si + C_gr
    k_p = GAMMA * C_p / C_n
    SIL, SID = ocp["si_c1"], ocp["si_d1"]
    GRL, GRD = ocp["gr_c"], ocp["gr_d"]
    PSC, PSD = ocp["ps_c"], ocp["ps_d"]

    x_si, x_gr, x_p = s0["x_si"], s0["x_gr"], s0["x_p"]
    h_si, h_gr, h_p = s0["h_si"], s0["h_gr"], s0["h_p"]

    n = len(t)
    cols = ["V_sim", "U_p", "U_si", "U_gr", "U_n", "x_si", "x_gr", "x_n", "x_p",
            "h_si", "h_gr", "h_p", "CS_si", "I_si", "I_gr"]
    out = np.empty((n, len(cols)))

    def record(k, cs, I_si, I_gr):
        U_si, _ = U_and_slope(x_si, h_si, SIL, SID)
        U_gr, _ = U_and_slope(x_gr, h_gr, GRL, GRD)
        U_p, _ = U_and_slope(x_p, h_p, PSC, PSD)
        x_n = (C_si * x_si + C_gr * x_gr) / C_n           # lithium balance
        out[k] = (U_p - U_si, U_p, U_si, U_gr, U_si, x_si, x_gr, x_n, x_p,
                  h_si, h_gr, h_p, cs, I_si, I_gr)

    record(0, np.nan, 0.0, 0.0)                           # initial state at t[0]

    XR = X_GRID[::-1]

    def balance(x_n, h_si, h_gr, U_guess):
        """Re-split x_n between Si and Gr at one common potential for the
        current h (lithium balance), warm-started at the previous U_n."""
        Us = ((1 - h_si) * SIL + h_si * SID)[::-1]          # rising in U
        Ug = ((1 - h_gr) * GRL + h_gr * GRD)[::-1]
        g = lambda U: (C_si * np.interp(U, Us, XR) + C_gr * np.interp(U, Ug, XR)) / C_n - x_n
        lo, hi = U_guess - 0.02, U_guess + 0.02
        while g(lo) < 0 and lo > Us[0] - 1: lo -= 0.05      # widen the bracket if needed
        while g(hi) > 0 and hi < Us[-1] + 1: hi += 0.05
        U = brentq(g, lo, hi, xtol=1e-12)
        return float(np.interp(U, Us, XR)), float(np.interp(U, Ug, XR)), U

    U_n = s0["U_n"]

    for k in range(1, n):
        dt = (t[k] - t[k - 1]) / 3600.0                   # h
        Ik = I[k] if abs(I[k]) > I_REST else 0.0

        if REEQUILIBRATE and Ik != 0.0:
            x_si, x_gr, U_n = balance((C_si * x_si + C_gr * x_gr) / C_n, h_si, h_gr, U_n)

        # 1. slopes dx/dU of the hysteresis-mixed OCPs at the current x
        _, s_si = U_and_slope(x_si, h_si, SIL, SID)
        _, s_gr = U_and_slope(x_gr, h_gr, GRL, GRD)
        q_si = C_si / s_si if s_si != 0.0 else 0.0        # C dx/dU  (Ah/V, negative)
        q_gr = C_gr / s_gr if s_gr != 0.0 else 0.0
        # a particle that is full (charging) or empty (discharging) takes no current
        if (Ik > 0 and x_si >= 1.0) or (Ik < 0 and x_si <= 0.0): q_si = 0.0
        if (Ik > 0 and x_gr >= 1.0) or (Ik < 0 and x_gr <= 0.0): q_gr = 0.0

        # 2. capacity share and current split
        cs = q_si / (q_si + q_gr) if (q_si + q_gr) != 0.0 else C_si / C_n
        I_si = cs * Ik
        I_gr = Ik - I_si

        # 3. stoichiometry change
        dx_si = dt * I_si / C_si
        dx_gr = dt * I_gr / C_gr
        dx_p = -dt * Ik / C_p

        # 4. hysteresis (Plett), target from the direction of each change
        h_si = plett(h_si, dx_si, KAPPA_SI, 0.0 if dx_si > 0 else 1.0)
        h_gr = plett(h_gr, dx_gr, KAPPA_GR, 0.0 if dx_gr > 0 else 1.0)
        h_p = plett(h_p, dx_p, k_p, 0.0 if dx_p < 0 else 1.0)

        # 5. new stoichiometries
        x_si = min(max(x_si + dx_si, 0.0), 1.0)
        x_gr = min(max(x_gr + dx_gr, 0.0), 1.0)
        x_p = x_p + dx_p

        # 6. potentials and terminal voltage
        record(k, cs, I_si, I_gr)

    return pd.DataFrame(out, columns=cols)


if __name__ == "__main__":

    param = json.load(open(parameters_file))
    print(param)
    # load each OCP file separately and interpolate it onto the common x grid
    ocp = {}
    for name, file in OCP_FILES.items():
        x_raw, U_raw = load_ocp_raw(file)
        ocp[name] = smooth_ocp(x_raw, U_raw) if SMOOTH_OCP else interpolate_ocp(x_raw, U_raw)

    ocp["si_c1"] = param.get("sVc", 1.0) * ocp["si_c"] + param.get("Uoc", 0.0)
    ocp["si_d1"] = param.get("sVd", 1.0) * ocp["si_d"] + param.get("Uod", 0.0)

    # ---- initial point of the drive profile ----
    t, I, V, CC = read_profile(data)
    s0 = initial_state(I, V, param, ocp)

    C_n = param["Csi"] + param["Cgr"]
    print(f"d0  = {s0['d0']:.6f} Ah")
    print(f"x_p = {s0['x_p']:.6f}   U_p = {s0['U_p']:.6f} V")
    print(f"x_n = {s0['x_n']:.6f}   U_n = {s0['U_n']:.6f} V   ->  "
          f"x_si = {s0['x_si']:.6f}, x_gr = {s0['x_gr']:.6f}")
    print(f"check: C_si*x_si + C_gr*x_gr = {param['Csi']*s0['x_si'] + param['Cgr']*s0['x_gr']:.6f}"
          f"   C_n*x_n = {C_n*s0['x_n']:.6f}")
    print(f"check: U_p - U_n = {s0['U_p'] - s0['U_n']:.6f} V   V[0] = {V[0]:.6f} V")

    # ---- drive cycle from the second point ----
    tic = time.time()
    R = run_drive(t, I, s0, param, ocp)
    print(f"\ndrive: {len(t)} points in {time.time() - tic:.1f} s")
    R.insert(0, "V_meas", V); R.insert(0, "I", I); R.insert(0, "t", t)
    R["error_V"] = R["V_sim"] - R["V_meas"]
    R["U_si_minus_U_gr"] = R["U_si"] - R["U_gr"]
    rmse = np.sqrt(np.mean(R["error_V"] ** 2))
    print(f"RMSE {rmse*1000:.2f} mV   max |error| {R['error_V'].abs().max()*1000:.1f} mV")
    print(f"max |U_si - U_gr| {R['U_si_minus_U_gr'].abs().max()*1000:.2f} mV")
    R.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")

    # ---- plot: cell voltage, current split, hysteresis ----
    th = R["t"] / 3600
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(th, R["V_meas"], color="tab:pink", lw=1, label="V measured")
    ax[0].plot(th, R["V_sim"], "k", lw=0.8, label="V simulated")
    ax[0].set_ylabel("V"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"RMSE {rmse*1000:.2f} mV,  d0 {s0['d0']:.4f} Ah")
    ax[1].plot(th, R["I"], "k", lw=0.8, label="I cell")
    ax[1].plot(th, R["I_si"], color="tab:red", lw=0.8, label="I_si")
    ax[1].plot(th, R["I_gr"], color="tab:blue", lw=0.8, label="I_gr")
    ax[1].set_ylabel("A (+ = charge)"); ax[1].legend(fontsize=8)
    ax[2].plot(th, R["h_si"], color="tab:red", lw=0.8, label="h_si")
    ax[2].plot(th, R["h_gr"], color="tab:blue", lw=0.8, label="h_gr")
    ax[2].plot(th, R["h_p"], color="tab:purple", lw=0.8, ls=":", label="h_p")
    ax[2].set_ylabel("h (0 = lithiation branch)"); ax[2].set_xlabel("time (h)")
    ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT_PNG, dpi=120); plt.show()
