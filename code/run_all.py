"""
Reproduce every number and every figure of the manuscript.

    python3 run_all.py

Outputs
-------
figures/fig_network.pdf      hospital transfer network and ward-level risk
figures/fig_scenarios.pdf    epidemic curves and ward burden per strategy
figures/fig_controls.pdf     optimal control profiles
figures/fig_threshold.pdf    R0 control landscape and transcritical bifurcation
figures/fig_validation.pdf   numerical validation of the theoretical results
results/auto_values.tex      LaTeX macros holding every number quoted in the text
results/summary.json         the same values in machine-readable form

Deterministic: the only random draws are seeded by amr_model.SEED.
"""

from __future__ import annotations

import datetime
import json
import os
import pickle
import re
import sys
import warnings

import matplotlib
import scipy

# Matplotlib stamps a creation date into every PDF it writes.  Pinning
# SOURCE_DATE_EPOCH before the import makes the figure files bit-identical from
# one run to the next, so "reproduces exactly on re-execution" is checkable by
# comparing bytes rather than by eye.  The value is arbitrary and fixed.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1700000000")

import numpy as np

# np.trapz was removed in NumPy 2; np.trapezoid is the replacement
_trapz = getattr(np, "trapezoid", None) or np.trapz
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq

import amr_model as am
from amr_model import Params

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGDIR = os.path.join(ROOT, "figures")
RESDIR = os.path.join(ROOT, "results")

DT = 0.05  # integration step (days)
# ======================================================================
# Normalization of everything that reaches a figure or a table
# ======================================================================
# Raw counts depend on how big the hospital is and how long we watch it, so
# they cannot be compared across the experiments below -- the size sweep alone
# spans a factor of sixteen in beds -- nor against published surveillance.
# Every quantity is therefore reduced to an intensive one before it is plotted
# or tabulated, using the denominator that the corresponding surveillance
# practice uses:
#
#   cumulative burden (infected, colonized or antibiotic-exposed patient-days)
#       -> per 1000 patient-days at risk, the denominator of healthcare-
#          associated infection surveillance and of antimicrobial-use
#          reporting (days of therapy per 1000 days present);
#   instantaneous counts (patients colonized or infected at a given time)
#       -> per cent of occupied beds, i.e. point prevalence, the quantity a
#          prevalence survey reports;
#   stewardship effort u_i(t)
#       -> fraction of the admissible cap u_i^max, so that the two instruments
#          share the scale [0, 1] that infection control v_i already has;
#   reproduction numbers, reductions, shares, spectral quantities and relative
#   errors are dimensionless already and are left alone.
#
# The three helpers below are the only place these denominators appear.

def patient_days(p: Params, T: float | None = None) -> float:
    """Patient-days at risk over the horizon: every bed is occupied throughout."""
    return float(p.Nbar.sum()) * float(p.T if T is None else T)


def per_1000_pd(value, p: Params, T: float | None = None):
    """Cumulative patient-day burden per 1000 patient-days at risk."""
    return 1000.0 * np.asarray(value) / patient_days(p, T)


def pct_beds(count, p: Params):
    """Instantaneous head-count as a percentage of occupied beds."""
    return 100.0 * np.asarray(count) / float(p.Nbar.sum())


def per_1000_pd_subset(value, p: Params, idx, T: float | None = None):
    """Burden of a ward subset per 1000 of *its own* patient-days at risk."""
    pd_sub = float(p.Nbar[idx].sum()) * float(p.T if T is None else T)
    return 1000.0 * np.asarray(value) / pd_sub


def effort_share(M, p: Params, idx):
    """Share of an instrument's effort falling on a ward subset.

    Effort is counted in patient-days, i.e. weighted by ward capacity, because
    an hour of hand hygiene in a four-bed ward is not an hour in a forty-bed
    ward.  The admissible cap does not enter: it is ward-uniform here, so it
    cancels from any share and cannot be what makes one meaningful.
    """
    W = np.asarray(M) * p.Nbar
    return 100.0 * W[:, idx].sum() / W.sum()


SEED_WARD_TYPE = "icu"  # index case admitted in an intensive care unit

# ---------------------------------------------------------------- style
# Wong colourblind-safe categorical palette; order validated for CVD
# separation (worst adjacent pair Delta-E 15.8 deutan).
STRATEGY_COLORS = ["#D55E00", "#CC79A7", "#E69F00", "#0072B2", "#009E73"]
STRATEGY_STYLES = ["-", "--", "-.", (0, (3, 1, 1, 1)), "-"]
WARD_COLORS = {"icu": "#D55E00", "surgery": "#E69F00",
               "medicine": "#56B4E9", "longterm": "#009E73"}
WARD_LABEL = {"icu": "ICU", "surgery": "Surgery",
              "medicine": "Medicine", "longterm": "Long-term"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fb", "#9ecae1", "#0072B2", "#08306b"])

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.6,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

VALUES: dict[str, object] = {}
RE_EMITTED: set[str] = set()      # macro names a figure-only rebuild can produce
FULL_RUN_ONLY: set[str] = set()


def sci(x: float, digits: int = 1) -> str:
    """Scientific notation as a LaTeX math expression."""
    mant, expo = f"{x:.{digits}e}".split("e")
    return f"${mant}\\times10^{{{int(expo)}}}$"


def rec(key: str, value, fmt: str = "{:.3g}") -> None:
    """Record a number that the manuscript quotes.

    The key becomes a LaTeX macro name, which may contain letters only.
    """
    if not key.isalpha():
        raise ValueError(f"macro name must be letters only, got {key!r}")
    VALUES[key] = value if isinstance(value, str) else fmt.format(value)
    RE_EMITTED.add(key)


# ======================================================================
# 1. Network, equilibrium and threshold diagnostics
# ======================================================================
def single_ward(p: Params, i: int) -> Params:
    """Extract ward i as an isolated one-ward model."""
    return Params(
        Nbar=p.Nbar[i:i + 1].copy(), mu=p.mu[i:i + 1].copy(),
        theta=p.theta[i:i + 1].copy(), betaC=p.betaC[i:i + 1].copy(),
        betaI=p.betaI[i:i + 1].copy(), G=np.zeros((1, 1)), Phi=np.zeros((1, 1)),
        kind=[p.kind[i]], eta=p.eta, sigma=p.sigma, alphaC=p.alphaC,
        gamC=p.gamC, gamI=p.gamI, delI=p.delI, eps=p.eps, umax=p.umax,
        vmax=p.vmax, wC=p.wC, wI=p.wI, bu=p.bu, bv=p.bv, T=p.T)


def FV_matrices(p: Params, u0=0.0, v0=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Full 2n x 2n new-infection and transition matrices."""
    n = p.n
    w = (1.0 - p.eps * np.asarray(v0, dtype=float)) * am.theta_eff(p, u0) / p.Nbar
    F = np.zeros((2 * n, 2 * n))
    F[:n, :n] = np.diag(w * p.betaC)
    F[:n, n:] = np.diag(w * p.betaI)
    V = np.zeros((2 * n, 2 * n))
    V[:n, :n] = np.diag(p.a() + p.nu) - p.G
    V[n:, :n] = -p.alphaC * np.eye(n)
    V[n:, n:] = np.diag(p.b() + p.nu) - p.G
    return F, V


def spectral_abscissa(A: np.ndarray) -> float:
    return float(np.max(np.real(np.linalg.eigvals(A))))


def network_diagnostics(p: Params) -> dict:
    S0, A0 = am.dfe(p)
    iso = np.array([am.R0_isolated(p, i) for i in range(p.n)])
    cb = am.betweenness(p.G)
    E = am.r0_elasticity(p)
    F, V = FV_matrices(p)

    d = dict(
        R0=am.R0(p), R0_sharp=am.R0_sharp(p),
        R0_u=am.R0(p, p.umax, 0.0), R0_v=am.R0(p, 0.0, 1.0),
        R0_uv=am.R0(p, p.umax, 1.0),
        iso=iso, betweenness=cb, elasticity=E,
        abx_frac=A0 / p.Nbar, S0=S0, A0=A0,
        s_FV=spectral_abscissa(F - V),
        beds=float(p.Nbar.sum()), transfers=float(p.Phi.sum()),
    )
    return d


def record_diag(p: Params, d: dict) -> None:
    """Macros from the network diagnostics.

    Separated from the computation so that a figure-only rebuild re-emits them
    from live code rather than inheriting whatever the last full run happened to
    write.
    """
    iso, cb, E = d["iso"], d["betweenness"], d["elasticity"]
    rec("Rzero", d["R0"], "{:.3f}")
    rec("RzeroSharp", d["R0_sharp"], "{:.3f}")
    rec("RzeroStewardship", d["R0_u"], "{:.3f}")
    rec("RzeroHygiene", d["R0_v"], "{:.3f}")
    rec("RzeroBoth", d["R0_uv"], "{:.3f}")
    rec("nWards", str(p.n))
    rec("nBeds", d["beds"], "{:.0f}")
    rec("dailyTransfers", d["transfers"], "{:.1f}")
    rec("RisoMax", iso.max(), "{:.3f}")
    rec("RisoMin", iso.min(), "{:.3f}")
    rec("RisoIcuMean", iso[[i for i in range(p.n) if p.kind[i] == "icu"]].mean(), "{:.3f}")
    rec("RisoLtcMean", iso[[i for i in range(p.n) if p.kind[i] == "longterm"]].mean(), "{:.3f}")
    rec("nSupercritical", str(int((iso > 1).sum())))
    rec("abxFracIcu", 100 * d["abx_frac"][[i for i in range(p.n) if p.kind[i] == "icu"]].mean(), "{:.1f}")
    rec("abxFracLtc", 100 * d["abx_frac"][[i for i in range(p.n) if p.kind[i] == "longterm"]].mean(), "{:.1f}")
    rec("elastMax", E.max(), "{:.3f}")
    rec("elastSum", E.sum(), "{:.3f}")
    rec("elastTopShare", 100 * E.max() / E.sum(), "{:.1f}")
    rec("btwMax", cb.max(), "{:.4f}")
    rec("sFV", d["s_FV"], "{:.4f}")
    rec("isoGap", 100 * (1 - d["R0"] / iso.max()), "{:.1f}")
    d["R0_floor"] = am.R0_asymptote(p)
    d["ustar"] = am.stewardship_threshold(p)
    rec("RzeroFloor", d["R0_floor"], "{:.3f}")
    rec("ustar", "none" if d["ustar"] is None else f"{d['ustar']:.3f}")
    rec("floorAboveOne", "yes" if d["R0_floor"] > 1.0 else "no")
    # the next-generation matrix is linear in beta, so this is the uniform
    # reduction in the transmission rates that would put the floor at one
    rec("floorMargin", 100 * (1 - 1.0 / d["R0_floor"]), "{:.2f}")


# ======================================================================
# 2. Control scenarios with matched budget
# ======================================================================
def static_cost(c: float, profile: np.ndarray, cap: float, weight: float,
                T: float) -> float:
    return T * 0.5 * weight * float(np.sum(np.clip(c * profile, 0.0, cap) ** 2))


def match_budget(profile: np.ndarray, cap: float, weight: float, T: float,
                 target: float) -> float:
    """Scale a static profile so that its control cost equals `target`."""
    if target <= 0:
        return 0.0
    hi = 1.0
    while static_cost(hi, profile, cap, weight, T) < target and hi < 1e6:
        hi *= 2.0
    if static_cost(hi, profile, cap, weight, T) < target:
        return hi  # saturated: cannot spend the whole budget
    return brentq(lambda c: static_cost(c, profile, cap, weight, T) - target,
                  0.0, hi, xtol=1e-12)


def constant_controls(p: Params, uvec: np.ndarray, vvec: np.ndarray, Nt: int):
    return (np.tile(uvec, (Nt + 1, 1)), np.tile(vvec, (Nt + 1, 1)))


def record_scen(p: Params, scen: dict) -> None:
    """Macros from the scenario comparison, normalized for reporting.

    Kept separate from `run_scenarios` so that a figure-only rebuild,
    which reloads `scen` from the cache, re-emits them under the current
    normalization instead of inheriting whatever the last full run wrote.
    """
    base = scen["none"]["infdays"]
    for name, s in scen.items():
        s["reduction"] = 100.0 * (1.0 - s["infdays"] / base)

    order = ["none", "uniform", "throughput", "risk", "optimal"]
    keymap = dict(none="None", uniform="Unif", throughput="Thr", risk="Risk",
                  optimal="Opt")
    for name in order:
        s, k = scen[name], keymap[name]
        # burdens per 1000 patient-days at risk, peaks as point prevalence
        rec(f"inf{k}", per_1000_pd(s["infdays"], p), "{:.2f}")
        rec(f"col{k}", per_1000_pd(s["coldays"], p), "{:.1f}")
        rec(f"abx{k}", per_1000_pd(s["abxdays"], p), "{:.0f}")
        rec(f"cost{k}", s["ccost"], "{:.3g}")
        rec(f"obj{k}", s["J"], "{:.4g}")
        rec(f"red{k}", s["reduction"], "{:.1f}")
        rec(f"Reff{k}", s["Reff"], "{:.3f}")
        rec(f"peak{k}", pct_beds(s["peak"], p), "{:.2f}")
        rec(f"prev{k}", s["final_prev"], "{:.2f}")
    # how much of the avoidable burden a rival policy actually captures: the
    # claim this supports is falsifiable from the reduction column, so it is
    # computed rather than asserted
    b0 = scen["none"]["infdays"]
    rec("uniformVsOpt", 100 * (b0 - scen["uniform"]["infdays"])
        / (b0 - scen["optimal"]["infdays"]), "{:.0f}")
    rec("gainOptVsUnif", 100 * (1 - scen["optimal"]["infdays"] / scen["uniform"]["infdays"]), "{:.1f}")
    rec("gainOptVsRisk", 100 * (1 - scen["optimal"]["infdays"] / scen["risk"]["infdays"]), "{:.1f}")
    rec("gainOptVsThr", 100 * (1 - scen["optimal"]["infdays"] / scen["throughput"]["infdays"]), "{:.1f}")
    rec("sweepIters", str(scen["optimal"]["sweep"]["iterations"]))
    opt = scen["optimal"]
    rec("costUopt",
        float(_trapz((0.5 * p.bu * opt["u"] ** 2).sum(axis=1), opt["t"])), "{:.3g}")
    rec("costVopt",
        float(_trapz((0.5 * p.bv * opt["v"] ** 2).sum(axis=1), opt["t"])), "{:.3g}")
    rec("umaxUsed", 100 * scen["optimal"]["u"].max() / p.umax, "{:.1f}")
    rec("vmaxUsed", 100 * scen["optimal"]["v"].max() / p.vmax, "{:.1f}")



def run_scenarios(p: Params, x0: np.ndarray, diag: dict) -> dict:
    Nt = int(round(p.T / DT))

    opt = am.forward_backward_sweep(p, x0, dt=DT, verbose=True)
    cost_u = float(_trapz((0.5 * p.bu * opt["u"] ** 2).sum(axis=1), opt["t"]))
    cost_v = float(_trapz((0.5 * p.bv * opt["v"] ** 2).sum(axis=1), opt["t"]))

    profiles = {
        "uniform": np.ones(p.n),
        "throughput": p.nu / p.nu.mean(),
        "risk": diag["iso"] / diag["iso"].mean(),
    }
    scen: dict[str, dict] = {}

    zero = np.zeros((Nt + 1, p.n))
    t, X = am.simulate(p, x0, zero, zero, DT)
    scen["none"] = dict(t=t, X=X, u=zero, v=zero, label="No control")

    for name, prof in profiles.items():
        cu = match_budget(prof, p.umax, p.bu, p.T, cost_u)
        cv = match_budget(prof, p.vmax, p.bv, p.T, cost_v)
        uvec = np.clip(cu * prof, 0.0, p.umax)
        vvec = np.clip(cv * prof, 0.0, p.vmax)
        u, v = constant_controls(p, uvec, vvec, Nt)
        t, X = am.simulate(p, x0, u, v, DT)
        scen[name] = dict(t=t, X=X, u=u, v=v, uvec=uvec, vvec=vvec)

    scen["uniform"]["label"] = "Uniform"
    scen["throughput"]["label"] = "Throughput-targeted"
    scen["risk"]["label"] = "Risk-targeted"
    scen["optimal"] = dict(t=opt["t"], X=opt["X"], u=opt["u"], v=opt["v"],
                           label="Optimal dynamic", sweep=opt)

    for name, s in scen.items():
        s["infdays"] = am.cumulative_infections(s["t"], s["X"])
        s["coldays"] = am.cumulative_colonized(s["t"], s["X"])
        s["abxdays"] = am.antibiotic_exposure(s["t"], s["X"])
        s["ccost"] = am.control_cost(s["t"], s["u"], s["v"], p)
        s["J"] = am.objective(s["t"], s["X"], s["u"], s["v"], p)
        s["Reff"] = am.R0(p, s["u"].mean(axis=0), s["v"].mean(axis=0))
        s["peak"] = float(s["X"][:, 3, :].sum(axis=1).max())
        # colonized *and* infected: the carriage burden the ward is left with
        s["final_prev"] = float(pct_beds((s["X"][-1, 2, :]
                                          + s["X"][-1, 3, :]).sum(), p))

    record_scen(p, scen)
    return scen


# ======================================================================
# 3. Validation of the theoretical results
# ======================================================================
def validate(p: Params, x0: np.ndarray, scen: dict) -> dict:
    out: dict[str, object] = {}
    Nt = int(round(p.T / DT))
    zero = np.zeros((Nt + 1, p.n))

    # -- (a) occupancy conservation ------------------------------------
    defects = [am.mass_defect(s["X"], p) for s in scen.values()]
    out["mass"] = max(defects)
    rec("massDefect", sci(out["mass"]))

    # -- (b) order of the RK4 integrator -------------------------------
    ref_dt = 0.00625
    steps = [0.4, 0.2, 0.1, 0.05]
    tr, Xr = am.simulate(p, x0, *[np.zeros((int(round(p.T / ref_dt)) + 1, p.n))] * 2, ref_dt)
    errs = []
    for dt in steps:
        m = int(round(p.T / dt))
        t, X = am.simulate(p, x0, np.zeros((m + 1, p.n)), np.zeros((m + 1, p.n)), dt)
        errs.append(float(np.max(np.abs(X[-1] - Xr[-1]))))
    errs = np.array(errs)
    orders = np.log2(errs[:-1] / errs[1:])
    out["dt"], out["err"], out["order"] = np.array(steps), errs, orders
    rec("rkOrder", float(orders[-1]), "{:.2f}")
    rec("rkError", sci(float(errs[-1])))

    # -- (c) the next-generation splitting against the implemented dynamics --
    # Comparing sign(rho(FV^-1)-1) with sign(s(F-V)) would only re-verify a
    # matrix theorem. The informative test is whether F - V really is the
    # linearisation of `rhs` at the disease-free equilibrium.
    rng = np.random.default_rng(am.SEED + 1)
    dev_entry, dev_abs, dev_dfe = 0.0, 0.0, 0.0
    trials = 200
    for _ in range(trials):
        q = build_perturbed(p, rng)
        S0, A0 = am.dfe(q)
        xdfe = np.stack([S0, A0, np.zeros(q.n), np.zeros(q.n)])
        dev_dfe = max(dev_dfe, float(np.max(np.abs(am.rhs(xdfe, np.zeros(q.n),
                                                          np.zeros(q.n), q)))))
        J = numerical_jacobian(q, xdfe)
        idx = np.r_[2 * q.n:4 * q.n]          # the (C, I) block
        Jyy = J[np.ix_(idx, idx)]
        F, V = FV_matrices(q)
        scale = max(np.max(np.abs(F - V)), 1e-12)
        dev_entry = max(dev_entry, np.max(np.abs(Jyy - (F - V))) / scale)
        dev_abs = max(dev_abs, abs(spectral_abscissa(Jyy) - spectral_abscissa(F - V)))
    out["jac_dev"] = dev_entry
    rec("jacDev", sci(dev_entry))
    rec("jacAbscissa", sci(dev_abs))
    rec("jacTrials", str(trials))
    rec("jacDfe", sci(dev_dfe))

    # -- (d) global decay when R0 < 1, versus the Lyapunov rate --------
    fac = brentq(lambda c: am.R0(scale_beta(p, c)) - 0.85, 0.01, 5.0)
    psub = scale_beta(p, fac)
    xs = am.initial_state(psub, seeded_ward=0, seed_colonized=6.0)
    xs[1] = np.minimum(xs[1], am.dfe(psub)[1])  # A(0) <= A^0
    # The transient rate exceeds the linear one; the asymptotic rate must equal
    # it. We therefore run long and fit on successive windows.
    plong = Params(**{**psub.__dict__, "T": 1600.0})
    mlong = int(round(plong.T / 0.2))
    zl = np.zeros((mlong + 1, p.n))
    t, X = am.simulate(plong, xs, zl, zl, 0.2)
    y = X[:, 2, :].sum(axis=1) + X[:, 3, :].sum(axis=1)
    F, V = FV_matrices(psub)
    bound = -spectral_abscissa(F - V)
    windows = [(60, 180), (180, 400), (400, 800), (800, 1600)]
    fits = []
    for lo, hi in windows:
        m = (t >= lo) & (t <= hi) & (y > 1e-300)
        fits.append(-np.polyfit(t[m], np.log(y[m]), 1)[0])
    rate = fits[0]
    out["decay"] = dict(t=t, y=y, rate=rate, bound=bound,
                        windows=windows, fits=fits)
    rec("decayEarly", fits[0], "{:.4f}")
    rec("decayLate", fits[-1], "{:.4f}")
    rec("decayRatioEarly", fits[0] / bound, "{:.3f}")
    rec("decayRatioLate", fits[-1] / bound, "{:.4f}")
    rec("decayObserved", rate, "{:.4f}")
    rec("decayTheory", -spectral_abscissa(F - V), "{:.4f}")
    rec("RzeroSub", am.R0(psub), "{:.3f}")

    # -- (e) transcritical bifurcation: endemic prevalence vs R0 -------
    # Two branches: starting from a light seed (upward) and from a heavily
    # colonized hospital (downward). A single low-start sweep cannot detect
    # hysteresis, because a subcritical run decays to zero whether or not a
    # high endemic branch exists.
    facs = np.linspace(0.35, 1.4, 26)
    r0s, prev_lo, prev_hi = [], [], []
    long_p = Params(**{**p.__dict__, "T": 4000.0})
    for c in facs:
        q = scale_beta(long_p, c)
        m = int(round(q.T / 0.25))
        z = np.zeros((m + 1, q.n))
        r0s.append(am.R0(q))
        t, X = am.simulate(q, am.initial_state(q, 0, 4.0), z, z, 0.25)
        prev_lo.append(float(pct_beds((X[-1, 2, :] + X[-1, 3, :]).sum(), q)))
        xh = high_start(q, 0.60)
        t, X = am.simulate(q, xh, z, z, 0.25)
        prev_hi.append(float(pct_beds((X[-1, 2, :] + X[-1, 3, :]).sum(), q)))
    r0s = np.array(r0s)
    prev_lo, prev_hi = np.array(prev_lo), np.array(prev_hi)
    out["bif"] = (r0s, prev_lo, prev_hi)
    idx = int(np.argmin(np.abs(r0s - 1.0)))
    rec("bifPrevAtOne", float(prev_lo[idx]), "{:.3f}")
    rec("bifPrevMax", float(np.max(prev_lo)), "{:.2f}")
    rec("bifGap", sci(float(np.max(np.abs(prev_lo - prev_hi)))))
    sub = r0s < 1.0
    rec("bifHighSub", sci(float(np.max(prev_hi[sub])) if sub.any() else 0.0))
    rec("bifNsub", str(int(sub.sum())))

    # -- (f) single ward: closed-form endemic equilibrium ---------------
    i_icu = [i for i in range(p.n) if p.kind[i] == "icu"][0]
    q = single_ward(p, i_icu)
    Cstar = endemic_single(q)
    m = int(round(4000.0 / 0.2))
    z = np.zeros((m + 1, 1))
    q_long = Params(**{**q.__dict__, "T": 4000.0})
    t, X = am.simulate(q_long, am.initial_state(q_long, 0, 1.0), z, z, 0.2)
    out["ee_formula"], out["ee_sim"] = Cstar, float(X[-1, 2, 0])
    rec("eeFormula", Cstar, "{:.5f}")
    rec("eeSim", float(X[-1, 2, 0]), "{:.5f}")
    rec("eeError", sci(abs(Cstar - X[-1, 2, 0]) / max(Cstar, 1e-300)))

    # -- (g) local stability of the endemic equilibrium, random sweep ---
    rng = np.random.default_rng(am.SEED + 2)
    stable = tested = 0
    worst = -np.inf
    while tested < 500:
        qq = random_single(rng)
        if am.R0(qq) <= 1.0:
            continue
        tested += 1
        C = endemic_single(qq)
        xstar = endemic_state(qq, C)
        ev = np.linalg.eigvals(numerical_jacobian(qq, xstar))
        ev = np.sort_complex(ev)[::-1]
        lead = np.max(np.real(ev[np.abs(ev) > 1e-9]))  # drop the conservation mode
        worst = max(worst, lead)
        stable += lead < 0
    out["ee_stable"] = (stable, tested, worst)
    rec("eeStable", str(stable))
    rec("eeTested", str(tested))
    rec("eeWorstEig", sci(worst, 2))

    # -- (g2) endemic equilibrium of the 20-ward network: one attractor? --
    fracs = [0.001, 0.05, 0.20, 0.40, 0.60, 0.80]
    long_p = Params(**{**p.__dict__, "T": 4000.0})
    m = int(round(long_p.T / 0.25))
    z = np.zeros((m + 1, p.n))
    ends = []
    for f in fracs:
        t, X = am.simulate(long_p, high_start(long_p, f), z, z, 0.25)
        ends.append(X[-1, 2, :] + X[-1, 3, :])
    ends = np.array(ends)
    spread = float(np.max(np.abs(ends - ends[0])))
    out["net_unique"] = (len(fracs), spread)
    rec("netUniqueRuns", str(len(fracs)))
    rec("netUniqueSpread", sci(spread))
    rec("netUniquePrev", float(pct_beds(ends[0].sum(), p)), "{:.2f}")

    # -- (h) optimality check: Hamiltonian residual and directed variations --
    # An isotropic random perturbation of a control with 2*n*(Nt+1) degrees of
    # freedom raises the cost whatever the gradient, so it certifies nothing.
    # We report instead the pointwise Hamiltonian-minimisation residual and a
    # directed variation, whose cost increase must be quadratic in the scale.
    opt = scen["optimal"]["sweep"]
    res_u = res_v = 0.0
    for m in range(Nt + 1):
        um, vm = am.optimal_controls(opt["X"][m], opt["L"][m], p)
        res_u = max(res_u, float(np.max(np.abs(um - opt["u"][m]))))
        res_v = max(res_v, float(np.max(np.abs(vm - opt["v"][m]))))
    rec("hamResU", sci(res_u))
    rec("hamResV", sci(res_v))

    # Rescaling the whole control by 1 + s. Upward, the response is purely
    # quadratic; downward it acquires a linear term, because a fraction of the
    # optimal control saturates its bound and relaxing an active constraint is
    # first-order costly. That asymmetry is the signature of the constrained
    # optimum, and a stronger check than a symmetric quadratic would be.
    ss = [-0.10, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.10]
    dJ = []
    for a in ss:
        u = np.clip((1 + a) * opt["u"], 0, p.umax)
        v = np.clip((1 + a) * opt["v"], 0, p.vmax)
        t, X = am.simulate(p, x0, u, v, DT)
        dJ.append(am.objective(t, X, u, v, p) - opt["J"])
    out["directed"] = (np.array(ss), np.array(dJ))
    d = dict(zip(ss, dJ))
    at_bound = float(np.mean((opt["u"] > p.umax - 1e-9)
                             | (opt["v"] > p.vmax - 1e-9)))
    rec("dJdown", d[-0.01], "{:.3f}")
    rec("dJup", d[0.01], "{:.3f}")
    rec("dJdownBig", d[-0.10], "{:.2f}")
    rec("dJupBig", d[0.10], "{:.2f}")
    rec("quadUp", d[0.10] / d[0.01], "{:.1f}")
    rec("quadDown", d[-0.10] / d[-0.01], "{:.1f}")
    rec("curvUp", d[0.01] / 0.01**2, "{:.0f}")
    rec("curvUpBig", d[0.10] / 0.10**2, "{:.0f}")
    rec("boundShare", 100 * at_bound, "{:.2f}")

    # -- (i) transfers: the resolvent identity and the two channels ----------
    rec("resolventDev", sci(am.resolvent_identity(p)))
    homo = [am.R0(am.homogeneous_network(5, c)) for c in [0.0, 0.01, 0.2, 1.0, 5.0]]
    out["homo"] = homo
    rec("homoR", homo[0], "{:.6f}")
    rec("homoSpread", sci(float(np.max(homo) - np.min(homo))))
    # Two counterfactuals. Scaling G alone lengthens ward stays, because the
    # total exit rate is mu_i + nu_i; the length-of-stay-matched family holds
    # 1/(mu_i + nu_i) fixed and is the one that isolates the transfers.
    cs = np.linspace(0.0, 3.0, 25)
    r0c = np.array([am.R0(am.scale_transfers(p, c)) for c in cs])
    cmax = float(np.min(1.0 + p.mu / np.maximum(p.nu, 1e-12)))
    cs_los = np.linspace(0.0, min(1.6, 0.98 * cmax), 25)
    r0los = np.array([am.R0(scale_transfers_los(p, c)) for c in cs_los])
    out["dilution"] = (cs, r0c, cs_los, r0los)
    rec("RnoTransfer", r0c[0], "{:.3f}")
    rec("dilution", 100 * (1 - am.R0(p) / r0c[0]), "{:.1f}")
    rec("RnoTransferLos", r0los[0], "{:.3f}")
    rec("dilutionLos", 100 * (1 - am.R0(p) / r0los[0]), "{:.1f}")
    rec("losFree", 1.0 / (am.scale_transfers(p, 0.0).mu[0]), "{:.1f}")
    rec("losTab", 1.0 / (p.mu[0] + p.nu[0]), "{:.1f}")
    iso_los = np.array([am.R0_isolated(no_transfer(p), i) for i in range(p.n)])
    rec("RisoMaxLos", iso_los.max(), "{:.3f}")
    rec("nSupercriticalLos", str(int((iso_los > 1).sum())))

    # -- (i) sweep convergence ------------------------------------------
    out["sweep_hist"] = opt["history"]
    return out


def high_start(p: Params, frac: float) -> np.ndarray:
    """A hospital in which a fraction `frac` of every ward is already colonized."""
    S0, A0 = am.dfe(p, 0.0)
    C = frac * p.Nbar
    rest = p.Nbar - C
    tot = S0 + A0
    return np.stack([rest * S0 / tot, rest * A0 / tot, C, np.zeros(p.n)])


def scale_beta(p: Params, c: float) -> Params:
    d = dict(p.__dict__)
    d["betaC"] = p.betaC * c
    d["betaI"] = p.betaI * c
    return Params(**d)


def build_perturbed(p: Params, rng) -> Params:
    d = dict(p.__dict__)
    d["betaC"] = p.betaC * np.exp(rng.normal(0, 0.6, p.n))
    d["betaI"] = p.betaI * np.exp(rng.normal(0, 0.6, p.n))
    d["theta"] = np.clip(p.theta * np.exp(rng.normal(0, 0.4, p.n)), 0.01, 0.9)
    d["sigma"] = float(rng.uniform(1.0, 6.0))
    d["mu"] = p.mu * np.exp(rng.normal(0, 0.3, p.n))
    d["alphaC"] = float(p.alphaC * np.exp(rng.normal(0, 0.4)))
    d["gamC"] = float(p.gamC * np.exp(rng.normal(0, 0.4)))
    d["gamI"] = float(p.gamI * np.exp(rng.normal(0, 0.3)))
    c = float(np.exp(rng.normal(0, 0.5)))
    d["G"] = p.G * c
    d["Phi"] = p.Phi * c
    return Params(**d)


def random_single(rng) -> Params:
    return Params(
        Nbar=np.array([float(rng.uniform(10, 40))]),
        mu=np.array([float(rng.uniform(0.03, 0.25))]),
        theta=np.array([float(rng.uniform(0.03, 0.5))]),
        betaC=np.array([float(rng.uniform(0.02, 0.35))]),
        betaI=np.array([float(rng.uniform(0.02, 0.5))]),
        G=np.zeros((1, 1)), Phi=np.zeros((1, 1)), kind=["icu"],
        eta=float(rng.uniform(0.07, 0.3)), sigma=float(rng.uniform(1.0, 6.0)),
        alphaC=float(rng.uniform(0.005, 0.08)), gamC=float(rng.uniform(0.005, 0.06)),
        gamI=float(rng.uniform(0.03, 0.2)), delI=float(rng.uniform(0.0, 0.03)))


def endemic_single(p: Params) -> float:
    """Endemic colonized level of a one-ward model, from the scalar equation."""
    Nb, a, b = p.Nbar[0], p.a()[0], p.b()[0]
    k = p.eta + p.mu[0]
    th, sg = p.theta[0], p.sigma
    chi = (p.betaC[0] + p.betaI[0] * p.alphaC / b) / Nb
    om = 1.0 + p.alphaC / b

    def g(C):
        return (Nb - om * C) * (k + sg * chi * C + sg * th) / (k + sg * chi * C + th) - a / chi

    return brentq(g, 1e-12, Nb / om - 1e-12)


def endemic_state(p: Params, C: float) -> np.ndarray:
    Nb, b = p.Nbar[0], p.b()[0]
    k = p.eta + p.mu[0]
    th, sg = p.theta[0], p.sigma
    chi = (p.betaC[0] + p.betaI[0] * p.alphaC / b) / Nb
    I = p.alphaC * C / b
    Sig = Nb - C - I
    S = Sig * (k + sg * chi * C) / (k + sg * chi * C + th)
    R = Sig * th / (k + sg * chi * C + th)
    return np.array([[S], [R], [C], [I]])


def numerical_jacobian(p: Params, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    z = np.zeros(p.n)
    f0 = am.rhs(x, z, z, p).ravel()
    J = np.zeros((4 * p.n, 4 * p.n))
    flat = x.ravel().copy()
    for j in range(4 * p.n):
        xp = flat.copy()
        step = h * max(1.0, abs(flat[j]))
        xp[j] += step
        J[:, j] = (am.rhs(xp.reshape(4, p.n), z, z, p).ravel() - f0) / step
    return J



# ======================================================================
# 3bis. Robustness, sensitivity and structure experiments
# ======================================================================
def no_transfer(p: Params, match_los: bool = True) -> Params:
    """The same hospital with the transfers switched off.

    Two counterfactuals are possible and they differ materially, neither being
    "the same hospital minus transfers". Setting G to zero and leaving mu alone
    lengthens every ward stay by the transferred share, because the total exit
    rate is mu_i + nu_i, but keeps the clearance rates a_i and therefore the
    residence time that the redistribution identity holds invariant. Matching
    the length of stay, mu <- mu + nu, keeps 1/(mu_i + nu_i) fixed but discharges
    patients from the hospital sooner. The two bracket the effect.
    """
    d = dict(p.__dict__)
    if match_los:
        d["mu"] = p.mu + p.nu
    d["G"] = np.zeros_like(p.G)
    d["Phi"] = np.zeros_like(p.Phi)
    return Params(**d)


def scale_transfers_los(p: Params, c: float) -> Params:
    """Scale the transfers by c while holding each ward's total exit rate fixed.

    This is one of two natural counterfactuals and it is not the one the
    propositions describe: holding the ward stay fixed changes mu_i, hence the
    clearance rate a_i and the residence time that the redistribution identity
    holds invariant. Holding mu fixed instead changes the ward stay. The two
    bracket the effect of the transfers.
    """
    d = dict(p.__dict__)
    d["mu"] = p.mu + (1.0 - c) * p.nu
    d["G"] = p.G * c
    d["Phi"] = p.Phi * c
    q = Params(**d)
    if np.any(q.mu < 0):
        raise ValueError("c too large: the discharge rate would go negative")
    return q


def solve_policies(p: Params, x0: np.ndarray, iso: np.ndarray,
                   dt: float = 0.2, itmax: int = 200) -> dict:
    """Optimal control and the three static policies at matched budget.

    Returns infected patient-days for each policy. Used both for the headline
    comparison and for the randomized robustness sweep, so the two cannot drift.
    """
    Nt = int(round(p.T / dt))
    opt = am.forward_backward_sweep(p, x0, dt=dt, tol=1e-4, itmax=itmax)
    cu = float(_trapz((0.5 * p.bu * opt["u"] ** 2).sum(axis=1), opt["t"]))
    cv = float(_trapz((0.5 * p.bv * opt["v"] ** 2).sum(axis=1), opt["t"]))
    out = {"optimal": am.cumulative_infections(opt["t"], opt["X"])}
    zero = np.zeros((Nt + 1, p.n))
    t, X = am.simulate(p, x0, zero, zero, dt)
    out["none"] = am.cumulative_infections(t, X)
    profiles = {"uniform": np.ones(p.n),
                "throughput": p.nu / p.nu.mean(),
                "risk": iso / iso.mean()}
    for name, prof in profiles.items():
        a = match_budget(prof, p.umax, p.bu, p.T, cu)
        b = match_budget(prof, p.vmax, p.bv, p.T, cv)
        u, v = constant_controls(p, np.clip(a * prof, 0, p.umax),
                                 np.clip(b * prof, 0, p.vmax), Nt)
        t, X = am.simulate(p, x0, u, v, dt)
        out[name] = am.cumulative_infections(t, X)
    out["_iters"] = opt["iterations"]
    out["_converged"] = bool(opt["converged"])
    out["_residual"] = float(opt["residual"])
    return out


def sigma_sensitivity(p: Params, sigmas: np.ndarray) -> dict:
    """R0 and the reach of each intervention as the amplification factor varies."""
    rows = []
    for sg in sigmas:
        q = Params(**{**p.__dict__, "sigma": float(sg)})
        rows.append((float(sg), am.R0(q), am.R0(q, q.umax, 0.0),
                     am.R0(q, 0.0, 1.0), am.R0_asymptote(q)))
    return dict(rows=np.array(rows))


def policy_robustness(p: Params, iso: np.ndarray, ndraws: int = 40,
                      dt: float = 0.2, seed: int = am.SEED + 7) -> dict:
    """Repeat the four-policy comparison over randomized hospitals.

    Each draw perturbs the transmission and prescribing rates, the
    amplification factor, the cost weights and the index ward. Only
    supercritical draws are kept, since a subcritical hospital has no epidemic
    to allocate effort against.
    """
    rng = np.random.default_rng(seed)
    recs = []
    tries = 0
    stalled = 0
    while len(recs) < ndraws and tries < 6 * ndraws:
        tries += 1
        d = dict(p.__dict__)
        d["betaC"] = p.betaC * np.exp(rng.normal(0, 0.30, p.n))
        d["betaI"] = p.betaI * np.exp(rng.normal(0, 0.30, p.n))
        d["theta"] = np.clip(p.theta * np.exp(rng.normal(0, 0.25, p.n)), 0.01, 0.9)
        d["sigma"] = float(rng.uniform(1.5, 4.5))
        d["bu"] = float(p.bu * np.exp(rng.normal(0, 0.40)))
        d["bv"] = float(p.bv * np.exp(rng.normal(0, 0.40)))
        q = Params(**d)
        if am.R0(q) <= 1.05:
            continue
        isoq = np.array([am.R0_isolated(q, i) for i in range(q.n)])
        ward = int(rng.integers(q.n))
        res = solve_policies(q, am.initial_state(q, ward, 2.0), isoq, dt)
        if not res["_converged"]:
            # a draw whose sweep stalls at the iteration cap contributes an
            # extremal that is not one; retry with a longer budget and a
            # heavier damping before giving up on it
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = solve_policies(q, am.initial_state(q, ward, 2.0), isoq,
                                     dt, itmax=1500)
            if not res["_converged"]:
                stalled += 1
                continue
        base = res["none"]
        red = {k: 100 * (1 - res[k] / base) for k in
               ("uniform", "throughput", "risk", "optimal")}
        best_static = min(res["uniform"], res["throughput"], res["risk"])
        recs.append(dict(R0=am.R0(q), sigma=q.sigma, ward=ward, **red,
                         gap=100 * (1 - res["optimal"] / best_static)))
        if len(recs) % 10 == 0:
            print(f"        robustness draw {len(recs)}/{ndraws}", flush=True)
    gaps = np.array([r["gap"] for r in recs])
    wins = sum(1 for r in recs if r["optimal"] >= max(
        r["uniform"], r["throughput"], r["risk"]) - 1e-9)
    if stalled:
        print(f"        {stalled} draw(s) dropped: sweep did not converge",
              flush=True)
    return dict(recs=recs, gaps=gaps, wins=wins, n=len(recs), stalled=stalled)


def seed_displacement(p: Params, diag: dict, dt: float = 0.1) -> dict:
    """Where does the optimum put effort when the outbreak starts elsewhere?

    In the headline run the index ward is simultaneously the seeded, the
    highest-risk and the most upstream ward, so nothing can be attributed to
    the reversed-graph structure. Moving the index case separates them.
    """
    cats = ["icu", "surgery", "medicine", "longterm"]
    order = {c: [i for i in range(p.n) if p.kind[i] == c] for c in cats}
    seeds = [max(order[c], key=lambda i: diag["iso"][i]) for c in cats]
    rows = []
    for w in seeds:
        opt = am.forward_backward_sweep(p, am.initial_state(p, w, 2.0),
                                        dt=dt, tol=1e-4)
        eff = _trapz(opt["u"], opt["t"], axis=0)
        # per-patient intensity, not patient-days: this experiment asks whether
        # the *shape* of the allocation moves with the seed, and the shape is
        # what the heat map shows.  The sentence quoting it says so.
        share = {c: 100 * eff[order[c]].sum() / eff.sum() for c in cats}
        rows.append(dict(seed=w, seed_kind=p.kind[w], top=int(np.argmax(eff)),
                         **share))
    return dict(rows=rows)


def optimality_order(p: Params, opt: dict, x0: np.ndarray) -> dict:
    """Observed order of the state-costate solve under control refinement.

    The controls are interpolated linearly at the Runge-Kutta midpoints, so the
    optimality system is second order even though the state solve alone is
    fourth order. We measure this on the converged control, resampled on
    successively finer grids.
    """
    tb = opt["t"]

    def sample(dt):
        m = int(round(p.T / dt))
        tg = np.linspace(0.0, p.T, m + 1)
        u = np.stack([np.interp(tg, tb, opt["u"][:, i]) for i in range(p.n)], 1)
        v = np.stack([np.interp(tg, tb, opt["v"][:, i]) for i in range(p.n)], 1)
        return tg, u, v

    def solve(dt):
        tg, u, v = sample(dt)
        t, X = am.simulate(p, x0, u, v, dt)
        L = am.solve_costates(p, X, u, v, dt)
        return L[0]

    ref = solve(0.0125)
    steps = [0.2, 0.1, 0.05]
    errs = [float(np.max(np.abs(solve(d) - ref))) for d in steps]
    orders = list(np.log2(np.array(errs[:-1]) / np.array(errs[1:])))
    return dict(steps=steps, errs=errs, orders=orders)


# ======================================================================
# 4. Figures
# ======================================================================
def ward_positions(p: Params) -> np.ndarray:
    """Grouped circular layout: one arc per ward category."""
    groups = ["icu", "surgery", "medicine", "longterm"]
    pos = np.zeros((p.n, 2))
    start = 0.0
    for g in groups:
        idx = [i for i in range(p.n) if p.kind[i] == g]
        span = 2 * np.pi * len(idx) / p.n
        for r, i in enumerate(idx):
            ang = start + span * (r + 0.5) / len(idx)
            pos[i] = [np.cos(ang), np.sin(ang)]
        start += span
    return pos


def fig_network(p: Params, diag: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3),
                           gridspec_kw=dict(width_ratios=[1.05, 1]))
    pos = ward_positions(p)

    a0 = ax[0]
    a0.set_axis_off()
    a0.set_aspect("equal")
    flows = p.Phi.copy()
    thr = np.quantile(flows[flows > 0], 0.80)
    fmax = flows.max()
    for i in range(p.n):
        for j in range(p.n):
            if flows[i, j] < thr:
                continue
            a0.annotate("", xy=pos[i], xytext=pos[j],
                        arrowprops=dict(arrowstyle="-|>", color="#9a9a9a",
                                        lw=0.3 + 1.8 * flows[i, j] / fmax,
                                        alpha=0.55, shrinkA=7, shrinkB=8,
                                        connectionstyle="arc3,rad=0.12"))
    for i in range(p.n):
        a0.scatter(*pos[i], s=9 * p.Nbar[i], c=WARD_COLORS[p.kind[i]],
                   edgecolors="white", linewidths=1.1, zorder=3)
    for g, c in WARD_COLORS.items():
        a0.scatter([], [], s=45, c=c, label=f"{WARD_LABEL[g]} "
                   f"({sum(1 for k in p.kind if k == g)})")
    a0.legend(loc="center", frameon=False, labelspacing=0.8, handletextpad=0.4)
    a0.set_title("(a) Ward transfer network", loc="left")
    a0.set_xlim(-1.45, 1.45)
    a0.set_ylim(-1.35, 1.35)

    a1 = ax[1]
    order = np.argsort(-diag["iso"])
    colors = [WARD_COLORS[p.kind[i]] for i in order]
    a1.bar(range(p.n), diag["iso"][order], color=colors, width=0.72)
    a1.axhline(1.0, color="#444444", lw=1.0, ls="--")
    a1.text(p.n - 0.4, 1.05, "threshold", ha="right", va="bottom", fontsize=7.5,
            color="#444444")
    a1.axhline(diag["R0"], color="#0072B2", lw=1.2, ls=":")
    a1.text(p.n - 0.4, diag["R0"] + 0.04,
            f"network $\\mathcal{{R}}_0={diag['R0']:.2f}$", ha="right", va="bottom",
            fontsize=7.5, color="#0072B2")
    a1.set_ylim(0, 1.18 * diag["iso"].max())
    a1.set_xticks(range(p.n))
    a1.set_xticklabels([str(i + 1) for i in order], fontsize=6)
    a1.set_xlabel("ward (sorted)")
    a1.set_ylabel("isolated $\\mathcal{R}_0^{(i)}$")
    a1.set_title("(b) Ward-level reproduction numbers", loc="left")
    fig.savefig(os.path.join(FIGDIR, "fig_network.pdf"))
    plt.close(fig)


def fig_scenarios(p: Params, scen: dict) -> None:
    """Infection burden over time, and its distribution across ward categories.

    The colonization curve is omitted: it is coupled to the infection curve
    through the progression rate, so it ranks the policies the same way and adds
    no independent evidence.  It is reported in the results table instead.
    """
    order = ["none", "uniform", "throughput", "risk", "optimal"]
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.5))
    for k, name in enumerate(order):
        s = scen[name]
        ax[0].plot(s["t"], pct_beds(s["X"][:, 3, :].sum(axis=1), p),
                   color=STRATEGY_COLORS[k], ls=STRATEGY_STYLES[k],
                   label=s["label"])
    ax[0].set_xlabel("time (days)")
    ax[0].set_ylabel("infected prevalence (% of beds)")
    ax[0].set_title("(a) Infection prevalence", loc="left")
    ax[0].legend(frameon=False, loc="upper left", fontsize=6)

    groups = ["icu", "surgery", "medicine", "longterm"]
    width = 0.16
    for k, name in enumerate(order):
        s = scen[name]
        vals = []
        for g in groups:
            idx = [i for i in range(p.n) if p.kind[i] == g]
            # each category against *its own* patient-days at risk, so the
            # bars compare burden density and not category size
            vals.append(per_1000_pd_subset(
                _trapz(s["X"][:, 3, idx].sum(axis=1), s["t"]), p, idx))
        ax[1].bar(np.arange(4) + (k - 2) * width, vals, width=width * 0.92,
                  color=STRATEGY_COLORS[k], label=s["label"])
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels([WARD_LABEL[g] for g in groups], rotation=20, ha="right")
    ax[1].set_ylabel("infected days per 1000\npatient-days in category")
    ax[1].set_title("(b) Burden density by category", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_scenarios.pdf"))
    plt.close(fig)


def fig_controls(p: Params, scen: dict) -> None:
    s = scen["optimal"]
    t, u, v = s["t"], s["u"], s["v"]
    order = np.argsort([{"icu": 0, "surgery": 1, "medicine": 2, "longterm": 3}[k]
                        for k in p.kind])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4),
                           gridspec_kw=dict(width_ratios=[1.25, 1]))

    sub = slice(None, None, 5)  # keep the vector file small
    # both instruments are shown as a fraction of their own admissible cap, so
    # that the two rows share one scale and one colour bar reading
    for row, (M, name, cap) in enumerate([(u / p.umax, "stewardship $u_i^*$", 1.0),
                                          (v / p.vmax, "infection control $v_i^*$", 1.0)]):
        im = ax[row, 0].pcolormesh(t[sub], np.arange(p.n), M[sub][:, order].T,
                                   cmap=SEQ, vmin=0, vmax=cap, shading="nearest",
                                   rasterized=True)
        cb = fig.colorbar(im, ax=ax[row, 0], pad=0.02)
        cb.ax.tick_params(labelsize=7)
        ax[row, 0].set_ylabel("ward")
        ax[row, 0].set_yticks(np.arange(p.n))
        ax[row, 0].set_yticklabels([str(i + 1) for i in order], fontsize=5)
        ax[row, 0].grid(False)
        ax[row, 0].set_title(f"({'ac'[row]}) Optimal {name}", loc="left")
        for g in ["icu", "surgery", "medicine", "longterm"]:
            idx = [r for r, i in enumerate(order) if p.kind[i] == g]
            ax[row, 0].plot([-6, -6], [min(idx) - 0.5, max(idx) + 0.5],
                            color=WARD_COLORS[g], lw=3, clip_on=False,
                            solid_capstyle="butt")
        for g in ["icu", "surgery", "medicine", "longterm"]:
            idx = [r for r, i in enumerate(order) if p.kind[i] == g]
            M2 = M[:, [order[r] for r in idx]].mean(axis=1)
            ax[row, 1].plot(t, M2, color=WARD_COLORS[g], label=WARD_LABEL[g])
        ax[row, 1].set_ylabel(name.split()[0] + " effort\n(fraction of cap)")
        ax[row, 1].set_title(f"({'bd'[row]}) Category averages", loc="left")
    ax[1, 0].set_xlabel("time (days)")
    ax[1, 1].set_xlabel("time (days)")
    ax[0, 1].legend(frameon=False, ncol=4, fontsize=7, loc="upper center",
                    bbox_to_anchor=(0.5, 1.32), columnspacing=1.0,
                    handlelength=1.4, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_controls.pdf"))
    plt.close(fig)


def fig_threshold(p: Params, diag: dict, val: dict) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2))

    # (a) the (u, v) landscape
    us = np.linspace(0, p.umax, 51)
    vs = np.linspace(0, p.vmax, 51)
    Z = np.array([[am.R0(p, ui, vi) for ui in us] for vi in vs])
    cf = ax[0, 0].contourf(us, vs, Z, levels=12, cmap=SEQ)
    cs = ax[0, 0].contour(us, vs, Z, levels=[1.0], colors="#D55E00", linewidths=1.8)
    lbl = ax[0, 0].clabel(cs, fmt={1.0: "$\\mathcal{R}_0=1$"}, fontsize=8)
    for tx in lbl:
        tx.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))
    cb = fig.colorbar(cf, ax=ax[0, 0], pad=0.02)
    cb.ax.tick_params(labelsize=7)
    ax[0, 0].set_xlabel("uniform stewardship $u$ (day$^{-1}$)")
    ax[0, 0].set_ylabel("uniform infection control $v$")
    ax[0, 0].set_title("(a) Threshold landscape", loc="left")
    ax[0, 0].grid(False)

    # (b) stewardship alone, against its floor
    uu = np.linspace(0, 12, 160)
    rr = [am.R0(p, u, 0.0) for u in uu]
    ax[0, 1].plot(uu, rr, color="#0072B2", label="$\\mathcal{R}_0(u)$")
    ax[0, 1].axhline(diag["R0_floor"], color="#D55E00", ls="--", lw=1.2,
                     label="floor $\\mathcal{R}_0^{\\infty}$")
    ax[0, 1].axhline(1.0, color="#444444", ls=":", lw=1.0)
    ax[0, 1].axvline(p.umax, color="#009E73", lw=1.0)
    ax[0, 1].text(p.umax * 1.15, max(rr) * 0.92, "$u^{\\max}$", fontsize=7.5,
                  color="#009E73")
    ax[0, 1].set_xscale("symlog", linthresh=0.5)
    ax[0, 1].set_xlim(0, 12)
    ax[0, 1].set_xlabel("uniform stewardship $u$ (day$^{-1}$)")
    ax[0, 1].set_ylabel("$\\mathcal{R}_0$")
    ax[0, 1].set_title("(b) Stewardship alone has a floor", loc="left")
    ax[0, 1].legend(frameon=False, fontsize=7.5)

    # (c) the two bifurcation branches
    r0s, lo, hi = val["bif"]
    ax[1, 0].plot(r0s, lo, "o-", ms=3, color="#0072B2", label="light seed")
    ax[1, 0].plot(r0s, hi, "s--", ms=3, color="#D55E00", mfc="none",
                  label="60% colonized start")
    ax[1, 0].axvline(1.0, color="#444444", ls="--", lw=1.0)
    ax[1, 0].set_xlabel("$\\mathcal{R}_0$")
    ax[1, 0].set_ylabel("endemic prevalence (\\% of beds)")
    ax[1, 0].set_title("(c) Forward branch, no hysteresis", loc="left")
    ax[1, 0].legend(frameon=False, fontsize=7.5)

    # (d) transfers act only through heterogeneity
    cs_, r0c, cs_los, r0los = val["dilution"]
    ax[1, 1].plot(cs_, r0c, color="#0072B2", label="free discharge rate")
    ax[1, 1].plot(cs_los, r0los, color="#CC79A7", ls="-.",
                  label="length of stay held fixed")
    homo = val["homo"][0]
    ax[1, 1].axhline(homo, color="#009E73", ls="--", lw=1.2,
                     label="homogeneous (invariant)")
    ax[1, 1].axhline(1.0, color="#444444", ls=":", lw=1.0)
    ax[1, 1].set_xlabel("transfer intensity $c$ (baseline $c=1$)")
    ax[1, 1].set_ylabel("$\\mathcal{R}_0$")
    ax[1, 1].set_title("(d) Two counterfactuals for the transfers",
                       loc="left", fontsize=8.4)
    ax[1, 1].legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_threshold.pdf"))
    plt.close(fig)


def fig_robust(p: Params, ext: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))

    # (a) sensitivity to the amplification factor
    rows = ext["sigma"]["rows"]
    ax[0].plot(rows[:, 0], rows[:, 1], color="#0072B2", label="no control")
    ax[0].plot(rows[:, 0], rows[:, 2], color="#E69F00", ls="-.",
               label="max stewardship")
    ax[0].plot(rows[:, 0], rows[:, 3], color="#009E73", ls="--",
               label="max infection control")
    ax[0].plot(rows[:, 0], rows[:, 4], color="#D55E00", ls=":", lw=2.2,
               label="stewardship floor")
    ax[0].axhline(1.0, color="#444444", lw=0.8)
    ax[0].axvline(p.sigma, color="#999999", lw=0.8)
    ax[0].set_xlabel("amplification $\\sigma$")
    ax[0].set_ylabel("$\\mathcal{R}_0$")
    ax[0].set_title("(a) Sensitivity to $\\sigma$", loc="left")
    ax[0].legend(frameon=False, fontsize=6.5)

    # (b) robustness of the comparison
    rb = ext["robust"]
    ax[1].hist(rb["gaps"], bins=14, color="#0072B2", alpha=0.85)
    ax[1].axvline(0.0, color="#D55E00", lw=1.2)
    ax[1].axvline(float(np.median(rb["gaps"])), color="#444444", ls="--", lw=1.0)
    ax[1].set_xlabel("optimum vs best static (% of burden)")
    ax[1].set_ylabel("draws")
    ax[1].set_title(f"(b) {rb['n']} randomized hospitals", loc="left")

    # (c) where the effort goes when the outbreak starts elsewhere
    cats = ["icu", "surgery", "medicine", "longterm"]
    rows = ext["seed"]["rows"]
    width = 0.2
    for k, c in enumerate(cats):
        ax[2].bar(np.arange(len(rows)) + (k - 1.5) * width,
                  [r[c] for r in rows], width=width * 0.9,
                  color=WARD_COLORS[c], label=WARD_LABEL[c])
    ax[2].set_xticks(range(len(rows)))
    ax[2].set_xticklabels([WARD_LABEL[r["seed_kind"]] for r in rows],
                          rotation=20, ha="right")
    ax[2].set_xlabel("ward category of the index case")
    ax[2].set_ylabel("share of stewardship effort (%)")
    ax[2].set_title("(c) Effort follows the graph", loc="left")
    ax[2].legend(frameon=False, fontsize=6.5, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_robust.pdf"))
    plt.close(fig)


def fig_endemic(p: Params, ext: dict) -> None:
    """Control from the endemic state, and the same comparison under noise."""
    e = ext["endemic"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))

    for k, name in enumerate(e["order"]):
        X = e["traj"][name]
        ax[0].plot(e["t"], pct_beds(X[:, 3, :].sum(axis=1), p),
                   color=STRATEGY_COLORS[k], ls=STRATEGY_STYLES[k],
                   label=name.replace("none", "no control").capitalize())
    ax[0].set_xlabel("time (days)")
    ax[0].set_ylabel("infected prevalence (% of beds)")
    ax[0].set_title("(a) Control from the endemic state", loc="left")
    ax[0].legend(frameon=False, fontsize=7)

    data = [per_1000_pd(e["sto"][k], p) for k in e["order"]]
    # outliers shown: the panel carries a claim about where the deterministic
    # value sits relative to the ensemble, and hiding the extremes in the one
    # figure that makes that claim would be indefensible
    bp = ax[1].boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                       flierprops=dict(marker=".", markersize=3,
                                       markerfacecolor="0.4",
                                       markeredgecolor="0.4"))
    for patch, c in zip(bp["boxes"], STRATEGY_COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#444444")
    for med in bp["medians"]:
        med.set_color("#222222")
    for k, name in enumerate(e["order"]):
        ax[1].plot(k + 1, per_1000_pd(e["det"][name], p), marker="D", ms=4.5,
                   color="#222222", zorder=5)
    ax[1].set_xticks(range(1, len(e["order"]) + 1))
    ax[1].set_xticklabels(["None", "Unif.", "Thr.", "Risk", "Opt."])
    ax[1].set_ylabel("infected days per 1000 patient-days")
    ax[1].set_title(f"(b) {e['nrep']} stochastic replicates", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_endemic.pdf"))
    plt.close(fig)


def fig_model(p: Params) -> None:
    """Compartment diagram of one ward, with the transfer coupling."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 3.95)
    pos = {"S": (1.5, 2.4), "A": (1.5, 0.8), "C": (5.0, 1.6), "I": (8.2, 1.6)}
    col = {"S": "#0072B2", "A": "#E69F00", "C": "#CC79A7", "I": "#D55E00"}
    lab = {"S": "$S_i$", "A": "$A_i$", "C": "$C_i$", "I": "$I_i$"}
    for k, (x, y) in pos.items():
        ax.text(x, y, lab[k], ha="center", va="center", fontsize=13,
                bbox=dict(boxstyle="round,pad=0.34", facecolor="white",
                          edgecolor=col[k], linewidth=1.3))

    def arc(a, b, rad, colr="#555555"):
        ax.annotate("", xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle="-|>", color=colr, lw=1.15,
                                    shrinkA=17, shrinkB=17,
                                    connectionstyle=f"arc3,rad={rad}"))

    def tag(x, y, txt, fs=8.5):
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7))

    arc("S", "A", -0.55)                     # prescription
    arc("A", "S", -0.55)                     # end of course, stewardship
    tag(0.78, 1.6, "$\\theta_i$")
    tag(2.28, 1.6, "$\\eta+u_i+\\mu_i$")

    arc("S", "C", 0.0)
    arc("A", "C", 0.0)
    tag(3.25, 2.30, "$\\lambda_i$")
    tag(3.25, 0.92, "$\\sigma\\lambda_i$")

    arc("C", "I", 0.0)
    tag(6.6, 1.82, "$\\alpha_C$")

    # clearance and discharge, both returning to the unexposed class
    ax.annotate("", xy=(1.5, 2.82), xytext=(5.0, 3.15),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.05,
                                connectionstyle="arc3,rad=0.25"))
    ax.annotate("", xy=(1.72, 2.82), xytext=(8.2, 3.52),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.05,
                                connectionstyle="arc3,rad=0.16"))
    tag(5.1, 3.28, "$\\gamma_C+\\mu_i$", 8)
    tag(7.9, 3.72, "$\\gamma_I+\\delta_I+\\mu_i$", 8)

    # transfers act on every class
    for k in ("S", "A", "C", "I"):
        x, y = pos[k]
        ax.annotate("", xy=(x - 0.20, y - 0.72), xytext=(x - 0.20, y - 0.36),
                    arrowprops=dict(arrowstyle="-|>", color="#aaaaaa", lw=1.0))
        ax.annotate("", xy=(x + 0.20, y - 0.36), xytext=(x + 0.20, y - 0.72),
                    arrowprops=dict(arrowstyle="-|>", color="#aaaaaa", lw=1.0))
    ax.text(9.9, 0.35, "transfers\n$\\nu_i$ out, $g_{ij}$ in",
            ha="right", va="center", fontsize=7.5, color="#777777")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_model.pdf"))
    plt.close(fig)


def fig_validation(p: Params, val: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    dt, err = val["dt"], val["err"]
    ax[0].loglog(dt, err, "o-", ms=4, color="#0072B2", label="observed")
    ax[0].loglog(dt, err[-1] * (dt / dt[-1]) ** 4, "--", color="#444444",
                 label="slope 4")
    ax[0].set_xlabel("step $\\Delta t$ (days)")
    ax[0].set_ylabel("error at $t=T$")
    ax[0].set_title("(a) RK4 convergence", loc="left")
    ax[0].set_xticks(dt)
    ax[0].set_xticklabels([f"{d:g}" for d in dt])
    ax[0].minorticks_off()
    ax[0].legend(frameon=False)

    d = val["decay"]
    ax[1].semilogy(d["t"], np.maximum(d["y"], 1e-16), color="#0072B2",
                   label="$\\|y(t)\\|_1$")
    ax[1].semilogy(d["t"], d["y"][0] * np.exp(-d["bound"] * d["t"]), "--",
                   color="#D55E00", label="rate $-s(F-V)$")
    ax[1].set_ylim(0.3 * float(np.min(d["y"])), 4 * float(d["y"][0]))
    ax[1].set_xlabel("time (days)")
    ax[1].set_ylabel("infection load")
    ax[1].set_title("(b) Decay when $\\mathcal{R}_0<1$", loc="left")
    ax[1].legend(frameon=False)

    h = val["sweep_hist"]
    ax[2].semilogy(np.arange(1, len(h) + 1), h, color="#009E73")
    ax[2].set_xlabel("sweep iteration")
    ax[2].set_ylabel("relative control update")
    ax[2].set_title("(c) Forward-backward sweep", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_validation.pdf"))
    plt.close(fig)


# ======================================================================
# 5. Export
# ======================================================================
def export(p: Params) -> None:
    rec("horizon", p.T, "{:.0f}")
    rec("sigma", p.sigma, "{:.1f}")
    rec("epsEff", p.eps, "{:.2f}")
    rec("umax", p.umax, "{:.2f}")
    rec("weightC", p.wC, "{:.0f}")
    rec("weightI", p.wI, "{:.0f}")
    rec("penU", p.bu, "{:.0f}")
    rec("penV", p.bv, "{:.0f}")
    rec("dtStep", DT, "{:.2f}")

    lines = ["% Generated by code/run_all.py -- do not edit by hand.",
             "% Every number quoted in the manuscript is defined here.", ""]
    for k in sorted(VALUES):
        lines.append(f"\\newcommand{{\\v{k}}}{{{VALUES[k]}}}")
    with open(os.path.join(RESDIR, "auto_values.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RESDIR, "summary.json"), "w") as f:
        json.dump(VALUES, f, indent=2, sort_keys=True)

    # every macro should be used: an orphan is either a number computed and then
    # not reported, or the residue of a rename.  Both have bitten this project.
    try:
        with open(os.path.join(ROOT, "manuscript.tex")) as fh:
            body = fh.read()
    except OSError:
        return
    for extra in (os.path.join(ROOT, "supplementary.tex"),
                  os.path.join(RESDIR, "table_results.tex"),
                  os.path.join(RESDIR, "table_parameters.tex")):
        if os.path.exists(extra):
            with open(extra) as fh:
                body += fh.read()
    used = set(re.findall(r"\\(v[A-Za-z]+)", body))
    orphans = sorted(k for k in VALUES if "v" + k not in used)
    if orphans:
        print(f"      note: {len(orphans)} macros defined and not used "
              f"({', '.join(orphans[:6])}{', ...' if len(orphans) > 6 else ''})")


def parameter_table(p: Params) -> None:
    """Emit the baseline parameter table straight from the code."""
    rows = [
        ("Ward capacity", "$\\bar N_i$", "12--40", "patients"),
        ("Length of stay in the ward", "$1/(\\mu_i+\\nu_i)$", "5--30", "days"),
        ("Discharge rate", "$\\mu_i$", f"{p.mu.min():.3f}--{p.mu.max():.3f}",
         "day$^{-1}$"),
        ("Transferred share of exits", "$\\nu_i/(\\mu_i+\\nu_i)$", "0.10--0.60", "--"),
        ("Antibiotic prescription rate", "$\\theta_i$", "0.06--0.35", "day$^{-1}$"),
        ("End of antibiotic course", "$\\eta$", f"{p.eta:.2f}", "day$^{-1}$"),
        ("Acquisition amplification", "$\\sigma$", f"{p.sigma:.1f}", "--"),
        ("Progression to infection", "$\\alpha_C$", f"{p.alphaC:.3f}", "day$^{-1}$"),
        ("Spontaneous decolonization", "$\\gamma_C$", f"{p.gamC:.3f}", "day$^{-1}$"),
        ("Clearance of infection", "$\\gamma_I$", f"{p.gamI:.3f}", "day$^{-1}$"),
        ("Infection-induced mortality", "$\\delta_I$", f"{p.delI:.3f}", "day$^{-1}$"),
        ("Transmission, colonized", "$\\beta_i^C$",
         f"{p.betaC.min():.3f}--{p.betaC.max():.3f}", "day$^{-1}$"),
        ("Transmission, infected", "$\\beta_i^I$",
         f"{p.betaI.min():.3f}--{p.betaI.max():.3f}", "day$^{-1}$"),
        ("Per-capita transfer outflow", "$\\nu_i$",
         f"{p.nu.min():.4f}--{p.nu.max():.3f}", "day$^{-1}$"),
        ("Infection-control efficacy", "$\\varepsilon$", f"{p.eps:.2f}", "--"),
        ("Maximal stewardship rate", "$u_i^{\\max}$", f"{p.umax:.2f}", "day$^{-1}$"),
        ("Colonization cost weight", "$w_C$", f"{p.wC:.0f}", "cost/pat.-day"),
        ("Infection cost weight", "$w_I$", f"{p.wI:.0f}", "cost/pat.-day"),
        ("Stewardship penalty", "$b^u_i$", f"{p.bu:.0f}", "cost$\\cdot$day"),
        ("Infection-control penalty", "$b^v_i$", f"{p.bv:.0f}", "cost/day"),
        ("Planning horizon", "$T$", f"{p.T:.0f}", "days"),
    ]
    out = ["% Generated by code/run_all.py -- do not edit by hand.",
           "\\begin{tabular}{@{}llll@{}}", "\\toprule",
           "Parameter & Symbol & Value & Unit \\\\", "\\midrule"]
    out += [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(RESDIR, "table_parameters.tex"), "w") as f:
        f.write("\n".join(out) + "\n")


def results_table(scen: dict) -> None:
    order = ["none", "uniform", "throughput", "risk", "optimal"]
    out = ["% Generated by code/run_all.py -- do not edit by hand.",
           "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
           "Strategy & Infected & Colonized & Antibiotic & Reduction "
           "& Final prev. & $\\mathcal{R}_0(\\bar u,\\bar v)$ \\\\",
           " & \\multicolumn{3}{c}{days per 1000 patient-days} "
           "& (\\%) & (\\% beds) & \\\\",
           "\\midrule"]
    for name in order:
        s = scen[name]
        key = dict(none="None", uniform="Unif", throughput="Thr",
                   risk="Risk", optimal="Opt")[name]
        out.append(f"{s['label']} & \\vinf{key} & \\vcol{key} & "
                   f"\\vabx{key} & \\vred{key} & \\vprev{key} & "
                   f"\\vReff{key} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(RESDIR, "table_results.tex"), "w") as f:
        f.write("\n".join(out) + "\n")


# ======================================================================
def stochastic_consistency(p: Params, scales=(1, 4, 16), nrep: int = 32,
                           dt: float = 0.2) -> dict:
    """Does the stochastic scheme converge to the deterministic one?

    A faithful tau-leap must reproduce the ODE as the population grows.  Each
    gap is reported with its standard error, because at a small replicate count
    the percentage carries several points of Monte Carlo error and quoting it
    to a decimal place claims a precision the experiment does not have.
    """
    rows = []
    for sc in scales:
        d = dict(p.__dict__)
        d["Nbar"] = p.Nbar * sc
        d["Phi"] = p.Phi * sc
        q = Params(**d)
        xe = am.endemic_state(q)
        cyc = am.cycle_decomposition(q.Phi)
        Nt = int(round(q.T / dt))
        z = np.zeros((Nt + 1, q.n))
        t, Xd = am.simulate(q, xe, z, z, dt)
        det = _trapz(Xd[:, 3, :].sum(axis=1), t)
        vals = np.array([_trapz(am.stochastic_run(
            q, xe, z, z, dt, np.random.default_rng(am.SEED + 900 + k),
            cycles=cyc)[:, 3, :].sum(axis=1), t) for k in range(nrep)])
        bias = 100 * (float(vals.mean()) / float(det) - 1)
        se = 100 * float(vals.std(ddof=1) / np.sqrt(nrep)) / float(det)
        rows.append((sc, float(q.Nbar.sum()), float(det), float(vals.mean()),
                     bias, se))
        print(f"        size {int(q.Nbar.sum()):5d} beds: "
              f"bias {bias:+.1f} +/- {se:.1f} %", flush=True)
    return dict(rows=rows, nrep=nrep)


def leap_refinement(p: Params, steps=(0.4, 0.2, 0.1, 0.05),
                    nrep: int = 128) -> dict:
    """Refine the leap step at fixed population size.

    Shrinking the population and shrinking the step both reduce a tau-leaping
    error, so the size sweep alone cannot say which of demographic noise and
    discretisation error the residual gap is.  Refining the step at fixed size
    separates them: a discretisation error shrinks with dt, demographic noise
    does not.
    """
    xe = am.endemic_state(p)
    cyc = am.cycle_decomposition(p.Phi)
    rows = []
    for dt in steps:
        Nt = int(round(p.T / dt))
        z = np.zeros((Nt + 1, p.n))
        t, Xd = am.simulate(p, xe, z, z, dt)
        det = _trapz(Xd[:, 3, :].sum(axis=1), t)
        vals = np.array([_trapz(am.stochastic_run(
            p, xe, z, z, dt, np.random.default_rng(am.SEED + 1300 + k),
            cycles=cyc)[:, 3, :].sum(axis=1), t) for k in range(nrep)])
        bias = 100 * (float(vals.mean()) / float(det) - 1)
        se = 100 * float(vals.std(ddof=1) / np.sqrt(nrep)) / float(det)
        rows.append((dt, float(det), float(vals.mean()), bias, se))
        print(f"        dt={dt:<5g} bias {bias:+.1f} +/- {se:.1f} %", flush=True)
    return dict(rows=rows, nrep=nrep)


def endemic_and_stochastic(p: Params, diag: dict, dt: float = 0.2,
                           nrep: int = 200) -> dict:
    """Control the epidemic downwards, and check the ranking against noise.

    Starting from the endemic equilibrium answers the objection that the
    seeded run distinguishes policies at compartment occupancies below one
    patient. The stochastic replicates then ask whether the ranking survives
    demographic noise at those occupancies, the controls being the
    deterministic ones applied open loop.
    """
    xe = am.endemic_state(p)
    Nt = int(round(p.T / dt))
    zero = np.zeros((Nt + 1, p.n))

    opt = am.forward_backward_sweep(p, xe, dt=dt, tol=1e-4)
    cu = float(_trapz((0.5 * p.bu * opt["u"] ** 2).sum(axis=1), opt["t"]))
    cv = float(_trapz((0.5 * p.bv * opt["v"] ** 2).sum(axis=1), opt["t"]))
    controls = {"none": (zero, zero), "optimal": (opt["u"], opt["v"])}
    for name, prof in (("uniform", np.ones(p.n)),
                       ("throughput", p.nu / p.nu.mean()),
                       ("risk", diag["iso"] / diag["iso"].mean())):
        a = match_budget(prof, p.umax, p.bu, p.T, cu)
        b = match_budget(prof, p.vmax, p.bv, p.T, cv)
        controls[name] = constant_controls(p, np.clip(a * prof, 0, p.umax),
                                           np.clip(b * prof, 0, p.vmax), Nt)

    det, traj = {}, {}
    for name, (u, v) in controls.items():
        t, X = am.simulate(p, xe, u, v, dt)
        det[name] = am.cumulative_infections(t, X)
        traj[name] = X
    order = ["none", "uniform", "throughput", "risk", "optimal"]

    # Common random numbers, done properly. Giving each policy the same seed is
    # not enough: `rng.poisson` consumes a rate-dependent number of variates, so
    # the streams desynchronise at the first step. We therefore pre-draw one
    # array of uniforms per replicate and obtain every Poisson count from it by
    # inverse transform, identically across policies.
    from scipy.stats import wilcoxon
    cycles = am.cycle_decomposition(p.Phi)
    nchan, _ = am.stochastic_channels(p, cycles)
    sto = {name: [] for name in order}
    tgrid = np.linspace(0, p.T, Nt + 1)
    print(f"        stochastic: {nrep} coupled replicates x {len(order)} policies",
          flush=True)
    for k in range(nrep):
        U = np.random.default_rng(am.SEED + 5000 + k).random((Nt, nchan))
        for name in order:
            u, v = controls[name]
            # a stream distinct from the one behind U: the uniforms in U are
            # already spoken for, and re-consuming them from position zero in a
            # second role is a stream reuse even if a harmless one
            rng = np.random.default_rng(am.SEED + 90000 + k)
            X = am.stochastic_run(p, xe, u, v, dt, rng, unif=U, cycles=cycles)
            sto[name].append(_trapz(X[:, 3, :].sum(axis=1), tgrid))
        if (k + 1) % 20 == 0:
            print(f"          replicate {k + 1}/{nrep}", flush=True)
    sto = {k: np.array(v) for k, v in sto.items()}

    # paired comparisons, with the evidence that the pairing works.  A win rate
    # and a p-value do not say how large the advantage is nor how large an
    # advantage the experiment could have detected, so the interval and the
    # power go with them.
    beats, corr, pval, ci, sd = {}, {}, {}, {}, {}
    for k in ("none", "uniform", "throughput", "risk"):
        d = sto[k] - sto["optimal"]
        beats[k] = float(np.mean(sto["optimal"] < sto[k]))
        corr[k] = float(np.corrcoef(sto[k], sto["optimal"])[0, 1])
        pval[k] = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        sd[k] = float(d.std(ddof=1))
        ci[k] = (float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se),
                 float(d.mean()), se)
    return dict(x0=xe, det=det, traj=traj, sto=sto, beats=beats,
                corr=corr, pval=pval, ci=ci, sdpair=sd, nrep=nrep, order=order,
                t=tgrid, ncycles=len(cycles[1]),
                flux=float(p.Phi.sum()))


def transfer_dispersion(p: Params, x: np.ndarray, nstep: int = 20000,
                        dt: float = 0.2, seeds=(4242, 777, 31415, 2718)) -> dict:
    """How much dispersion the cycle scheme costs, measured against the ideal.

    Drawing transfers as whole circulations makes every marginal exact -- each
    edge flow is Poisson(Phi_ij dt) and each ward's departures Poisson(nu_j
    Nbar_j dt), because every cycle is simple -- but it locks each ward's
    arrivals to its departures within a firing.  The joint law is therefore not
    that of independent edge channels, and the net flux into a ward is slightly
    under-dispersed.  This measures by how much, on a fixed state, so that the
    text can quote it instead of asserting the scheme is exact.

    The independent-channel reference is not an admissible scheme -- it does not
    conserve any ward's census -- but it is the right yardstick for the joint
    law, and the census defect it incurs is reported alongside.
    """
    if len(seeds) > 1:
        # the deficit is itself a Monte Carlo estimate; repeating it over
        # several streams is what says whether it is resolved
        runs = [transfer_dispersion(p, x, nstep, dt, seeds=(sd,)) for sd in seeds]
        dC = np.array([r["deficitC"] for r in runs])
        dI = np.array([r["deficitI"] for r in runs])
        return dict(deficitC=float(dC.mean()), deficitI=float(dI.mean()),
                    seC=float(dC.std(ddof=1) / np.sqrt(len(dC))),
                    seI=float(dI.std(ddof=1) / np.sqrt(len(dI))),
                    walk=max(r["walk"] for r in runs),
                    nstep=nstep * len(seeds), nseeds=len(seeds))
    rng = np.random.default_rng(seeds[0])
    cyc_list, cyc_rates = am.cycle_decomposition(p.Phi)
    pool = np.maximum(np.round(x), 0).astype(int)          # (4, n)
    edges = [(i, j) for i in range(p.n) for j in range(p.n) if p.Phi[i, j] > 0]
    erate = np.array([p.Phi[i, j] for i, j in edges])

    net_cyc = np.zeros((nstep, 2, p.n))     # colonized and infected net inflow
    net_ind = np.zeros((nstep, 2, p.n))
    census = np.zeros((nstep, p.n))
    for m in range(nstep):
        fired = rng.poisson(cyc_rates * dt)
        for idx in np.nonzero(fired)[0]:
            cyc, k = cyc_list[idx], int(fired[idx])
            mv = np.stack([rng.multivariate_hypergeometric(
                pool[:, j], min(k, int(pool[:, j].sum()))) for j in cyc], axis=1)
            for t, j in enumerate(cyc):
                net_cyc[m, :, j] -= mv[2:, t]
                net_cyc[m, :, cyc[(t + 1) % len(cyc)]] += mv[2:, t]
        kk = rng.poisson(erate * dt)
        for e, (i, j) in enumerate(edges):
            if kk[e] == 0:
                continue
            mv = rng.multivariate_hypergeometric(
                pool[:, j], min(int(kk[e]), int(pool[:, j].sum())))
            net_ind[m, :, j] -= mv[2:]
            net_ind[m, :, i] += mv[2:]
            census[m, j] -= mv.sum()
            census[m, i] += mv.sum()

    vc = net_cyc.var(axis=0).sum(axis=1)     # summed over wards, per class
    vi = net_ind.var(axis=0).sum(axis=1)
    return dict(varC=(float(vc[0]), float(vi[0])),
                varI=(float(vc[1]), float(vi[1])),
                deficitC=100 * (1 - float(vc[0]) / float(vi[0])),
                deficitI=100 * (1 - float(vc[1]) / float(vi[1])),
                walk=float(np.abs(census.cumsum(axis=0)).max()),
                nstep=nstep)


def record_ext(p: Params, ext: dict, scen: dict) -> None:
    """Macros derived from the robustness, sensitivity and structure runs."""
    if "endemic" in ext and "dispersion" not in ext:
        print("      measuring the transfer scheme's dispersion", flush=True)
        ext["dispersion"] = transfer_dispersion(p, ext["endemic"]["x0"])
    if "dispersion" in ext:
        dd = ext["dispersion"]
        rec("dispDeficitC", dd["deficitC"], "{:.0f}")
        rec("dispDeficitCSe", dd["seC"], "{:.0f}")
        rec("dispDeficitI", dd["deficitI"], "{:.0f}")
        rec("dispDeficitISe", dd["seI"], "{:.0f}")
        rec("dispWalk", dd["walk"], "{:.0f}")
        rec("dispSteps", str(dd["nstep"]))

    # timing of the optimal effort, by ward category: the manuscript describes
    # the shape of the controls, so the times it quotes come from here
    opt = scen["optimal"]
    t, uo, vo = opt["t"], opt["u"], opt["v"]
    icu = [i for i in range(p.n) if p.kind[i] == "icu"]
    rest = [i for i in range(p.n) if p.kind[i] != "icu"]
    rec("uPeakIcu", t[int(np.argmax(uo[:, icu].mean(axis=1)))], "{:.0f}")
    rec("vPeakIcu", t[int(np.argmax(vo[:, icu].mean(axis=1)))], "{:.0f}")
    rec("uPeakRest", t[int(np.argmax(uo[:, rest].mean(axis=1)))], "{:.0f}")
    rec("vPeakRest", t[int(np.argmax(vo[:, rest].mean(axis=1)))], "{:.0f}")
    # Two shares, because they answer two questions and differ by twenty
    # points.  Weighted by capacity, it is the share of the *effort* the ICUs
    # receive, effort being spent per patient; unweighted, it is the share of
    # the per-patient *intensity*, which is what the heat map shows.
    rec("uShareIcu", effort_share(uo, p, icu), "{:.0f}")
    rec("vShareIcu", effort_share(vo, p, icu), "{:.0f}")
    rec("uShareIcuRaw", 100 * uo[:, icu].sum() / uo.sum(), "{:.0f}")
    rec("vShareIcuRaw", 100 * vo[:, icu].sum() / vo.sum(), "{:.0f}")
    rec("icuBedShare", 100 * float(p.Nbar[icu].sum() / p.Nbar.sum()), "{:.1f}")
    # and the ICUs' share of the burden, which is what makes the comparison bite
    so = scen["optimal"]
    tot = _trapz(so["X"][:, 3, :].sum(axis=1), so["t"])
    rec("icuBurdenShare",
        100 * _trapz(so["X"][:, 3, icu].sum(axis=1), so["t"]) / tot, "{:.0f}")

    # cheap structural quantities, computed here so that a figure-only rebuild
    # refreshes them too
    VCinv = np.linalg.inv(np.diag(p.a() + p.nu) - p.G)
    # maximal infection control divides the force of infection by 1 - eps, so it
    # crosses the threshold exactly when R0 < 1 / (1 - eps)
    bound = 1.0 / (1.0 - p.eps)
    rec("hygieneBound", bound, "{:.2f}")
    rec("hygieneMargin", 100 * (1 - am.R0(p) / bound), "{:.1f}")
    # share of ward exits that are transfers rather than discharges: the
    # quantity an intra-hospital movement study reports, and the one to compare
    # our synthetic kernel against
    share = p.nu / (p.mu + p.nu)
    rec("transferShareMin", 100 * share.min(), "{:.0f}")
    rec("transferShareMax", 100 * share.max(), "{:.0f}")
    # the hospital-wide statement is a ratio of aggregate flows, not the mean of
    # the per-ward ratios: the two differ by two points here
    rec("transferShare", 100 * float((p.nu * p.Nbar).sum()
                                     / ((p.mu + p.nu) * p.Nbar).sum()), "{:.0f}")
    rec("residenceBase", VCinv.sum(axis=0).max(), "{:.1f}")
    q20 = am.scale_transfers(p, 20.0)
    VC20 = np.linalg.inv(np.diag(q20.a() + q20.nu) - q20.G)
    rec("residenceScaled", VC20.sum(axis=0).max(), "{:.1f}")
    rec("dfeShift", float(np.max(np.abs(am.dfe(p, 0.0)[1]
                                        - am.dfe(p, p.umax)[1]))), "{:.1f}")

    # a hospital with uniform transmission intensities but heterogeneous stays,
    # to show that clearance heterogeneity alone moves the threshold
    n = 4
    het = Params(
        Nbar=np.full(n, 25.0), mu=np.array([0.05, 0.15, 0.25, 0.35]),
        theta=np.full(n, 0.20), betaC=np.full(n, 0.07), betaI=np.full(n, 0.105),
        G=np.zeros((n, n)), Phi=np.zeros((n, n)), kind=["medicine"] * n,
        eta=p.eta, sigma=1.0, alphaC=p.alphaC, gamC=p.gamC, gamI=p.gamI,
        delI=p.delI, eps=p.eps, umax=p.umax, vmax=p.vmax, wC=p.wC, wI=p.wI,
        bu=p.bu, bv=p.bv, T=p.T)
    K = np.ones((n, n)) - np.eye(n)
    Phi = am.sinkhorn_balance(K, np.full(n, 1.0))
    het_c = Params(**{**het.__dict__, "Phi": Phi, "G": Phi / het.Nbar[None, :]})
    het_l = Params(**{**het_c.__dict__, "mu": het.mu - het_c.nu})
    rec("hetNoTransfer", am.R0(het), "{:.3f}")
    rec("hetTransfer", am.R0(het_c), "{:.3f}")
    rec("hetTransferLos", am.R0(het_l), "{:.3f}")
    rec("hetDrop", 100 * (1 - am.R0(het_c) / am.R0(het)), "{:.0f}")
    rec("hetRiseLos", 100 * (am.R0(het_l) / am.R0(het) - 1), "{:.1f}")
    rec("hetLosRatio", float(het.mu.max() / het.mu.min()), "{:.0f}")

    rows = ext["sigma"]["rows"]
    # The next-generation *matrix* is affine in sigma; its spectral radius is not,
    # unless A0_i / Nbar_i is ward-uniform.  On this network the departure from
    # linearity is tiny (a numerical observation, not a consequence).  What is
    # exact is the intercept: at sigma = 1 the exposed class carries no extra
    # risk, Theta = Nbar, and R0 equals the stewardship floor.
    rec("RzeroSigmaOne", rows[0, 1], "{:.3f}")
    lo = rows[np.argmin(np.abs(rows[:, 0] - 1.5))]
    rec("RzeroSigmaLow", lo[1], "{:.3f}")
    rec("sigmaLow", lo[0], "{:.1f}")
    hi = rows[np.argmin(np.abs(rows[:, 0] - 4.0))]
    rec("RzeroSigmaHigh", hi[1], "{:.3f}")
    rec("sigmaHigh", hi[0], "{:.1f}")
    rec("floorSpread", sci(float(rows[:, 4].max() - rows[:, 4].min())))
    over = rows[rows[:, 3] > 1.0]          # infection control alone insufficient
    rec("sigmaHygieneCrit", float(over[0, 0]) if len(over) else float("nan"),
        "{:.1f}")

    g = ext["robust"]["gaps"]
    rec("robustDraws", str(ext["robust"]["n"]))
    rec("robustStalled", str(ext["robust"].get("stalled", 0)))
    rec("robustWins", str(ext["robust"]["wins"]))
    rec("robustMedian", float(np.median(g)), "{:.1f}")
    rec("robustQlow", float(np.percentile(g, 25)), "{:.1f}")
    rec("robustQhigh", float(np.percentile(g, 75)), "{:.1f}")
    rec("robustMin", float(np.min(g)), "{:.1f}")

    tops = [r["top"] for r in ext["seed"]["rows"]]
    rec("seedTopWard", str(tops[0] + 1))
    rec("seedSameTop", str(sum(1 for t in tops if t == tops[0])))
    rec("seedRuns", str(len(tops)))
    rec("seedIcuShareLow", min(r["icu"] for r in ext["seed"]["rows"]), "{:.0f}")
    rec("seedIcuShareHigh", max(r["icu"] for r in ext["seed"]["rows"]), "{:.0f}")

    if "endemic" in ext:
        e = ext["endemic"]
        base = e["det"]["none"]
        for name, key in (("none", "None"), ("uniform", "Unif"),
                          ("throughput", "Thr"), ("risk", "Risk"),
                          ("optimal", "Opt")):
            rec(f"endInf{key}", per_1000_pd(e["det"][name], p), "{:.2f}")
            rec(f"endRed{key}", 100 * (1 - e["det"][name] / base), "{:.1f}")
        rec("endPrev", float(pct_beds((e["x0"][2] + e["x0"][3]).sum(), p)),
            "{:.2f}")
        rec("endPatients", float((e["x0"][2] + e["x0"][3]).sum()), "{:.0f}")
        # the endemic head-count is quoted as a count of patients only where the
        # point of the sentence is that the count is small; everywhere else it
        # is the prevalence above that carries the comparison
        rec("stoReps", str(e["nrep"]))
        for name, key in (("uniform", "Unif"), ("throughput", "Thr"),
                          ("risk", "Risk")):
            rec(f"stoBeats{key}", 100 * e["beats"][name], "{:.0f}")
        med = {k: float(np.median(v)) for k, v in e["sto"].items()}
        for k, key in (("none", "None"), ("uniform", "Unif"),
                       ("throughput", "Thr"), ("risk", "Risk"),
                       ("optimal", "Opt")):
            rec(f"stoMed{key}", per_1000_pd(med[k], p), "{:.2f}")
        rec("stoBias", 100 * (1 - med["none"] / e["det"]["none"]), "{:.0f}")
        for k, key in (("none", "None"), ("uniform", "Unif"),
                       ("throughput", "Thr"), ("risk", "Risk")):
            d = e["sto"][k] - e["sto"]["optimal"]
            rec(f"stoBeats{key}", 100 * e["beats"][k], "{:.0f}")
            rec(f"stoPair{key}", per_1000_pd(float(np.median(d)), p), "{:.2f}")
            rec(f"stoPairLo{key}", per_1000_pd(float(np.percentile(d, 25)), p),
                "{:.2f}")
            rec(f"stoPairHi{key}", per_1000_pd(float(np.percentile(d, 75)), p),
                "{:.2f}")
            rec(f"stoCorr{key}", e["corr"][k], "{:.2f}")
            rec(f"stoP{key}", sci(e["pval"][k]))
        rec("stoCorrMin", min(e["corr"].values()), "{:.2f}")
        rec("stoCorrMax", max(e["corr"].values()), "{:.2f}")
        rec("stoCycles", str(e["ncycles"]))
        # the paired advantage as an interval and as a power statement, not
        # only as a win rate and a p-value: a comparison that fails to resolve
        # an effect is not a comparison that excludes it
        for k, key in (("none", "None"), ("uniform", "Unif"),
                       ("throughput", "Thr"), ("risk", "Risk")):
            lo, hi, mean, se = e["ci"][k]
            rec(f"stoCiLo{key}", per_1000_pd(lo, p), "{:.2f}")
            rec(f"stoCiHi{key}", per_1000_pd(hi, p), "{:.2f}")
            rec(f"stoMean{key}", per_1000_pd(mean, p), "{:.2f}")
            rec(f"stoSe{key}", per_1000_pd(se, p), "{:.2f}")
            rec(f"stoSd{key}", per_1000_pd(e["sdpair"][k], p), "{:.2f}")
        det_gap = e["det"]["risk"] - e["det"]["optimal"]
        rec("stoDetGapRisk", per_1000_pd(det_gap, p), "{:.2f}")
        rec("stoCiPctLoRisk", 100 * e["ci"]["risk"][0] / e["sto"]["optimal"].mean(),
            "{:.1f}")
        rec("stoCiPctHiRisk", 100 * e["ci"]["risk"][1] / e["sto"]["optimal"].mean(),
            "{:.1f}")
        if "consistency" in ext:
            r = ext["consistency"]["rows"]
            rec("stoBiasSmall", abs(r[0][4]), "{:.0f}")
            rec("stoBiasSmallSe", r[0][5], "{:.0f}")
            rec("stoBiasLarge", abs(r[-1][4]), "{:.0f}")
            rec("stoBiasLargeSe", r[-1][5], "{:.0f}")
            rec("stoBedsSmall", r[0][1], "{:.0f}")
            rec("stoBedsLarge", r[-1][1], "{:.0f}")
            rec("stoSizes", str(len(r)))
        if "leap" in ext:
            r = ext["leap"]["rows"]
            rec("leapDtHigh", r[0][0], "{:g}")
            rec("leapDtLow", r[-1][0], "{:g}")
            rec("leapBiasHigh", abs(r[0][3]), "{:.1f}")
            rec("leapBiasLow", abs(r[-1][3]), "{:.1f}")
            # the quantity that carries the conclusion is the change across the
            # sweep and the error *on that difference*, not the largest of the
            # individual standard errors
            drift = abs(r[-1][3]) - abs(r[0][3])
            sed = float(np.hypot(r[-1][4], r[0][4]))
            rec("leapDrift", drift, "{:.1f}")
            rec("leapDriftSe", sed, "{:.1f}")
            rec("leapDriftSigma", abs(drift) / sed, "{:.1f}")
            rec("leapReps", str(ext["leap"]["nrep"]))
        rec("stoFlux", e["flux"], "{:.1f}")

    # A burden in patient-days is a prevalence integral, not the incidence
    # density that surveillance publishes.  Both are per 1000 patient-days and
    # they differ by a factor of five here, so the paper reports both rather
    # than inviting a comparison between quantities that only look alike.
    sn = scen["none"]
    inc = _trapz((p.alphaC * sn["X"][:, 2, :]).sum(axis=1), sn["t"])
    acq = _trapz((((p.betaC * sn["X"][:, 2, :] + p.betaI * sn["X"][:, 3, :])
                   / p.Nbar) * (sn["X"][:, 0, :]
                                + p.sigma * sn["X"][:, 1, :])).sum(axis=1),
                 sn["t"])
    rec("incInfNone", per_1000_pd(inc, p), "{:.2f}")
    rec("incAcqNone", per_1000_pd(acq, p), "{:.2f}")
    so = scen["optimal"]
    inco = _trapz((p.alphaC * so["X"][:, 2, :]).sum(axis=1), so["t"])
    rec("incInfOpt", per_1000_pd(inco, p), "{:.2f}")
    rec("incRedOpt", 100 * (1 - inco / inc), "{:.1f}")

    rec("sweepResidual", sci(scen["optimal"]["sweep"]["residual"]))
    rec("costateOrder", float(np.mean(ext["order"]["orders"])), "{:.2f}")
    scale = float(np.max(np.abs(scen["optimal"]["sweep"]["L"][0])))
    rec("costateErr", sci(ext["order"]["errs"][-1] / scale))


CACHE = os.path.join(RESDIR, "state")
OLD_CACHE = os.path.join(RESDIR, "state.pkl")
VERSION = "1.0.0"
ARTIFACTS = [
    "figures/fig_network.pdf",
    "figures/fig_scenarios.pdf",
    "figures/fig_controls.pdf",
    "figures/fig_threshold.pdf",
    "figures/fig_validation.pdf",
    "figures/fig_robust.pdf",
    "figures/fig_endemic.pdf",
    "figures/fig_model.pdf",
    "results/auto_values.tex",
    "results/summary.json",
    "results/table_parameters.tex",
    "results/table_results.tex",
    "results/manifest.json",
    "results/state/metadata.json",
    "results/state/arrays.npz",
]


def write_manifest() -> None:
    """Record reproducibility metadata for the current run."""
    manifest = {
        "version": VERSION,
        "seed": am.SEED,
        "source_date_epoch": os.environ.get("SOURCE_DATE_EPOCH"),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": sys.version,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "artifacts": sorted(ARTIFACTS),
    }
    with open(os.path.join(RESDIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)


def main() -> None:
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(RESDIR, exist_ok=True)

    # `--figs` redraws the figures and re-exports the numbers from the cached
    # state of the previous full run, without recomputing anything.
    if "--figs" in sys.argv and (os.path.isdir(CACHE) or os.path.exists(OLD_CACHE)):
        loaded_from_pickle = False
        if os.path.isdir(CACHE):
            state = am.load_state(CACHE)
        else:
            warnings.warn(
                f"{OLD_CACHE} is deprecated; loading from legacy pickle "
                "and migrating to the open cache.",
                DeprecationWarning, stacklevel=2)
            with open(OLD_CACHE, "rb") as fh:
                p, diag, scen, val, ext, values = pickle.load(fh)
            state = dict(p=p, diag=diag, scen=scen, val=val, ext=ext, values=values)
            loaded_from_pickle = True
        p, diag, scen, val, ext, values = (
            state["p"], state["diag"], state["scen"],
            state["val"], state["ext"], state["values"])
        # the cached macro set is inherited wholesale, so a macro that has been
        # renamed since the last full run would survive here under its old name
        # with its old value; the orphan check at the end of export() is what
        # catches that
        # The cached dictionary is a snapshot of what the code emitted at the
        # last full run.  Macros that live code re-emits below are overwritten;
        # what is dangerous is the rest -- a macro since renamed or retired
        # survives under its old name with its old value, which is how a
        # 32-replicate number once shipped beside the 128-replicate numbers that
        # replaced it.  So we record which names live code can still produce and
        # report the remainder instead of letting it pass silently.
        keys = set(ext)
        VALUES.update(values)
        live_before = set(VALUES)
        record_diag(p, diag)
        record_scen(p, scen)
        record_ext(p, ext, scen)
        FULL_RUN_ONLY.update(k for k in values if k not in set(VALUES) - live_before)
        unemitted = sorted(set(values) - RE_EMITTED)
        if unemitted:
            print(f"      note: {len(unemitted)} cached macros were not "
                  f"re-emitted by live code; check they are still computed by a "
                  f"full run ({', '.join(unemitted[:6])}"
                  f"{', ...' if len(unemitted) > 6 else ''})")
        if loaded_from_pickle or set(ext) != keys:
            am.save_state(CACHE, dict(p=p, diag=diag, scen=scen, val=val,
                                      ext=ext, values=values))
        print("[cached] redrawing figures from results/state")
        fig_network(p, diag)
        fig_scenarios(p, scen)
        fig_controls(p, scen)
        fig_threshold(p, diag, val)
        fig_validation(p, val)
        fig_robust(p, ext)
        fig_endemic(p, ext)
        fig_model(p)
        export(p)
        parameter_table(p)
        results_table(scen)
        write_manifest()
        print(f"      {len(VALUES)} macros written to results/auto_values.tex")
        return

    print("[1/5] building network and threshold diagnostics")
    p = am.build_network()
    diag = network_diagnostics(p)
    record_diag(p, diag)
    print(f"      R0 = {diag['R0']:.4f}   R0^sharp = {diag['R0_sharp']:.4f}")

    seed_ward = int(np.argmax([diag["iso"][i] if p.kind[i] == SEED_WARD_TYPE else -1
                               for i in range(p.n)]))
    rec("seedWard", str(seed_ward + 1))
    x0 = am.initial_state(p, seed_ward, 2.0)

    print("[2/5] solving the optimal control problem and the comparison scenarios")
    scen = run_scenarios(p, x0, diag)
    for name in ["none", "uniform", "throughput", "risk", "optimal"]:
        s = scen[name]
        print(f"      {s['label']:22s} inf-days={s['infdays']:8.1f} "
              f"J={s['J']:10.1f} Reff={s['Reff']:.3f}")

    print("[3/5] validating the theoretical results")
    val = validate(p, x0, scen)
    print(f"      occupancy defect {val['mass']:.1e}, RK4 order {val['order'][-1]:.2f}, "
          f"Jacobian vs F-V {val['jac_dev']:.1e}")
    print(f"      endemic equilibrium: formula {val['ee_formula']:.6f} vs "
          f"simulation {val['ee_sim']:.6f}")
    print(f"      endemic stability: {val['ee_stable'][0]}/{val['ee_stable'][1]} "
          f"(worst eigenvalue {val['ee_stable'][2]:.2e})")
    print(f"      directed variations dJ: {[round(x, 3) for x in val['directed'][1]]}")
    print(f"      endemic attractor on 20 wards: spread {val['net_unique'][1]:.1e}")
    print(f"      homogeneous R0 spread {max(val['homo']) - min(val['homo']):.1e}")

    print("[3b/5] robustness, sensitivity and structure")
    ext = {}
    ext["sigma"] = sigma_sensitivity(p, np.linspace(1.0, 5.0, 21))
    ext["robust"] = policy_robustness(p, diag["iso"])
    ext["seed"] = seed_displacement(p, diag)
    ext["order"] = optimality_order(p, scen["optimal"]["sweep"], x0)
    ext["endemic"] = endemic_and_stochastic(p, diag)
    ext["consistency"] = stochastic_consistency(p)
    print("      leap-step refinement at fixed population", flush=True)
    ext["leap"] = leap_refinement(p)
    record_ext(p, ext, scen)
    print(f"      R0 at sigma=1 is {VALUES['RzeroSigmaOne']}, "
          f"robustness median gap {VALUES['robustMedian']}%, "
          f"costate order {VALUES['costateOrder']}")

    # cache before drawing: a plotting bug must not cost the computation
    am.save_state(CACHE, dict(p=p, diag=diag, scen=scen, val=val,
                              ext=ext, values=dict(VALUES)))

    print("[4/5] drawing figures")
    fig_network(p, diag)
    fig_scenarios(p, scen)
    fig_controls(p, scen)
    fig_threshold(p, diag, val)
    fig_validation(p, val)
    fig_robust(p, ext)
    fig_endemic(p, ext)
    fig_model(p)

    print("[5/5] exporting numbers and tables")
    export(p)
    parameter_table(p)
    results_table(scen)
    am.save_state(CACHE, dict(p=p, diag=diag, scen=scen, val=val,
                              ext=ext, values=dict(VALUES)))
    write_manifest()
    print(f"      {len(VALUES)} macros written to results/auto_values.tex")


if __name__ == "__main__":
    main()
