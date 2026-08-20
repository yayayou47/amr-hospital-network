"""
Antimicrobial resistance spread in a heterogeneous hospital network.

Core numerical library: ward network, model right-hand side, disease-free
equilibrium, next-generation reproduction number, forward-backward sweep for
the optimal control problem, and graph diagnostics.

Model (ward i, i = 1..n), state (S_i, A_i, C_i, I_i):

  S_i' = mu_i(A_i + C_i) + (mu_i + delI) I_i - theta_i S_i + (eta + u_i) A_i
         + gamC C_i + gamI I_i - lam_i S_i + (G S)_i - nu_i S_i
  A_i' = theta_i S_i - k_i A_i - sigma lam_i A_i + (G A)_i - nu_i A_i
  C_i' = lam_i (S_i + sigma A_i) - a_i C_i + (G C)_i - nu_i C_i
  I_i' = alphaC C_i - b_i I_i + (G I)_i - nu_i I_i

  lam_i = (1 - eps v_i) (betaC_i C_i + betaI_i I_i) / Nbar_i
  k_i = eta + u_i + mu_i,  a_i = alphaC + gamC + mu_i,  b_i = gamI + delI + mu_i

S: susceptible, not exposed to antibiotics;   A: susceptible, antibiotic-exposed
(acquisition amplified by sigma > 1);  C: colonized;  I: infected.

Every discharge is replaced by a susceptible admission and the transfer matrix
is flow-balanced, so ward occupancy N_i = Nbar_i is exactly conserved.
G = (g_ij) is the per-capita transfer rate matrix (g_ii = 0) and
nu_i = sum_j g_ji is the per-capita outflow rate of ward i.

Controls: u_i antibiotic stewardship (accelerated return A -> S),
          v_i infection-control effort (transmission reduced by 1 - eps v_i).

Units: rates per day, populations in patients.
Every routine is a pure function of its arguments; no hidden state.

Authors: Y. Youssouf Yaya, M. Sy
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np

# np.trapz was removed in NumPy 2; np.trapezoid is the replacement
_trapz = getattr(np, "trapezoid", None) or np.trapz

SEED = 20260813


# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
@dataclass
class Params:
    """Epidemiological, network and control parameters."""

    # --- ward structure (filled by build_network) ----------------------
    Nbar: np.ndarray  # ward capacities (patients)
    mu: np.ndarray  # discharge rate = 1 / length of stay (1/day)
    theta: np.ndarray  # antibiotic prescription rate (1/day)
    betaC: np.ndarray  # transmission rate from colonized (1/day)
    betaI: np.ndarray  # transmission rate from infected (1/day)
    G: np.ndarray  # G[i, j] = per-capita transfer rate j -> i (1/day)
    Phi: np.ndarray  # Phi[i, j] = patient flow j -> i (patients/day)
    kind: list[str] = field(default_factory=list)  # ward category labels

    # --- pathogen / host parameters (ward-independent) -----------------
    eta: float = 0.14  # end of an antibiotic course (1/day) ~ 7-day course
    sigma: float = 3.0  # acquisition amplification under antibiotics (-)
    alphaC: float = 0.030  # progression colonization -> infection (1/day)
    gamC: float = 0.020  # spontaneous decolonization (1/day)
    gamI: float = 0.100  # clearance of infection under treatment (1/day)
    delI: float = 0.008  # infection-induced mortality (1/day)

    # --- control parameters --------------------------------------------
    eps: float = 0.60  # maximal efficacy of infection-control effort (-)
    umax: float = 0.50  # maximal stewardship rate (1/day)
    vmax: float = 1.00  # maximal infection-control effort (-)
    wC: float = 1.0  # cost weight per colonized patient-day
    wI: float = 10.0  # cost weight per infected patient-day
    bu: float = 40.0  # quadratic penalty on stewardship u
    bv: float = 120.0  # quadratic penalty on infection control v
    T: float = 180.0  # planning horizon (days)

    @property
    def n(self) -> int:
        return len(self.Nbar)

    @property
    def nu(self) -> np.ndarray:
        """Per-capita outflow rate of each ward."""
        return self.G.sum(axis=0)

    def a(self) -> np.ndarray:
        return self.alphaC + self.gamC + self.mu

    def b(self) -> np.ndarray:
        return self.gamI + self.delI + self.mu

    def k(self, u: np.ndarray | float = 0.0) -> np.ndarray:
        return self.eta + u + self.mu


# ----------------------------------------------------------------------
# Ward network
# ----------------------------------------------------------------------
WARD_TYPES = {
    #  label            count  capacity  LOS(d)  theta   betaC   transfer share
    "icu": dict(count=4, cap=12, los=10.0, theta=0.35, betaC=0.100, tshare=0.60),
    "surgery": dict(count=6, cap=25, los=5.0, theta=0.20, betaC=0.060, tshare=0.35),
    "medicine": dict(count=8, cap=30, los=7.0, theta=0.12, betaC=0.050, tshare=0.25),
    "longterm": dict(count=2, cap=40, los=30.0, theta=0.06, betaC=0.040, tshare=0.10),
}

# clinical proximity between ward categories (1 = closely related)
CLINICAL_DISTANCE = {
    ("icu", "icu"): 1,
    ("icu", "surgery"): 1,
    ("icu", "medicine"): 2,
    ("icu", "longterm"): 4,
    ("surgery", "surgery"): 1,
    ("surgery", "medicine"): 2,
    ("surgery", "longterm"): 3,
    ("medicine", "medicine"): 1,
    ("medicine", "longterm"): 2,
    ("longterm", "longterm"): 1,
}

# typical downstream care pathway
PATHWAY_RANK = {"icu": 0, "surgery": 1, "medicine": 2, "longterm": 3}


def clinical_distance(t1: str, t2: str) -> int:
    if (t1, t2) in CLINICAL_DISTANCE:
        return CLINICAL_DISTANCE[(t1, t2)]
    return CLINICAL_DISTANCE[(t2, t1)]


def sinkhorn_balance(K: np.ndarray, target: np.ndarray, tol: float = 1e-12,
                     itmax: int = 10_000) -> np.ndarray:
    """Scale kernel K into a flow matrix with prescribed row and column sums.

    Returns Phi = diag(r) K diag(c) such that Phi.sum(axis=1) = Phi.sum(axis=0)
    = target. Existence requires sum(target) to be the same for rows and
    columns, which holds here by construction.
    """
    n = K.shape[0]
    r = np.ones(n)
    c = np.ones(n)
    for _ in range(itmax):
        r_new = target / (K @ c)
        c_new = target / (K.T @ r_new)
        if max(np.max(np.abs(r_new - r)), np.max(np.abs(c_new - c))) < tol:
            r, c = r_new, c_new
            break
        r, c = r_new, c_new
    return r[:, None] * K * c[None, :]


def build_network(scale: float = 2.0, pathway_bias: float = 0.5,
                  betaI_ratio: float = 1.5, beta_jitter: float = 0.15,
                  seed: int = SEED) -> Params:
    """Build the synthetic 20-ward hospital network.

    The transfer kernel decays exponentially with clinical distance and is
    biased towards the downstream care pathway ICU -> surgery -> medicine ->
    long-term care. It is then Sinkhorn-balanced so that each ward's inflow
    equals its outflow, which keeps occupancy exactly constant. The outflow of
    ward j is a category-specific share `tshare` of its total discharge rate.
    """
    rng = np.random.default_rng(seed)

    kind: list[str] = []
    cap, los, theta, betaC, tshare = [], [], [], [], []
    for label, spec in WARD_TYPES.items():
        for _ in range(spec["count"]):
            kind.append(label)
            cap.append(spec["cap"])
            los.append(spec["los"])
            theta.append(spec["theta"])
            betaC.append(spec["betaC"])
            tshare.append(spec["tshare"])

    n = len(kind)
    Nbar = np.array(cap, dtype=float)
    tshare_a = np.array(tshare, dtype=float)
    exit_rate = 1.0 / np.array(los, dtype=float)   # total rate of leaving the ward
    # a share `tshare` of the exits is an internal transfer and the rest a
    # discharge, so the realised ward residence is exactly the tabulated LOS
    mu = (1.0 - tshare_a) * exit_rate
    theta = np.array(theta, dtype=float)
    betaC = np.array(betaC, dtype=float) * np.exp(beta_jitter * rng.standard_normal(n))
    betaI = betaI_ratio * np.array(
        [WARD_TYPES[k]["betaC"] for k in kind]
    ) * np.exp(beta_jitter * rng.standard_normal(n))
    # transfer kernel
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = clinical_distance(kind[i], kind[j])
            step = np.sign(PATHWAY_RANK[kind[i]] - PATHWAY_RANK[kind[j]])
            K[i, j] = np.exp(-d / scale) * np.exp(pathway_bias * step)

    # target throughput: the transferred share of each ward's total exit flow
    target = tshare_a * exit_rate * Nbar  # patients/day
    Phi = sinkhorn_balance(K, target)
    G = Phi / Nbar[None, :]  # per-capita rate of leaving j towards i
    np.fill_diagonal(G, 0.0)

    return Params(Nbar=Nbar, mu=mu, theta=theta, betaC=betaC, betaI=betaI,
                  G=G, Phi=Phi, kind=kind)


# ----------------------------------------------------------------------
# Graph diagnostics
# ----------------------------------------------------------------------
def shortest_path_lengths(length: np.ndarray) -> np.ndarray:
    """All-pairs shortest path lengths (Floyd-Warshall); length[v, w] = len(v->w)."""
    d = length.copy()
    np.fill_diagonal(d, 0.0)
    for k in range(d.shape[0]):
        d = np.minimum(d, d[:, [k]] + d[[k], :])
    return d


def betweenness(G: np.ndarray, rtol: float = 1e-9) -> np.ndarray:
    """Betweenness centrality of the weighted digraph with edge j -> i of rate G[i, j].

    The length of edge j -> i is 1 / G[i, j], so heavy transfer links are short.
    Shortest-path counts are obtained by dynamic programming over nodes sorted
    by distance, followed by Brandes' dependency accumulation. Normalised by
    (n-1)(n-2). Verified against hand-computed path and star graphs.
    """
    n = G.shape[0]
    length = np.full((n, n), np.inf)
    for v in range(n):
        for w in range(n):
            if v != w and G[w, v] > 0:
                length[v, w] = 1.0 / G[w, v]
    d = shortest_path_lengths(length)

    CB = np.zeros(n)
    for s in range(n):
        order = [w for w in np.argsort(d[s]) if np.isfinite(d[s][w])]
        sigma = np.zeros(n)
        sigma[s] = 1.0
        P: list[list[int]] = [[] for _ in range(n)]
        for w in order:
            if w == s:
                continue
            for v in order:
                if v == w or not np.isfinite(length[v, w]):
                    continue
                tot = d[s][v] + length[v, w]
                if abs(tot - d[s][w]) <= rtol * max(1.0, abs(d[s][w])):
                    P[w].append(v)
                    sigma[w] += sigma[v]
        delta = np.zeros(n)
        for w in reversed(order):
            for v in P[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != s:
                CB[w] += delta[w]
    return CB / ((n - 1) * (n - 2))


# ----------------------------------------------------------------------
# Disease-free equilibrium and reproduction number
# ----------------------------------------------------------------------
def dfe(p: Params, u0: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Disease-free equilibrium (S0, A0) at constant stewardship level u0.

A0 solves the M-matrix system (diag(theta + k + nu) - G) A = theta * Nbar,
    which has a unique positive solution; S0 = Nbar - A0.
    """
    Mmat = np.diag(p.theta + p.k(u0) + p.nu) - p.G
    A0 = np.linalg.solve(Mmat, p.theta * p.Nbar)
    return p.Nbar - A0, A0


def theta_eff(p: Params, u0: np.ndarray | float = 0.0) -> np.ndarray:
    """Effective susceptible pool Theta_i = S_i^0 + sigma A_i^0 at the DFE."""
    S0, A0 = dfe(p, u0)
    return S0 + p.sigma * A0


def next_generation(p: Params, u0: np.ndarray | float = 0.0,
                    v0: np.ndarray | float = 0.0,
                    Theta: np.ndarray | None = None) -> np.ndarray:
    """Nonzero block of the next-generation matrix K = F V^{-1}.

    K = Theta_beta^C VC^{-1} + alphaC Theta_beta^I VI^{-1} VC^{-1}, with
    VC = A + diag(nu) - G and VI = B + diag(nu) - G.
    """
    if Theta is None:
        Theta = theta_eff(p, u0)
    w = (1.0 - p.eps * np.asarray(v0, dtype=float)) * Theta / p.Nbar
    VC = np.diag(p.a() + p.nu) - p.G
    VI = np.diag(p.b() + p.nu) - p.G
    VCinv = np.linalg.inv(VC)
    VIinv = np.linalg.inv(VI)
    return np.diag(w * p.betaC) @ VCinv + p.alphaC * np.diag(w * p.betaI) @ VIinv @ VCinv


def R0(p: Params, u0: np.ndarray | float = 0.0, v0: np.ndarray | float = 0.0) -> float:
    """Basic reproduction number: spectral radius of the next-generation matrix."""
    return float(np.max(np.abs(np.linalg.eigvals(next_generation(p, u0, v0)))))


def R0_sharp(p: Params, u0: np.ndarray | float = 0.0,
             v0: np.ndarray | float = 0.0) -> float:
    """Conservative threshold obtained with Theta_i replaced by sigma * Nbar_i."""
    K = next_generation(p, u0, v0, Theta=p.sigma * p.Nbar)
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def R0_asymptote(p: Params, v0: np.ndarray | float = 0.0) -> float:
    """R0 in the limit of unbounded stewardship, where Theta_i -> Nbar_i.

    This is the floor that antibiotic stewardship alone can reach: it removes
    the whole amplification of susceptibility, and nothing else.
    """
    K = next_generation(p, 0.0, v0, Theta=p.Nbar)
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def stewardship_threshold(p: Params, v0: float = 0.0,
                          umax: float = 50.0):
    """Stewardship level u* at which R0 = 1, or None if the floor stays above 1."""
    from scipy.optimize import brentq
    if R0(p, 0.0, v0) < 1.0:
        return 0.0
    if R0_asymptote(p, v0) >= 1.0:
        return None
    return float(brentq(lambda u: R0(p, u, v0) - 1.0, 0.0, umax))


def homogeneous_network(n: int = 5, coupling: float = 1.0,
                        base: Params | None = None) -> Params:
    """A hospital of n identical wards with uniform all-to-all transfers.

    Used to exhibit the invariance of R0 under transfer intensity when the
    wards are identical, which isolates heterogeneity as the only channel
    through which transfers can move the threshold.
    """
    b = base if base is not None else build_network()
    Nbar = np.full(n, 25.0)
    Phi = coupling * (np.ones((n, n)) - np.eye(n))
    G = Phi / Nbar[None, :]
    return Params(
        Nbar=Nbar, mu=np.full(n, 0.15), theta=np.full(n, 0.20),
        betaC=np.full(n, 0.07), betaI=np.full(n, 0.105), G=G, Phi=Phi,
        kind=["medicine"] * n, eta=b.eta, sigma=b.sigma, alphaC=b.alphaC,
        gamC=b.gamC, gamI=b.gamI, delI=b.delI, eps=b.eps, umax=b.umax,
        vmax=b.vmax, wC=b.wC, wI=b.wI, bu=b.bu, bv=b.bv, T=b.T)


def scale_transfers(p: Params, c: float) -> Params:
    """Same transfer graph, intensity scaled by c (nu scales with it)."""
    d = dict(p.__dict__)
    d["Phi"] = p.Phi * c
    d["G"] = p.G * c
    return Params(**d)


def resolvent_identity(p: Params) -> float:
    """Max deviation from a^T V_C^{-1} = 1^T, which holds for every G.

    The a-weighted column sums of the colonized resolvent are invariant under
    the transfer matrix; that is the statement that the patient leaves the
    colonized state with probability one.  The *unweighted* total is not
    invariant, since a_i contains the discharge rate: moving a patient towards a
    fast-turnover ward does shorten the time the hospital carries the organism.
    """
    VC = np.diag(p.a() + p.nu) - p.G
    return float(np.max(np.abs(p.a() @ np.linalg.inv(VC) - 1.0)))


def R0_isolated(p: Params, i: int, u0: float = 0.0, v0: float = 0.0) -> float:
    """Reproduction number of ward i in isolation (transfers switched off)."""
    k = p.eta + u0 + p.mu[i]
    A0i = p.Nbar[i] * p.theta[i] / (p.theta[i] + k)
    Th = (p.Nbar[i] - A0i) + p.sigma * A0i
    a, b = p.a()[i], p.b()[i]
    return float((1.0 - p.eps * v0) * Th
                 * (p.betaC[i] / a + p.alphaC * p.betaI[i] / (a * b)) / p.Nbar[i])


def perron_vectors(K: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Right and left Perron vectors of K, normalised, with the spectral radius."""
    vals, vecs = np.linalg.eig(K)
    idx = int(np.argmax(np.abs(vals)))
    rho = float(np.abs(vals[idx]))
    z = np.real(vecs[:, idx])
    z = np.abs(z) / np.sum(np.abs(z))
    vals_l, vecs_l = np.linalg.eig(K.T)
    idx_l = int(np.argmax(np.abs(vals_l)))
    w = np.real(vecs_l[:, idx_l])
    w = np.abs(w) / np.sum(np.abs(w))
    return w, z, rho


def r0_elasticity(p: Params, u0: np.ndarray | float = 0.0,
                  v0: np.ndarray | float = 0.0) -> np.ndarray:
    """Normalised sensitivity of R0 to infection control in each ward.

    E_i = -(d rho / d v_i) / rho evaluated at v = v0, obtained from the Perron
    vectors: d rho = w^T (dK) z / (w^T z). Since row i of K is proportional to
    (1 - eps v_i), dK/dv_i = -eps/(1 - eps v_i) * (row i of K).
    """
    K = next_generation(p, u0, v0)
    w, z, rho = perron_vectors(K)
    v0a = np.asarray(v0, dtype=float) * np.ones(p.n)
    contrib = w * (K @ z) / (w @ z)  # per-row contribution to rho
    return p.eps / (1.0 - p.eps * v0a) * contrib / rho


# ----------------------------------------------------------------------
# State dynamics
# ----------------------------------------------------------------------
def rhs(x: np.ndarray, u: np.ndarray, v: np.ndarray, p: Params) -> np.ndarray:
    """Right-hand side; x has shape (4, n) holding (S, A, C, I)."""
    S, A, C, I = x
    lam = (1.0 - p.eps * v) * (p.betaC * C + p.betaI * I) / p.Nbar
    k = p.eta + u + p.mu
    mig = p.G @ x.T  # shape (n, 4) -> incoming transfers per compartment
    dS = (p.mu * (A + C) + (p.mu + p.delI) * I - p.theta * S + (p.eta + u) * A
          + p.gamC * C + p.gamI * I - lam * S + mig[:, 0] - p.nu * S)
    dA = p.theta * S - k * A - p.sigma * lam * A + mig[:, 1] - p.nu * A
    dC = lam * (S + p.sigma * A) - p.a() * C + mig[:, 2] - p.nu * C
    dI = p.alphaC * C - p.b() * I + mig[:, 3] - p.nu * I
    return np.stack([dS, dA, dC, dI])


def simulate(p: Params, x0: np.ndarray, u: np.ndarray, v: np.ndarray,
             dt: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """RK4 forward integration; u, v have shape (Nt+1, n). Returns (t, X)."""
    Nt = u.shape[0] - 1
    t = np.linspace(0.0, dt * Nt, Nt + 1)
    X = np.zeros((Nt + 1, 4, p.n))
    X[0] = x0
    for m in range(Nt):
        uh, vh = 0.5 * (u[m] + u[m + 1]), 0.5 * (v[m] + v[m + 1])
        k1 = rhs(X[m], u[m], v[m], p)
        k2 = rhs(X[m] + 0.5 * dt * k1, uh, vh, p)
        k3 = rhs(X[m] + 0.5 * dt * k2, uh, vh, p)
        k4 = rhs(X[m] + dt * k3, u[m + 1], v[m + 1], p)
        X[m + 1] = X[m] + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, X


def initial_state(p: Params, seeded_ward: int, seed_colonized: float = 2.0) -> np.ndarray:
    """DFE occupancy with `seed_colonized` colonized patients in one ward."""
    S0, A0 = dfe(p, 0.0)
    x = np.stack([S0.copy(), A0.copy(), np.zeros(p.n), np.zeros(p.n)])
    frac = seed_colonized / p.Nbar[seeded_ward]
    x[0, seeded_ward] *= 1.0 - frac
    x[1, seeded_ward] *= 1.0 - frac
    x[2, seeded_ward] = seed_colonized
    return x


# ----------------------------------------------------------------------
# Optimal control: adjoint system and forward-backward sweep
# ----------------------------------------------------------------------
def costate_rhs(l: np.ndarray, x: np.ndarray, u: np.ndarray, v: np.ndarray,
                p: Params) -> np.ndarray:
    """Adjoint right-hand side, integrated backwards from l(T) = 0.

    Costates propagate along the reversed transfer graph, hence the G^T terms.
    """
    S, A, C, I = x
    lS, lA, lC, lI = l
    w = 1.0 - p.eps * v
    lam = w * (p.betaC * C + p.betaI * I) / p.Nbar
    k = p.eta + u + p.mu
    Pi = (lC - lS) * S + p.sigma * (lC - lA) * A  # marginal infection gain
    piC = w * p.betaC / p.Nbar
    piI = w * p.betaI / p.Nbar
    GT = p.G.T

    dlS = p.theta * (lS - lA) + lam * (lS - lC) + p.nu * lS - GT @ lS
    dlA = k * (lA - lS) + p.sigma * lam * (lA - lC) + p.nu * lA - GT @ lA
    dlC = (-p.wC - (p.mu + p.gamC) * lS + (p.a() + p.nu) * lC - p.alphaC * lI
           - GT @ lC - piC * Pi)
    dlI = (-p.wI - (p.mu + p.gamI + p.delI) * lS + (p.b() + p.nu) * lI
           - GT @ lI - piI * Pi)
    return np.stack([dlS, dlA, dlC, dlI])


def optimal_controls(x: np.ndarray, l: np.ndarray, p: Params
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise minimisers of the Hamiltonian, projected on the admissible set."""
    S, A, C, I = x
    lS, lA, lC, lI = l
    Pi = (lC - lS) * S + p.sigma * (lC - lA) * A
    Phi = (p.betaC * C + p.betaI * I) / p.Nbar  # uncontrolled force of infection
    u = np.clip((lA - lS) * A / p.bu, 0.0, p.umax)
    v = np.clip(p.eps * Phi * Pi / p.bv, 0.0, p.vmax)
    return u, v


def running_cost(X: np.ndarray, u: np.ndarray, v: np.ndarray, p: Params) -> np.ndarray:
    C, I = X[:, 2, :], X[:, 3, :]
    return (p.wC * C + p.wI * I + 0.5 * p.bu * u**2 + 0.5 * p.bv * v**2).sum(axis=1)


def objective(t: np.ndarray, X: np.ndarray, u: np.ndarray, v: np.ndarray,
              p: Params) -> float:
    return float(_trapz(running_cost(X, u, v, p), t))


def solve_costates(p: Params, X: np.ndarray, u: np.ndarray, v: np.ndarray,
                   dt: float) -> np.ndarray:
    """Backward RK4 for the adjoint system with terminal condition l(T) = 0."""
    Nt = X.shape[0] - 1
    L = np.zeros((Nt + 1, 4, p.n))
    for m in range(Nt, 0, -1):
        xh = 0.5 * (X[m] + X[m - 1])
        uh, vh = 0.5 * (u[m] + u[m - 1]), 0.5 * (v[m] + v[m - 1])
        k1 = costate_rhs(L[m], X[m], u[m], v[m], p)
        k2 = costate_rhs(L[m] - 0.5 * dt * k1, xh, uh, vh, p)
        k3 = costate_rhs(L[m] - 0.5 * dt * k2, xh, uh, vh, p)
        k4 = costate_rhs(L[m] - dt * k3, X[m - 1], u[m - 1], v[m - 1], p)
        L[m - 1] = L[m] - dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return L


def forward_backward_sweep(p: Params, x0: np.ndarray, dt: float = 0.05,
                           tol: float = 1e-5, omega: float = 0.35,
                           itmax: int = 500, verbose: bool = False) -> dict:
    """Solve the optimal control problem by a relaxed forward-backward sweep."""
    Nt = int(round(p.T / dt))
    u = np.zeros((Nt + 1, p.n))
    v = np.zeros((Nt + 1, p.n))
    history = []
    it = 0
    for it in range(itmax):
        t, X = simulate(p, x0, u, v, dt)
        L = solve_costates(p, X, u, v, dt)
        unew = np.zeros_like(u)
        vnew = np.zeros_like(v)
        for m in range(Nt + 1):
            unew[m], vnew[m] = optimal_controls(X[m], L[m], p)
        du = np.max(np.abs(unew - u)) / max(np.max(np.abs(unew)), 1e-12)
        dv = np.max(np.abs(vnew - v)) / max(np.max(np.abs(vnew)), 1e-12)
        u = omega * unew + (1.0 - omega) * u
        v = omega * vnew + (1.0 - omega) * v
        history.append(max(du, dv))
        if verbose and it % 20 == 0:
            print(f"    sweep {it:3d}   rel. change = {max(du, dv):.3e}")
        if max(du, dv) < tol:
            break
    else:
        # returning silently at the iteration cap would let an unconverged
        # extremal propagate into every number downstream
        warnings.warn(
            f"forward_backward_sweep hit itmax={itmax} with relative change "
            f"{max(du, dv):.3e} > tol={tol:.3e}", RuntimeWarning, stacklevel=2)
    t, X = simulate(p, x0, u, v, dt)
    L = solve_costates(p, X, u, v, dt)
    return dict(t=t, X=X, L=L, u=u, v=v, iterations=it + 1,
                converged=bool(max(du, dv) < tol), residual=float(max(du, dv)),
                history=np.array(history), J=objective(t, X, u, v, p))


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------
def cumulative_infections(t: np.ndarray, X: np.ndarray) -> float:
    """Infected patient-days over the horizon."""
    return float(_trapz(X[:, 3, :].sum(axis=1), t))


def cumulative_colonized(t: np.ndarray, X: np.ndarray) -> float:
    return float(_trapz(X[:, 2, :].sum(axis=1), t))


def antibiotic_exposure(t: np.ndarray, X: np.ndarray) -> float:
    """Antibiotic-exposed patient-days over the horizon."""
    return float(_trapz(X[:, 1, :].sum(axis=1), t))


def control_cost(t: np.ndarray, u: np.ndarray, v: np.ndarray, p: Params) -> float:
    return float(_trapz((0.5 * p.bu * u**2 + 0.5 * p.bv * v**2).sum(axis=1), t))


def mass_defect(X: np.ndarray, p: Params) -> float:
    """Maximal relative violation of the constant-occupancy constraint."""
    N = X.sum(axis=1)
    return float(np.max(np.abs(N - p.Nbar[None, :]) / p.Nbar[None, :]))


# ----------------------------------------------------------------------
# Stochastic counterpart
# ----------------------------------------------------------------------
def cycle_decomposition(Phi: np.ndarray, rtol: float = 1e-12,
                        itmax: int | None = None):
    """Decompose a flow-balanced matrix into circulations.

    Because Phi has equal row and column sums, its support always contains a
    directed cycle, and subtracting the minimum flow along that cycle keeps the
    balance. Iterating gives Phi = sum_c m_c C_c with each C_c a *simple* cycle.
    Moving patients around a whole cycle conserves every ward's census exactly,
    which is what lets the stochastic model reproduce the deterministic closure
    without a second, unmodelled patient-movement channel.

    Two details matter for termination, and both were got wrong at first.  The
    tolerance is *relative* to the largest flow: an absolute one leaves the
    peeling residue -- floating-point dust of relative size ~1e-12 -- above the
    threshold as soon as Phi is scaled up, and the outer loop then refuses to
    stop.  And a walk that dies at an exhausted column must also drop the edge
    that led into it; zeroing the already-zero column alone makes no progress,
    so the next iteration picks the same start, walks the same path and dies in
    the same place, forever.  `itmax` is a backstop that raises rather than
    spins.
    """
    P = Phi.copy()
    n = P.shape[0]
    tol = rtol * max(float(np.abs(Phi).max()), 1.0)
    cycles, rates = [], []
    it, itmax = 0, (itmax if itmax is not None else 1000 * n * n)
    while P.sum() > tol:
        it += 1
        if it > itmax:
            raise RuntimeError(
                f"cycle_decomposition did not converge in {itmax} iterations "
                f"(residual {P.sum():.3e}, tolerance {tol:.3e})")
        j0 = int(np.argmax(P.sum(axis=0)))
        path, pos = [j0], {j0: 0}
        while True:
            j = path[-1]
            i = int(np.argmax(P[:, j]))
            if P[i, j] <= tol:
                P[:, j] = 0.0                     # dead end, drop the column
                if len(path) > 1:
                    P[j, path[-2]] = 0.0          # and the edge that led in
                else:
                    P[:, j0] = 0.0
                cyc = None
                break
            if i in pos:
                cyc = path[pos[i]:]
                break
            pos[i] = len(path)
            path.append(i)
        if cyc is None or len(cyc) < 2:
            continue
        edges = [(cyc[(t + 1) % len(cyc)], cyc[t]) for t in range(len(cyc))]
        m = min(P[a, b] for a, b in edges)
        for a, b in edges:
            P[a, b] -= m
        cycles.append(cyc)
        rates.append(m)
    return cycles, np.array(rates)


def stochastic_channels(p: Params, cycles) -> tuple[int, np.ndarray]:
    """Width of the uniform array `stochastic_run` consumes, and the offsets.

    The layout is fixed in advance and does not depend on the state, which is
    the whole point: two policies whose trajectories have drifted apart still
    read the same column for the same channel.  Columns 0..7n-1 carry the seven
    local Poisson channels, the next `ncyc` carry the cycle firings, and each
    cycle then owns 3 columns per node for the composition of the group it
    moves (three conditional draws suffice to split four classes).
    """
    cyc_list, _ = cycles
    off = np.zeros(len(cyc_list) + 1, dtype=int)
    base = 7 * p.n + len(cyc_list)
    off[0] = base
    for idx, cyc in enumerate(cyc_list):
        off[idx + 1] = off[idx] + 3 * len(cyc)
    return int(off[-1]), off


def _movers(pool: np.ndarray, k: np.ndarray, u3: np.ndarray) -> np.ndarray:
    """Multivariate hypergeometric draws by the conditional chain, inverse-CDF.

    `pool` is (4, L) and `k` is (L,): the group leaving each node of one cycle.
    Three uniforms per node suffice whatever k, so the number of variates
    consumed is fixed by the cycle, not by the state -- which is what
    `rng.multivariate_hypergeometric` gets wrong for a paired comparison, since
    it consumes a pool-dependent number and desynchronises the two policies at
    the first transfer event.
    """
    from scipy.stats import hypergeom as _hyper
    out = np.zeros_like(pool)
    rem_pool = pool.sum(axis=0).astype(float)
    rem_k = np.minimum(k, rem_pool).astype(float)
    for c in range(pool.shape[0] - 1):
        nc = pool[c].astype(float)
        x = _hyper.ppf(u3[c], rem_pool, nc, rem_k)
        x = np.nan_to_num(x, nan=0.0)
        x = np.clip(x, 0.0, np.minimum(nc, rem_k))
        out[c] = x.astype(int)
        rem_k -= x
        rem_pool -= nc
    out[-1] = np.maximum(rem_k, 0.0).astype(int)
    return out


def _round_census(x0: np.ndarray, Nbar: np.ndarray) -> np.ndarray:
    """Round to whole patients without breaking any ward's census.

    Rounding the four compartments independently loses or gains a patient
    wherever the fractional parts do not sum to an integer, which contradicts
    the exact-conservation property the cycle scheme exists to provide.  The
    deficit is put back on the largest compartment of the ward.
    """
    X = np.round(x0).astype(float)
    deficit = np.round(Nbar) - X.sum(axis=0)
    for j in np.nonzero(deficit)[0]:
        X[int(np.argmax(X[:, j])), j] += deficit[j]
    return np.maximum(X, 0.0)


def stochastic_run(p: Params, x0: np.ndarray, u: np.ndarray, v: np.ndarray,
                   dt: float, rng: np.random.Generator,
                   unif: np.ndarray | None = None,
                   cycles=None) -> np.ndarray:
    """Tau-leaping realisation of the same event system, in whole patients.

    Every transition of the deterministic model becomes a Poisson channel with
    the same rate: prescription and end of course, acquisition from either
    susceptible class, progression, clearance, and the ward-to-ward transfers.
    Transfers are drawn as whole circulations (see `cycle_decomposition`), so
    each ward's census is conserved exactly and no corrective mixing is needed.

    If `unif` is given -- an array of shape (Nt, nchan) of uniforms, with nchan
    from `stochastic_channels` -- every Poisson count *and* the composition of
    every moving group is obtained from it by inverse transform. Passing the
    same array to two policies couples their realisations, which is what makes a
    paired comparison meaningful. Coupling the counts alone is not enough: the
    compositions must be coupled too, or the streams desynchronise at the first
    transfer event and most of the variance reduction is lost.

    Returns X with shape (Nt+1, 4, n), in patients.
    """
    from scipy.stats import poisson as _poisson
    if cycles is None:
        cycles = cycle_decomposition(p.Phi)
    cyc_list, cyc_rates = cycles
    _, cyc_off = stochastic_channels(p, cycles)
    Nt = u.shape[0] - 1
    X = np.zeros((Nt + 1, 4, p.n))
    X[0] = _round_census(x0, p.Nbar)
    k0 = p.eta + p.mu

    def counts(rates, m, off, size):
        """Poisson counts, by inverse transform when a uniform stream is given."""
        lam = np.maximum(rates, 0.0) * dt
        if unif is None:
            return rng.poisson(lam)
        block = unif[m, off:off + size].reshape(lam.shape)
        return _poisson.ppf(block, lam).astype(int)

    for m in range(Nt):
        S, A, C, I = X[m]
        lam = (1.0 - p.eps * v[m]) * (p.betaC * C + p.betaI * I) / p.Nbar
        n = p.n

        outS = np.stack([p.theta * S, lam * S])                 # S->A, S->C
        outA = np.stack([(k0 + u[m]) * A, p.sigma * lam * A])    # A->S, A->C
        outC = np.stack([p.alphaC * C, (p.gamC + p.mu) * C])     # C->I, C->S
        outI = ((p.gamI + p.delI + p.mu) * I)[None, :]           # I->S

        eS = _cap(counts(outS, m, 0, 2 * n), S)
        eA = _cap(counts(outA, m, 2 * n, 2 * n), A)
        eC = _cap(counts(outC, m, 4 * n, 2 * n), C)
        eI = _cap(counts(outI, m, 6 * n, n), I)[0]

        x = np.stack([S - eS.sum(0) + eA[0] + eC[1] + eI,
                      A + eS[0] - eA.sum(0),
                      C + eS[1] + eA[1] - eC.sum(0),
                      I + eC[0] - eI])

        fired = counts(cyc_rates, m, 7 * n, len(cyc_rates))
        for idx in np.nonzero(fired)[0]:
            cyc, k = cyc_list[idx], int(fired[idx])
            pool = np.maximum(x[:, cyc], 0).astype(int)          # (4, L)
            kk = np.minimum(k, pool.sum(axis=0))
            if unif is None:
                movers = np.stack([rng.multivariate_hypergeometric(
                    pool[:, t], int(kk[t])) for t in range(len(cyc))], axis=1)
            else:
                u3 = unif[m, cyc_off[idx]:cyc_off[idx + 1]].reshape(len(cyc), 3).T
                movers = _movers(pool, kk, u3)
            for t, j in enumerate(cyc):
                x[:, j] -= movers[:, t]
                x[:, cyc[(t + 1) % len(cyc)]] += movers[:, t]
        X[m + 1] = x
    return X


def _cap(ev: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Thin competing channels so that no compartment is over-drawn."""
    tot = ev.sum(axis=0)
    over = tot > pool
    if np.any(over):
        scale = np.where(over, pool / np.maximum(tot, 1e-12), 1.0)
        ev = np.floor(ev * scale[None, :])
    return ev


def endemic_state(p: Params, T: float = 4000.0, dt: float = 0.25) -> np.ndarray:
    """The endemic equilibrium reached from a light seed, for use as a start."""
    m = int(round(T / dt))
    z = np.zeros((m + 1, p.n))
    _, X = simulate(p, initial_state(p, 0, 2.0), z, z, dt)
    return X[-1]


# ----------------------------------------------------------------------
# Open, self-describing state cache (JSON + compressed NumPy arrays)
# ----------------------------------------------------------------------
def _to_jsonable(obj: object, arrays: dict[str, np.ndarray]) -> object:
    """Recursively convert a nested structure into JSON-serializable objects.

    ``np.ndarray`` instances are moved into ``arrays`` and replaced by a marker
    dictionary. ``Params`` instances are converted to tagged dictionaries so
    they can be reconstructed losslessly. NumPy scalar types are reduced to
    plain Python scalars.
    """
    if isinstance(obj, np.ndarray):
        key = f"arr_{len(arrays)}"
        arrays[key] = obj
        return {"__ndarray__": key}
    if isinstance(obj, Params):
        return {"__params__": True,
                **{k: _to_jsonable(v, arrays) for k, v in asdict(obj).items()}}
    if isinstance(obj, dict):
        return {k: _to_jsonable(v, arrays) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__tuple__": [_to_jsonable(x, arrays) for x in obj]}
    if isinstance(obj, list):
        return [_to_jsonable(x, arrays) for x in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _from_jsonable(obj: object, arrays: dict[str, np.ndarray]) -> object:
    """Inverse of ``_to_jsonable``; reconstructs arrays, Params and tuples."""
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return arrays[obj["__ndarray__"]]
        if "__params__" in obj:
            kwargs = {k: _from_jsonable(v, arrays)
                      for k, v in obj.items() if k != "__params__"}
            return Params(**kwargs)
        if "__tuple__" in obj:
            return tuple(_from_jsonable(x, arrays) for x in obj["__tuple__"])
        return {k: _from_jsonable(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_jsonable(x, arrays) for x in obj]
    return obj


def save_state(path: str, state: object) -> None:
    """Save an arbitrary nested state as ``metadata.json`` + ``arrays.npz``.

    The directory ``path`` is created if it does not exist. All NumPy arrays
    are stored in a single compressed ``.npz`` archive; the JSON metadata
    describes the structure and references arrays by key. The format is open,
    text-readable, and does not depend on pickle.
    """
    os.makedirs(path, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    metadata = _to_jsonable(state, arrays)
    meta_path = os.path.join(path, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
    np.savez_compressed(os.path.join(path, "arrays.npz"), **arrays)


def load_state(path: str) -> object:
    """Load a state previously written by ``save_state``.

    The returned object has the same structure as the original, including
    ``Params`` instances and NumPy arrays.
    """
    with open(os.path.join(path, "metadata.json"), "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    with np.load(os.path.join(path, "arrays.npz")) as data:
        arrays = {k: data[k] for k in data.files}
    return _from_jsonable(metadata, arrays)
