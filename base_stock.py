"""Base-stock policy when the demand distribution must be learned.

A shop orders at the start of each period, unmet demand is backlogged, and the
law of the demand is known up to one parameter. The belief about this parameter
is updated with Bayes' rule after each demand. The optimal policy orders up to a
level S that depends only on the current belief [1]. This program computes S in
two cases and simulates the inventory.

Case 1. Exponential demand of rate xi, belief Gamma(a, rate lam). Then
S = lam * L(a), where L(a) is the zero of the function U_a defined by

    U_a(x) = ( K - P (1 + x)^(-a)
               + alpha a int_0^x U_{a+1}((x - z)/(1 + z)) (1 + z)^(-a-1) dz )^+ ,
    K = c (1 - alpha) + alpha h,   P = alpha (h + p).

With x = exp(t) - 1 this becomes a convolution,

    V_a(t) = ( K - P e^{-a t} + alpha int_0^t V_{a+1}(t - s) a e^{-a s} ds )^+ ,

which is computed exactly for a piecewise linear V, backward from a large a.

Case 2. The demand is exponential with rate 2 (low) or rate 1 (high). The belief
is beta = P(low) / P(high). On the lines log(beta) - x = w the equation is again
a convolution, with w replaced by w + log 2 after each demand.

[1] A. Bensoussan, S. P. Sethi, A. Thiam, J. Turi, Production and Operations
    Management 34 (2025), 3701-3722.

Run:  python base_stock.py
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.signal import lfilter

ALPHA, C, H, PENALTY = 0.9, 10.0, 1.0, 4.0

# Values printed in [1] for the same data, kept for comparison: L(1), ..., L(5) of section 7,
# S(1), ..., S(4) of Table 6, and the five demands of Table 1.
PRINTED_L = np.array([np.nan, 2.316, 0.778, 0.493, 0.351, 0.272])
PRINTED_S = np.array([0.6009298, 0.5350242, 0.5057317, 0.4900033])
DEMANDS = np.array([[6.418, 0.409, 0.458, 3.895, 5.542]])


def constants(p=PENALTY, alpha=ALPHA, c=C, h=H):
    return c * (1 - alpha) + alpha * h, alpha * (h + p)


def exponential_average(F, rate, dt):
    """int_0^t F(t - s) rate e^{-rate s} ds on a grid, exact for F linear between two points."""
    r = np.exp(-rate * dt)
    w1 = 1 - (1 - r) / (rate * dt)
    w0 = 1 - r - w1
    f = w0 * F[..., :-1] + w1 * F[..., 1:]
    out = np.zeros_like(F)
    out[..., 1:] = lfilter([1.0], [1.0, -r], f, axis=-1)
    return out


def zero(t, G):
    """First zero of an increasing function given on a grid."""
    k = np.searchsorted(G, 0.0)
    return t[k - 1] - G[k - 1] * (t[k] - t[k - 1]) / (G[k] - G[k - 1])


# ---------------------------------------------------------------- case 1
def surrogate_levels(a_max, p=PENALTY, extra=260, n=6000):
    """L(1), ..., L(a_max). The base-stock level of the belief (lam, a) is lam * L(a)."""
    K, P = constants(p)
    t = np.linspace(0, 1.02 * np.log(P / K), n + 1)
    V, L = np.zeros(n + 1), np.zeros(a_max + 1)
    for a in range(a_max + extra, 0, -1):
        G = K - P * np.exp(-a * t) + ALPHA * exponential_average(V, a, t[1])
        if a <= a_max:
            L[a] = np.expm1(zero(t, G))
        V = np.maximum(G, 0)
    return L


def iterates(a, k_max, x, p=PENALTY, n=20000):
    """U_a^1, ..., U_a^{k_max} at the points x: k is the number of periods taken into account."""
    K, P = constants(p)
    t = np.linspace(0, np.log1p(x[-1]), n + 1)
    rows, zeros = [], []
    for k in range(1, k_max + 1):
        V = np.zeros(n + 1)
        for b in range(a + k - 1, a - 1, -1):
            G = K - P * np.exp(-b * t) + ALPHA * exponential_average(V, b, t[1])
            V = np.maximum(G, 0)
        rows.append(np.interp(np.log1p(x), t, V))
        zeros.append(np.expm1(zero(t, G)))
    return np.array(rows), np.array(zeros)


def critical_fractile(a, p=PENALTY):
    """Level of the myopic policy divided by lam: P(demand > S) = K / P under the current belief."""
    K, P = constants(p)
    return (P / K) ** (1 / np.asarray(a, float)) - 1


def known_level(mean, p=PENALTY):
    K, P = constants(p)
    return mean * np.log(P / K)


def zero_from_the_formula(k, a=1, p=PENALTY):
    """Zero of U_a^k from its definition, with adaptive integration and no change of variable."""
    K, P = constants(p)

    def value(k, a, x):
        g = K - P * (1 + x) ** (-a)
        if k > 1:
            f = lambda z: max(value(k - 1, a + 1, (x - z) / (1 + z)), 0) * (1 + z) ** (-a - 1)
            g += ALPHA * a * quad(f, 0, x, limit=60, epsabs=1e-7, epsrel=1e-7)[0]
        return g
    return brentq(lambda x: value(k, a, x), 1e-6, critical_fractile(a, p) * 1.0001, xtol=1e-7)


# ---------------------------------------------------------------- case 2
def two_demands(w, k=60, p=PENALTY, n=3000, x_max=1.0):
    """Z'(x, beta) / (1 + beta) after k iterations on the lines beta = e^{w + x}. Returns x, the table and S."""
    K, P = constants(p)
    x = np.linspace(0, x_max, n + 1)
    F = np.zeros((len(w), n + 1))
    for j in range(k - 1, -1, -1):
        e = np.exp(np.minimum(w + j * np.log(2), 600))[:, None]
        share = e / (1 + e)
        A = exponential_average(F, 1.0, x[1]) * (1 + share)               # (1 + 2 e) / (1 + e)
        G = K * (share * np.exp(x) + 1 - share) - P * np.exp(-x) + ALPHA * A
        F = np.maximum(G, 0)
    S = np.array([zero(x, g) for g in G])
    return x, F / (share * np.exp(x) + 1 - share), S


def level_two(beta, k=60, p=PENALTY):
    """Base-stock level for the belief beta."""
    f = lambda w: w + two_demands(np.array([w]), k, p)[2][0] - np.log(beta)
    w = brentq(f, np.log(beta) - 1, np.log(beta), xtol=1e-11)
    return two_demands(np.array([w]), k, p)[2][0]


# ---------------------------------------------------------------- simulation
def simulate(demand, level, lam, a=1, p=PENALTY):
    """Order up to level(lam, a) in each period. Returns the levels, the inventories and the discounted cost."""
    paths, periods = demand.shape
    x, lam = np.zeros(paths), np.full(paths, float(lam))
    S, X, cost = np.empty_like(demand), np.empty_like(demand), np.zeros(paths)
    for k in range(periods):
        S[:, k], X[:, k] = level(lam, a + k), x
        order = np.maximum(S[:, k] - x, 0)
        cost += ALPHA**k * (H * np.maximum(x, 0) + p * np.maximum(-x, 0) + C * order)
        x = x + order - demand[:, k]
        lam = lam + demand[:, k]
    return S, X, cost


if __name__ == "__main__":
    K, P = constants()
    L = surrogate_levels(400)
    print("Case 1, exponential demand: L(a) for alpha = 0.9, c = 10, h = 1, p = 4")
    print("    a    optimal L(a)    critical fractile")
    for a in (1, 2, 3, 4, 5, 10, 50, 200):
        print(f"  {a:3d}    {L[a]:.6f}        {critical_fractile(a):.6f}")
    print("\nZero of U_1^k: from the formula, and from the convolution")
    z = iterates(1, 3, np.linspace(0, 3, 50))[1]
    for k in (1, 2, 3):
        print(f"  k = {k}   {zero_from_the_formula(k):.6f}   {z[k - 1]:.6f}")

    rng = np.random.default_rng(1)
    D = rng.exponential(4.0, (50000, 200))
    print("\nTrue mean demand 4: level when the demand is known", round(known_level(4.0), 4))
    print("  first belief    level in period 1, 10, 100, 200 (mean of 50000 paths)")
    for lam in (3, 5, 10):
        S, _, _ = simulate(D, lambda l, a: l * L[a], lam)
        print(f"  lam = {lam:2d}, a = 1   " + "  ".join(f"{S[:, k].mean():.4f}" for k in (0, 9, 99, 199)))

    print("\nCost when the parameter is drawn from the belief Gamma(3, rate 12), 200000 paths")
    xi = rng.gamma(3, 1 / 12, 200000)
    D = rng.exponential(1.0, (200000, 150)) / xi[:, None]
    best = simulate(D, lambda l, a: l * L[a], 12, 3)[2]
    print(f"  optimal levels                 {best.mean():.3f}")
    for name, f in (("critical fractile", lambda l, a: l * critical_fractile(a)), ("levels 10 percent lower", lambda l, a: 0.9 * l * L[a]),
                    ("levels 10 percent higher", lambda l, a: 1.1 * l * L[a])):
        d = simulate(D, f, 12, 3)[2] - best
        print(f"  {name:28s}   {d.mean():+.4f} from the optimal cost, standard error {d.std() / len(d) ** 0.5:.4f}")

    print("\nCase 2, demand of mean 1/2 or 1: base-stock level S(beta)")
    print("  beta   " + "  ".join(f"{b:8g}" for b in (0.25, 1, 2, 3, 4)))
    for k in (1, 2, 4, 60):
        print(f"  k = {k:2d} " + "  ".join(f"{level_two(b, k):8.6f}" for b in (0.25, 1, 2, 3, 4)))
    print(f"  limits: high demand known {known_level(1.0):.6f}, low demand known {known_level(0.5):.6f}")
    print("  printed in [1]  " + "  ".join(f"{v:.6f}" for v in PRINTED_S) + "   for beta = 1, 2, 3, 4")

    print("\nExample of Table 1 in [1]: five demands, first belief lam = 3, a = 1")
    for name, levels in (("L printed in [1]", PRINTED_L), ("L of this program", L)):
        S, X, _ = simulate(DEMANDS, lambda l, a: l * levels[a], 3)
        print(f"  {name:18s} L(1..5)   " + "  ".join(f"{v:7.3f}" for v in levels[1:6]))
        print("                     level     " + "  ".join(f"{v:7.3f}" for v in S[0]))
        print("                     inventory " + "  ".join(f"{v:7.3f}" for v in X[0]))
