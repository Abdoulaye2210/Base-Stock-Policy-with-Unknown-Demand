"""Writes the computed numbers behind the figures as CSV files in the folder data."""

import csv
import os
import numpy as np
import base_stock as bs

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def write(name, header, rows, digits=8):
    os.makedirs(HERE, exist_ok=True)
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[f"{v:.{digits}g}" if isinstance(v, float) else v for v in map(lambda v: v.item() if hasattr(v, "item") else v, r)] for r in rows])
    print("data/" + name, len(rows), "rows")


if __name__ == "__main__":
    L = bs.surrogate_levels(1000)
    write("computed_levels_exponential.csv", ["a", "optimal_L", "myopic_L"], [(a, L[a], bs.critical_fractile(a)) for a in range(1, 1001)])

    x = np.r_[np.linspace(0, 4, 81), np.arange(4.5, 100.1, 0.5)]
    ks = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 90)
    for a in (1, 2):
        U, zeros = bs.iterates(a, 90, x)
        write(f"computed_iterates_U{a}.csv", ["x"] + [f"U{a}_k{k}" for k in ks], [(v, *(U[k - 1, i] for k in ks)) for i, v in enumerate(x)], 7)
        write(f"computed_zeros_U{a}.csv", ["k", "zero"], [(k + 1, zeros[k]) for k in range(30)])

    beta = np.r_[0.0, np.arange(0.05, 10.001, 0.05)]
    S = [[bs.level_two(max(b, 1e-6), k) for k in (1, 2, 3, 4, 60)] for b in beta]
    write("computed_two_demands_levels.csv", ["beta", "S_1", "S_2", "S_3", "S_4", "S"], [(round(b, 2), *s) for b, s in zip(beta, S)])

    import figure
    x, beta = np.linspace(0, 4, 41), np.linspace(0, 4, 41)
    Z = [figure.derivative(k, x, beta) for k in (1, 2, 3)]
    write("computed_two_demands_derivatives.csv", ["x", "beta", "Z1", "Z2", "Z3"], [(round(v, 2), round(b, 2), *(z[i, j] for z in Z)) for i, v in enumerate(x) for j, b in enumerate(beta)], 7)

    D = np.random.default_rng(1).exponential(4.0, (20000, 200))
    rows = [(n + 1,) for n in range(200)]
    for lam in (3, 5, 10):
        q = np.percentile(bs.simulate(D, lambda l, k: l * L[k], lam)[0], [5, 50, 95], axis=0)
        rows = [(*r, *q[:, n]) for n, r in enumerate(rows)]
    write("computed_levels_while_learning.csv", ["period_n"] + [f"lambda{lam}_{q}" for lam in (3, 5, 10) for q in ("5percent", "median", "95percent")], rows, 6)
