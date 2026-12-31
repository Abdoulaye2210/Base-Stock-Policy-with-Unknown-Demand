"""Draws figure.png, simulation.png and surface.png."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageChops
from scipy.stats import gamma

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})
GRAY, NAVY, BRICK = "#9b9b9b", "#1f3a5f", "#a63d2f"
import base_stock as bs


def draw():
    """The iterates that give the first base-stock level, and the levels during the learning."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    x = np.linspace(0, 20, 600)
    rows, zeros = bs.iterates(1, 60, x)
    for k in (1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30):
        a.plot(x, rows[k - 1], color="#b5b5b5", lw=0.9, label="$U_1^k$" if k == 1 else None)
    a.plot(x, rows[-1], color=NAVY, lw=1.9, label="limit $U_1$")
    a.plot(zeros[-1], 0, "o", color=BRICK, ms=6, clip_on=False, zorder=5, label=f"zero $L(1)={zeros[-1]:.3f}$")
    a.set(xlabel="$x$", ylabel="$U_1^k(x)$", xlim=(0, 20), ylim=(0, None))
    a.set_title("From one period to infinitely many", loc="left")

    L, n = bs.surrogate_levels(120), 120
    D = np.random.default_rng(1).exponential(4.0, (20000, n))
    t = np.arange(1, n + 1)
    for lam, color in ((10, BRICK), (3, NAVY)):
        S = bs.simulate(D, lambda l, k: l * L[k], lam)[0]
        lo, mid, hi = np.percentile(S, [5, 50, 95], axis=0)
        b.fill_between(t, lo, hi, color=color, alpha=0.2, lw=0)
        b.plot(t, mid, color=color, lw=1.8, label=f"first belief $\\lambda={lam}$, $a=1$")
    b.axhline(bs.known_level(4.0), color="black", lw=0.9, ls=(0, (4, 3)), label="demand known, mean 4")
    b.set(xlabel="period", ylabel="base-stock level $S$", xlim=(1, n), ylim=(0, 11), xticks=[1, 20, 40, 60, 80, 100, 120])
    b.set_title("The level while the demand is learned", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3, handlelength=1.5, columnspacing=0.9, handletextpad=0.5)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2, handlelength=1.6, columnspacing=1.0)
    return fig


def draw_simulation():
    """One path of the inventory, and the belief about the rate of the demand."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", width_ratios=[1.3, 1])
    n, L = 30, bs.surrogate_levels(200)
    D = np.random.default_rng(12).exponential(4.0, (1, 200))
    S, X, _ = bs.simulate(D, lambda l, k: l * L[k], 10)
    s, x, d = S[0, :n], X[0, :n], D[0, :n]
    y = np.maximum(s, x)
    t = np.arange(1, n + 1)
    for k in range(n):
        a.plot([t[k], t[k]], [x[k], y[k]], color=BRICK, lw=1.3, label="order" if k == 0 else None)
        a.plot([t[k], t[k] + 1], [y[k], y[k] - d[k]], color=NAVY, lw=1.3, label="inventory during the period" if k == 0 else None)
    a.step(np.append(t, n + 1), np.append(s, s[-1]), where="post", color="#8a8a8a", lw=1.1, ls=(0, (4, 2)), label="base-stock level")
    a.axhline(0, color="black", lw=0.6)
    a.set(xlabel="period", ylabel="inventory (negative: backlog)", xlim=(1, n + 1), xticks=[1, 5, 10, 15, 20, 25, 30])
    a.set_title("One path, true mean demand 4", loc="left")
    xi = np.linspace(0, 0.62, 700)
    lam = 10 + np.r_[0, np.cumsum(D[0])]
    for m, color, lw in ((0, "#c9c9c9", 1.6), (5, "#8fa5bf", 1.6), (30, "#4a6a93", 1.7), (199, NAVY, 2.0)):
        b.plot(xi, gamma.pdf(xi, 1 + m, scale=1 / lam[m]), color=color, lw=lw, label=f"after {m} demands" if m else "first belief")
    b.axvline(0.25, color=BRICK, lw=1.1, ls=(0, (4, 3)), label="true rate 1/4")
    b.set(xlabel=r"rate $\xi$ of the demand", ylabel="density of the belief", xlim=(0, 0.62), ylim=(0, None))
    b.set_title("The belief", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3, handlelength=1.6, columnspacing=1.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2, handlelength=1.6, columnspacing=1.0)
    return fig


def draw_surface():
    """Case of two demands: the function whose zero gives the level, for all beliefs."""
    w = np.linspace(-9, 8, 500)
    x, R, S = bs.two_demands(w)
    keep = np.arange(0, len(x), 30)
    q = np.linspace(0.002, 0.998, 121)                                 # probability of the low demand
    Z = np.array([[np.interp(np.log(p / (1 - p)) - x[k], w, R[:, k]) for p in q] for k in keep])
    level = np.interp(np.log(q / (1 - q)), w + S, S)
    X, Q = np.meshgrid(x[keep], q, indexing="ij")
    ramp = LinearSegmentedColormap.from_list("ramp", ["#eef3f8", "#b4c7dc", "#6d8fb8", NAVY])
    rgb = LightSource(azdeg=200, altdeg=45).shade(Z, cmap=ramp, vert_exag=0.25, dx=X[1, 0], dy=q[1] - q[0], blend_mode="soft")
    fig = plt.figure(figsize=(5.4, 4.2))
    ax = fig.add_axes([0.02, 0.08, 0.95, 0.95], projection="3d", computed_zorder=False)
    ax.plot_surface(X, Q, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
    ax.plot(level, q, 0 * q + 0.01, color=BRICK, lw=2.6, zorder=5)
    ax.view_init(28, -122)
    ax.set_box_aspect((1.1, 1, 0.7), zoom=0.95)
    ax.set(xlabel="inventory $x$", ylabel="probability of the low demand", zlabel=r"$Z'(x,\beta)\,/\,(1+\beta)$", xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dedede", linewidth=0.5)
    fig.legend(handles=[Patch(fc="#6d8fb8", label="derivative of the value function"), Line2D([], [], color=BRICK, lw=2.6, label="base-stock level")],
               loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png", bbox_inches="tight")
    draw_simulation().savefig("simulation.png", bbox_inches="tight")
    save_without_margins(draw_surface(), "surface.png")
