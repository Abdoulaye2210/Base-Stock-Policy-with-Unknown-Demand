"""Draws the five figures of this repository: figure.png (Figures 1 and 2 of the paper), surface.png
(Figure 3 of the paper), levels.png (Table 6 of the paper), learning.png and simulation.png."""

from PIL import Image, ImageChops
from scipy.stats import gamma
from plotstyle import *
import base_stock as bs

SEQ, LIMIT = "#FF9500", "#0033CC"                      # orange and blue, as in the paper
LAYERS, DOMAIN = ("#2DB83D", "#FFE21A", "#4F6BFF"), "#FF45D8"
VIEW = (21, -46)


def iterates_panel(ax, a, shown, marked, x):
    """The functions U_a^k for the values of k in `shown`, and their limit."""
    rows, zeros = bs.iterates(a, 90, x)
    for k in shown:
        ax.plot(x, rows[k - 1], color=SEQ, lw=1.5)
    ax.plot(x, rows[-1], color=LIMIT, lw=2.8)
    for k in marked:
        ax.annotate(f"${k}$" if k > 1 else "$k=1$", (x[-1], rows[k - 1][-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10.5, color="#B36200")
    ax.set(xlim=(0, x[-1]), ylim=(0, 20), xlabel="$x$")
    return rows, zeros


def draw():
    fig = plt.figure(figsize=(7.0, 8.7))
    a = axes(fig, 0.75, 4.95, 5.6, 3.4)
    b, c = axes(fig, 0.75, 1.2, 2.55, 2.75), axes(fig, 3.95, 1.2, 2.4, 2.75)
    x = np.r_[np.linspace(0, 4, 400), np.linspace(4, 100, 900)[1:]]
    shown = [*range(1, 13), 15, 20, 30]
    rows, zeros = iterates_panel(a, 1, shown, (1, 2, 3, 4, 5, 6, 8, 10, 12, 20), x)
    a.set(ylabel="$U_1^k(x)$")
    a.set_title("(a) the functions $U_1^k$ and their limit $U_1$", loc="left")
    callout(a, "limit $U_1$", (17, 17.6), (x, rows[-1]), (27, 13.0), LIMIT, 1.4)
    callout(a, "one period only", (62, 0.75), (x, rows[0]), (48, 1.8), "#B36200", 0.8)

    near = np.linspace(0.95, 1.6, 600)
    r = bs.iterates(1, 90, np.r_[0, near])[0][:, 1:]
    for k in (1, 2, 3, 4, 5):
        b.plot(near, r[k - 1], color=SEQ, lw=1.6)
    b.plot(near, r[-1], color=LIMIT, lw=2.8)
    b.axhline(0, color="black", lw=1.0)
    b.set(xlim=(0.95, 1.6), ylim=(-0.13, 0.42), xlabel="$x$", ylabel="$U_1^k(x)$", xticks=[1.0, 1.2, 1.4, 1.6], yticks=[0, 0.2, 0.4])
    b.set_title("(b) near the zero", loc="left")
    callout(b, f"$k=1$: {zeros[0]:.3f}", (1.46, -0.075), ([zeros[0]], [0]), (zeros[0], 0), "#B36200", 0.8)
    callout(b, f"limit: {zeros[-1]:.3f}", (1.10, -0.075), ([zeros[-1]], [0]), (zeros[-1], 0), LIMIT, 1.2)
    rows, _ = iterates_panel(c, 2, shown, (1, 2, 3, 5, 8, 12, 20), x)
    c.set(xticks=[0, 25, 50, 75, 100])
    c.set_ylabel("$U_2^k(x)$", labelpad=1)
    c.set_title("(c) the case $a=2$", loc="left")
    key(fig, [line(SEQ, "sequence $U_a^k$, $k=1,2,\\ldots$", 1.5), line(LIMIT, "limit $U_a$", 2.8)], 2, 3.55, 0.58)
    return fig


def derivative(k, x, beta):
    """Z'_k(x, beta) of equation (79) of the paper, on a grid."""
    w = np.linspace(-16, 1.6, 900)
    X, F, _ = bs.two_demands(w, k=k, n=1600, x_max=4.0)
    out = np.empty((len(x), len(beta)))
    for i, v in enumerate(x):
        j = np.abs(X - v).argmin()
        out[i] = (1 + beta) * np.interp(np.log(np.maximum(beta, 1e-5)) - X[j], w, F[:, j])
    return out


def draw_surfaces():
    x, beta = np.linspace(0, 4, 41), np.linspace(0, 4, 33)
    X, B = np.meshgrid(x, beta, indexing="ij")
    fig = plt.figure(figsize=(7.0, 5.9))
    ax = fig.add_axes([-0.04, 0.09, 1.06, 1.0], projection="3d", computed_zorder=False)
    S = {k: np.array([bs.level_two(max(b, 1e-5), k) for b in beta]) for k in (1, 2, 3)}
    u = np.linspace(0, 1, 9)
    ax.plot_surface(np.outer(u, S[3]), np.tile(beta, (9, 1)), np.zeros((9, len(beta))), color=DOMAIN, edgecolor="black", linewidth=0.3, shade=False, zorder=1)
    ax.plot(S[3], beta, 0 * beta, color="black", lw=3.0, zorder=1.5)
    for k, color in enumerate(LAYERS, 1):
        # the mesh of each surface starts on its own curve x = S_k(beta)
        X1 = S[k] + (4 - S[k]) * np.linspace(0, 1, 37)[:, None]
        Z = derivative(k, x_fine := np.linspace(0, 4, 401), beta)
        Z1 = np.array([np.interp(X1[:, j], x_fine, Z[:, j]) for j in range(len(beta))]).T
        B1 = np.tile(beta, (37, 1))
        ax.plot_surface(X1, B1, Z1, facecolors=lit(color, X1, B1, Z1), edgecolor="black", linewidth=0.3, shade=False, rstride=1, cstride=1, zorder=1 + k)
    space(ax, (1.15, 1, 0.8), 0.93, VIEW, ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 5, 10, 15, 20, 25]), ("inventory $x$", r"belief $\beta$", r"$Z_k^{\prime}(x,\beta)$"), (7, 7, 5))
    patch = lambda color, name: Patch(fc=color, ec="black", lw=0.5, label=name)
    key(fig, [patch(LAYERS[0], r"$Z_1^{\prime}$, one period"), patch(LAYERS[1], r"$Z_2^{\prime}$, two periods"), patch(LAYERS[2], r"$Z_3^{\prime}$, three periods"),
              patch(DOMAIN, r"$0\leq x<S_3(\beta)$: order"), line("black", r"base-stock level $S_3(\beta)$", 3.0)], 2, 3.5, 0.92)
    return fig


def draw_levels():
    """The base-stock level for two possible demands, with the values printed in Table 6 of the paper."""
    fig = plt.figure(figsize=(7.0, 8.7))
    a, b = axes(fig, 0.85, 5.35, 5.95, 3.0), axes(fig, 0.85, 1.0, 5.95, 2.9)
    beta = np.r_[0, np.geomspace(0.01, 4.4, 119)]
    level = {k: np.array([bs.level_two(max(v, 1e-6), k) for v in beta]) for k in (1, 2, 3, 4, 60)}
    limit, low = level[60], bs.known_level(0.5)
    a.plot(beta, limit, color=LIMIT, lw=2.8)
    a.plot([0, 1, 2, 3, 4], [0.8622457, *bs.PRINTED_S], "o", color=BRICK, ms=7.5, zorder=5, clip_on=False)
    a.axhline(low, color="black", lw=1.2, ls=DASH)
    a.set(xlim=(0, 4.4), ylim=(0.4, 0.9), xlabel=r"belief $\beta$", ylabel=r"base-stock level $S(\beta)$")
    a.set_title("(a) the level for each belief", loc="left")
    callout(a, "limit $S(\\beta)$, this program", (1.55, 0.80), (beta, limit), (0.52, 0.675), LIMIT, 1.4)
    callout(a, "Table 6 of the paper", (2.75, 0.68), ([2], [bs.PRINTED_S[1]]), (2, 0.535), BRICK, 4.0)
    callout(a, f"low demand known: {low:.4f}", (1.0, 0.485), (beta, np.full(120, low)), (1.65, low), "black", 0.7)
    key(fig, [line(LIMIT, r"$S(\beta)$, this program", 2.8), line(BRICK, r"$S_6(\beta)$ in the paper", 0, marker="o", ms=7.5), line("black", "low demand known", 1.2, DASH)], 3, 3.65, 4.75, columnspacing=1.2, handletextpad=0.5)

    for k, color in zip((1, 2, 3, 4), (ORANGE, YELLOW, GREEN, PURPLE)):
        b.semilogy(beta[1:], (level[k] - limit)[1:], color=color, lw=2.4)
    b.set(xlim=(0, 4.4), ylim=(1e-7, 1e-2), xlabel=r"belief $\beta$: probability of the low demand divided by that of the high demand", ylabel=r"$S_k(\beta)-S(\beta)$")
    b.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=9))
    b.grid(which="major", color="#DADADA", lw=0.7)
    b.set_title("(b) the error after $k$ iterations", loc="left")
    key(fig, [line(c, f"$k={k}$", 2.4) for k, c in zip((1, 2, 3, 4), (ORANGE, YELLOW, GREEN, PURPLE))], 4, 3.82, 0.42)
    return fig


def draw_learning(paths=20000, n=120):
    """The base-stock level while the demand is learned, for two first beliefs."""
    L = bs.surrogate_levels(n)
    D = np.random.default_rng(1).exponential(4.0, (paths, n))
    t = np.arange(1, n + 1)
    fig = plt.figure(figsize=(7.0, 5.0))
    ax = axes(fig, 0.75, 1.25, 6.05, 3.4)
    mid = {}
    for lam, color, pale in ((10, BRICK, "#EFC3BC"), (3, BLUE, "#B5D6EC")):
        S = bs.simulate(D, lambda l, k: l * L[k], lam)[0]
        ax.plot(t, S[:25].T, color=pale, lw=0.9, zorder=1)
        lo, mid[lam], hi = np.percentile(S, [5, 50, 95], axis=0)
        for q in (lo, hi):
            ax.plot(t, q, color=color, lw=1.1, ls=(0, (3, 2)), zorder=3)
        ax.plot(t, mid[lam], color=color, lw=2.8, zorder=4)
    known = bs.known_level(4.0)
    ax.axhline(known, color="black", lw=1.3, zorder=5)
    ax.set(xlim=(1, n), ylim=(0, 11), xlabel="period $n$", ylabel="base-stock level $S_n$", xticks=[1, 20, 40, 60, 80, 100, 120])
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
    callout(ax, r"first belief $\lambda=10$, $a=1$", (31, 9.3), (t, mid[10]), (2.4, 6.2), BRICK, 1.4)
    callout(ax, r"first belief $\lambda=3$, $a=1$", (31, 0.75), (t, mid[3]), (3, 3.1), BLUE, 1.4)
    callout(ax, f"demand known: $S={known:.4f}$", (88, 7.3), (t, np.full(n, known)), (80, known), "black", 0.7)
    key(fig, [line(BRICK, r"median, $\lambda=10$", 2.8), line(BLUE, r"median, $\lambda=3$", 2.8), line("#555555", "5 and 95 percent", 1.1, (0, (3, 2))), line("#CFCFCF", "25 single paths each", 0.9),
              line("black", "demand known, mean 4", 1.3)], 3, 3.75, 0.68)
    return fig


def path(n=30):
    """One path of the inventory for the first belief lam = 10, a = 1 and a true mean demand of 4."""
    L = bs.surrogate_levels(200)
    D = np.random.default_rng(12).exponential(4.0, (1, 200))
    S, X, _ = bs.simulate(D, lambda l, k: l * L[k], 10)
    return D[0], S[0, :n], X[0, :n]


def inventory_panel(ax, D, S, X):
    """Orders as vertical lines, demands as falling lines, and the base-stock level."""
    n = len(S)
    t, y = np.arange(1, n + 1), np.maximum(S, X)
    ax.axhspan(-14, 0, color="#EDEDED", zorder=0)
    ax.vlines(t, X, y, color=BRICK, lw=2.0, zorder=3)
    for k in range(n):
        ax.plot([t[k], t[k] + 1], [y[k], y[k] - D[k]], color="black", lw=1.4, zorder=4)
    ax.step(np.append(t, n + 1), np.append(S, S[-1]), where="post", color=BLUE, lw=2.0, zorder=5)
    ax.axhline(0, color="black", lw=0.9)
    ax.set(xlim=(1, n + 1), ylim=(-12.5, 12.5), xlabel="period $n$", ylabel="inventory (units)", xticks=[1, 5, 10, 15, 20, 25, 30])
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    return t, y


def draw_simulation():
    D, S, X = path()
    fig = plt.figure(figsize=(7.0, 9.35))
    a, b = axes(fig, 0.75, 5.55, 6.05, 3.45), axes(fig, 0.75, 1.3, 6.05, 2.95)
    t, y = inventory_panel(a, D, S, X)
    a.set_title(r"(a) thirty periods, true mean demand 4, first belief $\lambda=10$, $a=1$", loc="left")
    callout(a, "base-stock level $S_n$", (14.5, 9.6), (np.repeat(np.arange(1, 32), 2)[1:-1], np.repeat(S, 2)), (12.0, 5.6), BLUE, 1.0)
    k = 7
    callout(a, "order up to $S_n$", (13.2, -5.4), ([t[k]] * 50, np.linspace(X[k], y[k], 50)), (8.1, -4.2), BRICK, 1.0)
    m = int(np.argmin(X))
    callout(a, f"demand of {D[m - 1]:.1f} units", (21.5, -9.6), (np.linspace(t[m - 1], t[m - 1] + 1, 60), np.linspace(y[m - 1], y[m - 1] - D[m - 1], 60)), (26.6, -7.0), "black", 0.8)
    a.text(1.5, -11.4, "backlog", fontsize=11.5, color="#555555", va="center")
    key(fig, [line("black", "inventory during the period", 1.4), line(BRICK, "order", 2.0), line(BLUE, "base-stock level", 2.0)], 3, 3.78, 4.93)

    xi = np.linspace(0, 0.6, 900)
    lam = 10 + np.r_[0, np.cumsum(D)]
    f = {m: gamma.pdf(xi, 1 + m, scale=1 / lam[m]) for m in (0, 5, 30, 199)}
    for m, color, width in ((0, "#B0B0B0", 1.8), (5, YELLOW, 2.0), (30, ORANGE, 2.0), (199, NAVY, 2.6)):
        b.plot(xi, f[m], color=color, lw=width)
    b.axvline(0.25, color="black", lw=1.2, ls=DASH)
    b.set(xlim=(0, 0.6), ylim=(0, 27), xlabel=r"rate $\xi$ of the demand (1/units)", ylabel="density of the belief (units)")
    b.set_title("(b) the belief about the rate, corrected by Bayes' rule", loc="left")
    callout(b, "first belief", (0.075, 13.5), (xi, f[0]), (0.045, 6.4), "#6A6A6A", 0.9)
    callout(b, "after 199 demands", (0.375, 21.5), (xi, f[199]), (0.243, 21.5), NAVY, 1.3)
    callout(b, "true rate 1/4", (0.40, 13.0), (np.full(200, 0.25), np.linspace(0, 27, 200)), (0.25, 10.5), "black", 0.6)
    key(fig, [line("#B0B0B0", "first belief", 1.8), line(YELLOW, "after 5 demands", 2.0), line(ORANGE, "after 30 demands", 2.0), line(NAVY, "after 199 demands", 2.6), line("black", "true rate", 1.2, DASH)], 3, 3.78, 0.68)
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png")
    save_without_margins(draw_surfaces(), "surface.png")
    draw_levels().savefig("levels.png")
    draw_learning().savefig("learning.png")
    draw_simulation().savefig("simulation.png")
