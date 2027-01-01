"""Draws the five figures of this repository: figure.png (Figures 1 and 2 of the paper), surface.png
(Figure 3 of the paper), levels.png (Table 6 of the paper), learning.png and simulation.png."""

from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageChops
from scipy.stats import gamma
from plotstyle import *
import base_stock as bs

SEQ, LIMIT = "#F5B070", "#5C97CF"                      # orange and blue, as in the paper
LAYERS, DOMAIN = ("#9AD6A0", "#FBE39A", "#9DBBEF"), "#F5B9DF"


def iterates_panel(ax, a, shown, marked, x):
    """The functions U_a^k for the values of k in `shown`, and their limit."""
    rows, zeros = bs.iterates(a, 90, x)
    for k in shown:
        ax.plot(x, rows[k - 1], color=SEQ, lw=1.5)
    ax.plot(x, rows[-1], color=LIMIT, lw=2.8)
    for k in marked:
        ax.annotate(f"${k}$" if k > 1 else "$k=1$", (x[-1], rows[k - 1][-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10.5, color="#8A6D4B")
    ax.set(xlim=(0, x[-1]), ylim=(0, 20), xlabel="$x$", yticks=[0, 5, 10, 15, 20])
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
    callout(a, "one period only", (62, 0.75), (x, rows[0]), (48, 1.8), "#8A6D4B", 0.8)

    near = np.linspace(0.95, 1.6, 600)
    r = bs.iterates(1, 90, np.r_[0, near])[0][:, 1:]
    for k in (1, 2, 3, 4, 5):
        b.plot(near, r[k - 1], color=SEQ, lw=1.6)
    b.plot(near, r[-1], color=LIMIT, lw=2.8)
    b.axhline(0, color=DARK, lw=1.0)
    b.set(xlim=(0.95, 1.6), ylim=(-0.13, 0.42), xlabel="$x$", ylabel="$U_1^k(x)$", xticks=[1.0, 1.2, 1.4, 1.6], yticks=[0, 0.2, 0.4])
    b.set_title("(b) near the zero", loc="left")
    callout(b, f"$k=1$: {zeros[0]:.3f}", (1.46, -0.075), ([zeros[0]], [0]), (zeros[0], 0), "#8A6D4B", 0.8)
    callout(b, f"limit: {zeros[-1]:.3f}", (1.10, -0.075), ([zeros[-1]], [0]), (zeros[-1], 0), LIMIT, 1.2)
    rows, _ = iterates_panel(c, 2, shown, (1, 2, 3, 5, 8, 12, 20), x)
    c.set(xticks=[0, 25, 50, 75, 100])
    c.set_ylabel("$U_2^k(x)$", labelpad=2)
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


def faces(X, Y, Z):
    """The cells of a mesh as four-sided faces in space."""
    P = np.stack([X, Y, Z], -1)
    return np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)


def surfaces(nx=27, nb=25, band=0.08):
    """The faces of Z'_1, Z'_2 and Z'_3, of the region where the shop orders and of its edge, with their colours."""
    beta, grid = np.linspace(0, 4, nb), np.linspace(0, 4, 401)
    S = np.array([bs.level_two(max(b, 1e-5), 3) for b in beta])
    X, B = S + (4 - S) * np.linspace(0, 1, nx)[:, None], np.tile(beta, (nx, 1))
    F, C = [], []
    for k, color in enumerate(LAYERS, 1):
        Z = derivative(k, grid, beta)
        Z = np.array([np.interp(X[:, j], grid, Z[:, j]) for j in range(nb)]).T
        Z[0] = 0
        F.append(faces(X, B, Z))
        C.append(lit(color, X, B, Z, light=(0.45, -0.55, 0.75), dark=0.62)[:-1, :-1].reshape(-1, 3))
    for left, right, color, n in ((0 * S, S - band, DOMAIN, 6), (S - band, S, DARK, 2)):
        U = left + (right - left) * np.linspace(0, 1, n)[:, None]
        F.append(faces(U, np.tile(beta, (n, 1)), 0 * U))
        C.append(np.tile(to_rgb(color), (len(F[-1]), 1)))
    return np.concatenate(F), np.concatenate(C)


def put_surfaces(fig, body, view, ratio, place, pads=(6, 6, 5)):
    """All faces are in one collection, so that from every side the nearer ones hide the others.
    `place` is the middle and the side of the square of the axes, in inches."""
    w, h = fig.get_size_inches()
    x, y, side = place
    ax = fig.add_axes([(x - side / 2) / w, (y - side / 2) / h, side / w, side / h], projection="3d", facecolor="none")
    ax.add_collection3d(Poly3DCollection(body[0], facecolors=body[1], edgecolors="#5B6A75", linewidths=0.35, clip_on=False))
    ax.set(xlim=(0, 4), ylim=(0, 4), zlim=(0, 25))
    space(ax, ratio, 1.0, view, ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 5, 10, 15, 20, 25]), ("inventory $x$", r"belief $\beta$", r"$Z_k^{\prime}(x,\beta)$"), pads)
    for axis, side in ((ax.xaxis, "right"), (ax.yaxis, "left")):      # keeps the two numbers at the front corner apart
        for t in axis.get_major_ticks():
            t.label1.set_horizontalalignment(side)
    return ax


def draw_surfaces():
    """Figure 3 of the paper, from two sides."""
    fig, body = plt.figure(figsize=(7.0, 10.8)), surfaces()
    put_surfaces(fig, body, (27, -53), (1.25, 1.05, 0.88), (3.15, 8.15, 5.5))
    put_surfaces(fig, body, (11, -28), (1.25, 1.05, 0.80), (3.05, 3.32, 5.6))
    fig.text(0.03, 10.68 / 10.8, "(a) seen from the front", fontsize=12.5, va="top")
    fig.text(0.03, 5.30 / 10.8, "(b) seen from the side of the large inventories", fontsize=12.5, va="top")
    patch = lambda color, name: Patch(fc=color, ec="#5B6A75", lw=0.5, label=name)
    key(fig, [patch(LAYERS[0], r"$Z_1^{\prime}$, one period"), patch(LAYERS[1], r"$Z_2^{\prime}$, two periods"), patch(LAYERS[2], r"$Z_3^{\prime}$, three periods"),
              patch(DOMAIN, r"$0\leq x<S_3(\beta)$: order"), line(DARK, r"base-stock level $S_3(\beta)$", 3.0)], 2, 3.5, 0.97)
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
    a.axhline(low, color=DARK, lw=1.2, ls=DASH)
    a.set(xlim=(0, 4.4), ylim=(0.4, 0.9), xlabel=r"belief $\beta$", ylabel=r"base-stock level $S(\beta)$")
    a.set_title("(a) the level for each belief", loc="left")
    callout(a, "limit $S(\\beta)$, this program", (1.55, 0.80), (beta, limit), (0.52, 0.675), LIMIT, 1.4)
    callout(a, "Table 6 of the paper", (2.75, 0.68), ([2], [bs.PRINTED_S[1]]), (2, 0.535), BRICK, 4.0)
    callout(a, f"low demand known: {low:.4f}", (1.0, 0.485), (beta, np.full(120, low)), (1.65, low), DARK, 0.7)
    key(fig, [line(LIMIT, r"$S(\beta)$, this program", 2.8), line(BRICK, r"$S_6(\beta)$ in the paper", 0, marker="o", ms=7.5), line(DARK, "low demand known", 1.2, DASH)], 3, 3.65, 4.75, columnspacing=1.2, handletextpad=0.5)

    for k, color in zip((1, 2, 3, 4), (ORANGE, YELLOW, GREEN, PURPLE)):
        b.semilogy(beta[1:], (level[k] - limit)[1:], color=color, lw=2.4)
    b.set(xlim=(0, 4.4), ylim=(1e-7, 1e-2), xlabel=r"belief $\beta$: probability of the low demand divided by that of the high demand", ylabel=r"$S_k(\beta)-S(\beta)$")
    b.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=9))
    b.grid(which="major", color="#E9ECEE", lw=0.7)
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
    for lam, color, pale in ((10, BRICK, "#F8D3CC"), (3, BLUE, "#C9E6F6")):
        S = bs.simulate(D, lambda l, k: l * L[k], lam)[0]
        ax.plot(t, S[:25].T, color=pale, lw=0.9, zorder=1)
        lo, mid[lam], hi = np.percentile(S, [5, 50, 95], axis=0)
        for q in (lo, hi):
            ax.plot(t, q, color=color, lw=1.1, ls=(0, (3, 2)), zorder=3)
        ax.plot(t, mid[lam], color=color, lw=2.8, zorder=4)
    known = bs.known_level(4.0)
    ax.axhline(known, color=DARK, lw=1.3, zorder=5)
    ax.set(xlim=(1, n), ylim=(0, 11), xlabel="period $n$", ylabel="base-stock level $S_n$", xticks=[1, 20, 40, 60, 80, 100, 120])
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
    callout(ax, r"first belief $\lambda=10$, $a=1$", (31, 9.3), (t, mid[10]), (2.4, 6.2), BRICK, 1.4)
    callout(ax, r"first belief $\lambda=3$, $a=1$", (31, 0.75), (t, mid[3]), (3, 3.1), BLUE, 1.4)
    callout(ax, f"demand known: $S={known:.4f}$", (88, 7.3), (t, np.full(n, known)), (80, known), DARK, 0.7)
    key(fig, [line(BRICK, r"median, $\lambda=10$", 2.8), line(BLUE, r"median, $\lambda=3$", 2.8), line("#7B8288", "5 and 95 percent", 1.1, (0, (3, 2))), line("#D9DDE0", "25 single paths each", 0.9),
              line(DARK, "demand known, mean 4", 1.3)], 3, 3.75, 0.68)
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
    ax.axhspan(-14, 0, color="#F4F5F6", zorder=0)
    ax.vlines(t, X, y, color=BRICK, lw=2.0, zorder=3)
    for k in range(n):
        ax.plot([t[k], t[k] + 1], [y[k], y[k] - D[k]], color=DARK, lw=1.4, zorder=4)
    ax.step(np.append(t, n + 1), np.append(S, S[-1]), where="post", color=BLUE, lw=2.0, zorder=5)
    ax.axhline(0, color=DARK, lw=0.9)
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
    callout(a, f"demand of {D[m - 1]:.1f} units", (21.5, -9.6), (np.linspace(t[m - 1], t[m - 1] + 1, 60), np.linspace(y[m - 1], y[m - 1] - D[m - 1], 60)), (26.6, -7.0), DARK, 0.8)
    a.text(1.5, -11.4, "backlog", fontsize=11.5, color="#7B8288", va="center")
    key(fig, [line(DARK, "inventory during the period", 1.4), line(BRICK, "order", 2.0), line(BLUE, "base-stock level", 2.0)], 3, 3.78, 4.93)

    xi = np.linspace(0, 0.6, 900)
    lam = 10 + np.r_[0, np.cumsum(D)]
    f = {m: gamma.pdf(xi, 1 + m, scale=1 / lam[m]) for m in (0, 5, 30, 199)}
    for m, color, width in ((0, "#BCC3C7", 1.8), (5, YELLOW, 2.0), (30, ORANGE, 2.0), (199, NAVY, 2.6)):
        b.plot(xi, f[m], color=color, lw=width)
    b.axvline(0.25, color=DARK, lw=1.2, ls=DASH)
    b.set(xlim=(0, 0.6), ylim=(0, 27), xlabel=r"rate $\xi$ of the demand (1/units)", ylabel="density of the belief (units)")
    b.set_title("(b) the belief about the rate, corrected by Bayes' rule", loc="left")
    callout(b, "first belief", (0.075, 13.5), (xi, f[0]), (0.045, 6.4), "#8A9095", 0.9)
    callout(b, "after 199 demands", (0.375, 21.5), (xi, f[199]), (0.243, 21.5), NAVY, 1.3)
    callout(b, "true rate 1/4", (0.40, 13.0), (np.full(200, 0.25), np.linspace(0, 27, 200)), (0.25, 10.5), DARK, 0.6)
    key(fig, [line("#BCC3C7", "first belief", 1.8), line(YELLOW, "after 5 demands", 2.0), line(ORANGE, "after 30 demands", 2.0), line(NAVY, "after 199 demands", 2.6), line(DARK, "true rate", 1.2, DASH)], 3, 3.78, 0.68)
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
