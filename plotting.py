"""Figures in the style of the paper (Figs. 3-7)."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

STYLE = {
    "BB":          dict(color="#1f5fbf", marker="o", ls="--", label="Optimal Deployment by BB"),
    "Alg2":        dict(color="#d0352b", marker="s", ls="-",  label="Suboptimal Deployment by Alg. 2"),
    "Fixed-State": dict(color="#e8a317", marker="^", ls="-",  label="Fixed-State Deployment"),
    "MaxTile":     dict(color="#7b2d8e", marker="o", ls="--", label="MaxTile Deployment", mfc="none"),
}


def _to_grid_coords(cd, xy):
    cfg = cd.config()
    X = xy[..., 0] + cd.bs_map[0]
    Y = xy[..., 1] + cd.bs_map[1]
    return X / cfg.grid_size + 0.5, (cfg.region_size - Y) / cfg.grid_size + 0.5   # col, row


def power_map(cd, values_dbm_full, ax, region="full", vmin=None, vmax=None, title=None):
    cfg = cd.config()
    n = cfg.n_grid
    img = np.array(values_dbm_full, float).reshape(n, n)
    img[cd.occupied.reshape(n, n)] = np.nan
    cmap = matplotlib.colormaps["jet"].copy()
    cmap.set_bad("black")
    if region == "D":
        r0, r1 = cfg.subregion_rows; c0, c1 = cfg.subregion_cols
        sub = img[r0 - 1:r1, c0 - 1:c1]
        im = ax.imshow(sub, cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[c0 - 0.5, c1 + 0.5, r1 + 0.5, r0 - 0.5])
    else:
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=[0.5, n + 0.5, n + 0.5, 0.5])
        r0, r1 = cfg.subregion_rows; c0, c1 = cfg.subregion_cols
        ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
                                   fill=False, ec="white", lw=2, ls="--"))
        br, bc = cfg.bs_grid
        ax.plot(bc, br, marker="^", color="white", mec="k", ms=11)
        ax.text(bc + 1, br - 1, "BS", color="white", fontsize=11, weight="bold")
    ax.set_xlabel("Column index (east →)")
    ax.set_ylabel("Row index (south →)")
    if title:
        ax.set_title(title, fontsize=10)
    return im


def deployment_map(prob, sol, ax, title=None):
    cd, cfg = prob.cd, prob.cfg
    P = prob.power(sol)
    full = np.full(len(cd.grid_xy), np.nan)
    full[cd.D_idx] = 10 * np.log10(P)
    im = power_map(cd, full, ax, region="D", vmin=cfg.p_min_dbm - 20, vmax=cfg.p_min_dbm + 25)
    # outage grids
    col, row = _to_grid_coords(cd, cd.grid_xy[cd.D_idx])
    out = P < prob.pmin * (1 - 1e-9)
    ax.plot(col[out], row[out], "x", color="w", ms=5, mew=1.2)
    for i, j, k, t in zip(sol.sites, sol.j, sol.k, sol.T):
        c, r = _to_grid_coords(cd, cd.cand_xy[i])
        nrm = cd.normals[i, k]
        # IRS drawn as a bar perpendicular to its normal; normal in grid coords: (nx, -ny)
        nv = np.array([nrm[0], -nrm[1]])
        tv = np.array([-nv[1], nv[0]])
        L = 0.25 + 0.03 * t
        h = cd.heights[j]
        ax.plot([c - tv[0] * L, c + tv[0] * L], [r - tv[1] * L, r + tv[1] * L],
                color="white" if h == min(cd.heights) else "0.6", lw=5, solid_capstyle="butt",
                path_effects=[matplotlib.patheffects.withStroke(linewidth=7, foreground="k")])
        ax.annotate("", xy=(c + nv[0] * 1.3, r + nv[1] * 1.3), xytext=(c, r),
                    arrowprops=dict(arrowstyle="->", color="magenta", lw=1.8))
        ax.text(c + 0.3, r - 0.45, f"$T_{{{i+1}}}$={t}", color="white", fontsize=8, weight="bold",
                path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="k")])
    if title:
        ax.set_title(title, fontsize=9)
    return im


def cost_curves(x, results, xlabel, fname, title=None):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    Y = {m: np.array([np.nan if (v is None or not np.isfinite(v)) else v for v in ys], float)
         for m, ys in results.items()}
    maxes = {m: np.nanmax(y) if np.isfinite(y).any() else np.nan for m, y in Y.items()}
    finite = [v for v in maxes.values() if np.isfinite(v)]
    cap = None
    if len(finite) >= 2:
        ref = sorted(finite)[-2]
        if max(finite) > 2.5 * ref:
            cap = 1.35 * ref                 # keep the interesting range readable
    for m, y in Y.items():
        st = STYLE.get(m, dict(label=m))
        yy = y if cap is None else np.minimum(y, cap)
        ax.plot(x, yy, **st)
        if cap is not None:
            for xi, yi in zip(x, y):
                if np.isfinite(yi) and yi > cap:
                    ax.annotate(f"{yi:g}\n(off-scale)", (xi, cap), textcoords="offset points",
                                xytext=(-8, -26), fontsize=7, color=st.get("color", "k"), ha="right")
    if cap is not None:
        ax.set_ylim(top=cap * 1.04)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized IRS Deployment Cost, $c$")
    ax.grid(True, ls=":")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


import matplotlib.patheffects  # noqa: E402  (used above)
