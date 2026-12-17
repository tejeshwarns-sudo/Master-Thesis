"""Reproduction of the numerical results in Sec. V (Figs. 3-7, Table II)."""
from __future__ import annotations
import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from .channel import ChannelData
from .optimize import (DeploymentProblem, solve_ilp, successive_refinement,
                       fixed_state, max_tile)
from . import plotting

OPTS = {"tighten": True}   # False => plain (P1) formulation for all BB solves
METHODS = {
    "BB": lambda p, e, tl: solve_ilp(p, e, time_limit=tl, tighten=OPTS["tighten"]),
    "Alg2": lambda p, e, tl: successive_refinement(p, e, bb_time_limit=tl),
    "Fixed-State": lambda p, e, tl: fixed_state(p, e, time_limit=tl, tighten=OPTS["tighten"]),
    "MaxTile": lambda p, e, tl: max_tile(p, e, time_limit=tl, tighten=OPTS["tighten"]),
}


def _sol_dict(s):
    return dict(cost=s.cost if np.isfinite(s.cost) else None, n_sites=len(s.sites),
                tiles=int(sum(s.T)), eta=s.eta, feasible=s.feasible, runtime=s.runtime,
                sites=[int(i) + 1 for i in s.sites], T=list(map(int, s.T)),
                height_idx=list(map(int, s.j)), orient_idx=list(map(int, s.k)),
                status=str(s.info.get("status", "")), mip_gap=s.info.get("mip_gap"))


class Runner:
    def __init__(self, channel_path, out_dir="results", bb_time_limit=600, methods=None, log=print):
        self.cd = ChannelData.load(channel_path)
        self.cfg0 = self.cd.config()
        self.out = out_dir
        os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
        self.tl = bb_time_limit
        self.methods = methods or list(METHODS)
        self.log = log

    def problem(self, **kw):
        return DeploymentProblem(self.cd, self.cfg0.replace(**kw))

    def _save(self, name, obj):
        with open(os.path.join(self.out, name), "w") as f:
            json.dump(obj, f, indent=1, default=float)

    def _fig(self, name):
        return os.path.join(self.out, "figures", name)

    # ------------------------------------------------------------------ Fig. 3
    def fig3(self):
        cd, cfg = self.cd, self.cfg0
        full = 10 * np.log10(cd.beta_full) + cfg.pt_dbm
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im = plotting.power_map(cd, full, ax[0], "full", vmin=-90, vmax=-35,
                                title="(a) BS average received power, full region $D_0$")
        fig.colorbar(im, ax=ax[0], label="Received Power (dBm)")
        prob = self.problem()
        im = plotting.power_map(cd, full, ax[1], "D", vmin=-90, vmax=-55,
                                title=f"(b) sub-region $D$: $\\eta_{{min}}$={prob.eta_min:.2f} "
                                      f"with $P^{{min}}$={cfg.p_min_dbm:g} dBm")
        fig.colorbar(im, ax=ax[1], label="Received Power (dBm)")
        fig.tight_layout(); fig.savefig(self._fig("fig3_beta_map.png"), dpi=150); plt.close(fig)
        info = dict(N=prob.N, I0=prob.I0, eta_min=prob.eta_min, eta_max=prob.eta_max())
        self._save("fig3_info.json", info)
        self.log(f"Fig.3: {info}")
        return info

    # ------------------------------------------------------------------ Fig. 4
    def fig4(self):
        cases = [("a", dict(eta0=1.0, T_max=25, c_site=5)),
                 ("b", dict(eta0=0.9, T_max=25, c_site=5)),
                 ("c", dict(eta0=1.0, T_max=16, c_site=5)),
                 ("d", dict(eta0=1.0, T_max=25, c_site=10))]
        fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
        res = {}
        for ax, (tag, kw) in zip(axes.ravel(), cases):
            p = self.problem(**kw)
            s = solve_ilp(p, kw["eta0"], time_limit=self.tl, tighten=OPTS["tighten"])
            s.method = "BB"
            res[tag] = dict(params=kw, **_sol_dict(s))
            self.log(f"Fig.4({tag}) {kw}: {s.summary()}")
            im = plotting.deployment_map(
                p, s, ax, f"({tag}) $\\eta_0$={kw['eta0']}, $T_0^{{max}}$={kw['T_max']}, "
                          f"$c_{{s,0}}$={kw['c_site']}: {len(s.sites)} IRSs, {sum(s.T)} tiles, c={s.cost:g}")
        fig.colorbar(im, ax=axes, label="Effective channel power $\\bar P_n$ (dBm)", shrink=0.6)
        fig.text(0.01, 0.005, "white bar: h=10 m, grey bar: h=15 m, magenta arrow: IRS normal, "
                 "x: grid in outage", fontsize=8)
        fig.savefig(self._fig("fig4_deployments.png"), dpi=150); plt.close(fig)
        self._save("fig4.json", res)
        return res

    # ------------------------------------------------------------------ sweeps
    def _sweep(self, name, xs, kw_of_x, xlabel, eta0_of_x):
        results = {m: [] for m in self.methods}
        raw = []
        for x in xs:
            kw = kw_of_x(x)
            p = self.problem(**kw)
            e = eta0_of_x(x)
            row = dict(x=x, params=kw)
            for m in self.methods:
                s = METHODS[m](p, e, self.tl)
                s.method = m
                results[m].append(s.cost if s.feasible else np.nan)
                row[m] = _sol_dict(s)
                self.log(f"{name} x={x}: {s.summary()}")
            raw.append(row)
            self._save(f"{name}.json", raw)
        return results, raw

    def fig5(self, etas=(0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)):
        r, raw = self._sweep("fig5", list(etas), lambda x: dict(eta0=x, T_max=25, c_site=5),
                             "eta0", lambda x: x)
        plotting.cost_curves(etas, r, "Coverage Rate Target, $\\eta_0$", self._fig("fig5_cost_vs_eta.png"),
                             "$c_{s,0}$=5, $T^{max}$=25")
        return raw

    def fig6(self, tmaxs=(14, 16, 18, 20, 22, 24, 26)):
        r, raw = self._sweep("fig6", list(tmaxs), lambda x: dict(eta0=1.0, T_max=int(x), c_site=5),
                             "Tmax", lambda x: 1.0)
        plotting.cost_curves(tmaxs, r, "Maximum number of Tiles Per IRS, $T_0^{max}$",
                             self._fig("fig6_cost_vs_tmax.png"), "$\\eta_0$=1, $c_{s,0}$=5")
        return raw

    def fig7(self, ratios=(0, 2, 4, 6, 8, 10)):
        r, raw = self._sweep("fig7", list(ratios), lambda x: dict(eta0=1.0, T_max=25, c_site=float(x)),
                             "cs/ch", lambda x: 1.0)
        plotting.cost_curves(ratios, r, "Cost Ratio, $c_{s,0}/c_{h,0}$", self._fig("fig7_cost_vs_ratio.png"),
                             "$\\eta_0$=1, $T^{max}$=25")
        return raw

    # ------------------------------------------------------------------ Table II
    def table2(self):
        cases = [dict(eta0=1.0, T_max=25), dict(eta0=0.9, T_max=25), dict(eta0=1.0, T_max=16)]
        rows = []
        for kw in cases:
            p = self.problem(**kw)
            bb = solve_ilp(p, kw["eta0"], time_limit=self.tl, tighten=OPTS["tighten"])
            a2 = successive_refinement(p, kw["eta0"], bb_time_limit=self.tl)
            rows.append(dict(params=kw, BB_time=bb.runtime, BB_cost=bb.cost, BB_status=str(bb.info.get("status")),
                             Alg2_time=a2.runtime, Alg2_cost=a2.cost))
            self.log(f"Table II {kw}: BB {bb.runtime:.2f}s (c={bb.cost})  Alg2 {a2.runtime:.2f}s (c={a2.cost})")
        self._save("table2.json", rows)
        with open(os.path.join(self.out, "table2.md"), "w") as f:
            f.write("| case | BB time (s) | BB cost | Alg. 2 time (s) | Alg. 2 cost |\n|---|---|---|---|---|\n")
            for r in rows:
                k = r["params"]
                f.write(f"| eta0={k['eta0']}, Tmax={k['T_max']} | {r['BB_time']:.2f} | {r['BB_cost']:g} | "
                        f"{r['Alg2_time']:.2f} | {r['Alg2_cost']:g} |\n")
        return rows

    # ------------------------------------------------------------------ replot
    def replot(self):
        """Redraw Figs. 5-7 from the saved JSON (no re-solving)."""
        spec = {"fig5": ("Coverage Rate Target, $\\eta_0$", "fig5_cost_vs_eta.png", "$c_{s,0}$=5, $T^{max}$=25"),
                "fig6": ("Maximum number of Tiles Per IRS, $T_0^{max}$", "fig6_cost_vs_tmax.png", "$\\eta_0$=1, $c_{s,0}$=5"),
                "fig7": ("Cost Ratio, $c_{s,0}/c_{h,0}$", "fig7_cost_vs_ratio.png", "$\\eta_0$=1, $T^{max}$=25")}
        for name, (xl, fn, tt) in spec.items():
            path = os.path.join(self.out, f"{name}.json")
            if not os.path.exists(path):
                continue
            raw = json.load(open(path))
            xs = [r["x"] for r in raw]
            res = {m: [r[m]["cost"] if r[m]["feasible"] else None for r in raw]
                   for m in self.methods if m in raw[0]}
            plotting.cost_curves(xs, res, xl, self._fig(fn), tt)

