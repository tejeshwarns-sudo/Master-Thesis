#!/usr/bin/env python3
"""Step 2: reproduce Sec. V of the paper.

  python run_experiments.py all                     # Figs. 3-7 + Table II
  python run_experiments.py fig5 --bb-time 1800
  python run_experiments.py single --eta0 0.95 --tmax 20 --cs 5   # one instance, all methods
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from irs_deploy.experiments import Runner, METHODS, OPTS     # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["all", "fig3", "fig4", "fig5", "fig6", "fig7", "table2", "single", "replot"])
    ap.add_argument("--channel", default="data/channel.pkl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bb-time", type=float, default=600, help="time limit per BB solve (s)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--plain-bb", action="store_true",
                    help="use the untightened ILP (P1) exactly as written in the paper")
    ap.add_argument("--eta0", type=float, default=1.0)
    ap.add_argument("--tmax", type=int, default=25)
    ap.add_argument("--cs", type=float, default=5.0)
    a = ap.parse_args()

    OPTS["tighten"] = not a.plain_bb
    r = Runner(a.channel, a.out, a.bb_time, a.methods)
    if a.what == "single":
        p = r.problem(eta0=a.eta0, T_max=a.tmax, c_site=a.cs)
        print(f"I0={p.I0}  N={p.N}  eta_min={p.eta_min:.3f}  eta_max={p.eta_max():.3f}")
        for m in a.methods:
            s = METHODS[m](p, a.eta0, a.bb_time); s.method = m
            print(s.summary())
            for i, j, k, t in zip(s.sites, s.j, s.k, s.T):
                print(f"      site {i+1:3d}: T={t:2d}  h={p.cd.heights[j]:g} m  "
                      f"theta={p.cd.orientations[k]*180/3.141592653589793:+.0f} deg")
        return
    todo = ["fig3", "fig4", "table2", "fig5", "fig6", "fig7"] if a.what == "all" else [a.what]
    for t in todo:
        print(f"===== {t} =====")
        getattr(r, t)()
    print(f"results in {a.out}/ (figures in {a.out}/figures/)")


if __name__ == "__main__":
    main()
