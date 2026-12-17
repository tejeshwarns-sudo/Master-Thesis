#!/usr/bin/env python3
"""Check the paper's large-scale channel approximations against the exact
field-response model (Sec. II-B/C), using the ray-traced paths:

  (16)  E_r |h_0,n(r)|^2           ~= ||u_0,n||^2          (spatial average over a grid)
  (19)  E_m |f_0,i(s_i, t_m)|^2    ~= ||sigma_0,i(s_i)||^2  (average over IRS elements)
  (21)  E_r |sum_m |f_m||g_m(r)||^2 (optimal IRS phases, per user position)
            vs.  T^2 M^4 kappa_0,i,n(s_i)                    (effective reflection gain)

  python validate_model.py [--channel data/channel.pkl] [--T 4]
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from irs_deploy.channel import ChannelData, prune_mask      # noqa: E402
from irs_deploy.raytracer import RayTracer                  # noqa: E402


def db(x):
    return 10 * np.log10(x)


def links(rt, tx, rx, prune):
    p = rt.trace(tx, rx[None])
    pw = np.abs(p["amp"]) ** 2
    m = prune_mask(p["rx"], pw, 1, prune)
    return {k: v[m] for k, v in p.items()}


def tile_layout(T):
    a = int(np.floor(np.sqrt(T)))
    while T % a:
        a -= 1
    return a, T // a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="data/channel.pkl")
    ap.add_argument("--T", type=int, default=4, help="tiles per IRS for check (21)")
    ap.add_argument("--n-grids", type=int, default=8)
    ap.add_argument("--n-irs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    cd = ChannelData.load(a.channel)
    cfg = cd.config()
    sc = cd.scene()
    rt = RayTracer(sc, cfg)
    lam, d = cfg.wavelength, cfg.grid_size
    bs = np.array([0, 0, cfg.bs_height])

    # dense sampling of a grid (local 2-D coordinates, eq. (5))
    g = np.linspace(-d / 2, d / 2, 201)
    X, Y = np.meshgrid(g, g)
    R = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)

    print("=== (16) BS -> grid: exact spatial average vs ||u||^2 ===")
    print(f"{'grid':>10s} {'L':>3s} {'||u||^2 (dB)':>13s} {'E|h|^2 (dB)':>12s} {'err (dB)':>9s}")
    tried = 0
    for n in rng.permutation(len(cd.D_idx)):
        rx = np.r_[cd.grid_xy[cd.D_idx[n]], cfg.rx_height]
        p = links(rt, bs, rx, cfg.path_prune_db)
        if len(p["amp"]) < 2:
            continue
        h = (np.exp(2j * np.pi * (R @ p["arr"].T) / lam) * p["amp"][None]).sum(1)
        u2 = np.sum(np.abs(p["amp"]) ** 2)
        e = np.mean(np.abs(h) ** 2)
        rc = tuple(int(v) for v in cd.grid_rc[cd.D_idx[n]])
        print(f"{str(rc):>10s} {len(p['amp']):3d} {db(u2):13.2f} {db(e):12.2f} {db(e / u2):9.3f}")
        tried += 1
        if tried >= a.n_grids:
            break

    print(f"\n=== (19) & (21) IRS with T={a.T} tiles ({a.T * cfg.M2} elements, lambda/2 spacing) ===")
    print(f"{'site':>5s} {'h':>4s} {'th':>5s} {'grid':>9s} {'L0':>3s} {'Lin':>3s} "
          f"{'(19) err dB':>11s} {'T^2M^4k (dB)':>12s} {'E opt (dB)':>10s} {'ratio dB':>9s}")
    ta, tb = tile_layout(a.T)
    M = int(round(np.sqrt(cfg.M2)))
    Ma, Mb = ta * M, tb * M
    ma, mb = np.meshgrid(np.arange(Ma), np.arange(Mb), indexing="ij")
    Delta = lam / 2
    rs = np.c_[rng.uniform(-d / 2, d / 2, (300, 2)), np.zeros(300)]
    shown = 0
    for i in rng.permutation(cd.kappa.shape[0]):
        j, k, n = np.unravel_index(np.argmax(cd.kappa[i]), cd.kappa[i].shape)
        if cd.kappa[i, j, k, n] <= 0:
            continue
        # pick a grid that is not the IRS's own grid
        order = np.argsort(-cd.kappa[i, j, k])
        n = next((q for q in order if q != cd.cand_grid[i] and cd.kappa[i, j, k, q] > 0), None)
        if n is None:
            continue
        nrm = np.r_[cd.normals[i, k], 0.0]
        ey = np.array([-nrm[1], nrm[0], 0.0]); ez = np.array([0, 0, 1.0])
        P = (ma.ravel()[:, None] * ey + mb.ravel()[:, None] * ez) * Delta        # element offsets
        irs = np.r_[cd.cand_xy[i], cd.heights[j]]
        # BS -> IRS, half-space
        p1 = links(rt, bs, irs, cfg.path_prune_db)
        f1 = p1["arr"][:, :2] @ nrm[:2] > 0
        sig, a1 = p1["amp"][f1], p1["arr"][f1]
        # IRS -> grid, half-space, x sqrt(2) amplitude
        rx = np.r_[cd.grid_xy[cd.D_idx[n]], cfg.rx_height]
        p2 = links(rt, irs, rx, cfg.path_prune_db)
        f2 = p2["dep"][:, :2] @ nrm[:2] > 0
        om = p2["amp"][f2] * np.sqrt(cfg.irs_halfspace_gain)
        d2, a2 = p2["dep"][f2], p2["arr"][f2]
        if len(sig) == 0 or len(om) == 0:
            continue
        f = (np.exp(2j * np.pi * (P @ a1.T) / lam) * sig[None]).sum(1)          # (Mi,)
        err19 = db(np.mean(np.abs(f) ** 2) / np.sum(np.abs(sig) ** 2))
        G = np.exp(2j * np.pi * (P @ d2.T) / lam) * om[None]                    # (Mi,L)
        g = G @ np.exp(2j * np.pi * (rs @ a2.T) / lam).T                       # (Mi,300)
        opt = np.mean(np.sum(np.abs(f)[:, None] * np.abs(g), 0) ** 2)
        model = a.T ** 2 * cfg.M2 ** 2 * cd.kappa[i, j, k, n]
        print(f"{i+1:5d} {cd.heights[j]:4.0f} {np.degrees(cd.orientations[k]):+5.0f} "
              f"{str(tuple(int(v) for v in cd.grid_rc[cd.D_idx[n]])):>9s} {len(sig):3d} {len(om):3d} {err19:11.3f} "
              f"{db(model):12.2f} {db(opt):10.2f} {db(opt / model):9.2f}")
        shown += 1
        if shown >= a.n_irs:
            break
    print("\nratio dB >= 0 means the effective-gain model (21) is conservative w.r.t. the\n"
          "per-position optimal passive beamforming gain (it equals it for single-path links).")


if __name__ == "__main__":
    main()
