#!/usr/bin/env python3
"""Step 1: build the propagation environment and the large-scale channel database.

  python build_environment.py                         # synthetic city (default, seed 5)
  python build_environment.py --seed 9 --out data/ch9.pkl
  python build_environment.py --geojson clementi.geojson --sw-lon 103.760 --sw-lat 1.309
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from irs_deploy.config import Config                       # noqa: E402
from irs_deploy.scene import synthetic_city, scene_from_geojson   # noqa: E402
from irs_deploy.channel import build_channel_data          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/channel.pkl")
    ap.add_argument("--seed", type=int, default=None, help="synthetic-city seed")
    ap.add_argument("--geojson", default=None, help="building footprints (e.g. OSM export)")
    ap.add_argument("--sw-lon", type=float, default=None)
    ap.add_argument("--sw-lat", type=float, default=None)
    ap.add_argument("--candidate-min-bs-gain-db", type=float, default=None,
                    help="BS->site gain threshold for candidate sites; use 'nan' to disable")
    ap.add_argument("--prune-db", type=float, default=None, help="path pruning window (paper: 6 dB)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    kw = {}
    if a.seed is not None:
        kw["seed"] = a.seed
    if a.candidate_min_bs_gain_db is not None:
        v = a.candidate_min_bs_gain_db
        kw["candidate_min_bs_gain_db"] = None if v != v else v
    if a.prune_db is not None:
        kw["path_prune_db"] = a.prune_db
    cfg = Config().replace(**kw)

    if a.geojson:
        sw = (a.sw_lon, a.sw_lat) if a.sw_lon is not None else None
        scene = scene_from_geojson(cfg, a.geojson, sw_lonlat=sw)
    else:
        scene = synthetic_city(cfg)
    print(f"scene: {len(scene.buildings)} buildings, {len(scene.w_p0)} walls, "
          f"{int(scene.grid_occupied.sum())} occupied grids, |N| = {len(scene.D_idx)} receiver grids in D")
    cd = build_channel_data(scene, cfg, workers=a.workers)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cd.save(a.out)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
