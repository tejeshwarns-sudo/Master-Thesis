"""
Simulation parameters (Section V of Fu, Zhu & Zhang, "Multi-IRS Enhanced Wireless
Coverage: Deployment Optimization Based on Large-Scale Channel Knowledge",
IEEE TWC, vol. 24, no. 11, Nov. 2025).

Every default below matches the paper unless marked  # [impl]  (an implementation
choice the paper leaves open).
"""
from dataclasses import dataclass, field, asdict
import json
import numpy as np


@dataclass
class Config:
    # ---------------- region / grids (Sec. V-A) ----------------
    region_size: float = 500.0          # full region D0: 500 m x 500 m
    grid_size: float = 10.0             # delta = 10 m  -> 50 x 50 = 2500 grids
    building_occupancy_height: float = 8.0   # grid centre higher than 8 m => building
    bs_grid: tuple = (28, 21)           # (row, col), 1-indexed, rows go south, cols go east
    subregion_rows: tuple = (1, 14)     # sub-region of interest D (inclusive)
    subregion_cols: tuple = (1, 16)

    # ---------------- radio ----------------
    fc: float = 2.8e9                   # carrier frequency
    pt_dbm: float = 30.0                # BS transmit power
    bs_height: float = 25.0
    rx_height: float = 1.5
    no_link_floor_dbm: float = -90.0    # beta_0,n shown as -90 dBm where no direct link

    # ---------------- ray tracer ----------------
    max_wall_reflections: int = 2       # [impl] paper's SBR: up to 8 refl + 2 diff (MATLAB)
    use_ground_reflection: bool = True  # [impl]
    use_edge_diffraction: bool = True   # [impl] single diffraction at vertical building edges
    path_prune_db: float = 6.0          # discard paths > 6 dB below strongest (paper)
    wall_eps_r: complex = 5.24 - 0.66j  # [impl] ITU-R P.2040 concrete @ 2.8 GHz
    ground_eps_r: complex = 5.24 - 0.66j
    irs_halfspace_gain: float = 2.0     # IRS->grid path gains scaled by 2 (3 dB) (paper)

    # ---------------- IRS (Sec. V-A) ----------------
    heights: tuple = (10.0, 15.0)                       # H_i
    orientations: tuple = (0.0, np.pi / 6, -np.pi / 6)  # O_i  (rad, w.r.t. facing the BS)
    M2: int = 256                       # elements per tile, M^2
    T_max: int = 25                     # T_0^max
    candidate_inset: float = 0.5        # [impl] move the farthest grid corner 0.5 m inwards
    candidate_min_bs_gain_db: float = -98.0  # [impl] "favourable" BS->site gain (footnote 2);
                                             #        None = pure connectivity rule

    # ---------------- cost / requirement ----------------
    c_site: float = 5.0                 # c_s,0
    c_tile: float = 1.0                 # c_h,0
    p_min_dbm: float = -68.0            # P^min
    eta0: float = 1.0                   # coverage target

    # ---------------- solver ----------------
    bb_time_limit: float = 600.0        # [impl] seconds per BB solve
    bb_mip_gap: float = 0.0             # 0 => prove optimality (if time allows)
    # ---------------- synthetic city [impl] ----------------
    seed: int = 5                       # synthetic city seed
    n_avenues: int = 1                  # diagonal avenues from BS towards D
    avenue_width: float = 22.0
    avenue_spacing: float = 60.0
    avenue_length: float = 230.0        # stops inside D -> partial coverage

    # ------------------------------------------------------------------
    @property
    def wavelength(self):
        return 299_792_458.0 / self.fc

    @property
    def pt_mw(self):
        return 10 ** (self.pt_dbm / 10)

    @property
    def p_min_mw(self):
        return 10 ** (self.p_min_dbm / 10)

    @property
    def n_grid(self):
        return int(round(self.region_size / self.grid_size))

    def replace(self, **kw):
        d = asdict(self)
        d.update(kw)
        return Config(**d)

    @staticmethod
    def from_json(txt):
        d = json.loads(txt)
        for k in ("wall_eps_r", "ground_eps_r"):
            if isinstance(d.get(k), list):
                d[k] = complex(*d[k])
        for k in ("bs_grid", "subregion_rows", "subregion_cols", "heights", "orientations"):
            if k in d:
                d[k] = tuple(d[k])
        return Config(**d)

    def to_json(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, complex):
                d[k] = [v.real, v.imag]
        return json.dumps(d, indent=2)
