"""
Propagation environment: buildings (vertical polygon prisms), the 10 m grid system,
the BS, the sub-region of interest D and the candidate IRS sites.

Coordinate conventions
----------------------
* "map" frame  : X east, Y north, origin at the south-west corner of D0 (0..500 m).
* "global" frame (paper, Fig. 1): origin O at the BS (x east, y north, z up).
* grids are indexed (row, col), 1-based, row 1 = northernmost, col 1 = westernmost,
  exactly as in Fig. 3 of the paper ("referenced from (1,1) in the north-west corner,
  positive coordinates extending eastward and southward").

Two ways to build a scene:
* `synthetic_city(cfg)`        – seeded Manhattan-like city (default; no downloads)
* `scene_from_geojson(path,..)` – real building footprints, e.g. an OpenStreetMap
                                  export of Clementi, Singapore (as used in the paper)
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
import numpy as np
from matplotlib.path import Path

from .config import Config


# ----------------------------------------------------------------------------
@dataclass
class Building:
    poly: np.ndarray      # (K,2) CCW footprint in GLOBAL frame
    height: float


class Scene:
    def __init__(self, cfg: Config, buildings_map: list[tuple[np.ndarray, float]]):
        """buildings_map: list of (polygon in MAP frame (K,2), height)."""
        self.cfg = cfg
        n = cfg.n_grid
        d = cfg.grid_size
        br, bc = cfg.bs_grid
        self.bs_map = np.array([(bc - 0.5) * d, cfg.region_size - (br - 0.5) * d])
        self.buildings: list[Building] = []
        for poly, h in buildings_map:
            p = np.asarray(poly, float) - self.bs_map
            if _signed_area(p) < 0:
                p = p[::-1]
            self.buildings.append(Building(p, float(h)))
        self._build_walls()
        self._build_grids()

    # ------------------------------------------------------------------ walls
    def _build_walls(self):
        P0, P1, H, NRM, BID, CORN, CORN_H = [], [], [], [], [], [], []
        for b_id, b in enumerate(self.buildings):
            p = b.poly
            K = len(p)
            for k in range(K):
                a, c = p[k], p[(k + 1) % K]
                e = c - a
                L = np.hypot(*e)
                if L < 1e-6:
                    continue
                P0.append(a); P1.append(c); H.append(b.height)
                NRM.append(np.array([e[1], -e[0]]) / L)   # outward for CCW polygon
                BID.append(b_id)
                # convex corner at vertex c?
                f = p[(k + 2) % K] - c
                if e[0] * f[1] - e[1] * f[0] > 1e-9:
                    CORN.append(c); CORN_H.append(b.height)
        self.w_p0 = np.array(P0); self.w_p1 = np.array(P1)
        self.w_h = np.array(H); self.w_n = np.array(NRM); self.w_bid = np.array(BID)
        self.corners = np.array(CORN).reshape(-1, 2)
        self.corner_h = np.array(CORN_H)
        self._paths = [Path(b.poly) for b in self.buildings]

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        """Building height at points (P,2) (0 if open ground)."""
        xy = np.atleast_2d(xy)
        h = np.zeros(len(xy))
        for b, pth in zip(self.buildings, self._paths):
            inside = pth.contains_points(xy)
            h[inside] = np.maximum(h[inside], b.height)
        return h

    # ------------------------------------------------------------------ grids
    def _build_grids(self):
        cfg = self.cfg
        n, d = cfg.n_grid, cfg.grid_size
        rows, cols = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
        X = (cols - 0.5) * d
        Y = cfg.region_size - (rows - 0.5) * d
        self.grid_rc = np.stack([rows.ravel(), cols.ravel()], 1)            # (2500,2)
        self.grid_xy = np.stack([X.ravel(), Y.ravel()], 1) - self.bs_map   # global
        self.grid_h = self.height_at(self.grid_xy)
        self.grid_occupied = self.grid_h > cfg.building_occupancy_height
        r0, r1 = cfg.subregion_rows
        c0, c1 = cfg.subregion_cols
        in_D = ((self.grid_rc[:, 0] >= r0) & (self.grid_rc[:, 0] <= r1) &
                (self.grid_rc[:, 1] >= c0) & (self.grid_rc[:, 1] <= c1))
        self.D_idx = np.where(in_D & ~self.grid_occupied)[0]   # receiver grids N
        self.outdoor_idx = np.where(~self.grid_occupied)[0]

    def grid_index(self, row, col):
        return (row - 1) * self.cfg.n_grid + (col - 1)

    def candidate_points(self):
        """Farthest-from-BS location in every receiver grid of D (Sec. V-A),
        pulled `candidate_inset` metres towards the grid centre."""
        d = self.cfg.grid_size / 2
        offs = np.array([[-d, -d], [-d, d], [d, -d], [d, d]])
        pts = []
        for g in self.D_idx:
            c = self.grid_xy[g]
            corners = c + offs
            far = corners[np.argmax(np.hypot(*corners.T))]
            v = c - far
            pts.append(far + v / np.linalg.norm(v) * self.cfg.candidate_inset * math.sqrt(2))
        return np.array(pts)


def _signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


# ----------------------------------------------------------------------------
def _rect(x0, y0, x1, y1, angle=0.0):
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - c
    if angle:
        R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        pts = pts @ R.T
    return pts + c


def synthetic_city(cfg: Config) -> Scene:
    """Seeded dense urban layout loosely mimicking a public-housing estate:
    irregular street grid, slab/point blocks of 12-55 m, some open plots."""
    rng = np.random.default_rng(cfg.seed)
    S = cfg.region_size

    def street_lines():
        xs, x = [], rng.uniform(15, 40)
        while x < S - 20:
            w = rng.uniform(12, 22)
            xs.append((x, x + w))
            x += w + rng.uniform(55, 100)
        return xs

    vstreets, hstreets = street_lines(), street_lines()
    xb = [0.0] + [v for s in vstreets for v in s] + [S]
    yb = [0.0] + [v for s in hstreets for v in s] + [S]
    xblocks = [(xb[i], xb[i + 1]) for i in range(0, len(xb), 2)]
    yblocks = [(yb[i], yb[i + 1]) for i in range(0, len(yb), 2)]

    buildings = []
    for (bx0, bx1) in xblocks:
        for (by0, by1) in yblocks:
            if rng.random() < 0.12:          # park / open space
                continue
            W, Hh = bx1 - bx0, by1 - by0
            horizontal = rng.random() < 0.5   # slab orientation
            n_slabs = rng.integers(1, 4)
            span = Hh if horizontal else W
            cuts = np.sort(rng.uniform(0, 1, n_slabs - 1)) if n_slabs > 1 else np.array([])
            edges = np.concatenate([[0], cuts, [1]]) * span
            for a, b in zip(edges[:-1], edges[1:]):
                if b - a < 14:
                    continue
                gap_a, gap_b = rng.uniform(3, 9), rng.uniform(3, 9)
                side_a, side_b = rng.uniform(4, 10), rng.uniform(4, 10)
                if horizontal:
                    x0, x1 = bx0 + side_a, bx1 - side_b
                    y0, y1 = by0 + a + gap_a, by0 + b - gap_b
                else:
                    x0, x1 = bx0 + a + gap_a, bx0 + b - gap_b
                    y0, y1 = by0 + side_a, by1 - side_b
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                h = float(rng.choice([rng.uniform(12, 25), rng.uniform(30, 55)], p=[0.45, 0.55]))
                ang = 0.0
                if rng.random() < 0.15:      # a few rotated point blocks
                    ang = rng.uniform(-0.3, 0.3)
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    s = 0.7
                    x0, x1 = cx - s * (cx - x0), cx + s * (x1 - cx)
                    y0, y1 = cy - s * (cy - y0), cy + s * (y1 - cy)
                buildings.append((_rect(x0, y0, x1, y1, ang), h))

    # keep the BS grid and its immediate surroundings free of buildings
    br, bc = cfg.bs_grid
    d = cfg.grid_size
    bs = np.array([(bc - 0.5) * d, S - (br - 0.5) * d])
    buildings = [(p, h) for p, h in buildings
                 if not Path(p).contains_point(bs) and
                 np.min(np.hypot(*(p - bs).T)) > 4]

    # diagonal avenue(s) from the BS towards the sub-region (Clementi has diagonal
    # roads giving the BS partial LoS into D); buildings touching them are removed
    r0, r1 = cfg.subregion_rows
    c0, c1 = cfg.subregion_cols
    Dc = np.array([((c0 + c1) / 2 - 0.5) * d, S - ((r0 + r1) / 2 - 0.5) * d])
    for k in range(cfg.n_avenues):
        tgt = Dc + np.array([1, -1]) * (k - (cfg.n_avenues - 1) / 2) * cfg.avenue_spacing
        u = (tgt - bs) / np.linalg.norm(tgt - bs)
        nrm = np.array([-u[1], u[0]])

        a, b = np.meshgrid(np.arange(0, cfg.avenue_length, 2.0),
                           np.linspace(-cfg.avenue_width / 2, cfg.avenue_width / 2, 7))
        samples = bs + a.reshape(-1, 1) * u + b.reshape(-1, 1) * nrm
        buildings = [(p, h) for p, h in buildings if not Path(p).contains_points(samples).any()]
    return Scene(cfg, buildings)


# ----------------------------------------------------------------------------
def scene_from_geojson(cfg: Config, path: str, sw_lonlat: tuple | None = None,
                       default_height: float = 15.0, level_height: float = 3.0) -> Scene:
    """Load building footprints from a GeoJSON FeatureCollection.

    * If `sw_lonlat=(lon, lat)` is given, coordinates are treated as WGS-84 lon/lat
      and projected (local equirectangular) so that this point is the SW corner of D0.
    * Otherwise coordinates are assumed to already be metres in the map frame.
    Height: properties 'height' (m) or 'building:levels' * level_height, else default.

    Example (real Clementi scene as in the paper): export buildings from
    https://overpass-turbo.eu for a 500 m x 500 m box and pass its SW corner.
    """
    with open(path) as f:
        gj = json.load(f)
    R = 6_378_137.0
    out = []
    for feat in gj["features"]:
        g = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        h = default_height
        try:
            if "height" in props and props["height"] not in (None, ""):
                h = float(str(props["height"]).split()[0])
            elif "building:levels" in props:
                h = float(props["building:levels"]) * level_height
        except ValueError:
            pass
        polys = []
        if g.get("type") == "Polygon":
            polys = [g["coordinates"][0]]
        elif g.get("type") == "MultiPolygon":
            polys = [pp[0] for pp in g["coordinates"]]
        for ring in polys:
            p = np.asarray(ring, float)[:, :2]
            if np.allclose(p[0], p[-1]):
                p = p[:-1]
            if sw_lonlat is not None:
                lon0, lat0 = sw_lonlat
                x = np.radians(p[:, 0] - lon0) * R * math.cos(math.radians(lat0))
                y = np.radians(p[:, 1] - lat0) * R
                p = np.stack([x, y], 1)
            if len(p) >= 3:
                out.append((p, h))
    return Scene(cfg, out)
