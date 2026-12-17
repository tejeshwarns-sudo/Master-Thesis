"""
Large-scale channel knowledge (Sec. II-C and Sec. V-A of the paper).

Produces, from ray-traced PRVs:
  beta[n]          = ||u_0,n||^2                       (16)  BS -> grid n
  sigma2[i,j,k]    = ||sigma_0,i(s_i)||^2, L0[i,j,k]   (19)  BS -> IRS i (height j, orient. k)
  omega2[i,j,k,n]  = ||omega_i,n(s_i)||^2, Lin[...]    (20)  IRS i -> grid n
  kappa[i,j,k,n]   = sigma2*omega2 / (L0*Lin)          (21)
All as linear *power gains* (no Tx power).  The cascaded average power is
  |h~_0,n(s_i,T_i)|^2 = T_i^2 M^4 kappa_0,i,n(s_i).

IRS emulation (as in the paper): the IRS is an isotropic antenna at (x_i, y_i, h);
for orientation theta only rays arriving on / departing from the reflective
half-space are kept; IRS->grid path gains are scaled by 2 (3 dB).
"""
from __future__ import annotations
import pickle
import time
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .config import Config
from .raytracer import RayTracer


@dataclass
class ChannelData:
    cfg_json: str
    heights: np.ndarray            # (J,)
    orientations: np.ndarray       # (K,)
    D_idx: np.ndarray              # (N,) global grid indices of receiver grids
    beta: np.ndarray               # (N,)
    beta_full: np.ndarray          # (2500,) for maps (nan on buildings)
    cand_xy: np.ndarray            # (I,2)
    cand_grid: np.ndarray          # (I,) index into D_idx of the hosting grid
    normals: np.ndarray            # (I,K,2)
    sigma2: np.ndarray             # (I,J,K)
    L0: np.ndarray                 # (I,J,K)
    omega2: np.ndarray             # (I,J,K,N)
    Lin: np.ndarray                # (I,J,K,N)
    kappa: np.ndarray              # (I,J,K,N)
    grid_rc: np.ndarray
    grid_xy: np.ndarray
    occupied: np.ndarray
    buildings: list = field(default_factory=list)   # [(poly in MAP frame, h)]
    bs_map: np.ndarray = None                       # BS position in map frame
    build_time: float = 0.0

    def config(self) -> Config:
        return Config.from_json(self.cfg_json)

    def scene(self):
        from .scene import Scene
        return Scene(self.config(), self.buildings)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "ChannelData":
        with open(path, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------
def prune_mask(rx_idx, power, n_rx, prune_db):
    """Keep paths within `prune_db` of the strongest path of the same link."""
    if prune_db is None or len(power) == 0:
        return np.ones(len(power), bool)
    mx = np.zeros(n_rx)
    np.maximum.at(mx, rx_idx, power)
    return power >= mx[rx_idx] * 10 ** (-prune_db / 10)


def irs_normal(w_xy, theta):
    """eq. (2): n_i(theta) = Rz(theta) * (-w_i/||w_i||), horizontal (x,y) part."""
    v = -np.asarray(w_xy, float) / np.linalg.norm(w_xy)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# worker globals (for multiprocessing)
_G = {}


def _init_worker(scene, cfg):
    _G["rt"] = RayTracer(scene, cfg)
    _G["cfg"] = cfg


def _trace_irs_to_grids(args):
    tx, rx = args
    p = _G["rt"].trace(tx, rx)
    return {k: p[k] for k in ("rx", "amp", "dep")}


def build_channel_data(scene, cfg: Config, workers: int = 2, verbose=True) -> ChannelData:
    t0 = time.time()
    rt = RayTracer(scene, cfg)
    J, K = len(cfg.heights), len(cfg.orientations)
    bs = np.array([0.0, 0.0, cfg.bs_height])
    prune = cfg.path_prune_db

    # ---- BS -> all outdoor grids (beta), eq. (16)
    out_idx = scene.outdoor_idx
    rx_all = np.c_[scene.grid_xy[out_idx], np.full(len(out_idx), cfg.rx_height)]
    p = rt.trace(bs, rx_all)
    pw = np.abs(p["amp"]) ** 2
    m = prune_mask(p["rx"], pw, len(rx_all), prune)
    b_out = np.bincount(p["rx"][m], pw[m], minlength=len(rx_all))
    floor = 10 ** ((cfg.no_link_floor_dbm - cfg.pt_dbm) / 10)
    b_out = np.where(b_out > 0, b_out, floor)
    beta_full = np.full(len(scene.grid_xy), np.nan)
    beta_full[out_idx] = b_out
    D_idx = scene.D_idx
    beta = beta_full[D_idx]
    N = len(D_idx)
    if verbose:
        print(f"[channel] BS->grids traced ({time.time()-t0:.1f}s); N={N}, "
              f"eta_min={np.mean(beta*cfg.pt_mw >= cfg.p_min_mw):.3f}")

    # ---- candidate sites (farthest point of every receiver grid)
    cand_all = scene.candidate_points()                  # (N,2)
    normals_all = np.array([[irs_normal(c, th) for th in cfg.orientations] for c in cand_all])

    # ---- BS -> candidate (all heights), eq. (19)
    rx_c = np.concatenate([np.c_[cand_all, np.full(N, h)] for h in cfg.heights])
    p = rt.trace(bs, rx_c)
    pw = np.abs(p["amp"]) ** 2
    m = prune_mask(p["rx"], pw, len(rx_c), prune)
    sig2 = np.zeros((N, J, K)); L0 = np.zeros((N, J, K), int)
    ci, hj = p["rx"] % N, p["rx"] // N
    for k in range(K):
        front = np.einsum("pk,pk->p", p["arr"][:, :2], normals_all[ci, k]) > 0
        sel = m & front
        np.add.at(sig2[:, :, k], (ci[sel], hj[sel]), pw[sel])
        np.add.at(L0[:, :, k], (ci[sel], hj[sel]), 1)
    ok = L0.reshape(N, -1).max(1) > 0
    if cfg.candidate_min_bs_gain_db is not None:
        ok &= 10 * np.log10(sig2.reshape(N, -1).max(1) + 1e-300) >= cfg.candidate_min_bs_gain_db
    keep = np.where(ok)[0]
    I = len(keep)
    if verbose:
        print(f"[channel] candidate IRS sites I0 = {I} (of {N} receiver grids)")

    # ---- IRS -> grids, eq. (20)
    rx_g = np.c_[scene.grid_xy[D_idx], np.full(N, cfg.rx_height)]
    jobs = [(np.array([*cand_all[i], h]), rx_g) for i in keep for h in cfg.heights]
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(scene, cfg)) as ex:
            res = list(ex.map(_trace_irs_to_grids, jobs, chunksize=4))
    else:
        _init_worker(scene, cfg)
        res = [_trace_irs_to_grids(j) for j in jobs]
    om2 = np.zeros((I, J, K, N)); Lin = np.zeros((I, J, K, N), int)
    for q, r in enumerate(res):
        ii, jj = divmod(q, J)
        pw = np.abs(r["amp"]) ** 2 * cfg.irs_halfspace_gain
        m = prune_mask(r["rx"], pw, N, prune)
        for k in range(K):
            front = r["dep"][:, :2] @ normals_all[keep[ii], k] > 0
            sel = m & front
            om2[ii, jj, k] = np.bincount(r["rx"][sel], pw[sel], minlength=N)
            Lin[ii, jj, k] = np.bincount(r["rx"][sel], minlength=N)
    sig2, L0 = sig2[keep], L0[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = sig2[..., None] * om2 / (L0[..., None] * Lin)
    kappa = np.nan_to_num(kappa, nan=0.0, posinf=0.0)
    if verbose:
        print(f"[channel] done in {time.time()-t0:.1f}s")
    return ChannelData(
        cfg_json=cfg.to_json(), heights=np.array(cfg.heights), orientations=np.array(cfg.orientations),
        D_idx=D_idx, beta=beta, beta_full=beta_full, cand_xy=cand_all[keep], cand_grid=keep,
        normals=normals_all[keep], sigma2=sig2, L0=L0, omega2=om2, Lin=Lin, kappa=kappa,
        grid_rc=scene.grid_rc, grid_xy=scene.grid_xy, occupied=scene.grid_occupied,
        buildings=[(b.poly + scene.bs_map, b.height) for b in scene.buildings],
        bs_map=scene.bs_map, build_time=time.time() - t0)
