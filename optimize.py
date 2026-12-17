"""
Multi-IRS deployment optimisation (Sec. III & IV of the paper).

  (P0)  min_{I,S,T}  c(I,T) = c_s|I| + c_h sum_i T_i                         (22)
        s.t.         eta(I,S,T) >= eta0,  s_i in H_i x O_i,  T_i <= T_max     (25)
        P_n = beta_n + sum_i T_i^2 M^4 kappa_i,n(s_i)                         (23)

Solvers
  * solve_ilp(...)            : (P1)/(P2.3) ILP, branch-and-bound (HiGHS)       Sec. IV-A
  * sequential_deployment(...) : Algorithm 1 for (P2)                          Sec. IV-B-1
  * successive_refinement(...) : Algorithm 2 for (P0)                          Sec. IV-B-2
  * fixed_state(...), max_tile(...) : benchmarks of Sec. V-A
All powers are handled in mW (received power = Pt x gain).
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

try:
    import highspy
    _HAVE_HIGHSPY = True
except ImportError:          # scipy.optimize.milp (also HiGHS B&B) is used instead
    _HAVE_HIGHSPY = False

from .channel import ChannelData
from .config import Config


# ============================================================================
@dataclass
class Solution:
    sites: list = field(default_factory=list)      # candidate indices (into I0)
    j: list = field(default_factory=list)          # height index per site
    k: list = field(default_factory=list)          # orientation index per site
    T: list = field(default_factory=list)          # tile number per site
    cost: float = math.inf
    eta: float = 0.0
    feasible: bool = False
    runtime: float = 0.0
    method: str = ""
    info: dict = field(default_factory=dict)

    def summary(self, prob=None):
        s = (f"{self.method:>22s}: cost={self.cost:7.2f}  |I|={len(self.sites):2d}  "
             f"tiles={int(sum(self.T)):3d}  eta={self.eta:.3f}  feasible={self.feasible}  "
             f"time={self.runtime:8.2f}s")
        if self.info.get("mip_gap") not in (None, 0):
            s += f"  gap={self.info['mip_gap']:.3g}"
        if self.info.get("status"):
            s += f"  [{self.info['status']}]"
        return s


class DeploymentProblem:
    def __init__(self, cd: ChannelData, cfg: Config):
        self.cd, self.cfg = cd, cfg
        self.pmin = cfg.p_min_mw
        self.B = cfg.pt_mw * cd.beta                                  # (N,)
        # per-tile-squared received power  K[i,j,k,n] = Pt M^4 kappa
        self.K = cfg.pt_mw * float(cfg.M2) ** 2 * cd.kappa            # (I,J,K,N)
        self.I0, self.J, self.Ko, self.N = self.K.shape
        self.Tmax = cfg.T_max
        self.cs, self.ch = cfg.c_site, cfg.c_tile
        self.covered0 = self.B >= self.pmin
        self.eta_min = self.covered0.mean()

    # ------------------------------------------------------------------
    def need(self, eta0):
        return int(math.ceil(eta0 * self.N - 1e-9))

    def power(self, sol: Solution):
        P = self.B.copy()
        for i, j, k, t in zip(sol.sites, sol.j, sol.k, sol.T):
            P += t * t * self.K[i, j, k]
        return P

    def evaluate(self, sol: Solution, eta0):
        sol.eta = float(np.mean(self.power(sol) >= self.pmin * (1 - 1e-9)))
        sol.cost = self.cs * len(sol.sites) + self.ch * float(sum(sol.T))
        sol.feasible = sol.eta * self.N >= self.need(eta0) - 1e-9
        if not sol.feasible:
            sol.cost = math.inf if not sol.sites else sol.cost
        return sol

    def eta_max(self, sites=None, T=None):
        sites = np.arange(self.I0) if sites is None else np.asarray(sites)
        T = self.Tmax if T is None else T
        best = self.B + (T * T * self.K[sites]).max(axis=(1, 2)).sum(0)
        return float(np.mean(best >= self.pmin))


# ============================================================================
#  ILP  (P1) / (P2.3) / benchmarks
# ============================================================================
def _build_ilp(prob: DeploymentProblem, eta0, sites, t_values, jk_mask, tighten=True):
    """Variables: xi[i,t,j,k] (binary) and chi[n] (binary) for not-yet-covered grids.
    Coverage constraint (30) is divided by P_min.  With tighten=True [impl] its
    coefficients are reduced to min(alpha/Pmin, 1-b_n) (valid because chi_n <= 1) and
    configurations dominated by another one with the same (site, tile number) are
    dropped; tighten=False keeps the plain formulation (P1) of the paper."""
    pmin = prob.pmin
    b = prob.B / pmin
    U = np.where(~prob.covered0)[0]
    t_values = np.asarray(t_values)
    cols, costs, A_cols = [], [], []
    for i in sites:
        for t in t_values:
            cand = []
            for j in range(prob.J):
                for k in range(prob.Ko):
                    if not jk_mask[j, k]:
                        continue
                    a = t * t * prob.K[i, j, k, U] / pmin
                    if tighten:
                        a = np.minimum(a, 1 - b[U])
                        if a.max() <= 1e-12:
                            continue
                    cand.append(((i, t, j, k), a))
            # remove configurations dominated (same cost) by another one of the same (i,t)
            keepc = [] if tighten else cand
            for q, (key, a) in enumerate(cand if tighten else []):
                dom = any(np.all(a2 >= a - 1e-12) and (np.any(a2 > a + 1e-12) or q2 < q)
                          for q2, (_, a2) in enumerate(cand) if q2 != q)
                if not dom:
                    keepc.append((key, a))
            for key, a in keepc:
                cols.append(key); A_cols.append(a)
                costs.append(prob.cs + prob.ch * key[1])
    nx = len(cols)
    # grids that can be covered at all with this variable set
    if nx:
        Acov = np.array(A_cols).T                        # (|U|, nx)
    else:
        Acov = np.zeros((len(U), 0))
    # upper bound on reachable power per grid: sum over sites of max config
    reach = np.zeros(len(U))
    site_of = np.array([c[0] for c in cols]) if nx else np.zeros(0, int)
    for i in sites:
        m = site_of == i
        if m.any():
            reach += np.minimum(Acov[:, m], (1 - b[U])[:, None]).max(1)
    Uc = np.where(reach >= (1 - b[U]) - 1e-12)[0]      # coverable uncovered grids
    meta = dict(cols=cols, U=U[Uc], n_cov0=int(prob.covered0.sum()), nx=nx)
    return np.array(costs), Acov[Uc], b[U[Uc]], site_of, meta


def _solve_mip(c, A, row_lo, row_hi, integrality, time_limit, mip_gap, warm=None, lp=False):
    n = len(c)
    t0 = time.time()
    if _HAVE_HIGHSPY:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(mip_gap))
        if lp:
            h.setOptionValue("solver", "ipm")
        model = highspy.HighsLp()
        model.num_col_, model.num_row_ = n, A.shape[0]
        model.col_cost_ = np.asarray(c, float)
        model.col_lower_ = np.zeros(n); model.col_upper_ = np.ones(n)
        model.row_lower_ = np.asarray(row_lo, float); model.row_upper_ = np.asarray(row_hi, float)
        Acsc = sp.csc_matrix(A)
        model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        model.a_matrix_.start_ = Acsc.indptr; model.a_matrix_.index_ = Acsc.indices
        model.a_matrix_.value_ = Acsc.data
        if not lp:
            model.integrality_ = [highspy.HighsVarType.kInteger] * n
        h.passModel(model)
        if warm is not None and not lp:
            s = highspy.HighsSolution()
            s.col_value = list(np.asarray(warm, float))
            s.value_valid = True
            h.setSolution(s)
        h.run()
        st = h.modelStatusToString(h.getModelStatus())
        sol = h.getSolution()
        x = np.array(sol.col_value) if sol.value_valid else None
        info = h.getInfo()
        gap = None if lp else info.mip_gap
        if x is not None and not lp and st not in ("Optimal", "Time limit reached"):
            x = None if info.primal_solution_status == 0 else x
        return x, st, gap, time.time() - t0
    # ---- scipy fallback
    cons = LinearConstraint(sp.csr_matrix(A), row_lo, row_hi)
    if lp:
        Ad = sp.csr_matrix(A)
        lo_rows = np.isfinite(row_lo); hi_rows = np.isfinite(row_hi)
        A_ub = sp.vstack([Ad[hi_rows], -Ad[lo_rows]])
        b_ub = np.concatenate([row_hi[hi_rows], -row_lo[lo_rows]])
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, 1), method="highs-ipm")
        return (r.x if r.status == 0 else None), r.message, None, time.time() - t0
    r = milp(c, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
             options=dict(time_limit=time_limit, mip_rel_gap=mip_gap))
    return r.x, r.message, getattr(r, "mip_gap", None), time.time() - t0


def solve_ilp(prob: DeploymentProblem, eta0, sites=None, t_values=None, jk_mask=None,
              time_limit=None, mip_gap=None, warm: Solution | None = None, method="BB",
              tighten=True):
    """Optimal deployment over the given sites / tile set / (height, orientation) set
    by branch-and-bound on the ILP (P1).  sites=I0* gives (P2.3)."""
    t0 = time.time()
    cfg = prob.cfg
    sites = np.arange(prob.I0) if sites is None else np.asarray(sites, int)
    t_values = np.arange(1, prob.Tmax + 1) if t_values is None else np.asarray(t_values)
    jk_mask = np.ones((prob.J, prob.Ko), bool) if jk_mask is None else jk_mask
    time_limit = cfg.bb_time_limit if time_limit is None else time_limit
    mip_gap = cfg.bb_mip_gap if mip_gap is None else mip_gap

    c, Acov, bU, site_of, meta = _build_ilp(prob, eta0, sites, t_values, jk_mask, tighten)
    nx, nU = len(c), len(bU)
    need_extra = prob.need(eta0) - meta["n_cov0"]
    sol = Solution(method=method)
    if need_extra <= 0:
        sol.runtime = time.time() - t0
        return prob.evaluate(sol, eta0)
    if need_extra > nU:
        sol.runtime = time.time() - t0
        sol.info["status"] = "infeasible (coverage target unreachable)"
        return sol
    # variables [xi (nx) | chi (nU)]
    rows = []
    # (26) one IRS per site
    S = sp.lil_matrix((len(sites), nx + nU))
    for r, i in enumerate(sites):
        S[r, np.where(site_of == i)[0]] = 1
    # (30)/Pmin : chi_n - sum a xi <= b_n
    C = sp.hstack([-sp.csr_matrix(Acov), sp.identity(nU)])
    # (32a)
    E = sp.csr_matrix(np.r_[np.zeros(nx), np.ones(nU)][None])
    A = sp.vstack([S.tocsr(), C, E]).tocsr()
    lo = np.r_[np.full(len(sites), -np.inf), np.full(nU, -np.inf), need_extra]
    hi = np.r_[np.ones(len(sites)), bU, np.inf]
    cost = np.r_[c, np.zeros(nU)]

    w = None
    if warm is not None and warm.feasible:
        w = np.zeros(nx + nU)
        index = {key: q for q, key in enumerate(meta["cols"])}
        okw = True
        for i, j, k, t in zip(warm.sites, warm.j, warm.k, warm.T):
            q = index.get((i, t, j, k))
            if q is None:
                okw = False; break
            w[q] = 1
        if okw:
            Pw = prob.power(warm)
            w[nx:] = Pw[meta["U"]] >= prob.pmin * (1 - 1e-9)
        else:
            w = None
    x, status, gap, _ = _solve_mip(cost, A, lo, hi, None, time_limit, mip_gap, warm=w)
    sol.info.update(status=status, mip_gap=gap, n_binary=nx + nU, n_xi=nx)
    if x is not None:
        for q in np.where(x[:nx] > 0.5)[0]:
            i, t, j, k = meta["cols"][q]
            sol.sites.append(int(i)); sol.T.append(int(t)); sol.j.append(int(j)); sol.k.append(int(k))
        prob.evaluate(sol, eta0)
    sol.runtime = time.time() - t0
    return sol


def fixed_state(prob, eta0, h=10.0, theta=0.0, **kw):
    """Benchmark: every IRS at h_i = 10 m, theta_i = 0 (facing the BS); BB on the ILP."""
    m = np.zeros((prob.J, prob.Ko), bool)
    j = int(np.argmin(np.abs(prob.cd.heights - h)))
    k = int(np.argmin(np.abs(prob.cd.orientations - theta)))
    m[j, k] = True
    return solve_ilp(prob, eta0, jk_mask=m, method="Fixed-State", **kw)


def max_tile(prob, eta0, **kw):
    """Benchmark: every IRS uses T_i = T_max; BB on the ILP."""
    return solve_ilp(prob, eta0, t_values=[prob.Tmax], method="MaxTile", **kw)


# ============================================================================
#  Algorithm 1 – sequential IRS deployment for (P2)
# ============================================================================
def sequential_deployment(prob: DeploymentProblem, eta0, cand_sites,
                          degenerate_fix=True) -> Solution:
    t0 = time.time()
    need = prob.need(eta0)
    pmin = prob.pmin
    tv = np.arange(1, prob.Tmax + 1, dtype=float)
    t2 = (tv ** 2)[:, None, None, None]
    P = prob.B.copy()
    sol = Solution(method="Alg1")
    remaining = list(cand_sites)
    while (P >= pmin).sum() < need and remaining:
        n_cov = int((P >= pmin).sum())
        deficit = np.maximum(pmin - P, 0)
        unc = deficit > 0
        best = []
        for i in remaining:
            add = t2 * prob.K[i][None]                                      # (T,J,K,N)
            cov = (P[None, None, None] + add >= pmin).sum(-1)               # (T,J,K)
            prog = np.minimum(add[..., unc] / deficit[unc], 1).sum(-1)      # tie-break [impl]
            key = cov + prog / (prob.N + 1)
            flat = key.reshape(len(tv), -1)
            arg = flat.argmax(1)                                            # s_i*(T), eq. (35)
            eta_T = cov.reshape(len(tv), -1)[np.arange(len(tv)), arg]
            if eta_T[-1] >= need:                                           # eq. (36)
                ti = int(np.argmax(eta_T >= need))
            elif eta_T[-1] > n_cov or not degenerate_fix:
                ti = int(np.argmax(eta_T == eta_T[-1]))
            else:
                # [impl] degenerate case: IRS i cannot cover any new grid on its own, so
                # eq. (36) would return T=1 (useless).  Use T_max so its power can combine
                # with later IRSs (only reached when the paper's rule makes no progress).
                ti = len(tv) - 1
            jj, kk = np.unravel_index(arg[ti], (prob.J, prob.Ko))
            best.append((i, ti + 1, int(jj), int(kk), int(eta_T[ti]), float(prog[ti, jj, kk])))
        C = [b for b in best if b[4] >= need]
        if C:
            pick = min(C, key=lambda b: (b[1], -b[4], -b[5]))
        else:
            pick = min(best, key=lambda b: (-b[4], b[1], -b[5]))
        i, T, j, k = pick[:4]
        sol.sites.append(int(i)); sol.T.append(T); sol.j.append(j); sol.k.append(k)
        P += T * T * prob.K[i, j, k]
        remaining.remove(i)
    prob.evaluate(sol, eta0)
    if not sol.feasible:
        sol.cost = math.inf
    sol.runtime = time.time() - t0
    return sol


# ============================================================================
#  Algorithm 2 – successive refinement for (P0)
# ============================================================================
def lp_relaxation_support(prob: DeploymentProblem, eta0, sites=None):
    """(P2.1): chi_n = 1 for all (coverable) grids, xi relaxed to [0,1].
    Returns I0* of eq. (39).  If infeasible, chi is relaxed too and (32a) kept [impl]."""
    sites = np.arange(prob.I0) if sites is None else np.asarray(sites)
    c, Acov, bU, site_of, meta = _build_ilp(prob, eta0, sites, np.arange(1, prob.Tmax + 1),
                                            np.ones((prob.J, prob.Ko), bool))
    nx, nU = len(c), len(bU)
    S = sp.lil_matrix((len(sites), nx))
    for r, i in enumerate(sites):
        S[r, np.where(site_of == i)[0]] = 1
    # sum a xi >= 1 - b_n      (chi_n = 1)
    A = sp.vstack([S.tocsr(), sp.csr_matrix(Acov)]).tocsr()
    lo = np.r_[np.full(len(sites), -np.inf), 1 - bU]
    hi = np.r_[np.ones(len(sites)), np.full(nU, np.inf)]
    x, st, _, _ = _solve_mip(c, A, lo, hi, None, 600, 0, lp=True)
    mode = "chi=1"
    if x is None:  # fall back: LP relaxation of the full (P1)
        need_extra = prob.need(eta0) - meta["n_cov0"]
        C = sp.hstack([-sp.csr_matrix(Acov), sp.identity(nU)])
        E = sp.csr_matrix(np.r_[np.zeros(nx), np.ones(nU)][None])
        S2 = sp.hstack([S.tocsr(), sp.csr_matrix((len(sites), nU))])
        A = sp.vstack([S2, C, E]).tocsr()
        lo = np.r_[np.full(len(sites), -np.inf), np.full(nU, -np.inf), need_extra]
        hi = np.r_[np.ones(len(sites)), bU, np.inf]
        x, st, _, _ = _solve_mip(np.r_[c, np.zeros(nU)], A, lo, hi, None, 600, 0, lp=True)
        mode = "relaxed-chi"
        if x is None:
            return np.array(sites), mode
        x = x[:nx]
    used = np.zeros(prob.I0)
    np.add.at(used, site_of, x)
    return np.where(used > 1e-6)[0], mode


def successive_refinement(prob: DeploymentProblem, eta0, final_bb=True, bb_time_limit=None,
                          verbose=False) -> Solution:
    t0 = time.time()
    I0 = np.arange(prob.I0)
    # ---- Step 1
    I0s, mode = lp_relaxation_support(prob, eta0)
    best = sequential_deployment(prob, eta0, list(I0s))
    if not best.feasible:                       # [impl] fall back to the full candidate set
        best = sequential_deployment(prob, eta0, list(I0))
    if not best.feasible:                       # [impl] ... then to BB on the LP support I0*
        best = solve_ilp(prob, eta0, sites=I0s, time_limit=bb_time_limit)
        mode += "+BB(I0*)"
    if verbose:
        print(f"  step1: |I0*|={len(I0s)} ({mode}) -> cost {best.cost:.2f}, |I|={len(best.sites)}")
    if not best.feasible:
        best.method, best.runtime = "Alg2", time.time() - t0
        return best
    step1_cost = best.cost
    # ---- Step 2
    I0s = list(best.sites)
    m = 0
    while m < len(I0s):
        others = [i for i in I0 if i not in I0s]
        im = I0s[m]
        base = [i for i in I0s if i != im]
        cand_best, cand_i = None, None
        for ip in others:                      # (P2.2) for every i' in I0 \ I0*
            s = sequential_deployment(prob, eta0, [ip] + base)
            if s.feasible and (cand_best is None or s.cost < cand_best.cost - 1e-9):
                cand_best, cand_i = s, ip
        if cand_best is not None and cand_best.cost < best.cost - 1e-9:
            best = cand_best
            I0s[m] = cand_i
        m += 1
    I0s = list(best.sites)                      # eq. (42)
    step2_cost = best.cost
    if verbose:
        print(f"  step2: cost {step2_cost:.2f}, sites {I0s}")
    # ---- Step 3: BB on (P2.3) restricted to I0*, warm-started
    if final_bb:
        s3 = solve_ilp(prob, eta0, sites=I0s, warm=best, time_limit=bb_time_limit)
        if s3.feasible and s3.cost <= best.cost + 1e-9:
            best = s3
    best.method = "Alg2"
    best.info.update(step1_cost=step1_cost, step2_cost=step2_cost)
    best.runtime = time.time() - t0
    if verbose:
        print(f"  step3: cost {best.cost:.2f}")
    return best
