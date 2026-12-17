"""Sanity tests:  python -m pytest tests -q   (or  python tests/test_core.py)"""
import itertools
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from irs_deploy.config import Config                       # noqa: E402
from irs_deploy.scene import Scene                         # noqa: E402
from irs_deploy.raytracer import RayTracer, KIND           # noqa: E402
from irs_deploy.optimize import (DeploymentProblem, Solution, solve_ilp,  # noqa: E402
                                 sequential_deployment, successive_refinement)


def _one_box_scene(cfg):
    # 20x20 m, 30 m tall building centred 100 m east of the BS
    bs = np.array([(cfg.bs_grid[1] - 0.5) * cfg.grid_size,
                   cfg.region_size - (cfg.bs_grid[0] - 0.5) * cfg.grid_size])
    box = np.array([[90, -10], [110, -10], [110, 10], [90, 10]]) + bs
    return Scene(cfg, [(box, 30.0)])


def test_free_space_los():
    cfg = Config(use_ground_reflection=False, max_wall_reflections=0, use_edge_diffraction=False)
    sc = Scene(cfg, [])
    rt = RayTracer(sc, cfg)
    p = rt.trace(np.array([0, 0, 25.0]), np.array([[0, 200, 1.5]]))
    d = math.dist((0, 0, 25), (0, 200, 1.5))
    assert len(p["amp"]) == 1
    assert np.isclose(abs(p["amp"][0]) ** 2, (cfg.wavelength / (4 * math.pi * d)) ** 2)


def test_blockage_and_reflection():
    cfg = Config(use_ground_reflection=False, use_edge_diffraction=False, max_wall_reflections=1)
    sc = _one_box_scene(cfg)
    rt = RayTracer(sc, cfg)
    tx = np.array([0, 0, 25.0])
    # receiver behind the building: LoS must be blocked
    p = rt.trace(tx, np.array([[200, 0, 1.5]]))
    assert not np.any(p["kind"] == KIND["los"])
    # receiver in front: LoS + one wall reflection from the west face (x = 90)
    rx = np.array([[40, 5, 1.5]])
    p = rt.trace(tx, rx)
    assert np.sum(p["kind"] == KIND["los"]) == 1
    r = p["kind"] == KIND["refl1"]
    assert np.sum(r) == 1
    img = np.array([180, 0, 25.0])                     # image of tx in plane x = 90
    assert np.isclose(p["length"][r][0], np.linalg.norm(rx[0] - img))


class _FakeCD:
    """Tiny synthetic instance for optimiser tests."""
    def __init__(self, rng, I=5, J=2, K=2, N=8):
        cfg = Config()
        self.beta = rng.uniform(0.2, 1.2, N) * cfg.p_min_mw / cfg.pt_mw
        self.kappa = rng.exponential(1.0, (I, J, K, N)) * (rng.random((I, J, K, N)) < 0.5)
        self.kappa *= 0.04 * cfg.p_min_mw / (cfg.pt_mw * cfg.M2 ** 2)
        self.heights = np.array([10.0, 15.0])[:J]
        self.orientations = np.array([0.0, 0.5])[:K]


def _brute_force(prob, eta0, Tmax):
    best = math.inf
    configs = [None] + [(t, j, k) for t in range(1, Tmax + 1)
                        for j in range(prob.J) for k in range(prob.Ko)]
    for choice in itertools.product(configs, repeat=prob.I0):
        s = Solution()
        for i, c in enumerate(choice):
            if c:
                s.sites.append(i); s.T.append(c[0]); s.j.append(c[1]); s.k.append(c[2])
        prob.evaluate(s, eta0)
        if s.feasible:
            best = min(best, s.cost)
    return best


def test_ilp_is_optimal_and_heuristics_feasible():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        cfg = Config(T_max=3)
        prob = DeploymentProblem(_FakeCD(rng, I=3, J=2, K=1, N=8), cfg)
        eta0 = min(1.0, prob.eta_max() - 1e-9)
        bf = _brute_force(prob, eta0, cfg.T_max)
        for tighten in (True, False):
            s = solve_ilp(prob, eta0, tighten=tighten)
            assert s.feasible and abs(s.cost - bf) < 1e-9, (seed, tighten, s.cost, bf)
        a1 = sequential_deployment(prob, eta0, list(range(prob.I0)))
        a2 = successive_refinement(prob, eta0)
        assert a2.feasible and a2.cost >= bf - 1e-9
        if a1.feasible:
            assert a1.cost >= bf - 1e-9


if __name__ == "__main__":
    test_free_space_los(); test_blockage_and_reflection(); test_ilp_is_optimal_and_heuristics_feasible()
    print("all tests passed")
