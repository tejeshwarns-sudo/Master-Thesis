# Multi-IRS deployment optimisation: full reproduction code

Python implementation of

> M. Fu, L. Zhu, R. Zhang, **"Multi-IRS Enhanced Wireless Coverage: Deployment Optimization
> Based on Large-Scale Channel Knowledge,"** *IEEE Trans. Wireless Commun.*, vol. 24, no. 11,
> pp. 9069–9084, Nov. 2025.

It includes everything needed to run the paper end to end:

1. **Environment.** A 500 m × 500 m urban scene, a 2.5-D ray tracer that stands in for the paper's MATLAB SBR tracer, the 10 m grid system, the BS, the sub-region D and the candidate IRS sites.
2. **Large-scale channel knowledge (Sec. II).** β₀,ₙ, ‖σ₀,ᵢ(sᵢ)‖², ‖ωᵢ,ₙ(sᵢ)‖², the path counts and κ₀,ᵢ,ₙ, with IRS half-space/orientation filtering and the +3 dB half-space gain.
3. **Problem (P0) (Sec. III)**: the cost (22), effective power (23) and coverage rate (24).
4. **Solvers (Sec. IV):**
   - optimal **ILP (P1) solved by branch-and-bound** (HiGHS);
   - **Algorithm 1**: sequential IRS deployment, eqs. (34)–(37);
   - **Algorithm 2**: successive refinement, i.e. LP relaxation (P2.1), refinement (P2.2), final BB (P2.3);
   - the **Fixed-State** and **MaxTile** benchmarks.
5. **Experiments (Sec. V)**: Figs. 3–7 and Table II.
6. **Model validation**: checks of approximations (16), (19) and (21) against the exact phase-accurate field-response model.

## Quick start

```bash
pip install -r requirements.txt
python build_environment.py                 # ~10-20 s  -> data/channel.pkl
python run_experiments.py all               # ~8 min    -> results/ + results/figures/
python validate_model.py                    # checks of eqs. (16), (19), (21)
python -m pytest tests -q                   # unit tests (ILP == brute-force optimum, ray tracer)
```

Other useful commands:

```bash
python run_experiments.py single --eta0 0.95 --tmax 20 --cs 5   # one instance, all 4 methods
python run_experiments.py fig5 --bb-time 1800                   # one figure
python run_experiments.py table2 --plain-bb                     # untightened ILP, exactly as (P1)
python run_experiments.py replot                                # redraw Figs. 5-7 from JSON
python build_environment.py --seed 9 --out data/ch9.pkl         # a different random city
```

## Paper-to-code map

| Paper | Code |
|---|---|
| Fig. 1, eq. (1)–(3): heights, orientation, normal nᵢ(θᵢ) | `config.py` (`heights`, `orientations`), `channel.irs_normal` |
| Eq. (4)–(13): PRVs/FRVs | `raytracer.py` (per-path complex gain, AoD, AoA) |
| Eq. (14)–(16): β₀,ₙ = ‖u₀,ₙ‖² | `channel.build_channel_data` |
| Eq. (17)–(20): ‖σ‖², ‖ω‖², half-space, ×2 gain | `channel.build_channel_data` |
| Eq. (21): Tᵢ²M⁴κ₀,ᵢ,ₙ | `DeploymentProblem.K` in `optimize.py` |
| Eq. (22)–(25): cost, P̄ₙ, η, (P0) | `DeploymentProblem.evaluate / power` |
| Eq. (26)–(32): ILP (P1), BB | `optimize.solve_ilp` |
| Eq. (33)–(37), Algorithm 1 | `optimize.sequential_deployment` |
| Eq. (38)–(43), Algorithm 2 | `optimize.lp_relaxation_support`, `optimize.successive_refinement` |
| Fixed-State / MaxTile benchmarks | `optimize.fixed_state`, `optimize.max_tile` |
| Sec. V-A: candidate sites | `Scene.candidate_points` + filter in `channel.py` |
| Figs. 3–7, Table II | `experiments.Runner` |

## Simulation set-up (Sec. V-A defaults, `config.py`)

These match the paper:

- 500 m × 500 m region of 10 m grids; a grid is a building if its centre is above 8 m.
- BS at grid (28,21), 25 m high, 2.8 GHz, 30 dBm.
- Receivers at 1.5 m; D = rows 1–14 × columns 1–16.
- Hᵢ = {10, 15} m and Oᵢ = {0, ±π/6}.
- M² = 256, T₀ᵐᵃˣ = 25, P_min = −68 dBm, c_h = 1, c_s = 5.
- Paths more than 6 dB below the strongest are discarded.

## Results with the default scene (seed 5)

The scene has |N| = 181 receiver grids (paper: 171) and I₀ = 90 candidate sites (paper: 87). Coverage without IRS is η_min = 0.50 (paper: 0.51).

| Case (BB optimum) | This code | Paper |
|---|---|---|
| Fig. 4(a) η₀=1, Tmax=25, c_s=5 | **4 IRSs, 70 tiles, cost 90** | 4 IRSs, 65 tiles, cost 85 |
| Fig. 4(b) η₀=0.9 | **2 IRSs, 29 tiles, cost 39** | 2 IRSs, 37 tiles, cost 47 |
| Fig. 4(c) Tmax=16 | 10 IRSs, 141 tiles | 6 IRSs |
| Fig. 4(d) c_s=10 | 4 IRSs, 70 tiles, cost 110 | 3 IRSs, 74 tiles |

Alg. 2 is optimal or within 1–2 cost units of BB at every point of Figs. 5–7. The method ordering is the same as in the paper: BB ≈ Alg. 2 < MaxTile, and Fixed-State is worst at high η₀. MaxTile's cost rises again for T_max > 22 (paper: > 20).

**Table II (running time).** Alg. 2 is 7–40× faster than BB when η₀ = 1 and T_max = 25, or when η₀ = 0.9. The paper reports 10³–10⁴×. Two things account for the difference here:

- HiGHS solves the ILP in seconds, not hours. This holds even for the untightened formulation (`--plain-bb`).
- In the T_max = 16 case, Alg. 2 needs its fallback path (below), which makes it slower than BB.

## Implementation choices the paper leaves open (marked `[impl]` in code)

- **Ray tracer.** It models LoS, ground reflection, 1st/2nd-order wall reflections and single vertical-edge diffraction (ITU-R P.526 knife-edge). The paper used MATLAB SBR with up to 8 reflections and 2 diffractions. Concrete has εr = 5.24 − 0.66j.
- **Scene.** The paper used OpenStreetMap Clementi. The default here is a seeded synthetic city with a diagonal avenue from the BS toward D (Clementi has diagonal roads). The seed was chosen so that N and η_min are close to the paper's. To use the real area, export the buildings as GeoJSON (e.g. from overpass-turbo) and run `python build_environment.py --geojson clementi.geojson --sw-lon <lon> --sw-lat <lat>`. The SW corner you pass must be the SW corner of the 500 m box.
- **Candidate sites.** Each is the grid corner farthest from the BS, moved 0.5 m inward. Diffraction gives almost every point *some* BS link, so footnote 2 ("favourable BS gain") is applied as max‖σ‖² ≥ −98 dB. This gives I₀ = 90. Use `--candidate-min-bs-gain-db nan` for the pure connectivity rule (I₀ = 181).
- **ILP strengthening.** Constraint (30) is divided by P_min, its coefficients are capped at 1 − βₙ/P_min (valid because χₙ ≤ 1), and configurations dominated within the same (site, T) are dropped. The optimum is unchanged, which the tests verify against brute force. `--plain-bb` disables this.
- **Algorithm 1.**
  - Ties in s*ᵢ(Tᵢ) are broken by partial progress toward P_min.
  - In the degenerate case where no single IRS can cover a new grid, eq. (36) gives T = 1, which is useless. T_max is used instead so the power can combine with later IRSs.
- **Algorithm 2.**
  - If (P2.1) with χ = 1 is infeasible, the full LP relaxation of (P1) is used.
  - If Alg. 1 is infeasible on I₀*, it is retried on I₀. If that also fails, BB on (P2.3) is run over the LP support.
  - Step 2 enumerates all i′ ∈ I₀\I₀* and keeps the best. This is equivalent to the in-loop update in the Alg. 2 listing.

## Model-validation findings (`validate_model.py`)

- **Eq. (19), element average.** Within ±0.15 dB for a 1024-element IRS, so the approximation is excellent.
- **Eq. (21), effective gain.** T²M⁴κ is about 2.3 dB *below* the exact per-position optimal passive-beamforming gain, i.e. conservative. It is exact for single-path links.
- **Eq. (16), grid average.** Usually within 0.1 dB, but errors reach **up to ±9 dB** where a LoS path and its ground reflection coexist. Both have the same horizontal wave vector, so A, B in (15) are ≈ 0 and their interference does not average out over the grid. The paper's "angularly distinguishable paths" assumption fails for this pair. Set `use_ground_reflection=False` to remove the effect.

## Files

```
irs_deploy/config.py       all parameters (paper defaults)
irs_deploy/scene.py        buildings, grids, BS, D, candidate sites; synthetic city; GeoJSON loader
irs_deploy/raytracer.py    2.5-D ray tracer (image method + knife-edge diffraction)
irs_deploy/channel.py      large-scale channel database (beta, sigma, omega, L, kappa)
irs_deploy/optimize.py     (P0)/(P1) ILP+BB, Algorithm 1, Algorithm 2, benchmarks
irs_deploy/experiments.py  Figs. 3-7, Table II
irs_deploy/plotting.py
build_environment.py  run_experiments.py  validate_model.py  tests/test_core.py
results/                   JSON, Markdown and PNG outputs of a full run
```
