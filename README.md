# Whale-aware ship routing (Sri Lanka south coast)

Joint speed- and route-optimization of a commercial vessel transit A→B that minimizes a relative
lethal-collision risk index with blue whales under a transit-time budget and an optional fuel cap,
solved via exact MILP (CBC and HiGHS), near-exact pseudo-polynomial label-setting DP, and
Lagrangian relaxation (with dual lower bound and path-speed repair).

## Reproduce
```bash
pip install -r requirements.txt
python3 download_obis.py       # OBIS blue whale records -> data/obis_blue_whale.csv (needs internet)
python3 download_gbif.py       # GBIF + deduplicated merge -> data/blue_whale_merged.csv
python3 download_bathymetry.py # ETOPO1 Bedrock bathymetry (~3.7 km stride-2) -> data/bathymetry.csv
python3 run_all.py             # main experiment (CBC), Pareto fronts, graphical abstract -> results/
python3 analysis.py            # data-source, seasonal, minimax, B=100 bootstrap, sensitivity, scaling, bathy -> results/
python3 connectivity.py        # 8- vs 16-neighbor grid connectivity sensitivity -> results/connectivity.csv
python3 benchmark_extra.py     # HiGHS 20-pt Pareto, B=100 HiGHS bootstrap, ETOPO1 bathy, figure refresh -> results/
```
Without `data/blue_whale_merged.csv` (or `data/obis_blue_whale.csv`), `run_all.py` falls back to a
synthetic hotspot density (labeled as such).

## Files
| File | Content |
|---|---|
| `whale_routing.py` | grid, risk/fuel/time model, `solve_milp` (`cbc`/`highs`), `lagrange_route` (with LB + `speed_dp`), `time_dp` |
| `run_all.py` | fuel-capped and time-only experiments (CBC), Pareto fronts, `graphical_abstract.png` |
| `analysis.py` | OBIS vs OBIS+GBIF, seasonal minimax, `B=100` bootstrap, $\sigma \times \kappa$ sensitivity, scaling, ETOPO1 |
| `connectivity.py` | 8- vs 16-neighbor (+ knight moves) grid-connectivity sensitivity |
| `benchmark_extra.py` | HiGHS vs CBC Pareto benchmark, `B=100` HiGHS bootstrap, ETOPO1 prior, figure refresh |
| `download_obis.py` | OBIS v3 API download (102 records) |
| `download_gbif.py` | GBIF v1 API download (171 records) + year/month deduplicated merge (134 records) |
| `download_bathymetry.py` | PacIOOS ERDDAP ETOPO1 Bedrock bathymetry download (6,097 points, ~3.7 km) |
| `paper/main.tex` | IEEE conference paper |

## Model
- Admissible speeds: `8, 10, 12, 14, 16, 18, 20` kn (baseline: `18` kn).
- Baseline lane: approximate 5-waypoint IMO "Off Dondra Head" Eastbound TSS (`5°42.5'N`, `80°25'–45'E` + approaches; secondary sources).
- Density: `1 km x 1 km` (`0.01°`) spatial thinning (`n=114`), 5-fold CV Gaussian KDE (`sigma*=0.10°`), open-sea floor (`eps=0.02`).
- Edge `e` at speed `v`: relative risk index `rho_e * L_e * P(v)` with `P(v) = 1 / (1 + exp(4.89 - 0.41*v))`;
  cubic fuel `F(v) = F0 * (v/v0)^3` (`F0 = 225` t/day at `v0 = 24` kn, 8,000-TEU ship); time `L_e / (1.852*v)`.
- Objective: `min sum risk` s.t. flow conservation, `time <= T_max` (`1.2 * T_short`), and
  optionally `fuel <= F_max` (`F_short`, fuel-capped regime).
