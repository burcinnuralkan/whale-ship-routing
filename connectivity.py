"""Grid-connectivity sensitivity: 8 neighbours (king moves) vs 16 neighbours (+ knight moves).
    python connectivity.py       -> results/connectivity.csv
Shows how much of the result is a grid artefact (zig-zag / path-length bias)."""
import csv
import time

import numpy as np

import whale_routing as W

DATA, SLACK, V0 = "data/blue_whale_merged.csv", 1.20, W.BASE_SPEED
rows = []
for nb in [8, 16]:
    W.NEIGHBOURS = nb
    g = W.Grid(DATA)
    s, t = g.cell(*W.A_PT), g.cell(*W.B_PT)
    short = W.dijkstra(g, s, t, [V0], 0, 0, 1)
    ms = W.route_metrics(g, short)
    TMAX, FMAX = SLACK * ms["time"], ms["fuel"]
    for scen, fmax in [("fuel-capped", FMAX), ("time-only", None)]:
        a, el = W.solve_milp(g, s, t, TMAX, fmax)
        t0 = time.time(); b, lb = W.lagrange_route(g, s, t, TMAX, fmax, init=short); el_l = time.time() - t0
        m, ml = W.route_metrics(g, a), W.route_metrics(g, b)
        rows.append(dict(neighbours=nb, edges=len(g.edges), scenario=scen, short_km=ms["km"], short_risk=ms["risk"],
                         milp_risk=m["risk"], milp_red=100 * (1 - m["risk"] / ms["risk"]), milp_km=m["km"],
                         milp_fuel=m["fuel"], milp_s=el, lag_risk=ml["risk"], lag_lb=lb, lag_s=el_l))
        r = rows[-1]
        print(f"{nb:2d}-nbr edges={r['edges']:6d} {scen:12s} shortest {r['short_km']:.0f} km risk {r['short_risk']:.2f} | "
              f"MILP risk {r['milp_risk']:.2f} ({r['milp_red']:.1f}%) {r['milp_km']:.0f} km {el:.1f}s | "
              f"Lagr {r['lag_risk']:.2f} LB {lb:.2f} {el_l:.2f}s", flush=True)
W.NEIGHBOURS = 8
with open("results/connectivity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
