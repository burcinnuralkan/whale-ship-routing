"""Reproduces the main results and figures of the paper:  python run_all.py

Two scenarios, both with a time budget T_max = SLACK * T_shortest:
  "fuel-capped": fuel <= fuel of the shortest route at the baseline speed (no extra fuel allowed)
  "time-only"  : no fuel limit
Methods: exact MILP (CBC), Lagrangian relaxation (lower bound + heuristic), and, for the
time-only problem, an exact pseudo-polynomial label-setting DP.
"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

import whale_routing as W

OUT = "results"
os.makedirs(OUT, exist_ok=True)
DATA = "data/blue_whale_merged.csv" if os.path.exists("data/blue_whale_merged.csv") else "data/obis_blue_whale.csv"
SLACK = 1.20
V0 = W.BASE_SPEED

grid = W.Grid(obis_csv=DATA)
s, t = grid.cell(*W.A_PT), grid.cell(*W.B_PT)
tss_cells = [s] + [grid.cell(*p) for p in W.TSS_WPS] + [t]
print(f"data {DATA}; grid {grid.ny}x{grid.nx}, {len(grid.edges)} edges, density source: {grid.source}, "
      f"{getattr(grid, 'n_obs', 0)} records; speeds {W.SPEEDS}, baseline {V0} kn")

a_short = W.dijkstra(grid, s, t, [V0], w_risk=0, w_time=1)
m_short = W.route_metrics(grid, a_short)
TMAX, FMAX = SLACK * m_short["time"], m_short["fuel"]
a_lane = sum((W.dijkstra(grid, u, v, [V0], 0, 0, 1) for u, v in zip(tss_cells[:-1], tss_cells[1:])), [])
short_edges = set(k for k, _ in a_short)


def timed(f, *a, **kw):
    t0 = time.time(); r = f(*a, **kw); return r, time.time() - t0


# ---------------------------------------------------------------- main table
rows, routes = [], {}
for scen, fmax in [("fuel-capped", FMAX), ("time-only", None)]:
    res = {"Shortest, %g kn" % V0: (a_short, 0.0, None), "IMO Dondra TSS, %g kn" % V0: (a_lane, 0.0, None)}
    a, el = W.solve_milp(grid, s, t, TMAX, fmax, allowed=short_edges); res["Speed only"] = (a, el, None)
    a, el = W.solve_milp(grid, s, t, TMAX, fmax, speeds=[V0]); res["Route only (%g kn)" % V0] = (a, el, None)
    a, el = W.solve_milp(grid, s, t, TMAX, fmax); res["Joint MILP"] = (a, el, None)
    (a, lb), el = timed(W.lagrange_route, grid, s, t, TMAX, fmax, init=a_short); res["Lagrangian"] = (a, el, lb)
    if fmax is None:
        a, el = timed(W.time_dp, grid, s, t, TMAX); res["Label-setting DP"] = (a, el, None)
    for name, (arcs, el, lb) in res.items():
        routes[(scen, name)] = arcs
        if arcs is None:
            print(scen, name, "infeasible"); continue
        m = W.route_metrics(grid, arcs)
        rows.append(dict(scenario=scen, name=name, risk=m["risk"], red=100 * (1 - m["risk"] / m_short["risk"]),
                         fuel=m["fuel"], time=m["time"], km=m["km"], solve_s=el,
                         lb=lb if lb is not None else "", gap=100 * (m["risk"] - lb) / m["risk"] if lb else ""))
with open(f"{OUT}/results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"T_max = {TMAX:.2f} h, F_max = {FMAX:.2f} t")
print(f"{'scenario':12s}{'method':22s}{'risk':>8s}{'red%':>7s}{'fuel t':>8s}{'time h':>8s}{'km':>6s}{'solve s':>9s}{'LB':>8s}{'gap%':>6s}")
for r in rows:
    lb = f"{r['lb']:8.2f}{r['gap']:6.1f}" if r["lb"] != "" else ""
    print(f"{r['scenario']:12s}{r['name']:22s}{r['risk']:8.2f}{r['red']:7.1f}{r['fuel']:8.2f}{r['time']:8.2f}{r['km']:6.0f}{r['solve_s']:9.2f}{lb}")
for scen in ["fuel-capped", "time-only"]:                  # where does the optimiser slow down?
    prof = {}
    for k, v in routes[(scen, "Joint MILP")]:
        L, rho = grid.edges[k][2], grid.edges[k][3]
        prof.setdefault(v, [0.0, 0.0]); prof[v][0] += L; prof[v][1] += rho * L
    print(f"speed profile, {scen} joint MILP (kn: km, density load):",
          {v: (round(a), round(b, 1)) for v, (a, b) in sorted(prof.items())})

# ---------------------------------------------------------------- Pareto fronts
slacks = [1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
pareto = []
for scen, fmax in [("fuel-capped", FMAX), ("time-only", None)]:
    for sl in slacks:
        a, el = W.solve_milp(grid, s, t, sl * m_short["time"], fmax)
        (b, lb), el2 = timed(W.lagrange_route, grid, s, t, sl * m_short["time"], fmax, init=a_short)
        ma, mb = W.route_metrics(grid, a), W.route_metrics(grid, b)
        pareto.append(dict(scenario=scen, slack=sl, milp_risk=ma["risk"], milp_time=ma["time"], milp_fuel=ma["fuel"],
                           milp_km=ma["km"], milp_s=el, lag_risk=mb["risk"], lag_time=mb["time"], lag_lb=lb, lag_s=el2))
fuel_front = []
for fr in [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]:
    a, el = W.solve_milp(grid, s, t, TMAX, fr * FMAX)
    if a:
        m = W.route_metrics(grid, a)
        fuel_front.append(dict(fuel_cap=fr, risk=m["risk"], fuel=m["fuel"], km=m["km"], time=m["time"]))
with open(f"{OUT}/pareto.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(pareto[0])); w.writeheader(); w.writerows(pareto)
with open(f"{OUT}/pareto_fuel.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(fuel_front[0])); w.writeheader(); w.writerows(fuel_front)
mt = sum(p["milp_s"] for p in pareto); lt = sum(p["lag_s"] for p in pareto)
gaps = [100 * (p["lag_risk"] - p["milp_risk"]) / p["milp_risk"] for p in pareto]
bgap = [100 * (p["milp_risk"] - p["lag_lb"]) / p["milp_risk"] for p in pareto]
print(f"Pareto ({len(pareto)} points): MILP {mt:.1f} s, Lagrangian {lt:.2f} s; "
      f"Lagrangian heuristic above optimum: mean {np.mean(gaps):.1f} %, max {np.max(gaps):.1f} %; "
      f"Lagrangian lower bound below optimum: mean {np.mean(bgap):.1f} %, max {np.max(bgap):.1f} %")
print("risk vs fuel cap (kappa=%.1f):" % SLACK, [(d["fuel_cap"], round(d["risk"], 2), round(d["km"])) for d in fuel_front])


# ---------------------------------------------------------------- figures
def xy(arcs):
    c = W.path_cells(grid, arcs)
    return np.array([grid.lons[i % grid.nx] for i in c]), np.array([grid.lats[i // grid.nx] for i in c])


def speed_line(ax, arcs, lw=3.5):
    x, y = xy(arcs)
    seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)
    lc = LineCollection(seg, cmap="plasma", norm=plt.Normalize(min(W.SPEEDS), max(W.SPEEDS)), lw=lw)
    lc.set_array(np.array([v for _, v in arcs])); ax.add_collection(lc)
    return lc


def draw_map(ax):
    ax.pcolormesh(grid.lons, grid.lats, np.ma.masked_where(~grid.sea, grid.density), cmap="Blues", shading="auto")
    ax.contourf(grid.lons, grid.lats, (~grid.sea).astype(float), levels=[0.5, 1.5], colors=["#c9b99a"])
    x, y = xy(a_short); ax.plot(x, y, "r--", lw=1.5, label="Shortest, %g kn" % V0)
    x, y = xy(a_lane); ax.plot(x, y, color="orange", ls=":", lw=1.8, label="IMO Dondra TSS, %g kn" % V0)
    lc = speed_line(ax, routes[("fuel-capped", "Joint MILP")])
    speed_line(ax, routes[("time-only", "Joint MILP")], lw=2.5)
    ax.plot([], [], color="purple", lw=3, label="Optimized (color = speed)")
    ax.text(80.0, 6.55, "fuel-capped:\nmodest detour + slow down", fontsize=7)
    ax.text(80.95, 5.1, "time-only: wider detour", fontsize=7)
    ax.plot(W.A_PT[1], W.A_PT[0], "ko"); ax.plot(W.B_PT[1], W.B_PT[0], "ks")
    ax.text(W.A_PT[1], W.A_PT[0] + .08, "A"); ax.text(W.B_PT[1], W.B_PT[0] + .08, "B")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.legend(fontsize=7, loc="upper right")
    return lc


def draw_pareto(ax):
    for scen, c in [("fuel-capped", "tab:blue"), ("time-only", "tab:green")]:
        P = [p for p in pareto if p["scenario"] == scen]
        ax.plot([p["milp_time"] for p in P], [p["milp_risk"] for p in P], "s-", c=c, ms=4, label=f"MILP, {scen}")
        ax.plot([p["lag_time"] for p in P], [p["lag_risk"] for p in P], "o", mfc="none", c=c, ms=6,
                label=f"Lagrangian, {scen}")
    ax.plot(m_short["time"], m_short["risk"], "r*", ms=12, label="Shortest, %g kn" % V0)
    ax.set_xlabel("Transit time (h)"); ax.set_ylabel("Relative risk index (a.u.)")
    ax.legend(fontsize=6.5); ax.grid(alpha=.3)


fig, ax = plt.subplots(figsize=(5.5, 4.2)); lc = draw_map(ax)
plt.colorbar(lc, ax=ax, label="Speed (kn)", fraction=.04); fig.tight_layout()
fig.savefig(f"{OUT}/fig_map.png", dpi=200); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
draw_pareto(axs[0]); axs[0].set_title("Risk – time", fontsize=9)
axs[1].plot([d["fuel"] for d in fuel_front], [d["risk"] for d in fuel_front], "s-")
axs[1].axvline(FMAX, color="r", ls="--", lw=1)
axs[1].text(FMAX, max(d["risk"] for d in fuel_front) * .9, " baseline fuel", fontsize=7)
axs[1].set_xlabel("Fuel used (t)"); axs[1].set_ylabel("Relative risk index (a.u.)"); axs[1].grid(alpha=.3)
axs[1].set_title(f"Risk – fuel (time budget {SLACK:.1f}×)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_pareto.png", dpi=200); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
lc = draw_map(axs[0]); plt.colorbar(lc, ax=axs[0], label="Speed (kn)", fraction=.04)
axs[0].set_title("Blue whale density (OBIS+GBIF), baseline and optimized routes", fontsize=10)
draw_pareto(axs[1]); axs[1].set_title("Risk – time trade-off", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/graphical_abstract.png", dpi=200); plt.close(fig)
print("figures written to", OUT)
