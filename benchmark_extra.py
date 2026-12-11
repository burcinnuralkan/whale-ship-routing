"""Targeted extra experiments using HiGHS + ETOPO1 + updated figure labels:  python benchmark_extra.py

1. HiGHS 20-point Pareto sweep vs saved CBC pareto.csv -> results/pareto_highs.csv
2. Bootstrap B=100 with exact HiGHS MILP (time-only) -> results/bootstrap_100.csv
3. ETOPO1 continental-slope bathymetry prior -> results/bathy_etopo1.csv, results/fig_bathy.png
4. Re-render fig_map.png, fig_pareto.png, graphical_abstract.png with updated English/risk-index labels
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
DATA = "data/blue_whale_merged.csv"
BATHY = "data/bathymetry.csv"
SLACK, V0 = 1.20, W.BASE_SPEED
os.makedirs(OUT, exist_ok=True)

grid = W.Grid(obis_csv=DATA)
s, t = grid.cell(*W.A_PT), grid.cell(*W.B_PT)
tss_cells = [s] + [grid.cell(*p) for p in W.TSS_WPS] + [t]
a_short = W.dijkstra(grid, s, t, [V0], w_risk=0, w_time=1)
m_short = W.route_metrics(grid, a_short)
TMAX, FMAX = SLACK * m_short["time"], m_short["fuel"]
a_lane = sum((W.dijkstra(grid, u, v, [V0], 0, 0, 1) for u, v in zip(tss_cells[:-1], tss_cells[1:])), [])

# ------------------------------------------------ 1. HiGHS 20-point Pareto sweep
print("== 1. HiGHS 20-point Pareto sweep")
with open(f"{OUT}/pareto.csv") as f:
    cbc_rows = list(csv.DictReader(f))
slacks = [1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
highs_rows = []
for scen, fmax in [("fuel-capped", FMAX), ("time-only", None)]:
    for sl in slacks:
        a, el = W.solve_milp(grid, s, t, sl * m_short["time"], fmax, time_limit=60, solver="highs")
        st = getattr(W.solve_milp, "last_status", "Unknown")
        m = W.route_metrics(grid, a) if a else {"risk": float("nan"), "time": float("nan"), "fuel": float("nan"), "km": float("nan")}
        print(f"  {scen:12s} slack={sl:.2f} status={st:10s} risk={m['risk']:6.3f} t={el:5.2f}s", flush=True)
        highs_rows.append(dict(scenario=scen, slack=sl, status=st, highs_risk=m["risk"], highs_time=m["time"],
                               highs_fuel=m["fuel"], highs_km=m["km"], highs_s=el))
with open(f"{OUT}/pareto_highs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(highs_rows[0])); w.writeheader(); w.writerows(highs_rows)

ht = sum(r["highs_s"] for r in highs_rows)
ct = sum(float(r["milp_s"]) for r in cbc_rows)
lt = sum(float(r["lag_s"]) for r in cbc_rows)
max_diff = max(abs(r["highs_risk"] - float(c["milp_risk"])) for r, c in zip(highs_rows, cbc_rows) if np.isfinite(r["highs_risk"]))
n_opt = sum(1 for r in highs_rows if r["status"] == "Optimal")
cbc_timeouts = sum(1 for c in cbc_rows if float(c["milp_s"]) >= 295.0)
print(f"Pareto 20 pts: CBC {ct:.1f} s ({cbc_timeouts}/20 >=295s), HiGHS {ht:.2f} s ({n_opt}/20 Optimal), Lagrangian {lt:.2f} s; "
      f"max |HiGHS-CBC| risk diff = {max_diff:.6f}", flush=True)

# ------------------------------------------------ 2. Bootstrap B=100 (time-only, HiGHS MILP)
print("== 2. Bootstrap B=100 (time-only, HiGHS)")
full = W.Grid(DATA, norm="mass")
R_short = W.route_metrics(full, a_short)["risk"]
ref_arcs, _ = W.solve_milp(full, s, t, TMAX, solver="highs")
R_ref = W.route_metrics(full, ref_arcs)["risk"]
pts = np.genfromtxt(DATA, delimiter=",", names=True)
rng = np.random.default_rng(0)
reg, red, boot_routes, B = [], [], [], 100
t0 = time.time()
for b in range(B):
    sample = pts[rng.integers(0, len(pts), len(pts))]
    np.savetxt(f"{OUT}/_boot.csv", np.c_[sample["lat"], sample["lon"], sample["year"], sample["month"]],
               delimiter=",", header="lat,lon,year,month", comments="")
    gb = W.Grid(f"{OUT}/_boot.csv", sigma_deg=full.sigma_deg, norm="mass")
    arcs, _ = W.solve_milp(gb, s, t, TMAX, time_limit=30, solver="highs")
    if arcs is None:
        continue
    R = W.route_metrics(full, arcs)["risk"]
    reg.append(100 * (R / R_ref - 1))
    red.append(100 * (1 - R / R_short))
    boot_routes.append(arcs)
    if (b + 1) % 20 == 0:
        print(f"  bootstrap {b+1}/{B} done ({time.time()-t0:.1f}s)", flush=True)
os.remove(f"{OUT}/_boot.csv")
n_distinct = len({tuple(k for k, _ in a) for a in boot_routes})
print(f"bootstrap ({B}) in {time.time()-t0:.1f}s: {n_distinct} distinct routes; "
      f"risk reduction {np.mean(red):.1f} +/- {np.std(red):.1f}% (full-data opt {100*(1-R_ref/R_short):.1f}%); "
      f"regret mean {np.mean(reg):.1f}%, median {np.median(reg):.1f}%, p95 {np.percentile(reg,95):.1f}%, max {np.max(reg):.1f}%")
with open(f"{OUT}/bootstrap_100.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run", "reduction_pct", "regret_pct"])
    for i, (a, b) in enumerate(zip(red, reg)):
        w.writerow([i, a, b])

# ------------------------------------------------ 3. ETOPO1 bathymetry prior
print("== 3. ETOPO1 bathymetry prior")
bathy_rows, bathy_grids, bathy_routes = [], {}, {}
for wb in [0.0, 0.3, 0.5]:
    gb = W.Grid(DATA, norm="mass", bathy_csv=BATHY, w_bathy=wb)
    bathy_grids[wb] = gb
    r0 = W.route_metrics(gb, a_short)["risk"]
    for sc, fmax in [("fuel-capped", FMAX), ("time-only", None)]:
        a, _ = W.solve_milp(gb, s, t, TMAX, fmax, solver="highs")
        m = W.route_metrics(gb, a)
        red_b = 100 * (1 - m["risk"] / r0)
        bathy_rows.append(dict(w_bathy=wb, scenario=sc, risk=m["risk"], red=red_b, km=m["km"], fuel=m["fuel"]))
        bathy_routes[(wb, sc)] = a
        print(f"w_bathy={wb:.1f} {sc:12s} risk={m['risk']:6.2f} red={red_b:5.1f}% km={m['km']:.0f} fuel={m['fuel']:.2f}")
with open(f"{OUT}/bathy_etopo1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(bathy_rows[0])); w.writeheader(); w.writerows(bathy_rows)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
bp = full._bathy_prior(BATHY)
axs[0].pcolormesh(full.lons, full.lats, np.ma.masked_where(~full.sea, bp), cmap="YlOrBr", shading="auto")
axs[0].contourf(full.lons, full.lats, (~full.sea).astype(float), levels=[0.5, 1.5], colors=["#c9b99a"])
axs[0].set_title("ETOPO1 continental-slope prior", fontsize=9)
axs[0].set_xlabel("Longitude (°E)"); axs[0].set_ylabel("Latitude (°N)")
gb = bathy_grids[0.3]
axs[1].pcolormesh(gb.lons, gb.lats, np.ma.masked_where(~gb.sea, gb.density), cmap="Blues", shading="auto")
axs[1].contourf(gb.lons, gb.lats, (~gb.sea).astype(float), levels=[0.5, 1.5], colors=["#c9b99a"])
for sc, c, ls in [("fuel-capped", "orange", "-"), ("time-only", "lime", "--")]:
    cx = W.path_cells(gb, bathy_routes[(0.3, sc)])
    axs[1].plot([gb.lons[i % gb.nx] for i in cx], [gb.lats[i // gb.nx] for i in cx], color=c, ls=ls, lw=2, label=sc)
axs[1].legend(fontsize=7, loc="upper right"); axs[1].set_title("Blended density (w=0.3) & optimal routes", fontsize=9)
axs[1].set_xlabel("Longitude (°E)"); axs[1].set_ylabel("Latitude (°N)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_bathy.png", dpi=200); plt.close(fig)

# ------------------------------------------------ 4. Re-render fig_map, fig_pareto, graphical_abstract
a_fc, _ = W.solve_milp(grid, s, t, TMAX, FMAX, solver="highs")
a_to, _ = W.solve_milp(grid, s, t, TMAX, None, solver="highs")
with open(f"{OUT}/pareto_fuel.csv") as f:
    fuel_front = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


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
    lc = speed_line(ax, a_fc)
    speed_line(ax, a_to, lw=2.5)
    ax.plot([], [], color="purple", lw=3, label="Optimized (color = speed)")
    ax.text(80.0, 6.55, "fuel-capped:\nmodest detour + slow down", fontsize=7)
    ax.text(80.95, 5.1, "time-only: wider detour", fontsize=7)
    ax.plot(W.A_PT[1], W.A_PT[0], "ko"); ax.plot(W.B_PT[1], W.B_PT[0], "ks")
    ax.text(W.A_PT[1], W.A_PT[0] + .08, "A"); ax.text(W.B_PT[1], W.B_PT[0] + .08, "B")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.legend(fontsize=7, loc="upper right")
    return lc


def draw_pareto(ax):
    for scen, c in [("fuel-capped", "tab:blue"), ("time-only", "tab:green")]:
        P = [r for r in cbc_rows if r["scenario"] == scen]
        ax.plot([float(p["milp_time"]) for p in P], [float(p["milp_risk"]) for p in P], "s-", c=c, ms=4, label=f"MILP, {scen}")
        ax.plot([float(p["lag_time"]) for p in P], [float(p["lag_risk"]) for p in P], "o", mfc="none", c=c, ms=6,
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
print("re-rendered figures successfully")
