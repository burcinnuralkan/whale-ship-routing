"""Robustness and scaling analysis:  python analysis.py

1. data source      : OBIS only vs OBIS+GBIF
2. seasons          : Nov-Jan vs Feb-Apr densities, cross-evaluation and minimax (robust) route
3. bootstrap        : resample records, re-optimise, evaluate on full data (regret)
4. sensitivity      : KDE width sigma x time slack, both scenarios
5. scaling          : grid resolution vs solve time of MILP, Lagrangian and DP
Robustness experiments use the exact methods (MILP / DP), so differences are due to data, not solver.
"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import whale_routing as W

OUT = "results"
OBIS, MERGED = "data/obis_blue_whale.csv", "data/blue_whale_merged.csv"
SLACK, V0 = 1.20, W.BASE_SPEED
os.makedirs(OUT, exist_ok=True)


def setup(csv_path, **kw):
    g = W.Grid(csv_path, **kw)
    s, t = g.cell(*W.A_PT), g.cell(*W.B_PT)
    sh = W.dijkstra(g, s, t, [V0], 0, 0, 1)
    return g, s, t, sh, W.route_metrics(g, sh)


full, s, t, short, ms = setup(MERGED, norm="mass")
TMAX, FMAX = SLACK * ms["time"], ms["fuel"]
SCEN = [("fuel-capped", FMAX), ("time-only", None)]

# ------------------------------------------------ 1. data source
print("== 1. data source")
data_rows = []
for name, path in [("OBIS", OBIS), ("OBIS+GBIF", MERGED)]:
    g, *_ = setup(path)
    for scen, fmax in SCEN:
        a, _ = W.solve_milp(g, s, t, TMAX, fmax)
        m, m0 = W.route_metrics(g, a), W.route_metrics(g, short)
        mf = W.route_metrics(full, a)                      # evaluated on the merged density
        data_rows.append([name, g.n_obs, scen, 100 * (1 - m["risk"] / m0["risk"]), m["km"],
                          100 * (1 - mf["risk"] / W.route_metrics(full, short)["risk"])])
        print(f"{name:10s} n={g.n_obs:3d} {scen:12s} reduction {data_rows[-1][3]:5.1f} % (own density), "
              f"{data_rows[-1][5]:5.1f} % (merged density), {m['km']:.0f} km")
with open(f"{OUT}/data_source.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["data", "n", "scenario", "reduction_own", "km", "reduction_on_merged"])
    w.writerows(data_rows)

# ------------------------------------------------ 2. seasonal scenarios + minimax route
print("== 2. seasons (time-only scenario)")
SEASONS = {"Nov-Jan": [11, 12, 1], "Feb-Apr": [2, 3, 4]}
grids = {k: W.Grid(MERGED, months=m, norm="mass") for k, m in SEASONS.items()}
for k, g in grids.items():
    print(f"{k}: {g.n_obs} records")
routes = {"Shortest, %g kn" % V0: short}
for k, g in grids.items():
    routes[f"Opt. for {k}"] = W.solve_milp(g, s, t, TMAX)[0]
routes["Minimax (robust)"] = W.solve_milp(full, s, t, TMAX, scenarios=list(grids.values()))[0]
rows = []
print(f"{'route':20s}" + "".join(f"{k:>10s}" for k in grids) + f"{'worst':>8s}{'km':>6s}")
for name, arcs in routes.items():
    r = [W.route_metrics(g, arcs)["risk"] for g in grids.values()]
    m = W.route_metrics(full, arcs)
    rows.append([name] + r + [max(r), m["km"], m["time"], m["fuel"]])
    print(f"{name:20s}" + "".join(f"{x:10.2f}" for x in r) + f"{max(r):8.2f}{m['km']:6.0f}")
with open(f"{OUT}/seasonal.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["route"] + list(grids) + ["worst", "km", "time_h", "fuel_t"]); w.writerows(rows)

# ------------------------------------------------ 3. bootstrap regret (data uncertainty)
print("== 3. bootstrap (time-only, HiGHS MILP)")
pts = np.genfromtxt(MERGED, delimiter=",", names=True)
ref, _ = W.solve_milp(full, s, t, TMAX, solver="highs")
R_ref, R_short = W.route_metrics(full, ref)["risk"], W.route_metrics(full, short)["risk"]
rng = np.random.default_rng(0)
reg, red, boot_routes, B = [], [], [], 100
for b in range(B):
    sample = pts[rng.integers(0, len(pts), len(pts))]
    np.savetxt(f"{OUT}/_boot.csv", np.c_[sample["lat"], sample["lon"], sample["year"], sample["month"]],
               delimiter=",", header="lat,lon,year,month", comments="")
    gb = W.Grid(f"{OUT}/_boot.csv", sigma_deg=full.sigma_deg, norm="mass")
    arcs, _ = W.solve_milp(gb, s, t, TMAX, time_limit=30, solver="highs")
    R = W.route_metrics(full, arcs)["risk"]
    reg.append(100 * (R / R_ref - 1)); red.append(100 * (1 - R / R_short)); boot_routes.append(arcs)
os.remove(f"{OUT}/_boot.csv")
n_distinct = len({tuple(k for k, _ in a) for a in boot_routes})
print(f"bootstrap ({B}): {n_distinct} distinct routes; risk reduction on full data {np.mean(red):.1f} ± {np.std(red):.1f} % "
      f"(full-data optimum {100 * (1 - R_ref / R_short):.1f} %); regret mean {np.mean(reg):.1f} %, max {np.max(reg):.1f} %")
with open(f"{OUT}/bootstrap.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run", "reduction_pct", "regret_pct"])
    for i, (a, b) in enumerate(zip(red, reg)): w.writerow([i, a, b])

# ------------------------------------------------ 4. sensitivity (0.5*sigma*, sigma*, 2*sigma* x time slack)
print("== 4. sensitivity")
sigma_star = full.sigma_deg
sigmas = [0.5 * sigma_star, sigma_star, 2.0 * sigma_star]
slacks = [1.1, 1.2, 1.4]
H = {sc: np.zeros((len(sigmas), len(slacks))) for sc, _ in SCEN}
for i, sg in enumerate(sigmas):
    g = W.Grid(MERGED, sigma_deg=sg, norm="mass")
    r0 = W.route_metrics(g, short)["risk"]
    for j, sl in enumerate(slacks):
        for sc, fmax in SCEN:
            a, _ = W.solve_milp(g, s, t, sl * ms["time"], fmax)
            H[sc][i, j] = 100 * (1 - W.route_metrics(g, a)["risk"] / r0)
with open(f"{OUT}/sensitivity.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scenario", "sigma_deg", "mult"] + [f"slack_{x}" for x in slacks])
    for sc in H:
        print(sc, "rows sigma_deg [0.5s*, s*, 2s*]", [round(x, 3) for x in sigmas], "cols slack", slacks)
        print(np.round(H[sc], 1))
        for mult, sg, r in zip(["0.5s*", "1.0s*", "2.0s*"], sigmas, H[sc]):
            w.writerow([sc, round(sg, 3), mult] + list(r))

# ------------------------------------------------ 5. scaling with grid resolution
print("== 5. scaling (time-only)")
scal = []
for res in [0.2, 0.1, 0.05]:
    W.RES = res
    g = W.Grid(MERGED, sigma_deg=sigma_star)
    gs, gt = g.cell(*W.A_PT), g.cell(*W.B_PT)
    sh = W.dijkstra(g, gs, gt, [V0], 0, 0, 1); T = SLACK * W.route_metrics(g, sh)["time"]
    a, el_m = W.solve_milp(g, gs, gt, T, time_limit=600)
    t0 = time.time(); b, lb = W.lagrange_route(g, gs, gt, T, init=sh); el_l = time.time() - t0
    t0 = time.time(); d = W.time_dp(g, gs, gt, T); el_d = time.time() - t0
    rm = W.route_metrics(g, a)["risk"] if a else float("nan")
    rl, rd = W.route_metrics(g, b)["risk"], W.route_metrics(g, d)["risk"]
    r0 = W.route_metrics(g, sh)["risk"]
    scal.append(dict(res=res, nodes=int(g.sea.sum()), edges=len(g.edges), vars=len(g.edges) * len(W.SPEEDS),
                     milp_s=el_m, lag_s=el_l, dp_s=el_d, milp_red=100 * (1 - rm / r0), lag_red=100 * (1 - rl / r0),
                     dp_red=100 * (1 - rd / r0), lag_gap_to_lb=100 * (rl - lb) / rl))
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in scal[-1].items()})
W.RES = 0.1
with open(f"{OUT}/scaling.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(scal[0])); w.writeheader(); w.writerows(scal)


# ------------------------------------------------ figure
def xy(arcs):
    c = W.path_cells(full, arcs)
    return [full.lons[i % full.nx] for i in c], [full.lats[i // full.nx] for i in c]


fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
ax = axs[0]
ax.pcolormesh(full.lons, full.lats, np.ma.masked_where(~full.sea, full.density), cmap="Blues", shading="auto")
ax.contourf(full.lons, full.lats, (~full.sea).astype(float), levels=[0.5, 1.5], colors=["#c9b99a"])
for a in boot_routes:
    x, y = xy(a); ax.plot(x, y, color="gray", alpha=.25, lw=1)
for name, c, ls in [("Shortest, %g kn" % V0, "r", "--"), ("Opt. for Nov-Jan", "orange", "-"),
                    ("Opt. for Feb-Apr", "m", ":"), ("Minimax (robust)", "lime", "-.")]:
    x, y = xy(routes[name]); ax.plot(x, y, color=c, ls=ls, lw=2, label=name)
ax.legend(fontsize=6, loc="upper right"); ax.set_title("Seasonal / robust routes (gray: bootstrap)", fontsize=9)
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
ax = axs[1]
names = list(routes); xs = np.arange(len(names)); wd = 0.38
for q, k in enumerate(grids):
    ax.bar(xs + (q - .5) * wd, [rows[i][1 + q] for i in range(len(names))], wd, label=f"scenario {k}")
ax.set_xticks(xs); ax.set_xticklabels([n.replace("Opt. for ", "Opt ") for n in names], rotation=25, fontsize=7)
ax.set_ylabel("Relative risk index (a.u.)"); ax.legend(fontsize=7); ax.set_title("Cross-season risk (time-only)", fontsize=9)
for ax, sc in zip(axs[2:], H):
    im = ax.imshow(H[sc], cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(slacks))); ax.set_xticklabels([f"{x:.1f}" for x in slacks])
    ax.set_yticks(range(len(sigmas))); ax.set_yticklabels([f"{m} ({sg:.2f}°)" for m, sg in zip(["0.5σ*", "σ*", "2σ*"], sigmas)], fontsize=7)
    for i in range(len(sigmas)):
        for j in range(len(slacks)):
            ax.text(j, i, f"{H[sc][i, j]:.0f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("Time slack factor κ"); ax.set_ylabel("CV KDE bandwidth σ")
    ax.set_title(f"Risk reduction (%), {sc}", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_robust.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(4, 3))
v = [d["vars"] for d in scal]
for key, lab, mk in [("milp_s", "MILP (CBC)", "s-"), ("dp_s", "Label-setting DP", "^-"), ("lag_s", "Lagrangian", "o-")]:
    ax.plot(v, [d[key] for d in scal], mk, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Binary variables |E|·|V|"); ax.set_ylabel("Solve time (s)")
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig_scaling.png", dpi=200); plt.close(fig)

# ------------------------------------------------ 6. bathymetry-informed prior (effort-bias check)
print("== 6. bathymetry prior (ETOPO1 continental slope)")
BATHY = "data/bathymetry.csv"
bathy_rows, bathy_grids, bathy_routes = [], {}, {}
for wb in [0.0, 0.3, 0.5]:
    gb = W.Grid(MERGED, norm="mass", bathy_csv=BATHY, w_bathy=wb)
    bathy_grids[wb] = gb
    r0 = W.route_metrics(gb, short)["risk"]
    for sc, fmax in SCEN:
        a, _ = W.solve_milp(gb, s, t, TMAX, fmax)
        m = W.route_metrics(gb, a)
        red = 100 * (1 - m["risk"] / r0)
        bathy_rows.append(dict(w_bathy=wb, scenario=sc, risk=m["risk"], red=red, km=m["km"], fuel=m["fuel"]))
        bathy_routes[(wb, sc)] = a
        print(f"w_bathy={wb:.1f} {sc:12s} risk={m['risk']:6.2f} red={red:5.1f}% km={m['km']:.0f} fuel={m['fuel']:.2f}")
with open(f"{OUT}/bathy_prior.csv", "w", newline="") as f:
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
print("saved fig_robust.png, fig_scaling.png, fig_bathy.png")
