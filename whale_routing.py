"""Whale-aware ship routing: grid model, risk/fuel/time, MILP and Lagrangian solvers."""
import heapq
import math
import os
import time

import numpy as np
import pulp
from matplotlib.path import Path as MPath
from scipy.sparse import csr_matrix, csgraph

# ----------------------------------------------------------------- parameters
LAT0, LAT1, LON0, LON1 = 5.0, 7.2, 79.4, 82.4   # Sri Lanka south coast box
RES = 0.1                                        # grid resolution (deg)
SPEEDS = [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]  # admissible speeds (knots)
BASE_SPEED = 18.0                                # typical container-ship service speed (baseline)
NEIGHBOURS = 8                                   # grid connectivity: 8 (king moves, main experiments) or 16 (+ knight moves)
A_PT = (6.5, 79.5)                               # (lat, lon) start
B_PT = (6.9, 82.2)                               # (lat, lon) end
# Approximate eastbound lane of the IMO "Off Dondra Head" TSS (~5°42.5'N, 80°25'-45'E) plus approach
# legs. NOTE: corner points are approximate (taken from secondary sources); the official text is in
# IMO "Ships' Routeing" and Admiralty chart 3265 and was NOT available to the author.
TSS_WPS = [(5.85, 80.10), (5.71, 80.42), (5.71, 80.58), (5.71, 80.75), (5.88, 81.10)]
# Cubic fuel law F(v) = F0 * (v / v0)^3 [t/day] (Psaraftis & Kontovas / IMO GHG reference, 8,000-TEU
# container ship: F0 = 225 t/day at design speed v0 = 24 kn; ~95 t/day at 18 kn).
F0_DAY = 225.0
V0_DESIGN = 24.0
KM_PER_DEG = 111.2
KNOT_KMH = 1.852

# rough land polygon (lon, lat) of southern Sri Lanka
LAND = [(79.85, 7.3), (79.85, 6.9), (79.9, 6.4), (80.0, 6.0), (80.3, 5.95), (80.6, 5.92),
        (80.95, 6.0), (81.25, 6.1), (81.5, 6.4), (81.75, 6.9), (81.85, 7.3)]


def lethality(v):
    """P(lethal | collision) vs speed [kn]; logistic fit to Vanderlaan & Taggart (2007):
    ~0.2 at 8.6 kn, ~0.8 at 15 kn."""
    return 1.0 / (1.0 + math.exp(4.89 - 0.41 * v))


def select_bandwidth_cv(pts_latlon):
    """5-fold cross-validated Gaussian KDE bandwidth (degrees) via sklearn GridSearchCV."""
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KernelDensity
    bw = np.linspace(0.03, 0.30, 28)
    gs = GridSearchCV(KernelDensity(kernel="gaussian"), {"bandwidth": bw}, cv=min(5, len(pts_latlon)))
    gs.fit(pts_latlon)
    return float(gs.best_params_["bandwidth"])


# ----------------------------------------------------------------- grid + data
class Grid:
    def __init__(self, obis_csv=None, seed=0, months=None, sigma_deg=None, norm="max",
                 bathy_csv=None, w_bathy=0.0, thin=True, eps_floor=0.02):
        self.months, self.sigma_deg, self.norm = months, sigma_deg, norm
        self.bathy_csv, self.w_bathy = bathy_csv, w_bathy
        self.thin, self.eps_floor = thin, eps_floor
        self.lats = np.arange(LAT0, LAT1 + 1e-9, RES)
        self.lons = np.arange(LON0, LON1 + 1e-9, RES)
        self.ny, self.nx = len(self.lats), len(self.lons)
        poly = MPath(LAND)
        LON, LAT = np.meshgrid(self.lons, self.lats)
        self.sea = ~poly.contains_points(np.c_[LON.ravel(), LAT.ravel()]).reshape(LAT.shape)
        self.LON, self.LAT = LON, LAT
        self.density, self.source = self._density(obis_csv, seed)
        self.edges = self._edges()          # list of (u, v, length_km, mean_density)

    def idx(self, i, j):
        return i * self.nx + j

    def cell(self, lat, lon):
        return self.idx(int(round((lat - LAT0) / RES)), int(round((lon - LON0) / RES)))

    def _density(self, csv, seed):
        if csv and os.path.exists(csv):                      # real observations (lat,lon cols)
            pts = np.genfromtxt(csv, delimiter=",", names=True)
            if self.months is not None:
                pts = pts[np.isin(pts["month"], self.months)]
            self.n_raw = len(pts)
            if self.thin:                                    # 1 km x 1 km (~0.01 deg) spatial thinning
                seen = {}
                for p in pts:
                    seen.setdefault((round(float(p["lat"]), 2), round(float(p["lon"]), 2)),
                                    (float(p["lat"]), float(p["lon"])))
                coords = np.array(list(seen.values()))
            else:
                coords = np.c_[pts["lat"], pts["lon"]]
            self.n_obs = len(coords)
            if self.sigma_deg is None:
                self.sigma_deg = select_bandwidth_cv(coords)
            H, _, _ = np.histogram2d(coords[:, 0], coords[:, 1],
                                     bins=[np.append(self.lats - RES / 2, LAT1 + RES / 2),
                                           np.append(self.lons - RES / 2, LON1 + RES / 2)])
            from scipy.ndimage import gaussian_filter
            d = gaussian_filter(H, self.sigma_deg / RES)
            src = f"OBIS+GBIF KDE (n={self.n_obs}, sigma*={self.sigma_deg:.2f} deg)"
        else:                                                # synthetic proxy, documented in paper
            def g(lat, lon, sl, so, w):
                return w * np.exp(-0.5 * (((self.LAT - lat) / sl) ** 2 + ((self.LON - lon) / so) ** 2))
            d = g(5.65, 80.7, 0.30, 0.55, 1.0) + g(5.9, 81.6, 0.25, 0.40, 0.5) + g(6.2, 79.8, 0.25, 0.3, 0.3)
            d += np.random.default_rng(seed).uniform(0, 0.03, d.shape)
            src = "synthetic hotspot proxy"
        d[~self.sea] = 0
        if self.w_bathy > 0 and self.bathy_csv and os.path.exists(self.bathy_csv):
            bp = self._bathy_prior(self.bathy_csv)
            d = (1.0 - self.w_bathy) * (d / max(d.max(), 1e-12)) + self.w_bathy * bp
            src += f" + bathymetry slope prior (w={self.w_bathy:.2f})"
        d = d / max(d.max(), 1e-12)
        if self.eps_floor > 0:                               # open-sea floor risk (avoids zero-whale assumption)
            d[self.sea] = np.maximum(d[self.sea], self.eps_floor)
        # "max": peak = 1 (main experiment); "mass": total mass fixed so seasons are comparable
        d = d / d.max() if self.norm == "max" else d / d.sum() * 100.0
        return d, src

    def _bathy_prior(self, csv_path):
        """Continental-slope habitat prior from ETOPO1 bathymetry (slope |grad depth|)."""
        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import gaussian_filter
        b = np.genfromtxt(csv_path, delimiter=",", names=True)
        blats, blons = np.unique(b["lat"]), np.unique(b["lon"])
        Z = b["elev_m"].reshape(len(blats), len(blons))
        interp = RegularGridInterpolator((blats, blons), Z, bounds_error=False, fill_value=None)
        depth = -interp(np.c_[self.LAT.ravel(), self.LON.ravel()]).reshape(self.LAT.shape)
        depth = np.clip(depth, 0.0, None)
        gy, gx = np.gradient(depth)
        slope = np.hypot(gx, gy)
        slope[~self.sea] = 0.0
        slope = gaussian_filter(slope, 1.0)
        slope[~self.sea] = 0.0
        return slope / max(slope.max(), 1e-12)

    def _edges(self):
        E = []
        moves = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
        if NEIGHBOURS == 16:                                 # add knight moves (reduces zig-zag bias)
            moves += [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)]
        for i in range(self.ny):
            for j in range(self.nx):
                if not self.sea[i, j]:
                    continue
                for di, dj in moves:
                    a, b = i + di, j + dj
                    if not (0 <= a < self.ny and 0 <= b < self.nx) or not self.sea[a, b]:
                        continue
                    cells = [(i, j), (a, b)]
                    if max(abs(di), abs(dj)) == 2:           # the two cells the segment passes through
                        if abs(di) == 2:
                            mid = [(i + di // 2, j), (i + di // 2, j + dj)]
                        else:
                            mid = [(i, j + dj // 2), (i + di, j + dj // 2)]
                        if not all(self.sea[m] for m in mid):
                            continue
                        cells += mid
                    dy = di * RES * KM_PER_DEG
                    dx = dj * RES * KM_PER_DEG * math.cos(math.radians(self.lats[i]))
                    L = math.hypot(dx, dy)
                    rho = float(np.mean([self.density[c] for c in cells]))
                    E.append((self.idx(i, j), self.idx(a, b), L, rho))
        return E


def edge_attrs(L, rho, v):
    """risk, fuel [t], time [h] for traversing an edge at speed v [kn]."""
    hours = L / (v * KNOT_KMH)
    risk = rho * L * lethality(v)
    fuel = (F0_DAY / 24.0) * (v / V0_DESIGN) ** 3 * hours
    return risk, fuel, hours


# ----------------------------------------------------------------- solvers
def route_metrics(grid, arcs):
    """arcs: list of (edge_index, speed). Returns dict of risk, fuel, time, km."""
    r = f = t = km = 0.0
    for e, v in arcs:
        _, _, L, rho = grid.edges[e]
        a, b, c = edge_attrs(L, rho, v)
        r += a; f += b; t += c; km += L
    return dict(risk=r, fuel=f, time=t, km=km)


def _tables(grid, speeds):
    """Per-(edge, speed) risk, fuel and time as arrays of shape (|E|, |speeds|), cached on the grid."""
    key = tuple(speeds)
    cache = grid.__dict__.setdefault("_tab", {})
    if key not in cache:
        R = np.array([[edge_attrs(L, rho, v)[0] for v in speeds] for (_, _, L, rho) in grid.edges])
        F = np.array([[edge_attrs(L, rho, v)[1] for v in speeds] for (_, _, L, rho) in grid.edges])
        T = np.array([[edge_attrs(L, rho, v)[2] for v in speeds] for (_, _, L, rho) in grid.edges])
        cache[key] = (R, F, T)
    if not hasattr(grid, "_uv"):
        grid._uv = np.array([(u, v) for (u, v, _, _) in grid.edges])
        grid._eid = {(u, v): k for k, (u, v, _, _) in enumerate(grid.edges)}
    return cache[key]


def shortest_path(grid, s, t, speeds, w_risk=1.0, w_fuel=0.0, w_time=0.0):
    """Dijkstra on the edge x speed multigraph with edge cost w_risk*r + w_fuel*f + w_time*t.
    For fixed weights only the cheapest speed of each edge matters, so the multigraph collapses
    to a simple graph. Returns (arcs, path_cost)."""
    R, F, T = _tables(grid, speeds)
    C = w_risk * R + w_fuel * F + w_time * T
    best = C.argmin(1)
    c = C[np.arange(len(C)), best] + 1e-12                  # csgraph ignores exact zeros
    n = grid.ny * grid.nx
    G = csr_matrix((c, (grid._uv[:, 0], grid._uv[:, 1])), shape=(n, n))
    dist, pred = csgraph.dijkstra(G, indices=s, return_predecessors=True)
    arcs, u = [], t
    while u != s:
        p = pred[u]
        k = grid._eid[(p, u)]
        arcs.append((k, speeds[best[k]])); u = p
    return arcs[::-1], dist[t]


def dijkstra(grid, s, t, speeds, w_risk=1.0, w_fuel=0.0, w_time=0.0):
    return shortest_path(grid, s, t, speeds, w_risk, w_fuel, w_time)[0]


def lagrange_route(grid, s, t, tmax, fmax=None, speeds=SPEEDS, iters=150, init=None, repair=True):
    """Lagrangian relaxation of the time (and optionally fuel) budget.

        L(mu, nu) = min_path sum(r + mu*t + nu*f) - mu*Tmax - nu*Fmax ,  mu, nu >= 0

    Every L(mu, nu) is a lower bound on the optimal risk.  The dual is maximised by a projected
    subgradient method with Polyak steps; every feasible path met on the way is a primal candidate.
    A final bisection on mu (nu fixed at its best value) improves the primal solution, and with
    repair=True the speeds of every distinct path met are re-optimised exactly by speed_dp.
    Returns (arcs, lower_bound)."""
    use_f = fmax is not None
    best, UB, LB = None, math.inf, -math.inf
    routes = {}                                            # distinct paths met (for speed repair)

    def consider(arcs):
        nonlocal best, UB
        routes.setdefault(tuple(k for k, _ in arcs), None)
        m = route_metrics(grid, arcs)
        if m["time"] <= tmax + 1e-9 and (not use_f or m["fuel"] <= fmax + 1e-9) and m["risk"] < UB:
            best, UB = arcs, m["risk"]
        return m

    if init is not None:
        consider(init)
    mu = nu = 0.0
    theta, stall, best_mu, best_nu = 2.0, 0, 0.0, 0.0
    for _ in range(iters):
        arcs, cost = shortest_path(grid, s, t, speeds, 1.0, nu if use_f else 0.0, mu)
        m = consider(arcs)
        L = cost - mu * tmax - (nu * fmax if use_f else 0.0)
        if L > LB + 1e-9:
            LB, best_mu, best_nu, stall = L, mu, nu, 0
        else:
            stall += 1
            if stall >= 10:
                theta, stall = theta / 2, 0
        g = np.array([m["time"] - tmax, (m["fuel"] - fmax) if use_f else 0.0])
        if not g.any() or theta < 1e-4:
            break
        target = UB if UB < math.inf else LB + abs(LB) + 1.0
        step = theta * max(target - L, 1e-6) / float(g @ g)
        mu, nu = max(0.0, mu + step * g[0]), max(0.0, nu + step * g[1])
    lo, hi = 0.0, max(10 * best_mu, 1.0)                    # primal improvement on mu
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        arcs, _ = shortest_path(grid, s, t, speeds, 1.0, best_nu if use_f else 0.0, mid)
        m = consider(arcs)
        lo, hi = (mid, hi) if m["time"] > tmax else (lo, mid)
    if repair:                                             # exact speed choice on every path met
        for edges in list(routes):
            nu_r = best_nu if use_f else 0.0
            for _ in range(6):                             # raise fuel price until fuel-feasible
                arcs = speed_dp(grid, edges, tmax, speeds, nu_r)
                if arcs is None:
                    break
                m = consider(arcs)
                if not use_f or m["fuel"] <= fmax + 1e-9:
                    break
                nu_r = max(2 * nu_r, 0.01)
    lagrange_route.last_nu = best_nu if use_f else 0.0
    return best, LB


def time_dp(grid, s, t, tmax, speeds=SPEEDS, nu=0.0, dt=0.002):
    """Pseudo-polynomial dynamic programme for the time-constrained problem (label setting over
    discretised time):  C[b, i] = least (risk + nu*fuel) to reach node i using exactly b time steps.
        C[b + steps(e,v), head(e)] = min( ., C[b, tail(e)] + r_ev + nu*f_ev )
    Steps are processed in increasing b; all edge times are >= 1 step, so C[b, .] is final when
    processed. Edge times are rounded UP to dt, so the result is feasible and exact up to the
    rounding. Complexity O(Tmax/dt * |E| * |V_speeds|). Returns arcs or None."""
    R, F, T = _tables(grid, speeds)
    C_e = R + nu * F + 1e-9 * T                            # tiny tie-break avoids zero-cost loops
    steps = np.ceil(T / dt - 1e-9).astype(int)
    U, V = grid._uv[:, 0], grid._uv[:, 1]
    n, nb = grid.ny * grid.nx, int(math.floor(tmax / dt + 1e-9))
    C = np.full((nb + 1, n), np.inf); C[0, s] = 0.0
    PE = np.full((nb + 1, n), -1, dtype=np.int32); PS = np.full((nb + 1, n), -1, dtype=np.int8)
    for b in range(nb + 1):
        cu = C[b, U]
        live = np.isfinite(cu)
        if not live.any():
            continue
        for si in range(len(speeds)):
            nbk = b + steps[:, si]
            ok = np.flatnonzero(live & (nbk <= nb))
            if ok.size == 0:
                continue
            cand = cu[ok] + C_e[ok, si]
            order = np.argsort(-cand)                       # smallest written last on duplicates
            ok, cand = ok[order], cand[order]
            rows, cols = nbk[ok], V[ok]
            better = cand < C[rows, cols]
            ok, cand, rows, cols = ok[better], cand[better], rows[better], cols[better]
            C[rows, cols] = cand; PE[rows, cols] = ok; PS[rows, cols] = si
    if not np.isfinite(C[:, t]).any():
        return None
    b, node, arcs = int(np.argmin(C[:, t])), t, []
    while not (node == s and b == 0):
        e, si = int(PE[b, node]), int(PS[b, node])
        arcs.append((e, speeds[si])); b -= steps[e, si]; node = U[e]
    return arcs[::-1]


def dp_route(grid, s, t, tmax, fmax=None, speeds=SPEEDS, nu0=0.0, dt=0.002):
    """time_dp; with a fuel cap the fuel is priced by nu (raised until the route is fuel-feasible)."""
    nu = 0.0
    for _ in range(12):
        arcs = time_dp(grid, s, t, tmax, speeds, nu, dt)
        if arcs is None or fmax is None or route_metrics(grid, arcs)["fuel"] <= fmax + 1e-9:
            return arcs
        nu = max(2 * nu, nu0, 0.01)
    return None


def speed_dp(grid, edges, tmax, speeds=SPEEDS, nu=0.0, dt=0.002):
    """Exact speed assignment for a FIXED path (multiple-choice knapsack):
    min risk + nu*fuel  s.t. time <= tmax.
    Dynamic programming over time discretised to dt hours; edge times are rounded UP, so every
    returned solution is time-feasible. Returns arcs or None."""
    R, F, T = _tables(grid, speeds)
    R = R + nu * F
    nb = int(math.floor(tmax / dt + 1e-9))
    INF = math.inf
    cost = np.full(nb + 1, INF); cost[0] = 0.0
    choice = []
    for k in edges:
        steps = np.ceil(T[k] / dt - 1e-9).astype(int)
        new = np.full(nb + 1, INF); arg = np.full(nb + 1, -1)
        for si, st in enumerate(steps):
            if st > nb:
                continue
            cand = np.full(nb + 1, INF)
            cand[st:] = cost[:nb + 1 - st] + R[k, si]
            better = cand < new
            new[better], arg[better] = cand[better], si
        cost = new; choice.append((arg, steps))
    if not np.isfinite(cost).any():
        return None
    b = int(np.argmin(cost)); out = []
    for k, (arg, steps) in zip(reversed(edges), reversed(choice)):
        si = int(arg[b]); out.append((k, speeds[si])); b -= steps[si]
    return out[::-1]


def solve_milp(grid, s, t, tmax, fmax=None, speeds=SPEEDS, allowed=None, time_limit=300,
               scenarios=None, solver="cbc", gap_rel=1e-4):
    """Exact model solved with CBC or HiGHS.

        min  risk(x)                (or z with z >= risk_k(x) for all scenarios k: minimax)
        s.t. flow conservation, at most one speed per edge, in-degree <= 1,
             time(x) <= tmax,  fuel(x) <= fmax (optional).
    Returns (arcs, solve_seconds)."""
    grids = scenarios or [grid]
    prob = pulp.LpProblem("whale", pulp.LpMinimize)
    x, tsum, fsum, risk = {}, [], [], [[] for _ in grids]
    out, inn = {}, {}
    for k, (u, v, L, _) in enumerate(grid.edges):
        if allowed is not None and k not in allowed:
            continue
        for si, sp in enumerate(speeds):
            var = pulp.LpVariable(f"x_{k}_{si}", cat="Binary")
            x[(k, si)] = var
            for q, g in enumerate(grids):
                risk[q].append(edge_attrs(L, g.edges[k][3], sp)[0] * var)
            _, f, h = edge_attrs(L, 0.0, sp)
            tsum.append(h * var); fsum.append(f * var)
            out.setdefault(u, []).append(var); inn.setdefault(v, []).append(var)
    if len(grids) == 1:
        prob += pulp.lpSum(risk[0])
    else:
        z = pulp.LpVariable("z", lowBound=0)
        prob += z
        for q in range(len(grids)):
            prob += pulp.lpSum(risk[q]) <= z
    for n in set(out) | set(inn):
        rhs = 1 if n == s else (-1 if n == t else 0)
        prob += pulp.lpSum(out.get(n, [])) - pulp.lpSum(inn.get(n, [])) == rhs
        if n != s:                                    # at most one arc enters a node (no cycles)
            prob += pulp.lpSum(inn.get(n, [])) <= 1
    for k in {k for k, _ in x}:
        prob += pulp.lpSum(x[(k, si)] for si in range(len(speeds))) <= 1
    prob += pulp.lpSum(tsum) <= tmax
    if fmax is not None:
        prob += pulp.lpSum(fsum) <= fmax
    t0 = time.time()
    cmd = (pulp.HiGHS(msg=0, timeLimit=time_limit, gapRel=gap_rel)
           if solver == "highs"
           else pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, gapRel=gap_rel))
    prob.solve(cmd)
    el = time.time() - t0
    solve_milp.last_status = pulp.LpStatus[prob.status]
    arcs = [(k, speeds[si]) for (k, si), var in x.items() if var.value() and var.value() > 0.5]
    if solve_milp.last_status != "Optimal" and not arcs:
        return None, el
    try:
        return order_arcs(grid, arcs, s, t), el
    except KeyError:
        return None, el


def order_arcs(grid, arcs, s, t):
    nxt = {grid.edges[k][0]: (k, sp) for k, sp in arcs}
    out, u = [], s
    while u != t:
        k, sp = nxt[u]; out.append((k, sp)); u = grid.edges[k][1]
    return out


def path_cells(grid, arcs):
    return [grid.edges[arcs[0][0]][0]] + [grid.edges[k][1] for k, _ in arcs]
