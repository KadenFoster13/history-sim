"""Contact over land: what carrying knowledge, seeds or stock across a cell costs those who
carry it (traders, herders, smiths), and which cells lie within a given travel of others.
Shared by technology (knowledge across short gaps) and farming (foragers who take up the
crops and herds of farmers they trade with)."""
import numpy as np
from numba import njit
from worldgen.hydrology import cell_river_flow


def contact_travel(world, cfg):
    """Cost of crossing each cell (an open plain is 1): the travel cost by biome and slope,
    as for armies, but deserts crossed on known routes (donkeys, later camels) at
    `tech_desert_travel`; great rivers carry people by boat. Sea and lakes: inf."""
    from .population import TRAVEL, _by_biome
    land = ~world.ocean & ~world.lake
    table = dict(TRAVEL, Desert=cfg.tech_desert_travel, **{"Salt flat": cfg.tech_desert_travel})
    cost = _by_biome(world.biome, table, 1.5) * (1 + world.slope_m_per_km.astype(np.float32) / 40)
    boats = cell_river_flow(world) > cfg.river_travel_flow
    cost = np.where(boats, np.minimum(cost, cfg.river_travel), cost)
    return np.where(land, cost, np.inf).astype(np.float64)


@njit(cache=True)
def cost_reach(src, cost, limit):
    """Cells within `limit` travel (in plain-cell steps; a step costs the mean of its two
    cells' costs, x1.41 on diagonals) of any source cell, by alternating raster sweeps
    (longitude wraps; impassable cells cost inf)."""
    h, w = src.shape
    d = np.full((h, w), np.inf)
    for y in range(h):
        for x in range(w):
            if src[y, x]:
                d[y, x] = 0.0
    dy = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
    dx = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    ln = np.array([1.414, 1.0, 1.414, 1.0, 1.0, 1.414, 1.0, 1.414])
    live = np.zeros(h + 2, np.bool_)         # rows (from 1) with a cell within the limit
    for y in range(h):
        live[y + 1] = src[y].any()
    for sweep in range(4):
        changed = False
        fwd = sweep % 2 == 0
        for yy in range(h):
            y = yy if fwd else h - 1 - yy
            if not (live[y] or live[y + 1] or live[y + 2]):
                continue
            for xx in range(w):
                x = xx if fwd else w - 1 - xx
                c = cost[y, x]
                if not np.isfinite(c):
                    continue
                best = was = d[y, x]
                if was == 0.0:
                    continue
                for k in range(8):
                    ny = y + dy[k]
                    if ny < 0 or ny >= h:
                        continue
                    nx = x + dx[k]
                    if nx < 0:
                        nx += w
                    elif nx >= w:
                        nx -= w
                    v = d[ny, nx]
                    if v > limit:
                        continue
                    nc = cost[ny, nx]
                    if not np.isfinite(nc):
                        continue
                    t = v + ln[k] * 0.5 * (c + nc)
                    if t < best:
                        best = t
                if best < was:
                    d[y, x] = best
                    changed = True
                    if best <= limit:
                        live[y + 1] = True
        if not changed:          # settled: further sweeps would change nothing
            break
    return d <= limit
