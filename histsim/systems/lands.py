"""Natural lands: regions of good country set apart by sea, mountains, escarpments and desert.

Peoples and rulers saw such a land as one country to be held whole: the Nile valley
("the Two Lands"), the Mesopotamian plain ("Sumer and Akkad"), the North China plain, an
island such as Britain. Worked out once per world.

How: good cells (farmable or irrigable) are joined across their lowest passes first, as
water would fill the land (single-linkage on pass height). Two pieces are joined only if
the pass between them rises less than `land_relief_m` above the lower of the two (a range
or an escarpment between a plain and a plateau keeps them apart: the Taurus between
Mesopotamia and Anatolia, the Pyrenees, the Alps) and the joined land stays under
`land_max_km2`. Desert, ice and sea are not good cells, so they part lands too. A land
must be mostly closed in (`land_enclosed`: share of its edge that is sea, poor land or
higher ground); one open to more of the same country on most sides is open country (the
North European plain, the steppe) and counts as none, as do lands under `land_min_km2`.
"""
import numpy as np

from .geo import cell_area_km2


def natural_lands(world, cfg):
    """Label per cell (int32): 0 = no land (sea, poor land, open country, too small), else
    a land id from 1."""
    h, w = world.ocean.shape
    n = h * w
    area = cell_area_km2(world).ravel().astype(np.float64)
    elev = np.maximum(world.elevation_m, 0).ravel().astype(np.float64)
    irrigable = getattr(world, "irrigable", np.zeros(world.ocean.shape, np.float32))
    good = (~world.ocean & ~world.lake & ~getattr(world, "glacial_ice", np.zeros_like(world.ocean))
            & ((world.arable >= cfg.land_good_arable) | (irrigable > 0.3))).ravel()
    idx = np.arange(n).reshape(h, w)
    right = np.roll(idx, -1, axis=1)          # longitude wraps
    down = np.vstack([idx[1:], np.full((1, w), -1)])
    a = np.concatenate([idx.ravel(), idx.ravel()])
    b = np.concatenate([right.ravel(), down.ravel()])
    keep = b >= 0
    a, b = a[keep], b[keep]
    keep = good[a] & good[b]
    a, b = a[keep], b[keep]
    passes = np.maximum(elev[a], elev[b])
    # A river through desert (good only because irrigable) is a thin bond: it holds a valley
    # together only where it hardly rises (Egypt ends at the cataracts, not in the Sudan).
    corridor = ~(world.arable.ravel() >= cfg.land_good_arable)
    passes = passes + cfg.land_corridor_m * (corridor[a] & corridor[b])
    order = np.argsort(passes, kind="stable")

    # Join across passes, lowest first, recording each join as a node of a tree (leaves are
    # cells), so a land too big can later be cut at its highest inner pass.
    parent = np.arange(n)
    node_of = np.arange(n)                    # the tree node each root stands for
    size = area.copy()
    total = elev * area                       # area-weighted elevation sum
    left, right, node_area = [], [], []

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    relief = cfg.land_relief_m
    for e in order:
        ra, rb = find(a[e]), find(b[e])
        if ra == rb:
            continue
        low = min(total[ra] / size[ra], total[rb] / size[rb])
        if passes[e] - low > relief:
            continue
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        left.append(node_of[ra]); right.append(node_of[rb]); node_area.append(size[ra] + size[rb])
        parent[rb] = ra
        size[ra] += size[rb]
        total[ra] += total[rb]
        node_of[ra] = n + len(left) - 1
    left, right, node_area = np.array(left, np.int64), np.array(right, np.int64), np.array(node_area)

    def area_of(node):
        return area[node] if node < n else node_area[node - n]

    roots = np.flatnonzero(good & (np.arange(n) == np.array([find(i) for i in range(n)])))
    piece = np.full(n, -1, np.int64)
    pieces = 0
    stack = [int(node_of[r]) for r in roots]
    while stack:
        node = stack.pop()
        if node >= n and area_of(node) > cfg.land_max_km2:
            stack += [int(left[node - n]), int(right[node - n])]   # cut at its highest pass
            continue
        leaves, todo = [], [node]
        while todo:
            x = todo.pop()
            if x < n:
                leaves.append(x)
            else:
                todo += [int(left[x - n]), int(right[x - n])]
        piece[leaves] = pieces
        pieces += 1
    roots = piece
    # Keep lands big enough and mostly closed in.
    uniq, inv = np.unique(roots, return_inverse=True)
    land_area = np.bincount(inv, weights=area)
    land_mean = np.bincount(inv, weights=elev * area) / np.maximum(land_area, 1e-9)
    lab = inv.reshape(h, w)
    open_edges = np.zeros(len(uniq))
    all_edges = np.zeros(len(uniq))
    # Edge cells: a land cell whose neighbour is not in the same land.
    flat_lab = lab.ravel()
    for shift_r, shift_c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb_idx = np.roll(idx, (shift_r, shift_c), axis=(0, 1)).ravel()
        if shift_r == 1:
            nb_idx = nb_idx.copy(); nb_idx[:w] = -1
        if shift_r == -1:
            nb_idx = nb_idx.copy(); nb_idx[-w:] = -1
        ok = good & (nb_idx >= 0)
        ok &= np.where(nb_idx >= 0, flat_lab[np.maximum(nb_idx, 0)] != flat_lab, True)
        cells = np.flatnonzero(ok)
        j = nb_idx[cells]
        own_land = flat_lab[cells]
        # Open: the neighbour is good land not much higher than this land.
        is_open = good[j] & (elev[j] - land_mean[own_land] < cfg.land_relief_m)
        np.add.at(all_edges, own_land, 1)
        np.add.at(open_edges, own_land, is_open)
    # Edges onto sea or poor land count as closed (in all_edges, not open_edges).
    enclosed = 1 - open_edges / np.maximum(all_edges, 1)
    keep = (land_area >= cfg.land_min_km2) & (enclosed >= cfg.land_enclosed) & (uniq >= 0)
    new_id = np.zeros(len(uniq), np.int32)
    new_id[keep] = np.arange(1, keep.sum() + 1)
    return new_id[lab]


def land_shares(labels, own, pop):
    """held[(land, state)]: people of each land held by each state, and each land's people."""
    m = (labels > 0) & (pop > 0)
    n_lands = int(labels.max()) + 1
    if not m.any():
        return {}, np.zeros(n_lands)
    key = labels[m].astype(np.int64) * 65536 + own[m].astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    sums = np.bincount(inv, weights=pop[m])
    held = {(int(k // 65536), int(k % 65536)): float(v) for k, v in zip(uniq, sums)}
    total = np.bincount(labels[m], weights=pop[m], minlength=n_lands)
    return held, total
