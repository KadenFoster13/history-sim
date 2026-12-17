"""Trade: routes between towns, the goods they carry, and what trade does (phase 4 step 4).

Every `trade_every` years, once towns have grown:

  routes     each town (of `trade_town_min` people or more) gets the land it reaches most
             cheaply. Travel is cheapest on open plains, costlier in forest, desert and
             mountains; cheaper with the wheel, on roads inside a state, along rivers where
             people sail, and along coasts by boat (paddling there without sailing is slow).
             Towns whose lands meet are linked, along the cheapest path between them.
  flows      every pair of towns within reach trades by a gravity rule (bigger places and
             nearer ones trade more: size x size / cost^2), carried along the chain of links
             between them, so busy roads and crossroads emerge.
  goods      copper, tin and gold or silver reach towns that lack them from towns that have
             them within `goods_reach` (bronze can be made far from tin, as on Earth).
  knowledge  each link carries what one end knows to the other (much faster than
             overland: systems/technology.py reads `offer`).
  ports      (from 0.25) a coastal cell within `port_reach_km` of the sources of the dearest goods
             (spices, incense, gold and silver) with `port_people` farmers or more, within
             `merchant_reach` of a trading town, is a port of call: it trades as a place of
             `port_size` people even with no town of its own, since merchants
             sailed to the sources of dear goods however small the harbour (Java, Sumatra,
             the Moluccas, the Swahili and incense coasts).
  towns      towns on busy routes grow (crossroads, river ports, coasts) and can be fed more.
  goods      (from 0.15) valuable goods flow from where they come from to the towns that want
             them, on top of the gravity flows: spices, incense, ivory, furs, amber, gold and
             silver, salt (worldgen 1.8 and before), silk (kept silkworms), horses (herders),
             crafts (towns) and grain (farmland by rivers and coasts, for big cities). How far
             a good is worth carrying depends on its value per weight (spices and silk cross
             oceans, grain hardly leaves its river), so long routes form: the Indian Ocean, a
             silk road, caravans across deserts. All goods together add `goods_share` of the
             gravity flows' volume. Tropical seas are cheaper for sailors (steady trade winds
             and monsoons).

The `trade` layer is the volume passing through each cell (for the Trade map mode).
"""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from .geo import shift
from worldgen.hydrology import cell_river_flow

from ..core.simulation import System
from .geo import coast as geo_coast
from .geo import strait as geo_strait
from .geo import DIRECTIONS4, cell_scale, great_circle_km, touches
from .population import FARMING, HERDING, TRAVEL, _by_biome

GOODS = ("copper_near", "tin_near", "precious_near")
# Traded goods: (value per weight, how fast trade in it falls off with distance).
TRADE_GOODS = {"spices": (10, 0.8), "silk": (10, 0.8), "precious": (10, 0.8), "incense": (8, 0.8),
               "ivory": (6, 1.3), "furs": (5, 1.3), "amber": (5, 1.3), "stones": (8, 0.8), "horses": (3, 1.3),
               "crafts": (3, 1.3), "salt": (2, 1.8), "grain": (1, 2.5)}


class Trade(System):
    name = "trade"

    def __init__(self):
        self.every = None

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.trade_every
        self.scale = cell_scale(world, cfg)
        self.world = world
        h, w = world.ocean.shape
        self.n = h * w
        self.xyz = np.stack(world.grid.xyz, axis=-1).reshape(-1, 3)
        land = ~world.ocean & ~world.lake
        self.land = land
        sea = world.ocean.copy()
        coast_sea = sea & touches(land)
        for _ in range(max(0, int(round(1 / self.scale)) - 1)):    # the same width in km on fine maps
            coast_sea |= sea & touches(coast_sea)
        self.coast_sea = coast_sea
        # Open water within `open_sea_km` of land: crossed only by peoples with seagoing ships
        # (outriggers, monsoon dhows, Phoenician ships), from the nearest shore.
        from scipy.ndimage import distance_transform_edt
        kpp0 = world.grid.km_per_px
        dist, (ri, ci) = distance_transform_edt(sea, return_indices=True)
        self.open_sea = sea & ~coast_sea & (dist * kpp0 <= cfg.open_sea_km)
        self.open_shore = (ri * w + ci).ravel()          # each sea cell's nearest land cell
        self.mask = land | coast_sea | self.open_sea
        # Ports of call: coasts at or next to the sources of the dearest goods (spices,
        # incense, gold and silver) or a short sail from them (`port_reach_km`: Java beside
        # Sumatra's pepper). Merchants sail to them however small the harbour.
        dear = np.zeros(land.shape, np.float32)
        for g in ("spices", "incense"):
            layer = getattr(world, g, None)
            if layer is not None:
                dear = np.maximum(dear, layer)
        gold, silver = getattr(world, "gold", None), getattr(world, "silver", None)
        if gold is not None and silver is not None:
            dear = np.maximum(dear, np.clip(gold + silver, 0, 1))
        to_dear = distance_transform_edt(~(land & (dear >= cfg.port_goods))) * kpp0
        self.port_site = (land & geo_coast(world) & (to_dear <= cfg.port_reach_km)).ravel()
        self.base = np.where(land, _by_biome(world.biome, TRAVEL, 1.5) * (1 + world.slope_m_per_km / 40), 1.0
                             ).astype(np.float32)
        self.river = land & (cell_river_flow(world) > 1000)
        self.strait = geo_strait(world)             # ships sail through straits narrower than a cell
        lat = np.abs(world.grid.lat)
        self.tropic = np.clip((30 - lat) / 10, 0, 1).astype(np.float32)
        from worldgen import SPECIES
        keys = [s.key for s in SPECIES]
        self._silk = keys.index("silkworm") if "silkworm" in keys else None
        self._horse = keys.index("horse") if "horse" in keys else None
        self.goods_volume = 0.0
        kpp = world.grid.km_per_px
        cos_lat = np.maximum(np.cos(np.radians(world.grid.lat)), 0.05)
        idx = np.arange(self.n).reshape(h, w)
        east = self.mask & np.roll(self.mask, -1, axis=1)
        south = self.mask[:-1] & self.mask[1:]
        self.ea = np.concatenate([idx[east], idx[:-1][south]])
        self.eb = np.concatenate([np.roll(idx, -1, axis=1)[east], idx[1:][south]])
        self.ekm = np.concatenate([(kpp * cos_lat)[east], np.full(int(south.sum()), kpp)]).astype(np.float64)
        state.add_layer("trade", np.float32, record="snapshot")
        self.offer = np.zeros(self.n, np.uint64)        # knowledge arriving by trade, per cell
        self.offer_weight = np.zeros(self.n, np.float32)
        self.goods = {g: np.zeros(self.n, bool) for g in GOODS}    # goods arriving by trade
        self.relay = {}                                  # ... and hand to hand (copper, tin)
        self.corridor = np.zeros(self.n, bool)           # the roads stones take to towns
        state.add_layer("relay", np.uint8, record="snapshot")
        state.tables["trade"] = self
        self.links = []
        self.towns = np.zeros(0, np.int64)
        self._stats(state, 0, 0.0, 0.0)

    # ------------------------------------------------------------------ step
    def step(self, state):
        cfg = state.config
        self._relay(state)
        size = state.cells.get("settlement")
        if size is None:
            return
        real = np.flatnonzero((size.ravel() >= cfg.trade_town_min) & self.mask.ravel())
        if len(real) < 2:
            return
        tech = state.cells.get("tech")
        cost = self._costs(state, tech)
        wt = self.ekm * 0.5 * (cost[self.ea] + cost[self.eb])
        graph = coo_matrix((np.concatenate([wt, wt]), (np.concatenate([self.ea, self.eb]),
                                                      np.concatenate([self.eb, self.ea]))),
                           shape=(self.n, self.n)).tocsr()
        towns = real
        if cfg.port_people > 0:
            pop = state.cells["population"].ravel()
            port = self.port_site & (pop >= cfg.port_people) & (state.cells["subsistence"].ravel() == FARMING)
            port[real] = False
            if port.any():           # only where merchants from a town come calling
                reach = dijkstra(graph, directed=False, indices=real, min_only=True, limit=cfg.merchant_reach)
                port &= np.isfinite(reach)
                towns = np.union1d(real, np.flatnonzero(port))
        else:
            port = np.zeros(self.n, bool)
        dist, pred, src = dijkstra(graph, directed=False, indices=towns, min_only=True,
                                   return_predecessors=True, limit=cfg.trade_link_cost)
        # Links: where two towns' lands meet, the cheapest crossing.
        sa, sb = src[self.ea], src[self.eb]
        ok = (sa >= 0) & (sb >= 0) & (sa != sb)
        if not ok.any():
            self._clear(state)
            return
        node_of = np.full(self.n, -1, np.int64)
        node_of[towns] = np.arange(len(towns))
        na, nb = node_of[sa[ok]], node_of[sb[ok]]
        lc = dist[self.ea[ok]] + wt[ok] + dist[self.eb[ok]]
        lo, hi = np.minimum(na, nb), np.maximum(na, nb)
        key = lo.astype(np.int64) * len(towns) + hi
        order = np.lexsort((lc, key))
        first = np.ones(len(order), bool)
        first[1:] = key[order][1:] != key[order][:-1]
        pick = order[first]
        link_a, link_b, link_cost = lo[pick], hi[pick], lc[pick]
        cross_a, cross_b = self.ea[ok][pick], self.eb[ok][pick]
        swap = na[pick] != link_a                        # crossing cells belong to (a, b) in order
        cross_a, cross_b = np.where(swap, cross_b, cross_a), np.where(swap, cross_a, cross_b)
        nt, nl = len(towns), len(link_a)
        # Flows between all towns within reach, carried along the cheapest chains of links.
        tgraph = coo_matrix((np.concatenate([link_cost, link_cost]),
                             (np.concatenate([link_a, link_b]), np.concatenate([link_b, link_a]))),
                            shape=(nt, nt)).tocsr()
        tdist, tpred = dijkstra(tgraph, directed=False, return_predecessors=True, limit=cfg.trade_reach)
        people = np.maximum(size.ravel()[towns], np.where(port[towns], cfg.port_size, 0.0)).astype(np.float64) / 1e4
        naming = state.tables.get("naming")
        if naming is not None and hasattr(naming, "trait_of"):   # merchant peoples trade more
            merc = naming.trait_of("mercantile", state.cells["culture"].ravel()[towns])
            people = people * np.sqrt(1 + cfg.trait_mercantile * (merc - 0.5) * 2)
        gov = state.tables.get("government")
        if gov is not None:                                       # merchant republics trade more
            people = people * np.where(gov.forms(state.cells["state"].ravel()[towns]) == 4,
                                       1 + cfg.gov_merchant_trade, 1.0)
        d = np.maximum(tdist, cfg.trade_near) / 100.0
        flow = np.where(np.isfinite(tdist), people[:, None] * people[None, :] / d ** 2, 0.0)
        np.fill_diagonal(flow, 0.0)
        link_id = np.full((nt, nt), -1, np.int32)
        link_id[link_a, link_b] = np.arange(nl)
        link_id[link_b, link_a] = np.arange(nl)
        far = np.where(np.isfinite(tdist), tdist, np.inf)
        order = np.argsort(far, axis=1).astype(np.int32)
        volume = _accumulate(tpred.astype(np.int32), flow, link_id, order, nl)
        goods = self._goods_flows(state, cfg, towns, src, tgraph, people, flow, nt, graph)
        if goods is not None:
            gflow, gpred = goods
            gorder = np.argsort(np.where(np.isfinite(gflow[1]), gflow[1], np.inf), axis=1).astype(np.int32)
            gvol = _accumulate(gpred.astype(np.int32), gflow[0], link_id, gorder, nl)
            self.goods_volume = float(gvol.sum())
            volume = volume + gvol
        # Volume on the map: along each link's path, from each end back to its town.
        trade = np.zeros(self.n, np.float32)
        _paint(pred.astype(np.int64), cross_a.astype(np.int64), cross_b.astype(np.int64),
               volume.astype(np.float32), trade)
        state.cells["trade"][:] = trade.reshape(state.shape)
        # The longest distance goods travel (pairs that trade more than a trickle).
        xyz_t = self.xyz[towns]
        strong = flow >= cfg.trade_min_flow
        longest = 0.0
        if strong.any():
            i, j = np.nonzero(strong)
            longest = float(great_circle_km(xyz_t[i], xyz_t[j]).max())
        self._goods(state, towns, tdist, src, dist)
        self._knowledge(state, tech, towns, link_a, link_b, volume)
        self.links = [(int(towns[a]), int(towns[b]), float(v)) for a, b, v in zip(link_a, link_b, volume)]
        self.towns = towns                       # the trading towns when routes were last worked out
        self._stats(state, nl, float(volume.sum()), longest)

    def _relay(self, state):
        """Relay trade: dear, light goods passed hand to hand across peopled land, below the
        towns' routes. Prestige stones and amber go up to relay_stone_km to the towns that want
        them; the paths they take are the corridors (the lapis road from Badakhshan). Copper and
        tin from found deposits go relay_metal_km hand to hand, farther along the corridors (the
        same hands: tin went west with the lapis). Empty country costs relay_empty times more,
        so a corridor breaks when the people along it go."""
        cfg, world = state.config, self.world
        from .geo import cell_area_km2
        if not hasattr(self, "_area"):
            self._area = cell_area_km2(world)
        pop = state.cells["population"].ravel()
        land = self.land.ravel()
        peopled = land & (pop / np.maximum(np.asarray(self._area, np.float64).ravel(), 1e-6) >= cfg.relay_density)
        cost = np.where(peopled, 1.0, cfg.relay_empty) * self.base.ravel()
        if not hasattr(self, "_land_edge"):
            self._land_edge = land[self.ea] & land[self.eb]
        ea, eb, km = self.ea[self._land_edge], self.eb[self._land_edge], self.ekm[self._land_edge]

        def graph(c):
            wt = km * 0.5 * (c[ea] + c[eb])
            return coo_matrix((np.concatenate([wt, wt]), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))),
                              shape=(self.n, self.n)).tocsr()

        value = np.zeros(self.n, np.float32)
        for g in ("stones", "amber"):
            layer = getattr(world, g, None)
            if layer is not None:
                value = np.maximum(value, np.asarray(layer, np.float32).ravel())
        # Each source (a connected patch of stone country) sends its own: lapis was wanted in
        # Mesopotamia though Anatolia's obsidian lay nearer.
        if not hasattr(self, "_stone_patch"):
            from scipy.ndimage import label
            lab, _ = label((value >= cfg.relay_source).reshape(state.shape) & self.land,
                           structure=np.ones((3, 3), int))
            self._stone_patch = lab.ravel()
        patch = self._stone_patch
        corridor = np.zeros(self.n, bool)
        size = state.cells.get("settlement")
        worked = np.unique(patch[(patch > 0) & (pop > 0)])
        if len(worked) and size is not None:
            g = graph(cost)
            town = (size.ravel() >= cfg.trade_town_min) & land
            for k in worked:
                src = np.flatnonzero((patch == k) & (pop > 0))
                dist, pred, _ = dijkstra(g, directed=False, indices=src, min_only=True,
                                         return_predecessors=True, limit=cfg.relay_stone_km)
                ends = np.flatnonzero(town & np.isfinite(dist))
                if len(ends):
                    road = np.zeros(self.n, bool)          # this source's own roads, traced in full
                    _trace(pred.astype(np.int64), ends.astype(np.int64), road)
                    corridor |= road
        self.corridor = corridor
        state.cells["relay"][:] = corridor.reshape(state.shape)
        relay = {}
        mining = state.tables.get("mining")
        if mining is not None and "found" in state.cells:
            from .mining import BIT
            found = state.cells["found"].ravel()
            gm = graph(cost * np.where(corridor, cfg.relay_corridor, 1.0))
            for need, r in (("copper_near", "copper"), ("tin_near", "tin")):
                src = np.flatnonzero((mining.rich[r].ravel() > 0) & ((found & np.uint8(1 << BIT[r])) != 0))
                if len(src):
                    d = dijkstra(gm, directed=False, indices=src, min_only=True, limit=cfg.relay_metal_km)
                    relay[need] = np.isfinite(d) & (pop > 0)
        self.relay = relay

    def _costs(self, state, tech):
        """Travel cost per cell (x km) with what each place knows."""
        cfg = state.config
        cost = self.base.ravel().copy()
        land = self.land.ravel()
        if tech is not None:
            from ..tech import bit
            t = tech.ravel()
            has = lambda key: (t & np.uint64(bit(key))) != 0
            cost = np.where(land & has("wheel"), cost * (1 - cfg.wheel_saving), cost)
            own = state.cells.get("state")
            if own is not None:
                cost = np.where(land & has("roads") & (own.ravel() > 0), cost * (1 - cfg.roads_saving), cost)
            sail = has("sailing")
            cost = np.where(self.river.ravel() & sail, np.minimum(cost, cfg.river_cost), cost)
            # A strait narrower than a cell (the Bosporus): sailed as coastal water.
            strait = self.strait.ravel()
            cost = np.where(strait, np.minimum(cost, np.where(sail, cfg.sea_cost_sail, cfg.sea_cost)), cost)
            # Coastal waters: by sail where the shore's people sail, else paddling.
            sail_grid = sail.reshape(state.shape)
            shore = np.zeros(state.shape, bool)
            for dy, dx in DIRECTIONS4:
                shore |= shift(sail_grid, dy, dx)
            sea = self.coast_sea.ravel()
            cost = np.where(sea, np.where(shore.ravel(), cfg.sea_cost_sail, cfg.sea_cost), cost)
            # Steady trade winds and monsoons make tropical seas regular sailing.
            cost = np.where(sea & shore.ravel(), cost * (1 - cfg.monsoon_saving * self.tropic.ravel()), cost)
            # A seafaring people sails more cheaply; a people of the land builds and keeps
            # roads, caravans and river barges instead.
            naming = state.tables.get("naming")
            if naming is not None and hasattr(naming, "trait_cells") and cfg.trait_seafaring > 0:
                s = naming.trait_cells(state, "seafaring")
                lean = (s - 0.5) * 2
                ashore = np.full(state.shape, 0.0)
                for dy, dx in DIRECTIONS4:
                    ashore = np.maximum(ashore, shift(np.where(self.land, lean, -1.0), dy, dx))
                cost = np.where(land, cost * (1 + cfg.trait_seafaring * lean.ravel()), cost)
                cost = np.where(sea, cost * (1 - cfg.trait_seafaring * np.clip(ashore.ravel(), -1, 1)), cost)
            # Open water: by seagoing ships where the nearest shore's people build them.
            deep = has("seagoing")[self.open_shore]
            open_sea = self.open_sea.ravel()
            cost = np.where(open_sea, np.where(deep, cfg.open_sea_cost * (1 - cfg.monsoon_saving * self.tropic.ravel()),
                                               cfg.closed_sea_cost), cost)
        else:
            cost = np.where(self.coast_sea.ravel(), cfg.sea_cost, cost)
            cost = np.where(self.open_sea.ravel(), cfg.closed_sea_cost, cost)
        return cost.astype(np.float64)

    def freight_graph(self, state, wt=None):
        """Freight costs (`freight_weights`) as a graph over the cells."""
        if wt is None:
            wt = self.freight_weights(state)
        return coo_matrix((np.concatenate([wt, wt]), (np.concatenate([self.ea, self.eb]),
                                                     np.concatenate([self.eb, self.ea]))),
                          shape=(self.n, self.n)).tocsr()

    def freight_weights(self, state):
        """The cost of carrying bulk food along each edge between cells (`ea`, `eb`: km x
        cost per km, plains on foot = 1). Grain is far more sensitive to the route than dear goods: by sea,
        river and land about 1 : 5 : 30-50 (Diocletian's price edict), so cities are fed by
        water. Settlements read it for the towns' food (systems/settlements.py)."""
        cfg = state.config
        tech = state.cells.get("tech")
        cost = self.base.ravel().astype(np.float64)
        land = self.land.ravel()
        sea = self.coast_sea.ravel()
        river = self.river.ravel()
        strait = self.strait.ravel()
        open_sea = self.open_sea.ravel()
        if tech is not None:
            from ..tech import bit
            t = tech.ravel()
            has = lambda key: (t & np.uint64(bit(key))) != 0
            cost = np.where(land & has("wheel"), cost * (1 - cfg.freight_wheel_saving), cost)
            own = state.cells.get("state")
            if own is not None:
                cost = np.where(land & has("roads") & (own.ravel() > 0), cost * (1 - cfg.freight_roads_saving), cost)
            sail = has("sailing")
            cost = np.where(river, np.minimum(cost, np.where(sail, cfg.freight_river, cfg.freight_river_paddle)), cost)
            boat = np.where(sail, cfg.freight_sea_sail, cfg.freight_sea_paddle)
            cost = np.where(strait, np.minimum(cost, boat), cost)
            sail_grid = sail.reshape(state.shape)
            shore = np.zeros(state.shape, bool)
            for dy, dx in DIRECTIONS4:
                shore |= shift(sail_grid, dy, dx)
            cost = np.where(sea, np.where(shore.ravel(), cfg.freight_sea_sail, cfg.freight_sea_paddle), cost)
            deep = has("seagoing")[self.open_shore]
            cost = np.where(open_sea, np.where(deep, cfg.freight_open_sea, cfg.closed_sea_cost), cost)
        else:
            cost = np.where(river, np.minimum(cost, cfg.freight_river_paddle), cost)
            cost = np.where(strait, np.minimum(cost, cfg.freight_sea_paddle), cost)
            cost = np.where(sea, cfg.freight_sea_paddle, cost)
            cost = np.where(open_sea, cfg.closed_sea_cost, cost)
        return self.ekm * 0.5 * (cost[self.ea] + cost[self.eb])

    def _supply(self, state):
        """Goods each cell yields (per good, in rich-cell units): gathered, mined or kept by the
        people living there, as many as are needed to work it."""
        cfg, world = state.config, self.world
        from .geo import cell_area_km2
        if not hasattr(self, "_area"):
            self._area = cell_area_km2(world)
        pop = state.cells["population"]
        work = np.clip(pop / np.maximum(self._area * cfg.goods_density, 1e-6), 0, 1) * self.scale ** 2
        out = {}
        for g in ("spices", "incense", "ivory", "furs", "amber", "stones", "salt"):
            layer = getattr(world, g, None)
            if layer is not None:
                out[g] = layer * work
        gold, silver = getattr(world, "gold", None), getattr(world, "silver", None)
        if gold is not None and silver is not None:
            out["precious"] = np.clip(gold + silver, 0, 1) * work
        tamed = state.cells.get("tamed")
        mode = state.cells["subsistence"]
        if tamed is not None and self._silk is not None:
            out["silk"] = ((tamed >> np.uint32(self._silk)) & 1).astype(np.float32) * work
        if tamed is not None and self._horse is not None:
            out["horses"] = (((tamed >> np.uint32(self._horse)) & 1) * (mode == HERDING)).astype(np.float32) * work
        size = state.cells.get("settlement")
        if size is not None:
            out["crafts"] = size / 1e4
        water = self.river | geo_coast(self.world)
        out["grain"] = np.where((mode == FARMING) & water, pop / 1e5, 0.0)
        return out

    def _goods_flows(self, state, cfg, towns, src, tgraph, people, gravity, nt, graph=None):
        """Flows of valuable goods between towns: supply x demand x value / cost^falloff,
        over longer reach than the gravity flows, scaled to `goods_share` of their volume."""
        if cfg.goods_share <= 0 or nt < 2:
            return None
        supply = self._supply(state)
        node_of = np.full(self.n, -1, np.int64)
        node_of[towns] = np.arange(nt)
        home = np.where(src >= 0, node_of[np.maximum(src, 0)], -1)
        ok = home >= 0
        # Merchants go to the sources of dear goods: a spice island with no town of its own
        # sells through a port far off (the Moluccas through Java and Malacca).
        far_home, far_ok = home, ok
        if graph is not None and cfg.merchant_reach > cfg.trade_link_cost:
            _, _, src2 = dijkstra(graph, directed=False, indices=towns, min_only=True,
                                  return_predecessors=True, limit=cfg.merchant_reach)
            far_home = np.where(src2 >= 0, node_of[np.maximum(src2, 0)], -1)
            far_ok = far_home >= 0
        gdist, gpred = dijkstra(tgraph, directed=False, return_predecessors=True, limit=cfg.trade_goods_reach)
        d = np.maximum(gdist, cfg.trade_near) / 100.0
        reach = np.isfinite(gdist)
        demand = people.copy()
        own = state.cells.get("state")
        polity = state.tables.get("polity")
        if own is not None and polity is not None:
            kinds = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in polity.records], bool)
            sid = own.ravel()[towns]
            demand = demand * (1 + cfg.goods_court_demand * kinds[np.minimum(sid, len(kinds) - 1)])
        flow = np.zeros((nt, nt), np.float64)
        for g, (value, falloff) in TRADE_GOODS.items():
            cell = supply.get(g)
            if cell is None:
                continue
            if value >= cfg.merchant_value:
                s = np.bincount(far_home[far_ok], weights=cell.ravel()[far_ok], minlength=nt)
            else:
                s = np.bincount(home[ok], weights=cell.ravel()[ok], minlength=nt)
            if s.sum() <= 0:
                continue
            dem = demand
            if g == "grain":   # only big cities buy grain from afar
                dem = np.where(people * 1e4 >= cfg.grain_city, demand, 0.0)
            f = value * s[:, None] * dem[None, :] / d ** falloff
            flow += np.where(reach, f, 0.0)
        np.fill_diagonal(flow, 0.0)
        total = flow.sum()
        if total <= 0:
            return None
        flow *= cfg.goods_share * float(gravity.sum()) / total
        return (flow, gdist), gpred

    def _goods(self, state, towns, tdist, src, dist):
        """Copper, tin, gold and silver reach towns within `goods_reach` of a town that has
        them, and the lands around those towns."""
        cfg = state.config
        system = state.tables.get("technology")
        if system is None:
            return
        region = (src >= 0) & np.isfinite(dist)
        node_of = np.full(self.n, -1, np.int64)
        node_of[towns] = np.arange(len(towns))
        cell_node = np.where(region, node_of[np.maximum(src, 0)], -1)
        for g in GOODS:
            have = system.static[g][towns]
            if not have.any():
                self.goods[g][:] = False
                continue
            reach = tdist[have].min(axis=0) <= cfg.goods_reach          # towns that get it by trade
            self.goods[g] = (cell_node >= 0) & reach[np.maximum(cell_node, 0)]

    def _knowledge(self, state, tech, towns, link_a, link_b, volume):
        """Each link offers what one end knows to the other, more strongly the busier it is."""
        cfg = state.config
        self.offer[:] = 0
        self.offer_weight[:] = 0
        if tech is None:
            return
        t = tech.ravel()
        weight = (volume / (volume + cfg.trade_half)).astype(np.float32)
        ca, cb = towns[link_a], towns[link_b]
        np.bitwise_or.at(self.offer, cb, t[ca])
        np.bitwise_or.at(self.offer, ca, t[cb])
        np.maximum.at(self.offer_weight, cb, weight)
        np.maximum.at(self.offer_weight, ca, weight)

    def _clear(self, state):
        state.cells["trade"][:] = 0
        self.offer[:] = 0
        self.offer_weight[:] = 0
        for g in GOODS:
            self.goods[g][:] = False
        self.links = []
        self._stats(state, 0, 0.0, 0.0)

    def busy(self, state):
        """0..1 per cell: how busy a place's trade is (half at `trade_half`)."""
        t = state.cells["trade"]
        return t / (t + state.config.trade_half)

    def _stats(self, state, links, volume, longest):
        state.stats.update({"trade_links": links, "trade_volume": volume, "longest_trade_km": longest})


@njit(cache=True)
def _accumulate(pred, flow, link_id, order, nl):
    """Volume on each link: every source's flows pushed back along its shortest-path tree."""
    nt = pred.shape[0]
    volume = np.zeros(nl)
    acc = np.zeros(nt)
    for s in range(nt):
        for j in range(nt):
            acc[j] = flow[s, j]
        for k in range(nt - 1, -1, -1):
            j = order[s, k]
            p = pred[s, j]
            if j == s or p < 0:
                continue
            l = link_id[p, j]
            if l >= 0:
                volume[l] += acc[j]
            acc[p] += acc[j]
    return volume


@njit(cache=True)
def _trace(pred, ends, out):
    """Mark the path from each end back to its source along `pred`."""
    for e in ends:
        c = e
        while c >= 0 and not out[c]:
            out[c] = True
            c = pred[c]


@njit(cache=True)
def _paint(pred, cross_a, cross_b, volume, out):
    """Add each link's volume along its path: from each crossing cell back to its town."""
    for l in range(len(cross_a)):
        v = volume[l]
        for start in (cross_a[l], cross_b[l]):
            c = start
            steps = 0
            while c >= 0 and steps < 100000:
                out[c] += v
                c = pred[c]
                steps += 1
