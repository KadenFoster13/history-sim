"""Settlements: villages become towns, and towns cities.

Farmers live in villages (part of each cell's population). Towns and cities grow where
three things meet:

  time      farming has been around for thousands of years: crafts, trade, temples and
            chiefs take time to appear (`town_delay_years`, `town_ramp_years`)
  people    a dense farming hinterland (the cells around) to feed townsfolk
  site      a good place: on a big river, a coast, a lake, a river mouth; plus luck

In each neighbourhood, the best site becomes the central place and draws a share of its
hinterland's people; towns grow and decline gradually, and an established town keeps an
advantage over newcomers (incumbency). Townspeople are fed by the hinterland, so a town
adds to what its cell can feed.

No place grows beyond what can be brought to it to eat (0.31). Farmers grow more than they
eat (`surplus_share`, more as farming intensifies), and each farm's surplus goes to the town
it reaches most cheaply by freight: overland most of it is eaten on the way within a few
hundred km, by river and sea far less (`grain_reach`, trade.freight_graph). Only part of it
is gathered (`collect_*`): little by villages' chiefs and temples, more as ranking grows, within a state, with
writing, officials and coinage. A region's main place eats `central_place_share` of what is
gathered. A state's capital also takes `tribute` (x cohesion) of what its other towns
gather, carried along the chain of towns whose lands meet (provincial granaries to the
capital), less what is eaten on the way: Rome fed by Egypt's grain, Chang'an and Kaifeng by
the canals' tax grain. A city of `grain_city` people or more with more reason to grow than
food buys other towns' spare grain the same way, more readily with coinage (Athens on Black
Sea grain, Flanders on the Baltic's). So the first cities stay small, and the great cities
are capitals and ports on cheap water routes into rich farmland.

Around each central place the rest of a region's townspeople live in a ladder of smaller
towns (rank-size: about ten times as many places above each tenfold-smaller size). Those
are not named one by one: the `small_towns` layer counts them per cell.

A place of `town_min` people or more is a named town (in the language of the culture
living there); 10,000 or more is a city. The `settlement` layer is the size of the
largest place in each cell, and `settlement_id` which named place it is.
"""
import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from worldgen import BIOME_ID
from worldgen.generator import smoothstep

from .geo import shift
from worldgen.hydrology import cell_river_flow
from worldgen.noise import Perlin3, fbm

from ..core.simulation import System
from .geo import coast as geo_coast
from .geo import cell_area_km2, cell_scale, touches
from .population import FARMING, HERDING

CITY = 10_000


class Settlements(System):
    name = "settlements"

    def __init__(self):
        self.every = None

    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.scale = cell_scale(world, cfg)
        self.area = cell_area_km2(world)
        land = ~world.ocean & ~world.lake
        self.land = land
        flow = cell_river_flow(world)
        river = land & (flow > 300)
        big_river = land & (flow > 3000)
        coast = land & geo_coast(world)
        lake = land & touches(world.lake)
        noise = np.exp(0.35 * fbm(Perlin3(world.cfg.seed * 7919 + state.seed * 17 + 9090), world.grid.xyz, 20, 2))
        self.site = ((1 + cfg.river_site * river + cfg.river_site * big_river + cfg.coast_site * coast
                      + 0.3 * lake + 0.5 * (river & coast)) * noise * land).astype(np.float32)
        self.site_mean = float(self.site[land].mean()) if land.any() else 1.0
        # What a place's name may be about.
        hills = land & (world.slope_m_per_km > 25)
        biome = world.biome
        self.features = {
            "river": river, "ford": river & ~big_river, "sea": coast, "bay": coast & ~hills,
            "lake": lake, "hill": hills, "stone": hills | (world.elevation_m > 1200),
            "forest": np.isin(biome, [BIOME_ID[b] for b in ("Temperate forest", "Boreal forest",
                                                             "Tropical rainforest", "Temperate rainforest")]),
            "marsh": biome == BIOME_ID["Wetland"],
            "desert": np.isin(biome, [BIOME_ID[b] for b in ("Desert", "Salt flat")]),
            "plain": np.isin(biome, [BIOME_ID[b] for b in ("Grassland", "Savanna")]),
        }

        self.water = (river | coast | lake).astype(np.float32)          # food can come by boat
        state.add_layer("settlement", np.float32, record="snapshot")
        state.add_layer("small_towns", np.float32, record="snapshot")     # towns below the main place
        state.add_layer("settlement_id", np.int32, record="changes")
        state.add_layer("farming_since", np.int32, fill=-(2 ** 31), record="changes")
        state.tables["settlements"] = [None]      # id 0 = none
        state.saved_tables.add("settlements")
        self._by_cell = {}                         # cell -> settlement id (kept after abandonment)
        self._first_town = self._first_city = False
        self._largest = None
        self._largest_event_year = -10 ** 9
        self._shed = None                          # (cells, their town, share that arrives) by freight
        self._nodes = np.zeros(0, np.int64)        # the towns (cells) whose lands were worked out
        self._node_of = np.full(land.size, -1, np.int64)
        self._tgraph = None                        # freight costs between towns whose lands meet
        self._cap_dist = {}                        # a capital's node -> freight cost to each town
        self._shed_year = None
        self._is_source = np.zeros(land.size, bool)
        self.fed = np.zeros(land.shape, np.float32)   # food reaching each main place (people it feeds)
        self.grain_pull = np.zeros(land.shape, np.float32)   # how hungry for more grain each farm's market is
        self._sold = np.zeros(land.size)
        state.tables["foodsheds"] = self          # farming reads grain_pull (draining marsh for markets)
        self._stats(state)

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        dt = self.every
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        since = state.cells["farming_since"]
        # Farming's age in each cell (time for crafts, trade, temples and chiefs), and the
        # farmers (and some herders) who feed townspeople. Compiled, cell by cell.
        complexity = np.empty(pop.shape)
        farm_pop = np.empty(pop.shape)
        # Hemmed-in farmland (a river oasis in desert, a valley between mountains and sea)
        # packs its people together: towns come sooner there, as states do (Carneiro).
        polity = state.tables.get("polity")
        circ = getattr(polity, "circumscribed", None)
        soon = (np.ones(pop.shape) if circ is None
                else 1 - cfg.town_circumscription_sooner * np.asarray(circ, np.float64))
        _town_inputs(since.ravel(), mode.ravel(), pop.ravel(), state.year, FARMING, HERDING,
                     cfg.town_delay_years, cfg.town_ramp_years, np.ascontiguousarray(soon).ravel(),
                     complexity.ravel(), farm_pop.ravel())
        r = max(1, round(cfg.hinterland_km / state.world.grid.km_per_px))
        hinter = _box(farm_pop, r, np.add)
        # The hinterland's density counts the land that feeds people, not the desert or
        # mountains around it: a river oasis (the Nile, the Mesopotamian plain) is as dense
        # as its fields, however much empty land lies beyond them.
        self._hinter_area = _box(self.area * self.land * (farm_pop > 0), r, np.add)
        size = state.cells["settlement"]
        trade = state.tables.get("trade")
        traded = state.cells["trade"] if trade is not None else np.zeros(1, np.float32)
        # Each place's urban share, site (crossroads and ports count more), and its score
        # as a central place.
        share = np.empty(pop.shape)
        site = np.empty(pop.shape)
        score = np.empty(pop.shape)
        _town_scores(hinter.ravel(), self._hinter_area.ravel(), complexity.ravel(), self.site.ravel(),
                     traded.ravel(), trade is not None, cfg.trade_half, cfg.trade_site, size.ravel(),
                     cfg.urban_share_max, cfg.urban_density_ref, cfg.incumbency,
                     share.ravel(), site.ravel(), score.ravel())
        # Towns live on surplus that keeps and can be counted and carried: grain. Where
        # people farm roots, tubers and tree crops (dug or picked as needed, quick to rot),
        # far fewer live in towns (highland New Guinea: dense farmers, no towns).
        farming = state.tables.get("farming")
        keep = 1.0
        if farming is not None and hasattr(farming, "storable_share"):
            keep = cfg.unstorable_towns + (1 - cfg.unstorable_towns) * farming.storable_share(state)
            share *= keep
            score *= keep
        centre = _centres(score, 2 * r)            # hinterlands that touch, not overlap
        # The food that can feed townspeople: farmers' surplus (more where farming is
        # intensive), what keeps of it, carried to each farm's nearest town by freight.
        intensity = state.cells.get("intensity")
        rate = cfg.surplus_share + (cfg.surplus_intensive * intensity if intensity is not None else 0.0)
        surplus = rate * np.maximum(farm_pop - size, 0) * keep
        gathered = self._collection(state) * self._food(state, surplus, centre, r)
        kept, tribute = self._tribute(state, gathered)
        self.fed = (cfg.central_place_share * kept + tribute).astype(np.float32)
        quality = np.clip(site / self.site_mean, 0.5, 2.5)
        target = np.where(centre, cfg.central_place_share * share * hinter * quality, 0)
        # A town can't outgrow the people around it for long: its own townspeople plus the
        # farmers of an 800-px cell's ~2,500 km2 around it, whatever the map's cell size
        # (on a fine map that area spans several cells; on a coarse one it is part of one).
        people = np.maximum(pop, 0)
        if self.scale == 1:
            nearby = people
        else:
            town_people = np.minimum(size, people)
            k = int(0.5 / self.scale + 1e-9)
            if k == 0:
                nearby = town_people + (people - town_people) / self.scale ** 2
            else:
                around = _box(people, k, np.add) - town_people
                nearby = town_people + around * (1 / self.scale ** 2 - 1) / ((2 * k + 1) ** 2 - 1)
        target = np.minimum(target, 0.9 * nearby + target * 0.1)
        draw = self._capital_draw(state, target.shape)
        self.fed = (self.fed + self._buy(state, target + draw, self.fed)).astype(np.float32)
        self._grain_pull(target + draw, self.fed)
        self._capitals(state, target, dt, self.fed, draw)
        want = float(target.sum())
        target = np.minimum(target, self.fed)
        # Share of the main places' reason to grow that their food can't feed.
        self._short = 1 - float(target.sum()) / want if want > 0 else 0.0
        # Smaller towns: up to half the size of their area's main place.
        self._small_towns(state, share, farm_pop, _box_max(target, 2 * r))
        # More people than food: hunger and flight empty a place within a generation
        # (`starve_years`), down to what it can eat; beyond that places grow and decline
        # slowly toward their reason to be big (`settlement_years`).
        floor = np.maximum(target, self.fed)
        over = size > floor
        if over.any():
            self._starving(state, size, over)
            size[over] += (floor[over] - size[over]) * (1 - np.exp(-dt / cfg.starve_years))
        size += (target - size) * (1 - np.exp(-dt / cfg.settlement_years))
        size[size < 50] = 0
        self._places(state)
        self._stats(state)

    def _collection(self, state):
        """Share of the food reaching each place that is gathered to feed townspeople (0..1):
        little where villages' chiefs and temples gather it, more with social ranking (temples
        and chiefs before states: Uruk), more within a state (half that in
        a chiefdom), with writing (records, granaries), officials and coinage (markets)."""
        cfg = state.config
        org = np.zeros(self.land.shape)
        own = state.cells.get("state")
        if own is not None:
            polity = state.tables.get("polity")
            records = state.tables.get("states") or []
            chief = None
            if polity is not None and hasattr(polity, "_lookups") and len(records) > 1:
                chief = polity._lookups(len(records))[1]
            if chief is not None and len(chief):
                o = np.clip(own, 0, len(chief) - 1)
                org += cfg.collect_state * np.where(own > 0, np.where(chief[o], 0.5, 1.0), 0.0)
            else:
                org += cfg.collect_state * (own > 0)
        rank = state.cells.get("ranking")
        if rank is not None:
            org += cfg.collect_rank * rank
        tech = state.cells.get("tech")
        if tech is not None:
            from ..tech import bit
            for key, w in (("writing", cfg.collect_writing), ("bureaucracy", cfg.collect_officials),
                           ("coinage", cfg.collect_coinage)):
                org += w * ((tech & np.uint64(bit(key))) != 0)
        return cfg.collect_base + (1 - cfg.collect_base) * np.clip(org, 0, 1)

    def _food(self, state, surplus, centre, r):
        """Food reaching each central place or town (per cell; 0 elsewhere): every farm's
        surplus goes to the town it reaches most cheaply by freight, less what is eaten on the
        way (exp(-cost / `grain_reach`)). Which town each farm feeds is worked out every
        `food_every` years (sooner if many new central places appear); the surplus each step."""
        cfg = state.config
        n = surplus.size
        trade = state.tables.get("trade")
        if trade is None or not hasattr(trade, "freight_graph"):
            # No routes: a place eats about half its hinterland's surplus.
            return np.where(centre, 0.5 * _box(np.asarray(surplus, np.float64), r, np.add), 0.0)
        size = state.cells["settlement"]
        places = centre.ravel().copy()
        polity = state.tables.get("polity")
        if polity is not None and hasattr(polity, "alive_ids"):     # capitals drawing on their state are fed wherever they are
            records = state.tables["states"]
            caps = [records[s]["capital"] for s in polity.alive_ids() if records[s].get("capital") is not None
                    and s < len(polity.people) and polity.people[s] >= 50_000]
            if caps:
                places = places.copy()
                places[np.asarray(caps, np.int64)] = True
        sources = np.flatnonzero(places)
        if not len(sources):
            return np.zeros(surplus.shape)
        stale = self._shed is None or state.year - self._shed_year >= cfg.food_every
        if not stale and state.year - self._shed_year >= 10:
            stale = (~self._is_source[sources]).sum() > 0.1 * len(sources)
        if stale:
            wt = trade.freight_weights(state)
            dist, _, src = dijkstra(trade.freight_graph(state, wt), directed=False, indices=sources, min_only=True,
                                    return_predecessors=True, limit=4 * cfg.grain_reach)
            cells = np.flatnonzero(self.land.ravel() & (src >= 0))
            self._shed = (cells, src[cells].astype(np.int64), np.exp(-dist[cells] / cfg.grain_reach))
            self._shed_year = state.year
            self._is_source[:] = False
            self._is_source[sources] = True
            self._town_graph(trade, sources, dist, src, wt)
        cells, town, arrive = self._shed
        food = np.bincount(town, weights=surplus.ravel()[cells] * arrive, minlength=n)
        return food.reshape(surplus.shape)

    def _town_graph(self, trade, sources, dist, src, wt):
        """Towns whose lands meet are linked, at the cheapest freight cost across the meeting
        (as trade links its towns): the chain tax grain travels to a capital."""
        self._node_of[self._nodes] = -1
        self._nodes = np.asarray(sources, np.int64)
        nt = len(self._nodes)
        self._node_of[self._nodes] = np.arange(nt)
        self._cap_dist = {}
        sa, sb = src[trade.ea], src[trade.eb]
        ok = (sa >= 0) & (sb >= 0) & (sa != sb)
        if not ok.any():
            self._tgraph = None
            return
        na, nb = self._node_of[sa[ok]], self._node_of[sb[ok]]
        lc = dist[trade.ea[ok]] + wt[ok] + dist[trade.eb[ok]]
        lo, hi = np.minimum(na, nb), np.maximum(na, nb)
        key = lo * nt + hi
        order = np.lexsort((lc, key))
        first = np.ones(len(order), bool)
        first[1:] = key[order][1:] != key[order][:-1]
        pick = order[first]
        a, b, c = lo[pick], hi[pick], lc[pick]
        self._tgraph = coo_matrix((np.concatenate([c, c]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                                  shape=(nt, nt)).tocsr()

    def _tribute(self, state, gathered):
        """Each state's capital takes `tribute` x cohesion (half in a chiefdom) of the food
        its other towns gather, carried along the chain of towns, less what is eaten on the way.
        Returns the food each town keeps and the tribute reaching each capital (per cell)."""
        cfg = state.config
        polity = state.tables.get("polity")
        own = state.cells.get("state")
        tribute = np.zeros(gathered.shape)
        if (polity is None or own is None or self._tgraph is None or cfg.tribute <= 0
                or not hasattr(polity, "alive_ids")):
            return gathered, tribute
        records = state.tables["states"]
        nodes = self._nodes
        g = gathered.ravel()[nodes]
        sid = own.ravel()[nodes]
        order = np.argsort(sid, kind="stable")
        bounds = np.searchsorted(sid[order], np.arange(len(records) + 1))
        kept = gathered.copy()
        kflat, tflat = kept.ravel(), tribute.ravel()
        for s in polity.alive_ids():
            if s >= len(polity.cohesion) or s + 1 >= len(bounds):
                continue
            members = order[bounds[s]:bounds[s + 1]]
            if len(members) < 2:
                continue
            cap = records[s]["capital"]
            k = self._node_of[cap]
            if k < 0:
                continue
            members = members[members != k]
            d = self._cap_dist.get(k)
            if d is None:
                d = dijkstra(self._tgraph, directed=False, indices=k, limit=5 * cfg.grain_reach)
                self._cap_dist[k] = d
            dm = d[members]
            reach = np.isfinite(dm)
            if not reach.any():
                continue
            members, dm = members[reach], dm[reach]
            rate = cfg.tribute * polity.cohesion[s] * (0.5 if records[s]["kind"] == "chiefdom" else 1.0)
            take = rate * g[members]
            kflat[nodes[members]] -= take
            tflat[cap] += float((take * np.exp(-dm / cfg.grain_reach)).sum())
        return kept, tribute

    def _small_towns(self, state, share, farm_pop, limit):
        """The towns below each region's main place: a rank-size ladder (Pareto, exponent 1)
        from `town_min` up to half what a place can be fed, holding the region's townspeople
        not in its main place. Counted per cell."""
        cfg = state.config
        hi = np.empty(limit.shape)
        people = np.empty(limit.size)
        _small_town_kernel(
            np.ascontiguousarray(share, np.float64).ravel(), np.ascontiguousarray(farm_pop, np.float64).ravel(),
            limit.ravel(), 1 - cfg.central_place_share, cfg.town_min, state.cells["small_towns"].ravel(), hi.ravel(),
            people)
        self._small_people = float(people.sum())
        self._small_hi = hi

    def _starving(self, state, size, over):
        """Chronicle the great cities that lose half their food (grain and tribute cut off),
        at most once in three centuries each."""
        cfg = state.config
        ids = state.cells["settlement_id"]
        records = state.tables["settlements"]
        hit = over & (size >= cfg.starve_event_size) & (self.fed < 0.5 * size) & (ids > 0)
        for cell in np.flatnonzero(hit):
            rec = records[ids.flat[cell]]
            if state.year - rec.get("starved", -10 ** 9) < 300:
                continue
            rec["starved"] = state.year
            state.event("settlement", f"{rec['name']}{self._of(state, rec)} can no longer be fed: its grain and "
                                      f"tribute fail, and hunger and flight begin to empty a city of "
                                      f"{_people(float(size.flat[cell]))}.",
                        settlement=rec["id"], lat=rec["lat"], lon=rec["lon"])

    def _capital_draw(self, state, shape):
        """People each capital draws from its whole state (`capital_share` of its people x
        the root of its cohesion; half for a chiefdom): its reason to grow beyond its own
        area's, if it can be fed."""
        draw = np.zeros(shape)
        polity = state.tables.get("polity")
        if polity is None or not hasattr(polity, "people"):
            return draw
        cfg = state.config
        records = state.tables["states"]
        for sid in polity.alive_ids():
            if sid >= len(polity.people) or polity.people[sid] < 50_000:
                continue
            share = cfg.capital_share * (0.5 if records[sid]["kind"] == "chiefdom" else 1.0)   # chiefs draw less
            draw.flat[records[sid]["capital"]] += share * polity.people[sid] * np.sqrt(polity.cohesion[sid])
        return draw

    def _buy(self, state, reason, fed):
        """Grain bought by cities of `grain_city` or more whose reason to grow exceeds their
        food: other towns' spare food (what they gather beyond what their main place eats) is
        shared among the buyers by shortfall and nearness (freight along the chain of towns),
        less what is eaten on the way; more readily with coinage."""
        cfg = state.config
        bought = np.zeros(fed.shape)
        self.grain_bought = 0.0
        self._sold[:] = 0.0
        if self._tgraph is None or cfg.buy_market <= 0:
            return bought
        nodes = self._nodes
        want = reason.ravel()[nodes]
        have = fed.ravel()[nodes]
        short = np.where(want >= cfg.grain_city, want - have, 0.0)
        buyers = np.flatnonzero(short > 0)
        spare = np.maximum(have - want, 0.0)
        if not len(buyers) or spare.sum() <= 0:
            return bought
        rows = []
        for k in buyers:
            d = self._cap_dist.get(int(k))
            if d is None:
                d = dijkstra(self._tgraph, directed=False, indices=int(k), limit=5 * cfg.grain_reach)
                self._cap_dist[int(k)] = d
            rows.append(d)
        arrive = np.exp(-np.vstack(rows) / cfg.grain_reach)          # buyers x towns (0 beyond reach)
        market = np.full(len(buyers), cfg.buy_market)
        tech = state.cells.get("tech")
        if tech is not None:
            from ..tech import bit
            coin = (tech.ravel()[nodes[buyers]] & np.uint64(bit("coinage"))) != 0
            market = np.where(coin, 1.0, market)
        pull = (short[buyers] * market)[:, None] * arrive
        total = pull.sum(axis=0)
        share = pull / np.where(total > 0, total, 1.0)
        offered = share * arrive * spare[None, :]
        asked = offered.sum(axis=1)
        got = np.minimum(asked, short[buyers])
        bought.ravel()[nodes[buyers]] = got
        # What each town sold (as it reached the buyers), for grain_pull.
        took = (offered * (got / np.where(asked > 0, asked, 1.0))[:, None]).sum(axis=0)
        self._sold[nodes] = np.where(have > 0, took / np.maximum(have, 1e-9), 0.0)
        self.grain_bought = float(got.sum())
        return bought

    def _grain_pull(self, reason, fed):
        """How much each farm's market wants more grain (0..1, per cell): the share of the
        food reaching its town that arrives (nearer farms feel it more) times the larger of the
        town's own shortfall (reason to grow it can't feed) and the share of its spare grain
        short cities bought. Estates, temples, monasteries and grain merchants drained marsh for
        such markets (farming._drain)."""
        self.grain_pull[...] = 0
        if self._shed is None:
            return
        r, f = reason.ravel(), fed.ravel()
        short = np.where(r > 0, np.clip((r - f) / np.maximum(r, 1e-9), 0, 1), 0.0)
        pull = np.maximum(short, np.clip(self._sold, 0, 1))
        cells, town, arrive = self._shed
        self.grain_pull.ravel()[cells] = (arrive * pull[town]).astype(np.float32)

    def _capitals(self, state, target, dt, limit=None, draw=None):
        """Capitals draw people, trade and tribute from their whole state: they grow far
        beyond what their own fields could support, fed by the rest of the state, and people
        move to them from across it."""
        polity = state.tables.get("polity")
        if polity is None or not hasattr(polity, "people"):
            return
        cfg = state.config
        pop = state.cells["population"]
        own = state.cells["state"]
        records = state.tables["states"]
        flat_pop = pop.ravel()
        # Each state's cells, in map order, found with one sort instead of a scan per state.
        flat_own = own.ravel()
        order = np.argsort(flat_own, kind="stable")
        bounds = np.searchsorted(flat_own[order], np.arange(len(records) + 1))
        for sid in polity.alive_ids():
            if sid >= len(polity.people) or polity.people[sid] < 50_000:
                continue
            cap = records[sid]["capital"]
            if draw is None:
                share = cfg.capital_share * (0.5 if records[sid]["kind"] == "chiefdom" else 1.0)   # chiefs draw less
                extra = share * polity.people[sid] * np.sqrt(polity.cohesion[sid])
            else:
                extra = draw.flat[cap]
            target.flat[cap] += extra
            if limit is not None:
                target.flat[cap] = min(target.flat[cap], limit.flat[cap])
            # Migration toward the capital, from across the state (people are conserved).
            want = target.flat[cap] / 0.9 - flat_pop[cap]
            if want <= 0:
                continue
            others = order[bounds[sid]:bounds[sid + 1]]
            others = others[others != cap]
            pool = flat_pop[others].sum()
            if pool <= 0:
                continue
            move = min(want * (1 - np.exp(-dt / cfg.settlement_years)), 0.02 * pool)
            flat_pop[others] *= 1 - move / pool
            flat_pop[cap] += move

    # ---------------------------------------------------------- named places
    def _places(self, state):
        cfg = state.config
        size = state.cells["settlement"]
        ids = state.cells["settlement_id"]
        records = state.tables["settlements"]
        w = size.shape[1]
        world = state.world

        for cell in np.flatnonzero((size >= cfg.town_min) & (ids == 0)):
            r, c = divmod(int(cell), w)
            sid = self._by_cell.get(int(cell))
            if sid is None:
                sid = self._found(state, r, c)
            else:
                records[sid]["ended"] = None          # a deserted town lives again
            ids[r, c] = sid
        gone = (ids > 0) & (size < cfg.town_min * 0.4)
        for cell in np.flatnonzero(gone):
            r, c = divmod(int(cell), w)
            rec = records[ids[r, c]]
            rec["ended"] = state.year
            if rec["peak"] >= CITY:
                state.event("settlement", f"{rec['name']}, once a city of {_people(rec['peak'])}, is deserted.",
                            settlement=rec["id"], lat=rec["lat"], lon=rec["lon"])
            ids[r, c] = 0

        alive = np.flatnonzero(ids > 0)
        for cell in alive:
            rec = records[ids.flat[cell]]
            s = float(size.flat[cell])
            if s > rec["peak"]:
                rec["peak"], rec["peak_year"] = round(s), state.year

        if alive.size:
            top = alive[np.argmax(size.flat[alive])]
            biggest = records[ids.flat[top]]
            s = float(size.flat[top])
            if s >= CITY and not self._first_city:
                self._first_city = True
                state.event("settlement", f"{biggest['name']}{self._of(state, biggest)} becomes the world's first "
                                          f"city, home to {_people(s)}.", settlement=biggest["id"],
                            lat=biggest["lat"], lon=biggest["lon"])
                self._largest, self._largest_event_year = biggest["id"], state.year
            elif (s >= CITY and biggest["id"] != self._largest
                  and state.year - self._largest_event_year >= cfg.largest_city_event_years):
                self._largest, self._largest_event_year = biggest["id"], state.year
                state.event("settlement", f"{biggest['name']}{self._of(state, biggest)} is now the largest city "
                                          f"in the world, with {_people(s)}.", settlement=biggest["id"],
                            lat=biggest["lat"], lon=biggest["lon"])

    def _found(self, state, r, c):
        world = state.world
        records = state.tables["settlements"]
        culture = int(state.cells["culture"][r, c]) if "culture" in state.cells else 0
        namer = state.tables.get("naming")
        lang = namer.language_of(state, culture) if namer is not None and culture else None
        features = [k for k, mask in self.features.items() if mask[r, c]] or ["field"]
        rng = state.rng.get("names")
        name = None
        if lang is not None:
            for _ in range(20):
                name = lang.place_name(rng, features)
                if name not in namer.used_names:
                    break
            namer.used_names.add(name)
        sid = len(records)
        name = name or f"Town {sid}"
        rec = {"id": sid, "name": name, "row": r, "col": c,
               "lat": round(float(world.grid.lat[r, c]), 2), "lon": round(float(world.grid.lon[r, c]), 2),
               "culture": culture, "founded": state.year, "ended": None,
               "peak": round(float(state.cells["settlement"][r, c])), "peak_year": state.year,
               "features": features}
        records.append(rec)
        self._by_cell[r * state.shape[1] + c] = sid
        if not self._first_town:
            self._first_town = True
            state.event("settlement", f"The first town in the world grows up at {name}{self._among(state, rec)}.",
                        settlement=sid, lat=rec["lat"], lon=rec["lon"])
        return sid

    @staticmethod
    def _people_of(state, rec):
        cultures = state.tables.get("cultures")
        if cultures and rec["culture"] and cultures[rec["culture"]]:
            return cultures[rec["culture"]]["name"]
        return None

    def _of(self, state, rec):
        name = self._people_of(state, rec)
        return f" of the {name}" if name else ""

    def _among(self, state, rec):
        name = self._people_of(state, rec)
        return f", among the {name}" if name else ""

    # ----------------------------------------------------------------- stats
    def _stats(self, state):
        cfg = state.config
        size = state.cells["settlement"]
        total = max(float(state.cells["population"].sum()), 1e-9)
        towns = size >= cfg.town_min
        small = state.cells["small_towns"]
        lo, hi = cfg.town_min, getattr(self, "_small_hi", 2 * cfg.town_min)
        # Smaller towns of 10,000+: the Pareto tail above 10,000 where the ladder reaches it.
        tail = np.where(hi > CITY, (1 / CITY - 1 / np.maximum(hi, CITY)) / (1 / lo - 1 / hi), 0)
        state.stats.update({
            "towns": int(towns.sum() + round(float(small.sum()))),
            "named_towns": int(towns.sum()),
            "cities": int((size >= CITY).sum() + round(float((small * tail).sum()))),
            "cities_100k": int((size >= 100_000).sum()),
            "largest_settlement": float(size.max()) if size.size else 0.0,
            "urban_share": float(size[towns].sum() + getattr(self, "_small_people", 0.0)) / total,
            "grain_bought": getattr(self, "grain_bought", 0.0),     # people fed by bought grain
            "towns_short": getattr(self, "_short", 0.0),           # share of main places' growth food can't feed
        })


@njit(cache=True, parallel=True)
def _town_inputs(since, mode, pop, year, farming, herding, delay, ramp, soon, complexity, farm_pop):
    never = np.int32(-(2 ** 31))
    for i in prange(since.shape[0]):
        m = mode[i]
        if since[i] == never and m == farming:
            since[i] = year
        age = year - since[i] if since[i] != never else 0
        t = min(max((age - delay * soon[i]) / (ramp * soon[i]), 0.0), 1.0)
        complexity[i] = t * t * (3 - 2 * t)
        farm_pop[i] = pop[i] if m == farming else (0.3 * pop[i] if m == herding else 0.0)


@njit(cache=True, parallel=True)
def _town_scores(hinter, hinter_area, complexity, base_site, traded, has_trade, trade_half, trade_site, size,
                 urban_share_max, urban_density_ref, incumbency, share, site, score):
    for i in prange(hinter.shape[0]):
        density = hinter[i] / max(hinter_area[i], 1e-6)
        sh = urban_share_max * complexity[i] * min(max(density / urban_density_ref, 0.0), 1.0)
        st = base_site[i]
        if has_trade:
            t = traded[i]
            st = st * (1 + trade_site * t / (t + trade_half))
        share[i] = sh
        site[i] = st
        score[i] = sh * hinter[i] * st * (1 + incumbency * (size[i] > 0))


@njit(cache=True, parallel=True)
def _small_town_kernel(share, farm_pop, limit, outside, lo, count_out, hi_out, people_out):
    """Townspeople outside each area's main place, in a rank-size (Pareto 1) ladder of towns
    from `lo` to half what a place can be fed: how many towns per cell (and their people)."""
    for i in prange(share.shape[0]):
        hi = max(0.5 * limit[i], 2 * lo)
        hi_out[i] = hi
        mean = lo * hi * np.log(hi / lo) / (hi - lo)
        people = outside * share[i] * farm_pop[i]
        c = people / mean
        count_out[i] = c if c >= 0.05 else 0.0
        people_out[i] = c * mean


def _box(a, r, op):
    """Combine each cell with its (2r+1) x (2r+1) neighbourhood (np.add sums, np.maximum
    takes the largest); wraps east-west, nothing beyond the poles. (Compiled.)"""
    a = np.ascontiguousarray(a)
    if r <= 0:
        return a.copy()
    if op is np.maximum:
        return _box_max(a, r)
    return _box_sum(a.astype(np.float64), r).astype(a.dtype if a.dtype.kind == "f" else np.float64)


@njit(cache=True)
def _centres(score, r):
    """Central places: the best-scoring site, then the best site not within r cells of one
    already chosen, and so on (each neighbourhood's best place, spaced across a whole
    settled region even where scores rise steadily toward one end, as down a river).
    Wraps east-west."""
    h, w = score.shape
    flat = score.ravel()
    cand = np.flatnonzero(flat > 0)
    order = cand[np.argsort(-flat[cand], kind="mergesort")]
    taken = np.zeros((h, w), np.bool_)
    out = np.zeros((h, w), np.bool_)
    for k in range(order.shape[0]):
        y, x = divmod(order[k], w)
        if taken[y, x]:
            continue
        out[y, x] = True
        for yy in range(max(y - r, 0), min(y + r + 1, h)):
            for dx in range(-r, r + 1):
                taken[yy, (x + dx) % w] = True
    return out


@njit(cache=True)
def _box_sum(a, r):
    h, w = a.shape
    rows = np.zeros((h, w))
    for y in range(h):
        s = 0.0
        for k in range(-r, r + 1):
            s += a[y, k % w]
        for x in range(w):
            rows[y, x] = s
            add = x + r + 1
            if add >= w:
                add -= w
            sub = x - r
            if sub < 0:
                sub += w
            s += a[y, add] - a[y, sub]
    out = np.zeros((h, w))
    acc = np.zeros(w)
    for k in range(0, min(h, r + 1)):          # window for row 0: rows 0..r
        for x in range(w):
            acc[x] += rows[k, x]
    for y in range(h):
        for x in range(w):
            out[y, x] = acc[x]
        if y + r + 1 < h:
            for x in range(w):
                acc[x] += rows[y + r + 1, x]
        if y - r >= 0:
            for x in range(w):
                acc[x] -= rows[y - r, x]
    return out


@njit(cache=True)
def _box_max(a, r):
    h, w = a.shape
    pad = np.empty(w + 2 * r, a.dtype)
    rows = np.empty_like(a)
    for y in range(h):
        for x in range(w + 2 * r):
            xx = x - r
            if xx < 0:
                xx += w
            elif xx >= w:
                xx -= w
            pad[x] = a[y, xx]
        for x in range(w):
            m = pad[x]
            for k in range(1, 2 * r + 1):
                if pad[x + k] > m:
                    m = pad[x + k]
            rows[y, x] = m
    out = np.empty_like(a)
    for y in range(h):
        lo, hi = max(0, y - r), min(h, y + r + 1)
        for x in range(w):
            out[y, x] = rows[lo, x]
        for k in range(lo + 1, hi):
            for x in range(w):
                if rows[k, x] > out[y, x]:
                    out[y, x] = rows[k, x]
    return out


def _shift_rows(a, dy):
    """out[y] = a[y + dy], with zeros beyond the poles."""
    out = np.zeros_like(a)
    if dy > 0:
        out[:-dy] = a[dy:]
    else:
        out[-dy:] = a[:dy]
    return out


def _people(n):
    n = float(n)
    if n >= 1e6:
        return f"about {n / 1e6:.1f} million people"
    return f"about {round(n, -3 if n >= 10_000 else -2):,.0f} people"
