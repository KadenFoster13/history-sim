"""Technology: knowledge found, spread and lost, cell by cell (phase 4 step 1).

The web of technologies is in histsim/tech.py. Each cell keeps what its people know as a
bit mask (the `tech` layer), so knowledge has a geography:

  found     where a technology's needs and prerequisites are met: a small chance each
            step, rising with the people there, towns, and how many people live within
            ~300 km (more minds and more exchange: Kremer, Henrich). Hard technologies
            need big connected populations, so they are found once or a few times and
            then spread; easy ones arise in several places. Only a find far from anyone
            who already knows it (`tech_independent_km`) is a new invention; nearer, the
            knowledge would have spread anyway.
  spread    to neighbouring cells that can use it, ~2 km a year overland, faster along
            coasts and big rivers and inside states
  lost      where what keeps it alive is gone (no towns for writing, no tin for bronze,
            nobody left), fading over a few centuries

Each invention is recorded (the `inventions` table) and named in the inventors' own
language. Step 1 adds no effects: states, farming and war don't use technology yet.
"""
import numpy as np
from numba import njit, prange
from .geo import shift
from worldgen.hydrology import cell_river_flow
from scipy.ndimage import maximum_filter

from ..core.simulation import System
from ..tech import INDEX, NEEDS, TECHS
from .geo import coast as geo_coast
from .geo import DIRECTIONS4, cell_scale, great_circle_km, rounds_for, touches
from .population import FARMING, HERDING
from .settlements import _box
from .contact import contact_travel, cost_reach as _cost_reach

ALL = np.uint64(2 ** 64 - 1)
SETTLED = 0.15          # farmland this intensive counts as settled farming (as in the viewer)


@njit(cache=True)
def _within_box(knows, reach, cols):
    """Cells with a True cell within `reach` rows and that row's `cols` columns (longitude wraps)."""
    h, w = knows.shape
    last = np.full(w, -10 ** 9)              # per column: the last row above with a True cell
    column = np.zeros((h, w), np.bool_)      # a True cell within `reach` rows
    for y in range(h):
        for x in range(w):
            if knows[y, x]:
                last[x] = y
            column[y, x] = y - last[x] <= reach
    last[:] = 10 ** 9
    for y in range(h - 1, -1, -1):
        for x in range(w):
            if knows[y, x]:
                last[x] = y
            if last[x] - y <= reach:
                column[y, x] = True
    out = np.zeros((h, w), np.bool_)
    for y in range(h):
        c = cols[y]
        first = -1
        for x in range(w):
            if column[y, x]:
                first = x
                break
        if first < 0:
            continue
        if 2 * c + 1 >= w:
            out[y] = True
            continue
        gap = w                                  # columns since the last True one, eastward, round once
        for k in range(first, first + w):
            x = k if k < w else k - w
            gap = 0 if column[y, x] else gap + 1
            if gap <= c:
                out[y, x] = True
        for k in range(first + w, first, -1):    # and westward
            x = k if k < w else k - w
            gap = 0 if column[y, x] else gap + 1
            if gap <= c:
                out[y, x] = True
    return out


class Technology(System):
    name = "technology"

    def __init__(self):
        self.every = None

    def _learners(self, state, t, i, knows, needs, idx, reach):
        """Cells that will learn technology `t` from those who know it rather than find it
        anew: within tech_independent_km of a knower, and linked to one by a chain of peopled
        places able to use it with gaps no wider than tech_contact_km over land. A people cut
        off by a wide stretch nobody can use (Egypt beyond a townless Levant) may find it
        itself, as isolated peoples did: writing and the arts of rule (tech_cutoff_groups),
        whose idea alone was enough (Egypt's writing beside Sumer's). Worked out every
        tech_block_years."""
        from scipy.ndimage import binary_dilation, label
        cfg = state.config
        shape = state.shape
        near = self._reach_box(knows.reshape(shape), reach).ravel()
        if t.group not in cfg.tech_cutoff_groups:
            return near                  # metals, farming, building: they spread, as before
        cache = self.__dict__.setdefault("_blocked", {})
        hit = cache.get(t.key)
        if hit is not None and state.year - hit[0] < cfg.tech_block_years:
            return hit[1]
        b = np.uint64(1 << i)
        able = np.ones(len(idx), bool)
        for n, bits in self.need_bits.items():
            if bits & b:
                able &= np.asarray(needs[n], bool)
        grid = knows.copy()
        grid[idx[able]] = True
        half = max(1, int(round(cfg.tech_contact_km / 2 / self.kpp)))
        zone = binary_dilation(grid.reshape(shape), structure=np.ones((3, 3), bool), iterations=half,
                               mask=self.land | grid.reshape(shape))
        labels, _ = label(zone, structure=np.ones((3, 3), int))
        flat = labels.ravel()
        linked = np.unique(flat[knows & (flat > 0)])
        blocked = near & np.isin(flat, linked)
        cache[t.key] = (state.year, blocked)
        return blocked

    def _reach_box(self, knows, reach):
        """Cells within `reach` equator-cells of a True cell of `knows` (2-D), as a box of
        that many km each way. Cells narrow toward the poles (by cos latitude), so the box
        spans more columns there: 1,500 km is ~37 columns of an 800-wide map at the equator
        but ~58 at 50 N (0.50.1; it had been 37 everywhere, ~960 km east-west at 50 N)."""
        h, w = knows.shape
        cols = self.__dict__.setdefault("_near_cols", {}).get(reach)
        if cols is None:
            lat = np.abs(self.row_lat)
            top = np.array([lat[max(0, r - reach):r + reach + 1].max() for r in range(h)])
            cols = np.ceil(reach / np.maximum(np.cos(np.radians(top)), 1e-3)).astype(int)
            self._near_cols[reach] = cols
        return _within_box(np.ascontiguousarray(knows, np.bool_), int(reach), cols.astype(np.int64))

    def _far_known(self, state, tech, known, usable, idx):
        """For the peopled cells `idx`: the technologies someone within tech_contact_km over
        land knows, among those each could use and does not know yet."""
        want = usable & ~known
        need = np.bitwise_or.reduce(want) if len(want) else np.uint64(0)
        out = np.zeros(len(idx), np.uint64)
        if not need:
            return out
        cfg = state.config
        shape = state.shape
        cache = self.__dict__.setdefault("_reach", {})
        limit = cfg.tech_contact_km / self.kpp            # in plain-cell steps
        for i in range(len(TECHS)):
            b = np.uint64(1 << i)
            if not (need & b):
                continue
            hit = cache.get(i)
            if hit is None or state.year - hit[0] >= cfg.tech_block_years:
                knows = ((tech & b) != 0).reshape(shape)
                if not knows.any():
                    continue
                reach = _cost_reach(knows, self.travel, limit).ravel()
                cache[i] = hit = (state.year, reach)
            out |= np.where(hit[1][idx] & ((want & b) != 0), b, np.uint64(0))
        return out

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.tech_every
        self.scale = cell_scale(world, cfg)
        self.rng = state.rng.get("technology")
        # Crafts learned only by practice (tech_local_lag_groups: smelting) mature in each place
        # apart: per such technology, the year each place first could find it (inf: not yet,
        # or its people died out). Others (ideas: counting, writing, rule) mature once for
        # the world, from the first year anyone could find them.
        self.ready = {}
        # Experience (0.54): per such technology, years of practice of its groundwork in each
        # place, gained faster where more people practise it nearby and fading where nobody can.
        self.xp = {i: np.zeros(world.ocean.size, np.float32) for i, t in enumerate(TECHS)
                   if t.lag > 0 and (t.group in cfg.tech_local_lag_groups or t.key in cfg.tech_local_keys)}
        self.kpp = world.grid.km_per_px
        self.row_lat = np.asarray(world.grid.lat)[:, 0]
        h, w = world.ocean.shape
        self.n = h * w
        self.xyz = np.stack(world.grid.xyz, axis=-1).reshape(-1, 3)
        land = ~world.ocean & ~world.lake
        self.land = land
        self.travel = contact_travel(world, cfg)     # what carrying knowledge across a cell costs
        # Neighbour cell of every cell in each direction (clamped at the poles, wrapping).
        index = np.arange(self.n).reshape(h, w)
        self.neighbours = np.stack([shift(index, dy, dx).ravel() for dy, dx in DIRECTIONS4])
        # Across the sea: coastal cells on other land masses within tech_sea_km count as
        # neighbours too (knowledge went by boat: Korea to Japan, Sumatra to Java, Britain to
        # France, the Aegean islands), pairs (a, b) meaning a hears from b.
        from scipy.spatial import cKDTree
        coast = (land & geo_coast(world)).ravel()
        cells = np.flatnonzero(coast)
        self.sea_a = self.sea_b = np.zeros(0, np.int64)
        if len(cells) > 1 and cfg.tech_sea_km > 0:
            pairs = cKDTree(self.xyz[cells]).query_pairs(2 * np.sin(cfg.tech_sea_km / 6371.0 / 2), output_type="ndarray")
            if len(pairs):
                a, b = cells[pairs[:, 0]], cells[pairs[:, 1]]
                lm = world.landmass_id.ravel()
                other = lm[a] != lm[b]
                a, b = a[other], b[other]
                self.sea_a, self.sea_b = np.concatenate([a, b]), np.concatenate([b, a])
        # Further across the open sea, from peoples with seagoing ships: each coastal cell
        # hears from its nearest few coasts on other land masses within tech_seagoing_km (the
        # Indianised kingdoms of Southeast Asia, Islam to Sumatra and Java).
        self.far_a = self.far_b = np.zeros(0, np.int64)
        if len(cells) > 1 and cfg.tech_seagoing_km > cfg.tech_sea_km:
            tree = cKDTree(self.xyz[cells])
            dd, ii = tree.query(self.xyz[cells], k=min(32, len(cells)),
                                distance_upper_bound=2 * np.sin(cfg.tech_seagoing_km / 6371.0 / 2))
            lm = world.landmass_id.ravel()
            fa, fb = [], []
            for j in range(ii.shape[1]):
                ok = np.isfinite(dd[:, j]) & (ii[:, j] < len(cells))
                src = np.where(ok, ii[:, j], 0)
                ok &= lm[cells[src]] != lm[cells]
                fa.append(cells[ok])
                fb.append(cells[src[ok]])
            if fa:
                self.far_a, self.far_b = np.concatenate(fa), np.concatenate(fb)
        # Fixed needs: water, hills, ore and river land within reach.
        river = cell_river_flow(world) > 1000
        static = {
            "water": land & (geo_coast(world) | river),
            "hills": land & (world.slope_m_per_km > 8),
            "copper_near": self._near(world.copper > 0.15, cfg.copper_reach_km),
            "tin_near": self._near(world.tin > 0.02, cfg.tin_reach_km),
            "own_tin": self._near(world.tin > 0.02, cfg.tech_own_tin_km),
            "iron_near": self._near(world.iron > cfg.iron_ore_min, cfg.iron_reach_km),
            "precious_near": self._near((world.gold > 0.1) | (world.silver > 0.1), cfg.precious_reach_km),
            "irrigable_near": self._near(land & (getattr(world, "irrigable", np.zeros_like(land, float)) > 0.3),
                                         cfg.irrigable_reach_km),
            "dry_irrigable_near": self._near(
                land & (getattr(world, "irrigable", np.zeros_like(land, float)) > 0.3)
                & (world.precip_mm < cfg.dry_irrigable_aridity * 55.0 * np.maximum(world.temperature_c, 1.0)),
                cfg.irrigable_reach_km),
        }
        heavy = (np.clip((world.precip_mm - 450) / 200, 0, 1) * np.clip((16 - world.temperature_c) / 4, 0, 1)
                 * np.clip(world.temperature_c / 3, 0, 1))         # as farming.heavy
        static["heavy_soil"] = land & (heavy >= cfg.tech_heavy_soil)
        wr = getattr(world, "winter_rain", None)
        static["summer_rain"] = land & ((wr < cfg.summer_dry_from) if wr is not None else True)
        self.static = {k: v.ravel() for k, v in static.items()}
        from ..tech import bit as _b
        self.hand_bits = np.uint64(0)
        for k in tuple(cfg.tech_farm_to_farm) + tuple(getattr(cfg, "tech_state_to_state", ())):
            self.hand_bits |= np.uint64(_b(k))
        # Bits of the technologies that need (or are kept by) each need.
        self.need_bits = {n: np.uint64(sum(1 << i for i, t in enumerate(TECHS) if n in t.needs)) for n in NEEDS}
        self.keep_bits = {n: np.uint64(sum(1 << i for i, t in enumerate(TECHS) if n in t.keep_needs)) for n in NEEDS}
        self.find_bits = {n: np.uint64(sum(1 << i for i, t in enumerate(TECHS) if n in t.find_needs)) for n in NEEDS}
        self.prereq = [(np.uint64(1 << i), np.uint64(sum(1 << INDEX[p] for p in t.prereqs)))
                       for i, t in enumerate(TECHS) if t.prereqs]
        from worldgen import SPECIES
        keys = [sp.key for sp in SPECIES]
        self.cattle = keys.index("cattle") if "cattle" in keys else None
        self.horse = keys.index("horse") if "horse" in keys else None
        self.sheep = keys.index("sheep_goat") if "sheep_goat" in keys else None
        self.pulse_bit = (1 << keys.index("legume")) if "legume" in keys else 0
        self.grain_bits = sum(1 << keys.index(k) for k in ("temperate_grain", "cold_grain", "wet_grain",
                             "tropical_grain", "slow_grain", "millet") if k in keys)
        self.rice = keys.index("wet_grain") if "wet_grain" in keys else None

        state.add_layer("tech", np.uint64, record="changes")
        state.tables["inventions"] = self.inventions = []
        state.saved_tables.add("inventions")
        state.tables["technology"] = self
        self.first = {}                # tech key -> year first found
        self._stats(state, np.flatnonzero(state.cells["population"].ravel() > 0), None)

    def _near(self, mask, km):
        r = max(0, int(round(km / self.kpp)))
        return _box(mask.astype(np.uint8), r, np.maximum).astype(bool) if r else mask

    # ------------------------------------------------------------- needs
    def _needs(self, state, idx):
        """Each need, met or not, in the cells `idx` (flat indices of cells with people)."""
        cfg = state.config
        mode = state.cells["subsistence"].ravel()[idx]
        farming = mode == FARMING
        intensity = state.cells.get("intensity")
        settled = farming & ((intensity.ravel()[idx] >= SETTLED) if intensity is not None else True)
        tamed = state.cells["tamed"].ravel()[idx]
        cattle = (tamed & np.uint32(1 << self.cattle)) != 0 if self.cattle is not None else np.zeros(len(idx), bool)
        horse = (tamed & np.uint32(1 << self.horse)) != 0 if self.horse is not None else np.zeros(len(idx), bool)
        sheep = (tamed & np.uint32(1 << self.sheep)) != 0 if self.sheep is not None else np.zeros(len(idx), bool)
        size = state.cells.get("settlement")
        if size is not None:
            r = max(0, int(round(cfg.tech_town_km / self.kpp)))
            towns = size >= cfg.town_min
            towns = (_box(towns.astype(np.uint8), r, np.maximum) > 0) if r else towns
            towns = towns.ravel()[idx]
        else:
            towns = np.zeros(len(idx), bool)
        own = state.cells.get("state")
        if own is not None:
            own = own.ravel()[idx]
            records = state.tables.get("states") or [None]
            big = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in records], bool)
            in_state, kingdom = own > 0, big[own]
        else:
            in_state = kingdom = np.zeros(len(idx), bool)
        smiths = (state.cells["tech"].ravel()[idx] & np.uint64(1 << INDEX["copper"])) != 0
        needs = {"people": np.ones(len(idx), bool), "farming": farming, "settled": settled, "smiths": smiths,
                 "herders": mode == HERDING,
                 "tillers_or_herders": farming | (mode == HERDING),
                 "herds": cattle | horse, "cattle": cattle, "horse": horse, "towns": towns,
                 "state": in_state, "kingdom": kingdom, "milkers": cattle | sheep, "sheep": sheep,
                 "pulses": ((tamed & np.uint32(self.pulse_bit)) != 0) & ((tamed & np.uint32(self.grain_bits)) != 0)}
        needs.update({k: v[idx] for k, v in self.static.items() if k in NEEDS})
        if self.rice is not None:            # paddies are canal works (see tech.py)
            rice = farming & ((tamed & np.uint32(1 << self.rice)) != 0)
            needs["dry_irrigable_near"] = needs["dry_irrigable_near"] | (rice & needs["irrigable_near"])
            needs["irrigable_near"] = needs["irrigable_near"] | rice
        trade = state.tables.get("trade")
        if trade is not None:                      # ores and metals that come by trade
            for k, v in trade.goods.items():
                needs[k] = needs[k] | v[idx]
            for k, v in getattr(trade, "relay", {}).items():    # and hand to hand (0.55)
                needs[k] = needs[k] | v[idx]
        return needs

    def _need(self, state, t, needs, known, idx, where):
        """How strongly the places `where` (into idx) want technology `t`, x its chance there:
        the heavy plough where farmers work heavy, wet soil; manuring and rotation where they
        keep livestock; iron where bronze users have no tin of their own (it came from afar,
        and when the trade broke - the Bronze Age collapse - smiths turned to iron)."""
        cfg = state.config
        f = cfg.tech_need_floor
        if t.key == "heavy_plough":
            farming = state.tables.get("farming")
            if farming is None or getattr(farming, "heavy", None) is None:
                return 1.0
            return f + (1 - f) * np.asarray(farming.heavy, np.float64).ravel()[idx[where]]
        if t.key == "rotation":
            return f + (1 - f) * needs["herds"][where]
        if t.key == "manuring":
            return f + (1 - f) * needs["milkers"][where]
        if t.key == "iron":
            bronze = (known[where] & np.uint64(1 << INDEX["bronze"])) != 0
            return 1 + cfg.tech_iron_tin_need * (bronze & ~self.static["own_tin"][idx[where]])
        return 1.0

    def _allowed(self, needs, known, bits):
        """Bit mask per cell of the technologies whose needs (`bits`: need_bits, find_bits or
        keep_bits) and prerequisites are met."""
        names = [n for n in needs if bits[n]]
        met = np.stack([np.asarray(needs[n], bool) for n in names]) if names else np.zeros((0, len(known)), bool)
        masks = np.array([bits[n] for n in names], np.uint64)
        if not hasattr(self, "_pre_bits"):
            self._pre_bits = np.array([b for b, _ in self.prereq], np.uint64)
            self._pre_need = np.array([p for _, p in self.prereq], np.uint64)
        ok = np.empty(len(known), np.uint64)
        _allowed_kernel(met, masks, self._pre_bits, self._pre_need, np.ascontiguousarray(known), ok)
        return ok

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        dt = self.every
        rng = self.rng
        tech = state.cells["tech"].ravel()
        pop = state.cells["population"].ravel()
        tech[pop <= 0] = 0                                  # nobody left to remember
        idx = np.flatnonzero(pop > 0)
        if not len(idx):
            return
        needs = self._needs(state, idx)

        # Loss: knowledge whose keepers are gone fades.
        known = tech[idx]
        keep = self._allowed(needs, known, self.keep_bits)
        lost = (known & ~keep) != 0
        if lost.any():
            fade = 1 - 0.5 ** (dt / cfg.tech_loss_half_life)
            go = np.flatnonzero(lost)[rng.random(int(lost.sum())) < fade]
            known[go] &= keep[go]
            tech[idx] = known

        # Spread to neighbours that can use it.
        usable = self._allowed(needs, known, self.need_bits)
        ease = (1 + cfg.tech_corridor * needs["water"]) * (1 + cfg.tech_state_spread * needs["state"])
        naming = state.tables.get("naming")
        if naming is not None and hasattr(naming, "trait_of"):   # open peoples take up others' ways
            ease = ease * (1 + cfg.trait_open_tech * (naming.trait_of("open", state.cells["culture"].ravel()[idx]) - 0.5) * 2)
        rounds = rounds_for(self.scale)
        rate = cfg.tech_spread_km_year * dt / rounds / self.kpp
        # Contact over land: what anyone within tech_contact_km knows, across country where
        # nobody uses it (traders, miners and herders crossed the Sinai, the Syrian steppe,
        # mountain passes); never across the sea, which has its own links above.
        far = self._far_known(state, tech, known, usable, idx) if cfg.tech_far_weight > 0 else None
        trade = state.tables.get("trade")
        offer = trade.offer if trade is not None else None
        for _ in range(rounds):
            # What neighbours (and trading partners, and coasts across the sea) know, for the
            # cells with people only.
            sea = np.zeros(self.n, np.uint64)
            if len(self.sea_a):
                np.bitwise_or.at(sea, self.sea_a, tech[self.sea_b])
            if len(self.far_a):
                from ..tech import bit as _bit
                sb = tech[self.far_b]
                ships = (sb & np.uint64(_bit("seagoing"))) != 0
                np.bitwise_or.at(sea, self.far_a[ships], sb[ships])
            nb = self.neighbours[:, idx]
            near = tech[nb[0]] | tech[nb[1]] | tech[nb[2]] | tech[nb[3]] | sea[idx]
            if far is not None:
                far = far & ~self.hand_bits         # field methods go farm to farm
                near |= far
            if offer is not None:
                near |= offer[idx] & ~self.hand_bits   # what trading partners know
            cand = near & ~known & usable
            j = np.flatnonzero(cand)
            if not len(j):
                break
            cells = idx[j]
            around = tech[self.neighbours[:, cells]]                     # (4, cells)
            gained = np.zeros(len(j), np.uint64)
            for i in range(len(TECHS)):
                b = np.uint64(1 << i)
                sel = np.flatnonzero(cand[j] & b)
                if not len(sel):
                    continue
                count = ((around[:, sel] & b) != 0).sum(axis=0) + ((sea[cells[sel]] & b) != 0)
                if far is not None:
                    count = count + cfg.tech_far_weight * ((far[j[sel]] & b) != 0)
                chance = 1 - np.exp(-rate * count / 2 * ease[j[sel]])
                if offer is not None and not (b & self.hand_bits):   # by trade: a chance per step
                    traded = (offer[cells[sel]] & b) != 0
                    w = trade.offer_weight[cells[sel]] * traded
                    chance = 1 - (1 - chance) * np.exp(-cfg.trade_tech * w * dt / rounds / 10)
                hit = sel[rng.random(len(sel)) < chance]
                gained[hit] |= b
            known[j] |= gained
            tech[idx] = known

        # Discovery: a chance in every cell where it could happen.
        r = max(1, int(round(cfg.tech_contact_km / self.kpp)))
        contact = _box(state.cells["population"], r, np.add).ravel()[idx] / 1e6
        base = pop[idx] / 1e6 * (1 + cfg.tech_town_boost * needs["towns"])
        # Farming methods come from need: farmers short of land work out how to get more from
        # it, in villages of any size (Boserup; the Andes', New Guinea's and West Africa's own
        # methods). Each community near what its land feeds counts alike (x cell area).
        cap = state.cells.get("capacity")
        crowded = (pop[idx] / np.maximum(cap.ravel()[idx], 1e-6) > cfg.tech_pressure_from
                   if cap is not None else np.zeros(len(idx), bool))
        pressed = crowded * float(self.scale) ** 2
        # Townspeople whose food an institution gathers (tech_admin_keys).
        size = state.cells.get("settlement")
        rank = state.cells.get("ranking")
        if size is not None and rank is not None:
            towns_here = np.where(size.ravel()[idx] >= cfg.town_min, size.ravel()[idx], 0.0)
            admin = towns_here * rank.ravel()[idx] * (0.5 + 0.5 * needs["state"]) / cfg.tech_admin_people
        else:
            admin = np.zeros(len(idx))
        usable = self._allowed(needs, known, self.find_bits)
        reach = max(1, int(round(cfg.tech_independent_km / self.kpp)))
        share = 2 * max(1, int(round(cfg.tech_contact_km / self.kpp))) + 1
        fade = 0.5 ** (dt / cfg.tech_practice_fade)
        for i, t in enumerate(TECHS):
            b = np.uint64(1 << i)
            xp = self.xp.get(i)
            if xp is not None:
                # Experience grows by practice: smiths smelting copper for centuries before
                # anyone made bronze, ploughmen on the clays before the mouldboard. The more
                # people practise the groundwork within tech_contact_km, the faster (a busy
                # hub of smiths a year a year); those in touch share the best of it; where
                # nobody can practise it any more (collapse, people gone) it fades.
                a = np.zeros(self.n, bool)
                a[idx[(usable & b) != 0]] = True
                if a.any():
                    r = max(1, int(round(cfg.tech_contact_km / self.kpp)))
                    people = _box(np.where(a, pop, 0).reshape(state.shape).astype(np.float64), r, np.add).ravel()
                    rate = np.minimum(people[a] / cfg.tech_practice_people, 1.0) ** cfg.tech_practice_power
                    near = maximum_filter(xp.reshape(state.shape), size=share, mode=("nearest", "wrap")).ravel()
                    grown = np.maximum(xp[a], near[a]) + rate * dt
                    xp *= fade
                    xp[a] = grown
                else:
                    xp *= fade
            where = np.flatnonzero(usable & ~known & b)
            if not len(where):
                continue
            # Its methods must mature first, in each place: nobody finds it until `lag` years
            # after they first could there (smiths worked copper for millennia before anyone
            # smelted iron; the Americas' smiths, with no one to learn from, never got there).
            if xp is not None:
                where = where[xp[idx[where]] >= t.lag]
                if not len(where):
                    continue
            elif state.year - self.ready.setdefault(t.key, state.year) < t.lag:
                continue
            # Only places far from anyone who knows it can find it anew: nearer ones will
            # learn it by spread, so they don't take the chances of distant, isolated peoples
            # (Mesoamerica's own writing and fields, while the Old World's spread).
            knows = (tech & b) != 0
            blocked = None
            if knows.any():
                blocked = self._learners(state, t, i, knows, needs, idx, reach)
                where = where[~blocked[idx[where]]]
                if not len(where):
                    continue
            if t.group == "farming" and t.key != "pottery":     # pottery: foragers made it too
                weight = pressed[where] * self._need(state, t, needs, known, idx, where)
                if not weight.any():
                    continue
                hazard = float(weight.sum()) * cfg.tech_pressure_rate / t.rarity     # per year
            elif t.key in cfg.tech_admin_keys:
                weight = admin[where] * self._need(state, t, needs, known, idx, where)
                if not weight.any():
                    continue
                hazard = float(weight.sum()) / (t.rarity * cfg.tech_years)      # per year
            else:
                weight = (base[where] * np.maximum(contact[where], 1e-9) ** t.crowd
                          * self._need(state, t, needs, known, idx, where))
                hazard = float(weight.sum()) / (t.rarity * cfg.tech_years)      # per year
            if rng.random() >= 1 - np.exp(-hazard * dt):
                continue
            pick = int(where[rng.choice(len(where), p=weight / weight.sum())])
            cell = int(idx[pick])
            knowers = np.flatnonzero(tech & b)
            if (len(knowers) and blocked is not None and blocked[cell]
                    and great_circle_km(self.xyz[knowers], self.xyz[cell]).min() < cfg.tech_independent_km):
                continue                     # near others who know it: it would just spread
            known[pick] |= b
            tech[cell] |= b
            self._invent(state, t, cell)

        self._stats(state, idx, known)

    # ------------------------------------------------------------ chronicle
    def _invent(self, state, t, cell):
        w = state.shape[1]
        r, c = divmod(cell, w)
        world = state.world
        culture = int(state.cells["culture"].flat[cell]) if "culture" in state.cells else 0
        namer = state.tables.get("naming")
        lang = namer.language_of(state, culture) if namer is not None and culture else None
        local = lang.spell(lang.word(t.key), capital=False) if lang is not None else None
        cultures = state.tables.get("cultures") or [None]
        people = cultures[culture]["name"] if culture and cultures[culture] else None
        sid = int(state.cells["state"].flat[cell]) if "state" in state.cells else 0
        states = state.tables.get("states") or [None]
        realm = states[sid]["name"] if sid and states[sid] else None
        first = t.key not in self.first
        if first:
            self.first[t.key] = state.year
        rec = {"id": len(self.inventions), "tech": t.key, "name": t.name, "local_name": local,
               "culture": culture, "state": sid, "row": r, "col": c,
               "lat": round(float(world.grid.lat[r, c]), 2), "lon": round(float(world.grid.lon[r, c]), 2),
               "first": first, "founded": state.year, "ended": None}
        self.inventions.append(rec)
        who = f"The {people}" if people else "People"
        where = f" of {realm}" if realm else ""
        word = f" (in their tongue, {local})" if local else ""
        if first:
            text = f"{who}{where} are the first in the world to {t.verb}{word}."
        else:
            text = f"{who}{where} {t.verb}{word}, far from anyone who knew how."
        state.event("technology", text, tech=t.key, first=first, invention=rec["id"],
                    lat=rec["lat"], lon=rec["lon"])

    # ----------------------------------------------------------------- stats
    def _stats(self, state, idx, known):
        pop = state.cells["population"].ravel()
        total = max(float(pop.sum()), 1e-9)
        stats = {}
        if known is None:
            known = state.cells["tech"].ravel()[idx]
        people = pop[idx]
        for i, t in enumerate(TECHS):
            has = (known & np.uint64(1 << i)) != 0
            stats[f"know_{t.key}"] = float(people[has].sum()) / total
        count = np.zeros(len(known), np.int16)
        for i in range(len(TECHS)):
            count += ((known >> np.uint64(i)) & np.uint64(1)).astype(np.int16)
        stats["inventions"] = len(self.inventions)
        stats["technologies_most"] = int(count.max()) if len(count) else 0
        stats["technologies_mean"] = float((count * people).sum()) / total
        state.stats.update(stats)


@njit(cache=True, parallel=True)
def _allowed_kernel(met, masks, pre_bits, pre_need, known, ok):
    full = ~np.uint64(0)
    for c in prange(known.shape[0]):
        v = full
        for k in range(masks.shape[0]):
            if not met[k, c]:
                v &= ~masks[k]
        kn = known[c]
        for k in range(pre_bits.shape[0]):
            if (kn & pre_need[k]) != pre_need[k]:
                v &= ~pre_bits[k]
        ok[c] = v


def tech_names(mask):
    """English names of the technologies in one cell's mask."""
    return [t.name for i, t in enumerate(TECHS) if int(mask) >> i & 1]
