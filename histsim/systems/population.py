"""People: where they live, how many the land can feed, growth, migration and famine.

Before year 0 a quick "peopling" pass spreads humans out of one homeland across the
ice-age world. After that, every step:

  capacity = how many people each cell can feed: foraging (from plant growth, fish and
             rivers), herding or farming (from the Farming system), in this year's climate
  growth   = slow growth toward capacity; quick die-off when people exceed it (famine)
  movement = people drift from crowded cells to roomier neighbours (and into empty land)
  coasts   = exposed ice-age plains drown as the sea rises; their people move inland
"""
import heapq

import numpy as np
from numba import njit, prange
from worldgen import BIOME_ID
from worldgen.generator import distance_to

from .geo import shift
from worldgen.hydrology import cell_river_flow

from ..core.simulation import System
from .geo import DIRECTIONS4, ShelfSource, band, cell_area_km2, cell_scale, land_now, touches

FORAGING, HERDING, FARMING = 1, 2, 3     # values of the `subsistence` layer (0 = nobody)

# How much of the plant growth in each biome is food foragers can use (open land is best;
# dense forest hides most of its food in the canopy).
OPENNESS = {
    "Grassland": 1.0, "Savanna": 1.0, "Desert": 1.0, "Scrubland": 0.9, "Wetland": 0.9,
    "Tropical dry forest": 0.8, "Tundra": 0.8, "Temperate forest": 0.7, "Alpine": 0.6,
    "Boreal forest": 0.55, "Temperate rainforest": 0.5, "Tropical rainforest": 0.35,
    "Salt flat": 0.2, "Ice sheet": 0.0, "Glacier": 0.0,
}
# Years per km for Stone Age people to settle across each biome (inverse of spread speed).
TRAVEL = {
    "Grassland": 1.0, "Savanna": 1.0, "Scrubland": 1.1, "Tropical dry forest": 1.2,
    "Temperate forest": 1.4, "Wetland": 2.0, "Boreal forest": 2.0, "Temperate rainforest": 2.0,
    "Tropical rainforest": 2.5, "Tundra": 2.5, "Desert": 3.0, "Salt flat": 3.0, "Alpine": 5.0,
}


def _by_biome(biome, table, default):
    lookup = np.full(int(biome.max()) + 1, default, np.float32)
    for name, value in table.items():
        lookup[BIOME_ID[name]] = value
    return lookup[biome]


# Wild staples settled foragers harvested and stored: grains and pulses (not teosinte, a
# poor wild food, nor roots and fruit, which don't keep).
# Storable wild staples and how rich their wild stands are (0..1): wild wheat and barley
# grew in dense stands of big seeds (a family could gather a year's grain in a few weeks:
# the Natufians settled on it before farming); wild rice shatters in the marsh, wild
# millets and sorghum have tiny seeds or sparse stands; wild pulses are scattered.
WILD_STAPLES = {"temperate_grain": 1.0, "cold_grain": 0.7, "wet_grain": 0.6, "tropical_grain": 0.6,
                "millet": 0.5, "legume": 0.4}


def wild_harvest(world):
    """0..1 per cell: how well the best storable wild staple growing natively there suits it."""
    from worldgen import SPECIES
    native = getattr(world, "species_native", None)
    suit = getattr(world, "species_suitability", None)
    out = np.zeros(world.ocean.shape, np.float32)
    if native is None or suit is None:
        return out
    for i, sp in enumerate(SPECIES):
        if sp.key in WILD_STAPLES:
            np.maximum(out, np.where(native[i], suit[i] * WILD_STAPLES[sp.key], 0).astype(np.float32), out=out)
    return out


# Forests whose trees drop storable nuts, and how fully (temperate rainforest here includes
# the subtropical evergreen oak and chestnut forests of south China and southern Japan).
NUT_BIOMES = {"Temperate forest": 1.0, "Temperate rainforest": 1.0, "Tropical dry forest": 0.4, "Scrubland": 0.3}


def nut_forest(world):
    """0..1 per cell: mast forest (acorns, chestnuts, hickory, hazel): broadleaf forest from a
    mean year of ~6 C (fully from 10 C) to ~22 C (fading out by 26 C), with 500+ mm of rain."""
    from worldgen import BIOME_ID
    t, p = world.temperature_c, world.precip_mm
    out = np.zeros(world.ocean.shape, np.float32)
    for name, v in NUT_BIOMES.items():
        if name in BIOME_ID:
            out = np.where(world.biome == BIOME_ID[name], v, out)
    warm = np.clip((t - 6) / 4, 0, 1) * np.clip((26 - t) / 4, 0, 1)
    wet = np.clip((p - 500) / 300, 0, 1)
    return (out * warm * wet * ~world.ocean).astype(np.float32)


def plant_growth(temperature_c, precip_mm):
    """Net plant growth, g/m2/yr (the 'Miami model': limited by warmth or by rain)."""
    by_warmth = 3000 / (1 + np.exp(1.315 - 0.119 * temperature_c))
    by_rain = 3000 * (1 - np.exp(-0.000664 * np.maximum(precip_mm, 0)))
    return np.minimum(by_warmth, by_rain)


class Population(System):
    name = "population"

    def __init__(self):
        self.every = None   # set from the config in setup()

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.scale = cell_scale(world, cfg)
        self.area = cell_area_km2(world)
        self._droughts = {}             # great droughts under way: their famine and flight so far
        self.shelf = ShelfSource(world)
        # Fixed per-cell facts, with exposed sea floor borrowing from the nearest land.
        self.openness = self.shelf.fill(_by_biome(world.biome, OPENNESS, 0.7), world)
        rivers = band((cell_river_flow(world) > 200) | touches(world.lake), self.scale)
        self.aquatic = 1 + cfg.river_bonus * rivers
        self.rivers = np.asarray(rivers, np.float32)
        self.base_temp = self.shelf.fill(world.temperature_c.astype(np.float32), world)
        self.base_precip = self.shelf.fill(world.precip_mm.astype(np.float32), world)
        # Wild harvests: where a storable wild staple grows natively (wild cereals, wild rice,
        # wild pulses), foragers can gather and store a year's food in weeks and live in
        # villages (the Natufians on wild wheat and barley); 0..1 per cell.
        self.wild_harvest = self.shelf.fill(wild_harvest(world), world)
        fish = getattr(world, "fish", None)
        self.fish = (np.zeros(world.ocean.shape, np.float32) if fish is None
                     else np.where(~world.ocean, fish, 0).astype(np.float32))
        state.tables["wild_harvest"] = self.wild_harvest
        # Mast forests: broadleaf forest (oaks, chestnuts, hickory, walnuts, hazel) from cool
        # temperate to subtropical, wet enough for trees. Feeds foragers only (nuts weren't
        # what was tamed into crops).
        self.nuts = self.shelf.fill(nut_forest(world), world)

        pop = state.add_layer("population", np.float32, record="snapshot")
        state.add_layer("subsistence", np.uint8, record="changes")
        state.add_layer("capacity", np.float32, record="none")
        state.add_layer("forager_capacity", np.float32, record="none")
        voyages = []
        arrival = None
        if self.scale > 1 and cfg.peopling_on_reference_map:
            arrival = _arrival_from_finer_map(world, cfg, state.rng.get("peopling"), voyages)
        if arrival is None:
            arrival = people_the_world(world, cfg, state.rng.get("peopling"), voyages)
        state.tables["ancient_voyages"] = voyages   # prehistory: how far lands were first reached
        state.cells["arrival_year"] = arrival
        state.record_modes["arrival_year"] = "static"

        climate = _climate_now(state)
        land = land_now(world, climate.sea_level_m if climate else 0.0)
        forage = self.forager_capacity(state, land)
        settled_for = np.clip(state.year - arrival, 0, None)
        pop[:] = np.where(np.isfinite(arrival) & land, forage * (1 - np.exp(-settled_for / 3000)), 0)
        state.cells["subsistence"][:] = np.where(pop > 0, FORAGING, 0)
        self._last_drowning_event = -10 ** 9
        self._stats(state, famine=0.0, drowned=0.0)

    # ------------------------------------------------------------- capacity
    def forager_capacity(self, state, land):
        """People each cell can feed by foraging this year (whole cell, not per km2)."""
        cfg, world = state.config, state.world
        climate = state.climate
        key = np.packbits(land).tobytes()                 # the coastline moves with the sea
        if getattr(self, "_coast_key", None) != key:
            self._coast = np.where(land, band(touches(~land & ~world.lake), self.scale), 0).astype(np.float32)
            self._coast_key = key
        off = climate.temperature_offset_c if climate else np.zeros(land.shape, np.float32)
        factor = climate.precip_factor if climate else np.ones(land.shape, np.float32)
        base = self.base_precip
        extra = getattr(climate, "extra_rain_mm", None) if climate else None
        if extra is not None:
            # Rain added outright (the early-Holocene monsoon: a green Sahara), not scaled
            # from the present desert's few mm.
            base = (self.base_precip * factor + extra).astype(np.float32)
            factor = np.ones(land.shape, np.float32)
        cap = np.zeros(land.shape, np.float32)
        _forage_kernel(np.ascontiguousarray(land).ravel(), self.base_temp.ravel(), np.ascontiguousarray(off).ravel(),
                       np.ascontiguousarray(base).ravel(), np.ascontiguousarray(factor).ravel(), self.openness.ravel(),
                       np.ascontiguousarray(self.aquatic, np.float32).ravel(), self._coast.ravel(), self.area.ravel(),
                       cfg.forager_density_per_npp, cfg.coast_bonus, cap.ravel())
        if cfg.wild_harvest_bonus > 0:
            cap = (cap * (1 + cfg.wild_harvest_bonus * self.wild_harvest)).astype(np.float32)
        if cfg.nut_forest_bonus > 0:
            cap = (cap * (1 + cfg.nut_forest_bonus * self.nuts)).astype(np.float32)
        # Fish and waterfowl don't depend on the rain where the river runs: a big river or
        # lake feeds some foragers even through desert (the Nile, the Euphrates, the Indus).
        unfrozen = (self.base_temp + off) > -2
        cap = np.maximum(cap, np.where(land & unfrozen, cfg.river_forager_density * self.rivers * self.area, 0)
                         .astype(np.float32))
        # Fish and shellfish feed whoever lives on the shore: rich coasts and lakes kept
        # foragers settled and well fed long after farmers were next door (Denmark's
        # Ertebolle until ~4000 BCE, Japan's Jomon, the Pacific Northwest never farmed).
        # Farmers there fish too (farming.capacity adds the same), so farming wins a coast
        # only on what its crops add over wild land.
        if cfg.fish_density > 0:
            cap = cap + np.where(land & ((self.base_temp + off) > -12),
                                 cfg.fish_density * self.fish * self.area, 0).astype(np.float32)
        state.cells["forager_capacity"] = cap
        return cap

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg, world = state.config, state.world
        dt = self.every
        climate = state.climate
        land = land_now(world, climate.sea_level_m if climate else 0.0)
        forage = self.forager_capacity(state, land)
        farming = state.tables.get("farming")
        if farming is not None:
            cap, mode = farming.capacity(state, forage, land)
        else:
            cap, mode = forage, np.where(forage > 0, FORAGING, 0)
        own = state.cells.get("state")
        if own is not None and cfg.state_food_bonus:    # states' farmland feeds more (off by default)
            cap = np.where((own > 0) & (mode == FARMING), cap * (1 + cfg.state_food_bonus), cap).astype(np.float32)
        town = state.cells.get("settlement")
        if town is not None:   # townspeople are fed by their hinterland
            cap = np.where(cap > 0, cap + town, 0).astype(np.float32)
        state.cells["capacity"] = cap
        pop = state.cells["population"]

        # The spread that began before year 0 carries on: when a cell's arrival year comes
        # round, a small founding group appears (late-settled lands, ancient voyagers).
        arrival = state.cells["arrival_year"]
        arriving = (arrival <= state.year) & (pop <= 0) & (forage > 0)
        if arriving.any():
            pop[arriving] = forage[arriving] * 0.1

        # Drowned or frozen cells: most people move to a habitable neighbour.
        lost = (cap <= 0) & (pop > 0)
        drowned = 0.0
        if lost.any():
            moving = np.where(lost, pop * 0.6, 0)
            drowned = float(pop[lost].sum() - moving.sum())
            ok = cap > 0
            n_ok = sum(shift(ok.astype(np.int8), dy, dx) for dy, dx in DIRECTIONS4)
            share = np.where(lost & (n_ok > 0), moving / np.maximum(n_ok, 1), 0)
            for dy, dx in DIRECTIONS4:   # each neighbour receives its share from lost cells
                pop += np.where(ok, shift(share, -dy, -dx), 0)
            pop[lost] = 0
            if drowned > 1000 and climate and climate.sea_level_m < 0 and state.year - self._last_drowning_event > 1000:
                state.event("environment", "Rising seas drown coastal plains; their people flee inland.",
                            people=round(drowned))
                self._last_drowning_event = state.year

        # Flight: where the land suddenly feeds far fewer than live on it (a great drought, a
        # volcanic winter), many leave for land with room nearby rather than wait to starve.
        # A share of them die on the way or in clashes with the people they come among.
        before_flight = pop.copy()
        fled, lost_fleeing = _flee(pop, cap, cfg.flight_share, max(1, int(round(cfg.flight_km / world.grid.km_per_px))),
                                   cfg.flight_deaths)
        # Who left and who arrived this step, for the states (refugees as a cause of war).
        state.tables["flight"] = (fled, np.maximum(pop - before_flight + fled, 0))

        # Growth toward capacity, and famine where people exceed it (compiled, cell by cell).
        famine_cells = _grow(pop, cap, mode, dt, cfg.farmer_growth, cfg.forager_growth,
                             0.5 ** (dt / cfg.famine_halving_years), HERDING)
        famine = float(famine_cells.sum())
        state.tables["famine"] = famine_cells + lost_fleeing      # deaths per cell this step, for the states
        self._drought_toll(state, famine_cells + lost_fleeing, fled)
        state.stats["flight_deaths_per_year"] = float(lost_fleeing.sum()) / dt

        # Movement: people drift from crowded cells toward roomier neighbours.
        # Each flow is worked out once per pair of neighbours (east and south) and applied
        # to both, so people are never created or lost by moving. Smaller cells need more
        # rounds of it to move people as far (diffusion: rounds ~ 1 / cell size squared).
        total = min(0.24, cfg.migration_rate * dt) / self.scale ** 2
        rounds = int(np.ceil(total / 0.24 - 1e-9))
        _migrate(pop, cap, total / rounds, rounds)
        pop[pop < 1] = 0   # nobody left
        state.cells["subsistence"] = np.where(pop > 0, mode, 0).astype(np.uint8)
        self._stats(state, famine=famine, drowned=drowned)

    def _drought_toll(self, state, famine, fled):
        """Famine deaths and people fleeing inside each great drought, told when it ends."""
        climate = state.climate
        active = {}
        if climate is not None:
            for start, end, lat, lon, radius, severity in getattr(climate, "droughts", []) or []:
                key = (round(start, 1), round(lat, 2), round(lon, 2))
                if key not in self._droughts:
                    from worldgen.earth import great_circle_km
                    world = state.world
                    inside = great_circle_km(world.grid.lat, world.grid.lon, lat, lon) < radius
                    self._droughts[key] = {"inside": inside, "deaths": 0.0, "fled": 0.0, "lat": lat, "lon": lon,
                                           "years": round(end - start), "start": start}
                active[key] = True
        for key, d in list(self._droughts.items()):
            if key in active:
                d["deaths"] += float(famine[d["inside"]].sum())
                d["fled"] += float(fled[d["inside"]].sum())
                continue
            if d["deaths"] + d["fled"] >= state.config.drought_event_people:
                lat, lon = d["lat"], d["lon"]
                state.event("drought", f"The great drought near {abs(lat):.0f}{'N' if lat >= 0 else 'S'} "
                                       f"{abs(lon):.0f}{'E' if lon >= 0 else 'W'} ends after {d['years']} years: famine "
                                       f"and flight killed about {d['deaths'] / 1e6:.1f} million; {d['fled'] / 1e6:.1f} million fled.",
                            lat=lat, lon=lon, deaths=round(d["deaths"]), fled=round(d["fled"]))
            del self._droughts[key]

    def _stats(self, state, famine, drowned):
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        land = ~state.world.ocean & ~state.world.lake
        state.stats.update({
            "world_population": float(pop.sum()),
            "foragers": float(pop[mode == FORAGING].sum()),
            "herders": float(pop[mode == HERDING].sum()),
            "farmers": float(pop[mode == FARMING].sum()),
            "inhabited_land_share": float(((pop > 0) & land).sum() / max(land.sum(), 1)),
            "famine_deaths_per_year": famine / self.every,
            "drowned_per_year": drowned / self.every,
        })


def _climate_now(state):
    climate = state.climate
    if climate is None:
        from worldgen import ClimateHistory
        climate = ClimateHistory(state.world).at(state.year)
        state.climate = climate
    return climate


# ---------------------------------------------------------------- peopling
@njit(cache=True, parallel=True)
def _grow_kernel(pop, cap, mode, dt, farmer_growth, forager_growth, famine_kept, herding, famine):
    """Growth toward capacity (faster for herders and farmers), and famine where people
    exceed what the land feeds (the excess halves every `famine_halving_years`); the deaths
    per cell go to `famine`."""
    h, w = pop.shape
    for y in prange(h):
        for x in range(w):
            p, c = pop[y, x], cap[y, x]
            famine[y, x] = 0.0
            if p > c:
                new = c + (p - c) * famine_kept
                famine[y, x] = p - new
                pop[y, x] = new
            elif p > 0:
                room = 1 - p / max(c, 1e-6) if c > 0 else 0.0
                room = min(max(room, 0.0), 1.0)
                g = farmer_growth if mode[y, x] >= herding else forager_growth
                pop[y, x] = p * np.exp(g * dt * room)


def _grow(pop, cap, mode, dt, farmer_growth, forager_growth, famine_kept, herding):
    """Famine deaths per cell (people are grown or starved in place)."""
    famine = np.empty(pop.shape)
    _grow_kernel(pop, cap, mode, dt, farmer_growth, forager_growth, famine_kept, herding, famine)
    return famine


def _flee(pop, cap, share, r, deaths=0.0):
    """`share` of the people beyond what each cell feeds leave for peopled cells with room
    within a box of `r` cells, each taking in by its room; `deaths` of those who leave die on
    the way (nobody else is created or lost: the box sums are symmetric). Returns how many
    left each cell, and how many of them died (counted where they left)."""
    from scipy.ndimage import uniform_filter
    if share <= 0:
        return np.zeros(pop.shape), np.zeros(pop.shape)
    excess = np.maximum(pop - cap, 0) * share
    if not excess.any():
        return excess, np.zeros(pop.shape)
    room = np.where(pop > 0, np.maximum(cap - pop, 0), 0).astype(np.float64)   # to peopled land
    size, mode = 2 * r + 1, ("nearest", "wrap")
    near_room = uniform_filter(room, size, mode=mode)
    # No more leave than the room within reach could take (this also keeps out / near_room
    # bounded, so the box sums stay exact).
    out = np.minimum(excess, near_room * size * size)
    out[near_room <= 1e-9] = 0
    arrive = out * (1 - deaths)
    incoming = room * uniform_filter(np.where(near_room > 0, arrive / np.maximum(near_room, 1e-12), 0), size, mode=mode)
    pop += (incoming - out).astype(pop.dtype)
    np.maximum(pop, 0, out=pop)
    return out, out - arrive


@njit(cache=True, inline="always")
def _flow(rate, pressure, cap, pop, y, x, y2, x2):
    """People moving from (y, x) to its neighbour (y2, x2) in one round (negative: the other
    way), at most a quarter of either cell's people."""
    f = rate * (pressure[y, x] - pressure[y2, x2]) * min(cap[y, x], cap[y2, x2]) / 4
    return min(max(f, -pop[y2, x2] / 4), pop[y, x] / 4)


@njit(cache=True, parallel=True)
def _migrate_round(pop, cap, rate, pressure, new):
    h, w = pop.shape
    for yy in prange(h):
        y = np.int64(yy)
        for x in range(w):
            xe = x + 1 if x < w - 1 else 0
            xw = x - 1 if x > 0 else w - 1
            change = -_flow(rate, pressure, cap, pop, y, x, y, xe)      # to the east
            change += _flow(rate, pressure, cap, pop, y, xw, y, x)      # from the west
            if y < h - 1:
                change -= _flow(rate, pressure, cap, pop, y, x, y + 1, x)   # to the south
            if y > 0:
                change += _flow(rate, pressure, cap, pop, y - 1, x, y, x)   # from the north
            v = pop[y, x] + change
            new[y, x] = v if v > 0 else 0.0


@njit(cache=True, parallel=True)
def _pressure(pop, cap, out):
    h, w = pop.shape
    for y in prange(h):
        for x in range(w):
            c = cap[y, x]
            out[y, x] = pop[y, x] / max(c, 1e-6) if c > 0 else 0.0


def _migrate(pop, cap, rate, rounds):
    """People drift from crowded cells toward roomier neighbours: each round, a flow
    between every pair of east-west neighbours (wrapping) and north-south neighbours,
    worked out from the round's starting numbers; each cell adds up its own four flows, so
    nobody is created or lost (and cells can be worked out in parallel)."""
    pressure = np.empty(pop.shape)
    new = np.empty(pop.shape, pop.dtype)
    for _ in range(rounds):
        _pressure(pop, cap, pressure)
        _migrate_round(pop, cap, rate, pressure, new)
        pop[:] = new


@njit(cache=True, parallel=True)
def _forage_kernel(land, base_temp, offset, base_precip, factor, openness, aquatic, coast, area, per_npp,
                   coast_bonus, cap):
    """Foragers each cell can feed: from plant growth (the Miami model, as `plant_growth`),
    open land, rivers and lakes, and coasts; nobody under the ice."""
    for i in prange(land.shape[0]):
        if not land[i]:
            continue
        t = base_temp[i] + offset[i]
        if t < -12:
            continue
        p = base_precip[i] * factor[i]
        by_warmth = 3000 / (1 + np.exp(1.315 - 0.119 * t))
        by_rain = 3000 * (1 - np.exp(-0.000664 * max(p, 0.0)))
        npp = min(by_warmth, by_rain)
        cap[i] = per_npp * npp * openness[i] * (aquatic[i] + coast_bonus * coast[i]) * area[i]


def _arrival_from_finer_map(world, cfg, rng, voyages):
    """On a coarse map, people the world on the reference-width map of the same world and
    carry the arrival years over (the earliest in each coarse cell). Small islands, the
    stepping stones of early seafarers, vanish on a coarse map, so chains that people crossed
    would otherwise be uncrossable there. None if the finer map can't be had."""
    import dataclasses

    import worldgen

    h, w = world.ocean.shape
    f = int(round(cfg.reference_width / w))
    if f < 2 or f * w != cfg.reference_width:
        return None
    try:
        fine = worldgen.load_or_generate(dataclasses.replace(world.cfg, width=w * f), cfg.world_cache_dir)
    except Exception:
        return None
    if fine.ocean.shape != (h * f, w * f):
        return None
    arrival = people_the_world(fine, cfg, rng, voyages)
    return arrival.reshape(h, f, w, f).min(axis=(1, 3))


def people_the_world(world, cfg, rng, voyages=None):
    """When people first arrived in each cell (simulation year; inf = never, by year 0).

    People leave one warm, open, well-watered homeland on a large landmass and spread
    across the ice-age world: land is wider (lower sea), ice sheets block the cold
    north and south, and boats manage open water up to `max_sea_crossing_km` (long
    crossings much later than short ones). Arrival times are scaled so the spread starts
    at `out_of_homeland_year` and has reached nearly everywhere by `settled_by_year`.

    Then rare ancient voyages: any large landmass (at least `voyage_min_area` of the
    globe) still empty but within `ancient_voyage_km` of settled land gets founders,
    landing on the coast nearest their homeland, later the longer the crossing; newly
    settled landmasses can launch further voyages. Truly remote lands and small islands
    stay empty for later seafarers. If `voyages` is a list, each voyage is appended to it.
    """
    from worldgen.generator import label_wrapped

    h, w = world.ocean.shape
    kpp = world.grid.km_per_px
    land_then = land_now(world, cfg.glacial_sea_level_m)
    shelf = ShelfSource(world)
    ice = land_then & (shelf.fill(world.temperature_c, world) < -9)
    walkable = land_then & ~ice

    travel = shelf.fill(_by_biome(world.biome, TRAVEL, 1.5), world)
    slope = shelf.fill(world.slope_m_per_km.astype(np.float32), world)
    travel = travel * (1 + slope / 20)
    # Distance to the shore: to the edge of the nearest land cell, not its centre, so the
    # widest sea that can be crossed is the same on maps of any resolution.
    to_land_km = np.maximum(distance_to(walkable)[0] * kpp - kpp / 2, 0)
    crossing = ~walkable & ~ice & (to_land_km <= cfg.max_sea_crossing_km / 2 + 0.05 * kpp)   # (cells a hair over 50/100 km)
    # Open water is slow to cross, and much slower far from any shore: short hops are
    # managed early, long ones only late in the 60,000 years (island-hopping).
    sea_cost = 6.0 * (1 + (to_land_km / cfg.sea_crossing_difficulty_km) ** 2)
    cost = np.where(walkable, travel, np.where(crossing, sea_cost, np.inf)).astype(np.float64)

    # The homeland: warm, open, watered land on one of the largest landmasses.
    lm, area = world.landmass_id, world.landmass_area
    big = np.isin(lm, np.argsort(-area)[:3]) & (area[lm] > 0.005)
    open_land = np.isin(world.biome, [BIOME_ID[b] for b in ("Savanna", "Grassland", "Tropical dry forest")])
    score = (big & open_land & (world.temperature_c > 18) & (world.temperature_c < 28)) * (0.3 + world.fresh_water)
    if not score.any():
        score = (walkable * 1.0)
    f = max(1, w // 400)
    origin = _pick_homeland(score, 4 * f, rng)

    # Travel time over a coarser grid (fast), then back to full resolution.
    ch, cw = h // f, w // f
    blocks = cost[:ch * f, :cw * f].reshape(ch, f, cw, f)
    on_foot = walkable[:ch * f, :cw * f].reshape(ch, f, cw, f)
    # A block is land if at least half of it is (min keeps narrow passages open); otherwise
    # it is crossed by boat, so seas are as wide as on a map of 400-px cells.
    land_cost = np.where(on_foot, blocks, np.inf).min(axis=(1, 3))
    at_sea = ~on_foot & np.isfinite(blocks)
    n_sea = at_sea.sum(axis=(1, 3))
    sea_cost = np.where(n_sea > 0, np.where(at_sea, blocks, 0).sum(axis=(1, 3)) / np.maximum(n_sea, 1), np.inf)
    sea_cost = np.where(n_sea * 2 >= (~on_foot).sum(axis=(1, 3)), sea_cost, np.inf)   # mostly open sea: no way
    coarse = np.where(on_foot.mean(axis=(1, 3)) >= 0.5, land_cost, sea_cost)
    km_ns = kpp * f
    km_ew = km_ns * np.maximum(np.cos(np.radians(world.grid.lat[:ch * f:f, 0])), 0.05)

    def travel_from(cell):
        time = _dijkstra(coarse, (cell // w) // f, (cell % w) // f, km_ns, km_ew)
        full = np.repeat(np.repeat(time, f, axis=0), f, axis=1)
        t = np.full((h, w), np.inf)
        t[:full.shape[0], :full.shape[1]] = full
        return np.where(walkable, t, np.inf)

    t = travel_from(origin)
    reached = np.isfinite(t)
    if not reached.any():
        return t.astype(np.float32)
    scale = (cfg.settled_by_year - cfg.out_of_homeland_year) / max(np.percentile(t[reached], 97), 1e-6)
    arrival = cfg.out_of_homeland_year + t * scale

    # Rare ancient voyages to large empty landmasses within reach.
    lands, n = label_wrapped(walkable)
    cos_lat = np.cos(np.radians(world.grid.lat))
    land_area = np.bincount(lands.ravel(), weights=cos_lat.ravel(), minlength=n + 1) / cos_lat.sum()
    span = cfg.settled_by_year - cfg.out_of_homeland_year
    for _ in range(cfg.max_voyages):                     # chains of voyages, nearest first
        settled = np.isfinite(arrival)
        dist_km, iy, ix = distance_to(settled & walkable)
        dist_km = dist_km * kpp
        best = None
        for land_id in range(1, n + 1):
            if land_area[land_id] < cfg.voyage_min_area:
                continue
            cells = lands == land_id
            if settled[cells].any():
                continue
            d = np.where(cells, dist_km, np.inf)
            landing = int(np.argmin(d))
            gap = float(d.ravel()[landing])
            if gap <= cfg.ancient_voyage_km and (best is None or gap < best[1]):
                best = (land_id, gap, landing)
        if best is None:
            break
        land_id, gap, landing = best
        r, c = divmod(landing, w)
        from_cell = (iy[r, c], ix[r, c])
        departed = float(arrival[from_cell])
        # Longer voyages happen later: somewhere between the departure point's own
        # settlement and the end of the spread.
        year = departed + (cfg.settled_by_year - departed) * (0.3 + 0.6 * gap / cfg.ancient_voyage_km)
        local = travel_from(landing)
        cells = lands == land_id
        arrival = np.where(cells & np.isfinite(local), year + local * scale * 0.5, arrival)
        if voyages is not None:
            voyages.append({"year": round(year), "gap_km": round(gap),
                            "landing_lat": float(world.grid.lat[r, c]), "landing_lon": float(world.grid.lon[r, c]),
                            "from_lat": float(world.grid.lat[from_cell]), "from_lon": float(world.grid.lon[from_cell]),
                            "land_share": float(land_area[land_id])})
    return arrival.astype(np.float32)


def _pick_homeland(score, f, rng):
    """A cell drawn in proportion to `score`, the same place at any map width: a ~400 km
    block drawn on a fixed 100-wide grid (blocks of f x f cells), one ticket per block (a
    weighted reservoir draw, which small changes in score barely move), then the best
    cell in it."""
    h, w = score.shape
    ch, cw = h // f, w // f
    block = score[:ch * f, :cw * f].reshape(ch, f, cw, f).mean(axis=(1, 3))
    tickets = rng.random((ch, cw))
    key = np.where(block > 0, np.log(tickets) / np.maximum(block, 1e-12), -np.inf)
    br, bc = np.unravel_index(int(np.argmax(key)), key.shape)
    inner = score[br * f:(br + 1) * f, bc * f:(bc + 1) * f]
    r, c = np.unravel_index(int(np.argmax(inner)), inner.shape)
    return int((br * f + r) * w + bc * f + c)


def _dijkstra(cost, start_r, start_c, km_ns, km_ew):
    """Least travel time from one cell over a grid that wraps east-west (8 neighbours)."""
    h, w = cost.shape
    best = np.full((h, w), np.inf)
    best[start_r, start_c] = 0.0
    heap = [(0.0, start_r, start_c)]
    c = cost
    while heap:
        t, r, col = heapq.heappop(heap)
        if t > best[r, col]:
            continue
        here = c[r, col]
        for dr in (-1, 0, 1):
            rr = r + dr
            if rr < 0 or rr >= h:
                continue
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                cc = (col + dc) % w
                there = c[rr, cc]
                if there == np.inf:
                    continue
                step = (km_ns if dc == 0 else (km_ew[r] if dr == 0 else (km_ns ** 2 + km_ew[r] ** 2) ** 0.5))
                nt = t + step * 0.5 * (here + there)
                if nt < best[rr, cc]:
                    best[rr, cc] = nt
                    heapq.heappush(heap, (nt, rr, cc))
    return best
