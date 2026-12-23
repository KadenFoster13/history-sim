"""Mining: deposits are found by the people who live near them, worked, and worked out.

Prospecting
  The world's ore and salt (worldgen layers) are there from the start, but nobody knows of
  them until they are found. Each year a deposit may be found, the more readily the richer
  it is and the more people live by it; people who already work the matching craft look
  for it and find it several times sooner (copper smiths found tin, iron ore and silver:
  lead-silver was smelted by copper smelters, haematite used as flux). Gold in river sands
  and salt are found by anyone. Technologies that need ore (copper, bronze, iron, coinage)
  need a *found* deposit within reach (systems/technology.py), and trade carries only what
  has been found (systems/trade.py).

Mines
  A found deposit is worked by the people living on it, if they know how (copper by copper
  workers, tin once bronze is known, iron ore by iron workers; gold, silver and salt by
  anyone, and gold and silver are worth more once coins are struck). What it yields is the
  `mines` layer, which makes the state holding it richer and stronger
  (systems/states.py) and is fought over. Worked deposits run down over `mine_life_years`
  (Laurion's silver was worked out in some centuries).
"""
import numpy as np

from ..core.rng import draws_at
from ..core.simulation import System
from .geo import cell_area_km2

# resource: (worldgen layer, least richness for a deposit, richness counting in full,
#            craft that finds it sooner, craft needed to work it, value of a full deposit,
#            how readily it is found without that craft)
# Copper shows itself (native copper, green malachite) and gold glints in river sand; tin
# (cassiterite), lead-silver and iron ore look like any stone until smiths look for them.
RESOURCES = {
    "copper": ("copper", 0.15, 0.4, "copper", "copper", 1.0, 1.0),
    "tin":    ("tin", 0.02, 0.3, "copper", "bronze", 2.0, 0.05),
    "iron":   ("iron", 0.15, 0.6, "copper", "iron", 0.5, 0.05),
    "gold":   ("gold", 0.1, 0.4, None, None, 2.5, 1.0),
    "silver": ("silver", 0.1, 0.3, "copper", None, 2.0, 0.05),
    "salt":   ("salt", 0.5, 1.0, None, None, 0.6, 1.0),
}
NAMES = {"copper": "copper", "tin": "tin", "iron": "iron ore", "gold": "gold", "silver": "silver", "salt": "salt"}
BIT = {r: i for i, r in enumerate(RESOURCES)}
# Technology needs (systems/technology.py) fed by found deposits.
NEEDS = {"copper_near": ("copper",), "tin_near": ("tin",), "iron_near": ("iron",), "precious_near": ("gold", "silver")}


class Mining(System):
    name = "mining"

    def __init__(self):
        self.every = None

    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.mine_every
        self.rng = state.rng.get("mining")
        land = ~world.ocean & ~world.lake
        self.area = cell_area_km2(world)
        self.rich = {}             # resource -> richness left (0 where no deposit)
        for r, (layer, least, _full, *_rest) in RESOURCES.items():
            a = getattr(world, layer, None)
            if a is None:
                a = np.zeros(world.ocean.shape, np.float32)
            min_rich = cfg.iron_ore_min if r == "iron" else least
            self.rich[r] = np.where(land & (a >= min_rich), a, 0).astype(np.float32)
        state.add_layer("found", np.uint8, record="changes")      # bit per resource found
        state.add_layer("mines", np.float32, record="snapshot")   # yield of worked deposits
        state.tables["finds"] = self.finds = []
        state.saved_tables.add("finds")
        state.tables["mining"] = self
        self._fed = None           # found-deposit counts the technology needs were last worked out from

    # ------------------------------------------------------------------ step
    def step(self, state):
        cfg = state.config
        dt = self.every
        found = state.cells["found"]
        pop = state.cells["population"]
        tech = state.cells.get("tech")
        people = np.clip(pop / np.maximum(self.area * cfg.mine_people_density, 1e-6), 0, 1)
        # Settled farmers look for what lies in their land; foragers and herders pass over it
        # (unless they are smiths), but salt everyone finds.
        from .population import FARMING
        settled = np.where(state.cells["subsistence"] == FARMING, people, 0)
        from ..tech import INDEX
        knows = {}

        def craft(key):
            if key is None:
                return np.ones(pop.shape, bool)
            if key not in knows:
                knows[key] = (tech & np.uint64(1 << INDEX[key])) != 0 if tech is not None else np.zeros(pop.shape, bool)
            return knows[key]

        sought = {}

        def prospected(key):
            if key not in sought:
                from scipy.ndimage import maximum_filter
                k = max(1, int(round(cfg.mine_prospect_km / state.world.grid.km_per_px)))
                sought[key] = maximum_filter(craft(key), size=2 * k + 1, mode=("nearest", "wrap"))
                # Along the relay corridors, traders and gold panners find ore too (the tin of
                # the Zeravshan in the gravels beside the gold, on the lapis road; 0.55).
                corridor = getattr(state.tables.get("trade"), "corridor", None)
                if corridor is not None and corridor.size == pop.size:
                    sought[key] = sought[key] | corridor.reshape(pop.shape)
            return sought[key]

        new = []
        for r, (layer, least, full, finder, worker, value, plain) in RESOURCES.items():
            rich = self.rich[r]
            bit = np.uint8(1 << BIT[r])
            # Smiths send prospectors out for ore within `mine_prospect_km` of where their
            # craft is known, into herders' country too (the tin of Afghanistan and Central
            # Asia that made the Near East's bronze was found by such men, not by locals).
            if r == "salt":
                seekers = people
            elif finder:
                seekers = np.where(prospected(finder) & (pop > 0), np.maximum(people, cfg.mine_expedition), settled)
            else:
                seekers = settled
            unfound = (rich > 0) & ((found & bit) == 0) & (seekers > 0)
            if unfound.any():
                at = np.flatnonzero(unfound)     # (worked out, and drawn for, only there)
                speed = np.where(prospected(finder).ravel()[at], cfg.mine_craft_finds, plain) if finder else plain
                rate = np.clip(rich.ravel()[at] / full, 0, 1) * seekers.ravel()[at] * speed / getattr(cfg, f"find_{r}_years")
                hit = at[draws_at(self.rng, pop.size, at) < 1 - np.exp(-rate * dt)]
                if len(hit):
                    found.ravel()[hit] |= bit
                    new.append((r, hit))
        if new:
            self._tell(state, new)
        self._feed_needs(state, found)
        # Mines: found deposits worked by people who know how; worked ones run down.
        mines = state.cells["mines"]
        mines[:] = 0
        coins = craft("coinage")
        self.worked_mask = {}
        for r, (layer, least, full, finder, worker, value, plain) in RESOURCES.items():
            rich = self.rich[r]
            bit = np.uint8(1 << BIT[r])
            worked = (rich > 0) & ((found & bit) != 0) & craft(worker)
            self.worked_mask[r] = worked & (people > 0)
            if not worked.any():
                continue
            at = np.flatnonzero(worked)
            work, ore = people.ravel()[at], rich.ravel()[at]
            v = value * (1 + cfg.mine_coin_value * coins.ravel()[at]) if r in ("gold", "silver") else value
            mines.ravel()[at] += (v * np.clip(ore / full, 0, 1) * work).astype(np.float32)
            rich.ravel()[at] = ore * np.exp(-dt * work / cfg.mine_life_years).astype(np.float32)

    def _feed_needs(self, state, found):
        """Hand the technology system the ore its people have found (within reach)."""
        tech = state.tables.get("technology")
        if tech is None or not hasattr(tech, "static"):
            return
        counts = tuple(int(np.count_nonzero(found & np.uint8(1 << b))) for b in range(len(RESOURCES)))
        if counts == self._fed:
            return
        self._fed = counts
        cfg = state.config
        reach = {"copper_near": cfg.copper_reach_km, "tin_near": cfg.tin_reach_km,
                 "iron_near": cfg.iron_reach_km, "precious_near": cfg.precious_reach_km}
        for need, rs in NEEDS.items():
            mask = np.zeros(found.shape, bool)
            for r in rs:
                mask |= (self.rich[r] > 0) & ((found & np.uint8(1 << BIT[r])) != 0)
            tech.static[need] = tech._near(mask, reach[need]).ravel()
            if need == "tin_near":         # tin of their own (systems/technology.py: iron's need)
                tech.static["own_tin"] = tech._near(mask, cfg.tech_own_tin_km).ravel()

    def _tell(self, state, new):
        records = state.tables.get("states") or [None]
        own = state.cells.get("state")
        polity = state.tables.get("polity")
        for r, cells in new:
            for c in cells:
                sid = int(own.flat[c]) if own is not None else 0
                self.finds.append({"resource": r, "cell": int(c), "year": state.year, "state": sid})
                rich = float(self.rich[r].flat[c]) / RESOURCES[r][2]
                if sid and rich >= 0.8 and polity is not None and polity._notable(sid, sid):
                    place = polity._place_name(state, int(c))
                    where = f" at {place}" if place else ""
                    state.event("discovery", f"Prospectors of the {records[sid]['title']} find {NAMES[r]}{where}.")

    def worked(self, state, n):
        """Per state: bit mask of resources it works in its land."""
        own = state.cells["state"]
        out = np.zeros(n, np.int64)
        for r, worked in getattr(self, "worked_mask", {}).items():
            m = worked & (own > 0)
            if m.any():
                ids = np.unique(own[m])
                out[ids[ids < n]] |= 1 << BIT[r]
        return out
