"""States: chiefdoms, city-states, kingdoms and empires; territory, war, peace and breakup.

Ranking     (from 0.26) each place's social ranking (0 = equal households, 1 = hereditary
            chiefs) moves toward the pressure of its way of life: land filling up and densely
            peopled, with a surplus that keeps (grain, herds; less for roots and tree crops),
            towns, and trade passing through; more on hemmed-in land. It fades slowly when the
            pressure eases, and neighbours of the same culture take on part of it (settlers
            carry their homeland's ranks; villages copy their neighbours' chiefs).
Formation   where ranking has grown and towns have grown among farmers (or farmers crowd the
            land), a chief may rise and found a chiefdom; dense herders may form a confederation of their own. Farmland
            hemmed in by desert, mountains or sea forms states sooner and more often
            (Carneiro's circumscription: losers have nowhere to flee, so wars end in
            subjects and tribute, not migration - the Nile, Mesopotamia, coastal Peru).
Territory   a state's grip on a cell is its strength (people, weighted for herders'
            horsemanship, times its cohesion) fading with travel distance from the
            capital: rough country, forests and mountains cost more distance than open
            plains, so borders follow the land. Strong states take in stateless villages
            nearby, for what they are worth (farmers to tax: sparse foragers' and herders'
            land, tundra and desert stay outside); how far they reach grows with their size
            and with the technology of rule (writing, roads, riding, bureaucracy).
Growth      comes in bursts: a young dynasty is eager to expand, the drive fades with age
            and a new ruling house may revive it; a state digesting recent gains holds back.
            Between bursts borders hold for long stretches.
War         rulers decide (see agents/) to attack a neighbour when clearly stronger along
            the shared border, more readily when it is busy elsewhere. Along the front each
            cell may change hands, depending on both sides' local strength and on defence:
            hills, rivers, towns and capitals. Conquest costs lives. Wars end in peace (and a
            truce of some decades), when one side loses its capital (a small state is
            annexed, a large one moves its court), or when the fighting has no front left.
            Allies join defensive wars. Terms follow what the war was for and what the
            winner can hold: border districts, mines and claimed land (anywhere within its
            reach, or by sea), vassalage or annexation, an indemnity paid over decades,
            tribute without vassalage, a forced alliance, port tolls.
Treasury    each state puts by part of its revenue (taxable people, more with coinage,
            officials, trade and mines), spends it in war, pays and receives indemnities and
            tribute; a full one hires soldiers and makes armies good, an empty one wearies
            its wars, and a payer who cannot pay loses cohesion.
Cohesion    (Turchin's "asabiya") grows in states facing other peoples on long frontiers
            and fades in comfortable cores. Young frontier states rise; old empires, mostly
            interior, lose cohesion, and with it the strength to hold distant provinces.
            Bureaucracy and writing let big states hold together; written law and monuments
            slow the loss.
Breakup     distant regions, especially of other cultures, may rebel and become
            independent; the weaker the state's cohesion, the more readily (written law
            calms them). Collapsing states and weak ones let poor outlying land go back to
            governing itself.
Kinds       chiefdom (small, ~100 km reach, raids more than conquers, dissolves back into
            villages within a few generations unless it grows into a kingdom), city-state
            (a single city and its fields), kingdom (essentially one people's land), empire
            (a realm of 1.5M+ people ruled through officials over peoples or lands not its
            own: other peoples, other language families, or several vassals); named in the
            rulers' language. Who rules it (monarchy, republic, ...) is its government
            (systems/government.py); its title follows both.
Arms        a state fights with what its capital's people know: copper, bronze or iron
            weapons, chariots, professional armies; walls defend its towns, siegecraft
            breaches its enemies'.
"""
import colorsys
from dataclasses import replace as dc_replace

import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from .geo import shift
from worldgen.hydrology import cell_river_flow

from ..agents import Neighbour, Situation, StateAI
from ..battle import TACTICS, BattleRules, Force, Ground, battle, tactic_set
from ..core.calendar import real_label
from ..core.rng import draws_at, hits
from ..core.simulation import System
from .geo import strait as geo_strait
from .geo import (DIRECTIONS4, ShelfSource, band, cell_area_km2, cell_graph, cell_scale, cells_for, rounds_for,
                  great_circle_km, land_now)
from .government import title_of
from .claims import ClaimMemory
from .lands import land_shares, natural_lands
from .population import FARMING, FORAGING, HERDING, TRAVEL, _by_biome

TITLES = {"chiefdom": "Chiefdom of {}", "city-state": "City of {}", "kingdom": "Kingdom of {}",
          "empire": "{} Empire"}
DIRECTIONS8 = DIRECTIONS4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))
MAX_STATES = 65_000          # the state layer is uint16
NOTABLE = 300_000            # people: wars and events involving states this big are chronicled


@njit(cache=True)
def _state_totals(own, pop, mode, tamed, horse, herding, herder_military, way, area, worth_density,
                  people, cells, military, worth):
    for i in range(own.shape[0]):
        p = pop[i]
        s = own[i]
        people[s] += p
        cells[s] += 1
        m = 1.0
        if horse >= 0 and mode[i] == herding and (tamed[i] >> np.uint32(horse)) & np.uint32(1):
            m += herder_military
        military[s] += p * m
        if p > 0:
            v = p * way[mode[i]] / max(area[i], 1e-6) / worth_density
            worth[i] = min(max(v, 0.0), 1.0)


@njit(cache=True, parallel=True)
def _local_strength(own, dist, offset, reach, root_power, local):
    for i in prange(own.shape[0]):
        s = own[i]
        if s == 0:
            continue
        d = dist[i]
        if offset != 0:
            d = max(d + offset, 0.0)
        if not np.isfinite(d):
            d = 1e9
        local[i] = root_power[s] * np.exp(-d / reach[s])


_NEIGHBOURS8 = {}


@njit(cache=True, parallel=True)
def _absorb_kernel(own, pop, local, area, worth, expanding, room, creep, cell_count, few_cells, nbr8, resistance, rate,
                   best_owner, chance):
    for i in prange(own.shape[0]):
        if own[i] != 0 or not pop[i] > 0:
            continue
        bo = 0
        bl = np.float32(0.0)
        for k in range(4):                       # DIRECTIONS4 (the first 4 of DIRECTIONS8)
            j = nbr8[k, i]
            if own[j] > 0 and local[j] > bl:
                bo = own[j]
                bl = local[j]
        if bo == 0:
            continue
        best_owner[i] = bo
        density = pop[i] / max(area[i], 1e-6)
        ratio = bl / (resistance[i] * np.sqrt(max(density, 1e-3) * 2500))
        way = (worth[i] * expanding[bo] + creep[i]) * room[bo]
        hold = 0
        for k in range(nbr8.shape[0]):
            if own[nbr8[k, i]] == bo:
                hold += 1
        compact = min(max((hold - 1) / 2, 0.0), 2.0)
        if cell_count[min(bo, cell_count.shape[0] - 1)] <= few_cells:
            compact = max(compact, 0.5)
        chance[i] = 1 - np.exp(-rate * min(max(ratio - 1, 0.0), 1.0) * way * compact)


@njit(cache=True, parallel=True)
def _front_kernel(own, local, keys, momentum, base_defence, works, open_defence, capitals, siege, siege_breach, war_edge,
                  coarse_rate, fine_rate, scale, nbr8, best_p, best_owner):
    for i in prange(own.shape[0]):
        o = own[i]
        if o == 0:
            continue
        bp = np.float32(0.0)
        bo = 0
        for k in range(4):                       # DIRECTIONS4
            a = own[nbr8[k, i]]
            if a == 0 or a == o:
                continue
            key = np.int64(a) * 65536 + np.int64(o)
            pos = np.searchsorted(keys, key)
            if pos >= keys.shape[0] or keys[pos] != key:
                continue                         # not at war with each other
            push = war_edge * np.log(max(local[nbr8[k, i]], 1e-9) / max(local[i], 1e-9)) + momentum[pos]
            defence = base_defence[i] + works[i] * (1 - siege_breach * siege[a])
            if scale > 1:
                q_open = coarse_rate / (1 + np.exp(min(max(-3 * (push - open_defence[i]), -50.0), 50.0)))
                q_core = coarse_rate / (1 + np.exp(min(max(-3 * (push - defence), -50.0), 50.0)))
                depth = (scale - 1) / 2 if capitals[i] else scale - 1
                p = min(1 / (depth / max(q_open, 1e-12) + 1 / max(q_core, 1e-12)), 1.0)
            else:
                p = min(fine_rate / (1 + np.exp(-3 * (push - defence))), 1.0)
            cnt = 0
            for m in range(nbr8.shape[0]):
                if own[nbr8[m, i]] == a:
                    cnt += 1
            p = p * min(max(cnt / 3, 1 / 3), 5 / 3)
            if p > bp:
                bp = p
                bo = a
        best_p[i] = bp
        best_owner[i] = bo


@njit(cache=True, parallel=True)
def _surrounded_kernel(own, owner, nbr, count):
    for i in prange(own.shape[0]):
        o = owner[i]
        if o <= 0:
            continue
        c = 0
        for k in range(nbr.shape[0]):
            if own[nbr[k, i]] == o:
                c += 1
        count[i] = c


class States(System):
    name = "states"

    def __init__(self):
        self.every = None

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.cfg = cfg
        self.scale = cell_scale(world, cfg)
        self.rng = state.rng.get("states")
        self.name_rng = state.rng.get("names")
        h, w = world.ocean.shape
        self.n = h * w
        self.w = w
        self.area = cell_area_km2(world)
        self.xyz = np.stack(world.grid.xyz, axis=-1).reshape(-1, 3)
        shelf = ShelfSource(world)
        travel = shelf.fill(_by_biome(world.biome, TRAVEL, 1.5), world)
        slope = shelf.fill(world.slope_m_per_km.astype(np.float32), world)
        self.cost = (travel * (1 + slope / 40)).astype(np.float64)   # ~1 on open plains, 2-5 in rough country
        # Great rivers are highways: boats carry rulers, soldiers and tribute up and down
        # them, whatever the land beside (the Nile through the desert, the Euphrates).
        if cfg.river_travel > 0:
            boats = (cell_river_flow(world) > cfg.river_travel_flow) & ~world.ocean
            self.cost = np.where(boats, np.minimum(self.cost, cfg.river_travel), self.cost)
        else:
            boats = np.zeros(world.ocean.shape, bool)
        # Land on or beside a great river: a realm whose people nearly all live there is held
        # together by it (see _update_cohesion).
        from scipy.ndimage import maximum_filter
        self.river_side = maximum_filter(band(boats, self.scale).astype(np.float32), size=3,
                                         mode=("nearest", "wrap")) * ~world.ocean
        ever_land = land_now(world, cfg.glacial_sea_level_m) | (~world.ocean & ~world.lake)
        self.graph, self.edges = cell_graph(world, self.cost, ever_land)
        self.circumscribed = self._circumscription(state)
        river = ((cell_river_flow(world) > 1000) | geo_strait(world)) & ~world.ocean   # a strait defends like a great river
        self.defence = (cfg.hill_defence * np.clip(slope / 30, 0, 1.5) + cfg.river_defence * river).astype(np.float32)
        # Hills cover a whole cell; a river line, walls or a capital only a ~50 km core of it.
        self.hill_defence = (cfg.hill_defence * np.clip(slope / 30, 0, 1.5)).astype(np.float32)
        self.river_defence = (cfg.river_defence * river).astype(np.float32)
        # Natural lands (systems/lands.py) and how much of a barrier each cell edge is: a
        # range, an escarpment, a great river (sea edges are counted apart).
        self.lands = natural_lands(world, cfg)
        self.elev = np.maximum(world.elevation_m, 0).astype(np.float32)
        self.water = world.ocean | world.lake
        coast = np.zeros_like(world.ocean)
        for dy, dx in DIRECTIONS4:
            coast |= shift(world.ocean, dy, dx)
        self.coast = coast & ~world.ocean           # land on the sea: provinces can be taken by sea

        state.add_layer("state", np.uint16, record="changes")
        state.add_layer("ranking", np.float32, record="snapshot")
        state.add_layer("waste", np.float32, record="snapshot")   # farmland lying waste after invasions (0..1)
        state.add_layer("state_distance", np.float32, fill=np.inf, record="none")
        state.tables["states"] = self.records = [None]
        state.tables["wars"] = []
        state.saved_tables.update({"states", "wars"})
        state.tables["polity"] = self
        self.ai = StateAI(cfg, self.rng)
        from worldgen import SPECIES
        self.horse = next((i for i, sp in enumerate(SPECIES) if sp.key == "horse"), None)
        self.wars = {}               # war id -> record (active wars)
        self.pair_war = {}           # (a, b) with a < b -> war id
        self.truces = {}             # (a, b) -> year the truce ends
        self.truce_info = {}         # (a, b) -> {year sworn, each side's strength then}
        self.reputation = np.zeros(1)   # by state: its standing (0 neutral; truce-breakers and defaulters below)
        self.alliances = {}          # (a, b) -> year the alliance ends
        self.treasury = np.zeros(1)       # by state: money put by (in revenue units: taxable people)
        self.revenue = np.zeros(1)        # by state: yearly revenue
        self._funded = np.zeros(1, bool)  # by state: given its first treasury
        self.trade_ratio = np.ones(1)     # by state: its share of the world's trade / its share of people
        self.payments = []                # {payer, payee, per_year, until (None: tribute), kind, rec}
        self.owed = {}                    # (payee, payer) -> year its grievance at a stopped payment ends
        self.bound = {}                   # beaten state -> (victor whose wars it must fight, until)
        state.tables["treaties"] = []     # money terms: {year, war, kind, payer, payee, share, years, ended, how}
        state.saved_tables.add("treaties")
        self._rec_version = 0          # bumped when a state changes kind or capital
        self.cohesion = np.zeros(1)
        self.aggression = np.zeros(1)
        self.drive = np.zeros(1)          # drive to expand (0..1): high in a young dynasty
        self.gained = np.zeros(1)         # recent gains still being digested (share of the state)
        self.surge_until = np.zeros(1)    # nomad states: year their steppe surge ends (0 = none)
        self.depleted = np.zeros(1)       # share of a state's armies lost in battle, not yet made good
        self.tactics = np.zeros(1, np.int64)   # by state: tactics it fights with (bits of battle.TACTICS)
        self.adapted = np.zeros(1, np.int64)   # ... and enemy tactics it has learnt to meet
        state.tables["tactics"] = []           # each tactic found: {tactic, state, year}
        state.saved_tables.add("tactics")
        # Claims (systems/claims.py): the realm each cell remembers, and who claims it.
        self.memory = ClaimMemory(self.n)
        self._claim_now = {}                   # (claimant, holder) -> claim strength, this decision
        self._claimed = {}                     # claimant -> realms it claims
        # The Two Lands: natural lands once held whole remember it, and every state seated
        # in one claims the rest (see _unity_claims).
        self.united = {}                       # land -> last year one realm held it whole
        self._uniting = {}                     # land -> (state holding it whole, since)
        self._unity_now = {}                   # (claimant, holder) -> (strength, land), this decision
        state.tables["restorations"] = []      # {year, state, realm, share}
        state.saved_tables.add("restorations")
        self.battle_rules = BattleRules(morale_weight=cfg.battle_morale, luck=cfg.battle_luck,
                                        tactic_edge=cfg.tactic_edge,
                                        winner_loss=cfg.battle_winner_loss, loser_loss=cfg.battle_loser_loss,
                                        rout_loss=cfg.battle_rout_loss)
        self._migrated = set()            # great droughts that have already driven a migration
        self._drought_area = {}           # each great drought's land, worked out once
        self.ruler_culture = np.zeros(1, np.int64)
        self.overlord = np.zeros(1, np.int64)       # by state: its overlord (0 = none): vassals and tribute
        self.vassal_since = np.zeros(1)
        self.hold = np.full(1, 1e12)                # by state: people it can hold (the ladder of rule)
        self._last_admin = self._last_decide = -10 ** 9
        self._first_kingdom = self._first_empire = False
        self._largest, self._largest_year = None, -10 ** 9
        self._deaths = 0.0
        self._world_people = float(state.cells["population"].sum())
        self._notable_share = cfg.notable_share
        self._summary(state)
        self._stats(state)

    # ------------------------------------------------------------- summaries
    def _summary(self, state):
        """Per-state totals and each cell's local strength (for this step)."""
        cfg = state.config
        own = state.cells["state"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        n = len(state.tables["states"])
        flat = own.ravel()
        knows = self._knows(state, n)
        self.knows = knows
        # People, cells and fighting strength per state, and what each cell is worth to a
        # state (the people it can tax: farmers fully, herders and foragers hardly, per km2),
        # in one pass over the map (compiled).
        farming = state.tables.get("farming")
        tamed = state.cells.get("tamed")
        horse = self.horse if (farming is not None and self.horse is not None and tamed is not None) else -1
        self.people = np.zeros(n)
        self.cell_count = np.zeros(n, np.int64)
        military_sum = np.zeros(n)
        worth = np.zeros(own.size, np.float32)
        way = np.array([0, cfg.worth_foragers, cfg.worth_herders, 1.0], np.float32)
        _state_totals(flat, pop.ravel(), mode.ravel(), tamed.ravel() if tamed is not None else np.zeros(1, np.uint32),
                      horse, HERDING, cfg.herder_military, way, self.area.ravel(), cfg.worth_density,
                      self.people, self.cell_count, military_sum, worth)
        # Weapons and armies: the best metal its core works, chariots, professional soldiers.
        arms = 1 + np.maximum.reduce([cfg.copper_war * knows["copper"], cfg.bronze_war * knows["bronze"],
                                      cfg.iron_war * knows["iron"]]) \
            + cfg.chariot_war * knows["chariot"] + cfg.armies_war * knows["armies"]
        self.military = military_sum * arms
        naming = state.tables.get("naming")
        if naming is not None and hasattr(naming, "trait_of"):   # a martial people's armies
            rc = self.ruler_culture[:n] if len(self.ruler_culture) >= n else np.zeros(n, np.int64)
            self.military = self.military * (1 + cfg.trait_martial_army * (naming.trait_of("martial", rc) - 0.5) * 2)
        rulers = state.tables.get("rulers_system")
        if rulers is not None:   # a martial ruler's armies, a great general
            ids = np.arange(n)
            self.military = self.military * rulers.factor("martial", ids, cfg.ruler_martial) \
                * np.where(ids < len(rulers.general), rulers.general[np.minimum(ids, len(rulers.general) - 1)], 1.0)
        # A steppe surge: riders united under one ruler fight far above their numbers.
        surging = self.surge_until[:n] > state.year
        if surging.any():
            self.military = np.where(surging, self.military * cfg.surge_military, self.military)
        # Armies broken in battle are made good only as new men are raised and trained.
        self.men = military_sum
        self.horse_share = np.where(self.people > 0, (military_sum / np.maximum(self.people, 1e-9) - 1)
                                    / max(cfg.herder_military, 1e-9), 0.0)
        self.military = self.military * (1 - self.depleted[:n])
        self.power = self.military * self.cohesion[:n]
        # Vassals pay tribute and send levies: part of their strength is their overlord's.
        vs = np.flatnonzero(self.overlord[:n] > 0)
        if len(vs):
            np.add.at(self.power, self.overlord[vs], self.cfg.tribute_share * self.power[vs])
        # Tolls and markets: a state through whose towns much trade passes is the stronger.
        trade = state.cells.get("trade")
        if trade is not None and cfg.trade_power > 0 and float(trade.sum()) > 0:
            t_share = np.bincount(flat, weights=trade.ravel(), minlength=n)[:n] / float(trade.sum())
            p_share = self.people / max(float(self.people.sum()), 1e-9)
            ratio = t_share / np.maximum(p_share, 1e-9)
            self.power = self.power * (1 + cfg.trade_power * np.clip(ratio - 1, -0.5, 1.0))
        # Mines: a state working much of the world's ore, gold and silver pays more soldiers.
        mines = state.cells.get("mines")
        if mines is not None and cfg.mine_power > 0 and float(mines.sum()) > 0:
            m_share = np.bincount(flat, weights=mines.ravel(), minlength=n)[:n] / float(mines.sum())
            p_share = self.people / max(float(self.people.sum()), 1e-9)
            self.power = self.power * (1 + cfg.mine_power * np.clip(m_share / np.maximum(p_share, 1e-9) - 1, -0.5, 1.0))
        if len(self.overlord) >= n and len(vs) and cfg.vassal_cost > 0:
            self.power[vs] = self.power[vs] * (1 - cfg.vassal_cost * cfg.tribute_share)   # tribute leaves the vassal
        if cfg.treasury:
            self._money(state, n, flat, pop, mode, knows, way)
        # Unlettered rulers keep no records and send no written orders: size carries their
        # grip less far.
        growth = cfg.reach_growth * (cfg.reach_growth_unlettered + (1 - cfg.reach_growth_unlettered) * knows["writing"])
        base_reach = cfg.reach_km * (1 + growth * np.log10(1 + self.people / 1e5))
        self.reach = base_reach.copy()
        # The technology of rule carries a state's grip further.
        self.reach *= (1 + cfg.writing_reach * knows["writing"] + cfg.roads_reach * knows["roads"]
                       + cfg.riding_reach * knows["riding"] + cfg.bureaucracy_reach * knows["bureaucracy"]
                       + cfg.post_reach * knows["post"])
        if rulers is not None:
            self.reach *= rulers.factor("administration", np.arange(n), cfg.ruler_admin_reach)
        if naming is not None and hasattr(naming, "trait_of"):   # a centralised people's rule reaches further
            self.reach *= 1 + cfg.trait_central_reach * (naming.trait_of("centralised", rc) - 0.5) * 2
        # Rulers reach as far as they can collect: grain keeps, can be counted and carried
        # to a granary; roots, tubers and tree crops are dug or picked as needed and rot.
        # States whose people live on those reach much less far (Amazonia's chiefdoms were
        # large in people but never became kingdoms). (Per-state share, worked out once a step.)
        if farming is not None and hasattr(farming, "storable_share") and cfg.unstorable_reach < 1:
            if getattr(self, "_store_year", None) != state.year or len(self._store) < n:
                store = farming.storable_share(state).ravel()
                weighted = np.bincount(flat, weights=pop.ravel() * store, minlength=n)
                self._store = np.where(self.people > 0, weighted / np.maximum(self.people, 1e-9), 1.0)
                self._store_year = state.year
            self.reach *= cfg.unstorable_reach + (1 - cfg.unstorable_reach) * self._store[:n]
        caps, chief = self._lookups(n)
        self.chief = chief
        self.centres = self._centres(state, n, caps)
        if cfg.chief_tiers:
            # A chief rules as far as the lesser chiefs under him carry his word: a simple
            # chiefdom about a day's walk around its seat, a paramount one over several
            # lesser centres much further (Mississippian chiefdoms ~30-40 km apart; a
            # Hawaiian island chiefdom ~100-150 km across). Not his headcount.
            tier = np.minimum(self.centres / max(cfg.kingdom_centres, 1), 1.0)
            chief_km = cfg.chief_reach_km + (cfg.chief_paramount_km - cfg.chief_reach_km) * tier
            factor = self.reach / np.maximum(base_reach, 1e-9)       # what else carries it (crops that keep, rulers)
            self.reach[:len(chief)][chief] = (chief_km * factor)[:len(chief)][chief]
        else:
            self.reach[:len(chief)][chief] *= cfg.chiefdom_reach     # chiefs rule only nearby
        self.worth = worth.reshape(own.shape)
        # Each cell's local strength: its state's power, fading with travel distance from the
        # capital. (Distances are measured to cell centres, half a cell inside a border: on
        # coarse maps 50 km in, on the 800-px map 25 km; strength along a border is kept as
        # on that map.)
        local = np.zeros(own.size, np.float32)
        _local_strength(flat, state.cells["state_distance"].ravel(), 25.0 * (self.scale - 1), self.reach,
                        np.sqrt(self.power), local)
        ov = getattr(self, "_overseas", None)
        if cfg.sea_rule and ov is not None and len(ov) == local.size and cfg.sea_overseas_hold != 1:
            local[ov & (flat > 0)] *= cfg.sea_overseas_hold
        self.local = local.reshape(own.shape)

    def _refresh_new(self, state):
        """Per-state lookups for states founded since the last summary."""
        n = len(self.records)
        if len(self.chief) < n:
            self.knows = self._knows(state, n)
            self.chief = self._lookups(n)[1]

    def _centres(self, state, n, caps):
        """Lesser centres per state: the seats of other states in its land (chiefdoms it took
        in, or that fell within seat_memory_years: their chiefly lineages still lead the
        district) and its vassals. (Settlements record only notable towns, too few to count
        district seats by.)"""
        own = state.cells["state"].ravel()
        recent = state.year - state.config.seat_memory_years
        seats = np.array([r["capital"] for r in self.records
                          if r is not None and (r["ended"] is None or r["ended"] >= recent)], np.int64)
        seats = np.unique(seats)
        holder = own[seats]
        cnt = np.bincount(holder[holder > 0], minlength=n)[:n].astype(np.float64)
        cnt -= (own[np.minimum(caps[:n], own.size - 1)] == np.arange(n))   # its own seat
        if len(self.overlord) >= n:
            vs = np.flatnonzero(self.overlord[:n] > 0)
            np.add.at(cnt, self.overlord[vs], 1)
        return np.maximum(cnt, 0)

    def _lookups(self, n):
        """Capitals and which states are chiefdoms, by state id (rebuilt only when a state is
        founded, changes kind or moves its capital)."""
        key = (n, self._rec_version)
        if getattr(self, "_lookup_key", None) != key:
            recs = self.records[:n]
            self._caps = np.array([r["capital"] if r is not None else 0 for r in recs], np.int64)
            self._chief = np.array([r is not None and r["kind"] == "chiefdom" for r in recs], bool)
            self._lookup_key = key
        return self._caps, self._chief

    def _knows(self, state, n):
        """For each technology of rule and war, which states know it (what their capital's
        people know: a state uses what its core knows)."""
        from ..tech import INDEX
        tech = state.cells.get("tech")
        keys = ("copper", "bronze", "iron", "chariot", "armies", "writing", "roads", "riding",
                "bureaucracy", "law", "monuments", "walls", "siegecraft", "coinage", "provinces", "census",
                "post", "examinations", "estates")
        if tech is None or n == 0:
            return {k: np.zeros(n, np.float32) for k in keys}
        caps = self._lookups(n)[0]
        known = tech.ravel()[caps]
        return {k: ((known >> np.uint64(INDEX[k])) & np.uint64(1)).astype(np.float32) for k in keys}

    def _circumscription(self, state):
        """0..1: good farmland whose surroundings (~200 km) are mostly poor land or sea."""
        from worldgen.generator import blur
        world, cfg = state.world, state.config
        farming = state.tables.get("farming")
        arable = getattr(farming, "arable_eff", None)
        if arable is None:
            arable = world.arable
        good = (arable >= cfg.circumscription_arable) & ~world.ocean & ~world.lake
        share = blur(good.astype(np.float32), cfg.circumscription_km / world.grid.km_per_px)
        return np.where(good, np.clip((0.75 - share) / 0.5, 0, 1), 0).astype(np.float32)

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        own = state.cells["state"]
        pop = state.cells["population"]
        own[pop <= 0] = 0
        self._reseat(state)
        self._deaths = 0.0
        self._world_people = float(pop.sum())
        self._notable_share = cfg.notable_share
        self._summary(state)
        self._update_cohesion(state)
        self.reputation *= 0.5 ** (self.every / cfg.reputation_halflife)
        if cfg.treasury:
            self._treasury(state)
        self._nomads(state)
        self._ranking(state)
        self._form(state)
        self._refresh_new(state)
        self._battles(state)
        rounds = rounds_for(self.scale)         # fronts cross more cells on fine maps
        for k in range(rounds):
            if k:
                self._summary(state)
            self._absorb(state, rounds)
            self._fight(state, rounds)
            if cfg.sea_rule:
                self._sea_settle(state, rounds)
                self._sea_fight(state, rounds)
        if state.year - self._last_decide >= cfg.decision_years:
            self._last_decide = state.year
            self._decide(state)
        self._end_wars(state)
        if state.year - self._last_admin >= cfg.admin_years:
            self._last_admin = state.year
            self._admin(state)
            self._vassals(state)
        self._fallen_empires(state)
        self._stats(state)

    # ------------------------------------------------------------- cohesion
    def _update_cohesion(self, state):
        """Cohesion grows where a state faces other peoples, fades in its quiet core."""
        cfg = state.config
        dt = self.every
        own = state.cells["state"]
        cult = state.cells.get("culture")
        records = state.tables["states"]
        n = len(records)
        if n <= 1 or cult is None:
            return
        families = self._family_lookup(state)
        fam = families[cult]
        frontier = np.zeros(own.shape, bool)    # facing peoples of another language family
        rivals = np.zeros(own.shape, bool)      # facing another state of the same family
        for dy, dx in DIRECTIONS4:
            nf = shift(fam, dy, dx)
            frontier |= (nf != fam) & (nf > 0)
            no = shift(own, dy, dx)
            rivals |= (own > 0) & (no > 0) & (no != own) & (nf == fam)
        for _ in range(max(0, int(round(1 / self.scale)) - 1)):   # a ~50 km band on maps of any size
            wider, wider_r = frontier.copy(), rivals.copy()
            for dy, dx in DIRECTIONS4:
                wider |= shift(frontier, dy, dx)
                wider_r |= shift(rivals, dy, dx)
            frontier, rivals = wider, wider_r
        pop = state.cells["population"]
        # Rival states of one culture build cohesion too, at a share of a foreign frontier's
        # pull: peer polities competing in war, display and building (Sumer's city-states,
        # Greece's poleis, China's Warring States), not only peoples facing strangers.
        edge = np.where(frontier, 1.0, np.where(rivals, cfg.peer_cohesion, 0.0))
        front_people = np.bincount(own.ravel(), weights=(pop * edge).ravel(), minlength=n)
        f = np.minimum(front_people / np.maximum(self.people, 1e-9) / max(self.scale, 1), 1.0)   # coarse cells: part of a cell
        a = self.cohesion[:n]
        k = self.knows
        # Big states also overextend: elites multiply and quarrel, provinces drift apart.
        # Scribes and officials (bureaucracy, writing) let much bigger states hold together.
        # The ladder of rule: how many people a state can hold before its size wears it down,
        # from what its rulers know (chiefs and kings without writing ~0.8M; with everything
        # up to examined officials ~100M: Han China, Rome, the Yuan).
        hold = cfg.hold_base * np.ones(n)
        for key, mult in (("writing", cfg.hold_writing), ("bureaucracy", cfg.hold_bureaucracy),
                          ("law", cfg.hold_law), ("roads", cfg.hold_roads), ("coinage", cfg.hold_coinage),
                          ("provinces", cfg.hold_provinces), ("census", cfg.hold_census),
                          ("post", cfg.hold_post), ("examinations", cfg.hold_examinations)):
            hold = hold * (1 + (mult - 1) * k[key])
        self._grow_arrays(n)
        self.hold[:n] = hold
        rulers = state.tables.get("rulers_system")
        ids = np.arange(n)
        if rulers is not None:   # an able administrator holds a big realm together
            hold = hold * rulers.factor("administration", ids, cfg.ruler_admin)
        # A chief holds only so many villages without officials: beyond `hold_chief` people a
        # chiefdom's hold wears away fast and most split or dissolve before they grow into
        # kingdoms (chiefly cycling); only a rare one, pressed together on a frontier or under
        # an able chief, breaks through.
        chief = self.chief[:n] if len(self.chief) >= n else np.zeros(n, bool)
        nomad = np.array([r is not None and bool(r.get("nomadic")) for r in self.records[:n]], bool)
        if len(nomad) < n:
            nomad = np.concatenate([nomad, np.zeros(n - len(nomad), bool)])
        # Nomad confederations hold far more through their tribes and decimal army units.
        hold = np.where(chief, np.minimum(hold, np.where(nomad, cfg.hold_nomad, cfg.hold_chief)), hold)
        overextension = 1 + self.people / hold
        # Written law and great monuments slow the loss; chiefs' authority fades fast.
        loss = cfg.cohesion_loss * (1 - cfg.law_cohesion * k["law"] - cfg.monument_cohesion * k["monuments"])
        loss = loss * np.where(self.chief[:n], cfg.chiefdom_fade, 1.0)
        if rulers is not None:
            loss = loss * rulers.factor("administration", ids, -cfg.ruler_admin)
        naming = state.tables.get("naming")
        if naming is not None and hasattr(naming, "trait_of"):   # a centralised people holds together
            rc = self.ruler_culture[:n] if len(self.ruler_culture) >= n else np.zeros(n, np.int64)
            loss = loss * (1 - cfg.trait_central_cohesion * (naming.trait_of("centralised", rc) - 0.5) * 2)
        # A faith shared by rulers and people binds a realm; subjects of another universal
        # faith than their rulers' strain it (systems/religion.py).
        religion = state.tables.get("religion")
        if religion is not None and len(religion.state_same) >= n:
            loss = loss * (1 - cfg.faith_cohesion * religion.state_same[:n])
        # Institutions hold a quiet heartland: cohesion there drifts down to a floor set by
        # writing, officials, written law, roads, a faith shared with the rulers, a people
        # used to strong rule and an able administrator (Rome's and Han China's long
        # centuries), not to nothing; below it, it recovers toward it. Chiefdoms have none.
        floor = (cfg.floor_writing * k["writing"] + cfg.floor_bureaucracy * k["bureaucracy"]
                 + cfg.floor_law * k["law"] + cfg.floor_roads * k["roads"])
        if religion is not None and len(religion.state_same) >= n:
            floor = floor + cfg.floor_faith * religion.state_same[:n]
        naming = state.tables.get("naming")
        if naming is not None and hasattr(naming, "trait_of") and len(self.ruler_culture) >= n:
            floor = floor + cfg.floor_centralised * np.clip(
                (naming.trait_of("centralised", self.ruler_culture[:n]) - 0.5) * 2, 0, 1)
        if rulers is not None:
            floor = floor + cfg.floor_admin * np.clip(rulers.factor("administration", ids, 1.0) - 1, 0, 1)
        gov = state.tables.get("government")
        if gov is not None:   # bound kings rule steadier; priests hold a faithful realm; leagues drift
            same = religion.state_same if religion is not None and len(religion.state_same) >= n else np.zeros(n)
            g_loss, g_floor = gov.cohesion_terms(n, same)
            loss = loss * g_loss
            floor = floor + g_floor
        floor = np.where(self.chief[:n], 0.0, np.clip(floor, 0, cfg.floor_max))
        # A river spine: where nearly all a realm's people live along one great river, boats
        # carry its officials, soldiers and tax grain to every district in days, and a rebel
        # province has no hinterland to hold out in (Egypt's Nile through the desert). Its
        # quiet heartland settles higher (above floor_max too). Chiefdoms have none.
        spine = np.zeros(n)
        if cfg.floor_river > 0:
            on_river = np.bincount(own.ravel(), weights=(pop * self.river_side).ravel(), minlength=n)[:n]
            share = on_river / np.maximum(self.people, 1e-9)
            spine = np.clip((share - cfg.river_spine_from) / (1 - cfg.river_spine_from), 0, 1)
            floor = floor + np.where(self.chief[:n], 0.0, cfg.floor_river * spine)
        # Ranked lineages hold chiefs in place: among a ranked people the chiefly line endures
        # (Polynesian and Javanese chiefdoms lasted centuries), chiefdoms included.
        if cfg.floor_rank > 0 and "ranking" in state.cells:
            ranked = np.bincount(own.ravel(), weights=(pop * state.cells["ranking"]).ravel(), minlength=n)[:n]
            floor = np.maximum(floor, cfg.floor_rank * ranked / np.maximum(self.people, 1e-9))
        floor = floor / overextension          # beyond what its institutions hold, the floor sinks
        # Below its floor a state's institutions pull it back up (new officials, a restored
        # order), at `floor_recovery` a year of the gap if faster than its drift - for a realm on
        # a river spine `floor_recovery_river`, where the river carries the new order everywhere.
        rate = loss * overextension
        recover = np.maximum(rate, cfg.floor_recovery + (cfg.floor_recovery_river - cfg.floor_recovery) * spine)
        rate = np.where(a < floor, np.where(self.chief[:n], rate, recover), rate)
        da = dt * (cfg.cohesion_gain * f * a * (1 - a) - rate * (1 - f) * (a - floor))
        # Secular cycles (Turchin): long crowding on the land - people at what it feeds, land
        # short, rents high, elites multiplying - wears a state's cohesion down, and famine
        # breaks it at a stroke (the Yellow Turbans, the Red Turbans, Li Zicheng).
        cap = state.cells.get("capacity")
        if cap is not None and cfg.crowding_cohesion > 0:
            full = np.clip((pop / np.maximum(cap, 1e-6) - cfg.crowding_from) / (1 - cfg.crowding_from), 0, 1)
            crowded = np.bincount(own.ravel(), weights=(pop * full).ravel(), minlength=n)[:n]
            da -= dt * cfg.crowding_cohesion * crowded / np.maximum(self.people, 1e-9) * a
        famine = state.tables.get("famine")
        if famine is not None and cfg.famine_cohesion > 0:
            starved = np.bincount(own.ravel(), weights=famine.ravel(), minlength=n)[:n]
            # Granaries: rulers with scribes and officials store grain against bad harvests
            # (Egypt's state granaries, China's ever-normal granaries, Mesopotamia's temple
            # stores); people fed from them do not turn on their rulers.
            relief = np.clip(cfg.granary_writing * k["writing"] + cfg.granary_bureaucracy * k["bureaucracy"], 0, 1)
            da -= cfg.famine_cohesion * (1 - relief) * starved / np.maximum(self.people, 1e-9) * a
        if religion is not None and len(religion.state_other) >= n and cfg.faith_unrest > 0:
            da -= dt * cfg.faith_unrest * religion.state_other[:n] * a
        self.cohesion[:n] = np.clip(a + da, 0.02, 1.0)
        # The drive to expand fades as a dynasty ages; a new ruling house may revive it; a
        # state still digesting recent gains holds back.
        alive = np.array([r is not None and r["ended"] is None for r in self.records[:n]])
        self.drive[:n] *= np.exp(-dt / cfg.drive_years)
        # (with rulers, new houses bring the renewal: systems/rulers.py)
        renew = alive & (self.rng.random(n) < 1 - np.exp(-dt / cfg.dynasty_years)) & (rulers is None)
        self.drive[:n] = np.where(renew, np.maximum(self.drive[:n], self.rng.uniform(0.3, 1.0, n)), self.drive[:n])
        self.gained[:n] *= np.exp(-dt / cfg.digest_years)

    def _drive_now(self, sids):
        """Drive to expand (0..1), held back by recent gains still being digested."""
        return self.drive[sids] / (1 + self.gained[sids] / self.cfg.digest_share)

    def _eagerness(self, sids):
        """How readily states go to war now (about 1 on average; ~0.2 when old or sated)."""
        cfg = self.cfg
        return cfg.drive_floor + (2 - 2 * cfg.drive_floor) * self._drive_now(sids)

    def _expanding(self, sids):
        """0..1: whether states are in a phase of expansion (taking in new land at all):
        bursts while the drive is high, plateaus in between."""
        cfg = self.cfg
        return np.clip((self._drive_now(sids) - cfg.expand_from) / cfg.expand_ramp, 0, 1)

    def _creep(self, state):
        """Per cell: how readily a neighbouring state takes in this stateless village even
        between bursts of expansion, by what it is worth to have (Sweden creeping up the
        Norrland coast and into Finland for furs, fish and farmland, racing Novgorod):
        dense farmers to tax, valuable goods (furs, salt, gold and silver, spices, ivory,
        amber, incense), trade passing through, and land a rival also borders. Poor land
        with nothing to take stays outside (only a driven state pushes into it)."""
        cfg = state.config
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        way = np.array([0, cfg.worth_foragers, cfg.worth_herders, 1.0], np.float32)
        value = np.clip(pop * way[mode] / np.maximum(self.area, 1e-6) / cfg.creep_density, 0, 1)
        if getattr(self, "_goods_value", None) is None:
            from .trade import TRADE_GOODS
            world = state.world
            g = np.zeros(pop.shape, np.float32)
            for name in ("spices", "incense", "ivory", "furs", "amber", "stones", "salt"):
                layer = getattr(world, name, None)
                if layer is not None:
                    g = np.maximum(g, layer * TRADE_GOODS[name][0] / 10)
            gold, silver = getattr(world, "gold", None), getattr(world, "silver", None)
            if gold is not None and silver is not None:
                g = np.maximum(g, np.clip(gold + silver, 0, 1))
            self._goods_value = g
        value = value + self._goods_value
        trade = state.cells.get("trade")
        if trade is not None:
            value = value + cfg.creep_trade * trade / (trade + cfg.trade_half)
        own = state.cells["state"]
        first = np.zeros(own.shape, own.dtype)
        rival = np.zeros(own.shape, bool)
        for dy, dx in DIRECTIONS4:
            nb = shift(own, dy, dx)
            rival |= (nb > 0) & (first > 0) & (nb != first)
            first = np.where((first == 0) & (nb > 0), nb, first)
        value = value + cfg.creep_rival * rival
        return (cfg.creep_pace * np.clip((value - cfg.creep_from) / (1 - cfg.creep_from), 0, 1)).astype(np.float64)

    def _horses(self, state):
        """Cells whose people keep horses (riders: herders become formidable)."""
        farming = state.tables.get("farming")
        if farming is None or self.horse is None:
            return np.zeros(state.shape, bool)
        return farming.has(state, self.horse)

    def _family_lookup(self, state):
        cultures = state.tables.get("cultures") or [None]
        if getattr(self, "_fam_n", 0) != len(cultures):
            self._fam = np.array([c["family"] + 1 if c else 0 for c in cultures], np.int64)
            self._fam_n = len(cultures)
        return self._fam

    # ---------------------------------------------------------------- nomads
    def _nomads(self, state):
        """Steppe surges, conquest dynasties settling, and great migrations (phase 6 step 3)."""
        cfg = state.config
        dt = self.every
        year = state.year
        n = len(self.records)
        own = state.cells["state"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        herders = np.bincount(own.ravel(), weights=np.where(mode == HERDING, pop, 0).ravel(), minlength=n)
        # A people who live mostly by herding on horseback make a nomad power, however their
        # state began (a chiefdom among the herders, a breakaway, a conquest); one whose people
        # are now mostly farmers settles among them (the Khazars, the Bulgars on the Danube).
        if cfg.nomad_share < 1:
            riders = np.bincount(own.ravel(), weights=np.where((mode == HERDING) & self._horses(state), pop, 0).ravel(),
                                 minlength=n)
            people = np.bincount(own.ravel(), weights=pop.ravel(), minlength=n)
            farmers = np.bincount(own.ravel(), weights=np.where(mode == FARMING, pop, 0).ravel(), minlength=n)
            for sid in list(self.alive_ids()):
                rec = self.records[sid]
                if people[sid] <= 0:
                    continue
                if not rec.get("nomadic") and riders[sid] >= cfg.nomad_share * people[sid]:
                    rec["nomadic"] = True
                    self._rec_version += 1
                elif (rec.get("nomadic") and self.surge_until[sid] <= year
                      and farmers[sid] >= cfg.settle_share * people[sid]):
                    self._settle(state, sid)
        for sid in self.alive_ids():
            rec = self.records[sid]
            if not rec.get("nomadic"):
                continue
            until = self.surge_until[sid]
            if until > 0 and year >= until:
                self.surge_until[sid] = 0
                self._settle(state, sid)
                continue
            if until > year or herders[sid] < cfg.surge_min_herders:
                continue
            if year - rec.get("last_surge", -10 ** 9) < cfg.surge_cooldown:
                continue
            if self.rng.random() < 1 - np.exp(-dt / cfg.surge_years_between):
                self._surge(state, sid)
        self._invasions(state)
        self._migrations(state)

    def _invasions(self, state):
        """Deep invasions: while a nomad power surges its riders strike far beyond the
        everyday raids, along open land (the Huns into Pannonia and Gaul, the Avars, the
        Magyars into Germany and Italy, the Mongols through Rus to Hungary in 1241). Where
        they strike, farmers are killed or carried off and the land is left waste, the
        survivors fled to the forest and hills; it comes back over generations. Strongest
        near the steppe, fading with distance and in forest and hills; a kingdom's forts
        and walls hold broken country better than open plain."""
        cfg = state.config
        waste = state.cells.get("waste")
        if waste is None:
            return
        dt = self.every
        if waste.any():
            waste *= np.float32(0.5 ** (dt / cfg.invasion_recovery_years))
        farming = state.tables.get("farming")
        if cfg.invasion_toll <= 0 or farming is None or getattr(farming, "raid_open", None) is None:
            return
        year = state.year
        surging = [s for s in self.alive_ids() if s < len(self.surge_until) and self.surge_until[s] > year]
        if not surging:
            return
        own = state.cells["state"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        key = (tuple(surging), year // 25)
        if getattr(self, "_strike_key", None) != key:
            self._strike_key = key
            src = np.isin(own, surging).astype(np.float32)
            p = farming._steppe_reach(state, src, cfg.invasion_reach_km) * farming.raid_open
            records = state.tables["states"]
            big = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in records], bool)
            shield = cfg.raid_state_shield * (1 - 0.8 * farming.raid_open)
            p = np.where(big[own], p * (1 - shield), p)
            self._strike = np.where(np.isin(own, surging), 0, p).astype(np.float32)
        hit = (mode == FARMING) & (pop > 0) & (self._strike > 0.02)
        if not hit.any():
            return
        s = self._strike[hit]
        lost = 1 - np.exp(-cfg.invasion_toll * dt * s)
        self._deaths += float((pop[hit] * lost).sum())
        pop[hit] *= (1 - lost).astype(pop.dtype)
        waste[hit] = np.maximum(waste[hit], cfg.invasion_waste * s)

    def _surge(self, state, sid):
        """A nomad state unites the herders around it under one ruler and turns on the
        farmlands (the Xiongnu, the Huns, the Turks, the Mongols)."""
        cfg = state.config
        rec = self.records[sid]
        rec["last_surge"] = state.year
        rec.setdefault("surges", []).append(state.year)
        self.surge_until[sid] = state.year + cfg.surge_years
        self.cohesion[sid] = 1.0
        self.drive[sid] = 1.0
        self.gained[sid] = 0.0
        self.aggression[sid] = max(self.aggression[sid], cfg.surge_aggression)
        joined = 0
        for (a, b) in list(self._borders(state).keys()):
            if sid not in (a, b):
                continue
            other = b if a == sid else a
            orec = self.records[other]
            if (orec is not None and orec["ended"] is None and orec.get("nomadic")
                    and self.surge_until[other] <= state.year):
                self._submit(state, other, sid)
                joined += 1
        self._rec_version += 1
        if self.people[sid] >= NOTABLE or joined:
            more = f", {joined} other confederations bowing to it" if joined > 1 else ""
            state.event("state", f"The {rec['title']} unites the herders of the steppe under one ruler{more}; "
                                 f"its riders turn on the farmlands around it.", state_id=sid)

    def _settle(self, state, sid):
        """After its surge a nomad state ruling mostly farmers takes up its subjects' ways: its
        rulers adopt their culture (a conquest dynasty: the Yuan, the Mughals' forebears)."""
        cfg = state.config
        own = state.cells["state"]
        cult = state.cells.get("culture")
        mask = own == sid
        pop = state.cells["population"]
        total = float(pop[mask].sum())
        if total <= 0 or cult is None:
            return
        farm = float(pop[mask & (state.cells["subsistence"] == FARMING)].sum())
        if farm / total < cfg.settle_share:
            return
        c = int(np.bincount(cult[mask], weights=pop[mask]).argmax())
        rec = self.records[sid]
        rec["nomadic"] = False
        rec["settled"] = state.year
        if c and c != rec["culture"]:
            rec["culture"] = c
            self.ruler_culture[sid] = c
        self._rec_version += 1
        if total >= NOTABLE:
            state.event("state", f"The rulers of the {rec['title']} settle among their subjects and take "
                                 f"up their ways.", state_id=sid)

    def _migrations(self, state):
        """In a great drought, herders beyond what their land feeds may move en masse into
        farmland beyond it, fight its people and take it over (the Goths, the Magyars)."""
        cfg = state.config
        climate = state.climate
        droughts = getattr(climate, "droughts", None) if climate is not None else None
        if not droughts or cfg.great_migration_rate <= 0:
            return
        from worldgen.earth import great_circle_km
        world = state.world
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        cap = state.cells.get("capacity")
        cult = state.cells.get("culture")
        if cap is None or cult is None:
            return
        current = {(round(d[0], 1), round(d[2], 2), round(d[3], 2)) for d in droughts}
        for k in [k for k in self._drought_area if k not in current]:
            del self._drought_area[k]                  # droughts over: forget their land
        for start, end, lat, lon, radius, severity in droughts:
            key = (round(start, 1), round(lat, 2), round(lon, 2))
            if key in self._migrated:
                continue
            inside = self._drought_area.get(key)
            if inside is None:
                inside = great_circle_km(world.grid.lat, world.grid.lon, lat, lon) < radius
                self._drought_area[key] = inside
            stressed = inside & (mode == HERDING) & (pop > cap)
            if float(pop[stressed].sum()) < cfg.migration_min_people:
                continue
            if self.rng.random() >= 1 - np.exp(-cfg.great_migration_rate * self.every):
                continue
            mc = int(np.bincount(cult[stressed], weights=pop[stressed]).argmax())
            if mc == 0:
                continue
            movers = inside & (cult == mc) & (mode == HERDING)
            moving = pop[movers] * cfg.migration_share
            m_total = float(moving.sum())
            if m_total < cfg.migration_min_people * cfg.migration_share:
                continue
            # Where to: peopled farmland beyond the drought within reach of where the movers
            # live (their most peopled cell), drawn by its people.
            home = int(np.flatnonzero(movers)[np.argmax(pop[movers])])
            from_home = great_circle_km(world.grid.lat, world.grid.lon, float(world.grid.lat.flat[home]),
                                        float(world.grid.lon.flat[home]))
            dest = (~inside) & (from_home < cfg.migration_km) & (mode == FARMING) & (pop > 0) & (cult != mc)
            cand = np.flatnonzero(dest)
            if not len(cand):
                continue
            target = int(cand[self.rng.choice(len(cand), p=pop.flat[cand] / pop.flat[cand].sum())])
            tl, tn = float(world.grid.lat.flat[target]), float(world.grid.lon.flat[target])
            tdist = great_circle_km(world.grid.lat, world.grid.lon, tl, tn)
            land_cells = (tdist < cfg.migration_dest_km) & (pop > 0) & (mode != 0)
            land_cells.flat[target] = True
            self._migrated.add(key)
            pop[movers] -= moving.astype(pop.dtype)
            natives = float(pop[land_cells].sum())
            killed = (natives + m_total) * cfg.migration_war_deaths
            pop[land_cells] *= np.float32(1 - cfg.migration_war_deaths)
            arrive = m_total * (1 - cfg.migration_war_deaths)
            share = pop[land_cells] / max(float(pop[land_cells].sum()), 1e-9)
            pop[land_cells] += (arrive * share).astype(pop.dtype)
            cult[land_cells] = mc
            self._deaths += killed
            sid = self._found(state, target, 0, culture=mc, cells=np.flatnonzero(land_cells), cohesion=0.9)
            cultures = state.tables.get("cultures") or [None]
            people = cultures[mc]["name"] if mc < len(cultures) and cultures[mc] else "herders"
            if sid is not None:
                self.records[sid]["nomadic"] = True
                self.records[sid]["migrated"] = state.year
                self.surge_until[sid] = state.year + cfg.surge_years // 2
                self.drive[sid] = 1.0
            ns = lambda v: "N" if v >= 0 else "S"
            ew = lambda v: "E" if v >= 0 else "W"
            hl, hn = float(world.grid.lat.flat[home]), float(world.grid.lon.flat[home])
            state.event("migration", f"Driven by drought, the {people} leave their land near {abs(hl):.0f}{ns(hl)} "
                                     f"{abs(hn):.0f}{ew(hn)}: about {_people(m_total)} move into the "
                                     f"farmland near {abs(tl):.0f}{ns(tl)} {abs(tn):.0f}{ew(tn)} and take it, some "
                                     f"{_people(killed)} dying in the fighting.",
                        people=round(m_total), deaths=round(killed), lat=tl, lon=tn)

    # ------------------------------------------------------------- formation
    def _form(self, state):
        cfg = state.config
        dt = self.every
        own = state.cells["state"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        size = state.cells.get("settlement")
        rng = self.rng
        since = state.cells.get("farming_since")
        circ = self.circumscribed
        delay = cfg.state_delay_years * (1 - cfg.circumscription_sooner * circ)
        old_farming = (since > -(2 ** 31)) & (state.year - since >= delay) if since is not None else True
        if cfg.rank_chief > 0:            # chiefs rise where ranking has grown, not after a set wait
            old_farming = (since > -(2 ** 31)) & (state.cells["ranking"] >= cfg.rank_chief)
        if size is not None:
            towns = (size >= cfg.state_town_min) & (own == 0) & old_farming
            if towns.any():
                chance = 1 - np.exp(-cfg.state_formation_rate * dt * np.clip(size / 5000, 0.5, 3)
                                    * (1 + cfg.circumscription_states * circ))
                for cell in np.flatnonzero(hits(rng, towns, chance)):
                    if own.flat[cell] == 0:
                        # a chiefdom starts as its seat and the land just around it
                        self._found(state, int(cell), radius=int(cfg.chiefdom_seed_cells / self.scale))
        density = pop / np.maximum(self.area, 1e-6)
        # Chiefs also rise among dense farming villages without a town (a big man's following
        # becomes a chiefdom): this fills the land between states once farmers crowd it.
        dense = (mode == FARMING) & (own == 0) & old_farming & (density >= cfg.chief_density)
        if dense.any():
            chance = 1 - np.exp(-cfg.chief_rate * self.scale ** 2 * dt)
            for cell in np.flatnonzero(hits(rng, dense, chance)):
                if own.flat[cell] == 0:
                    self._found(state, int(cell), radius=int(cfg.chiefdom_seed_cells / self.scale))
        herders = (mode == HERDING) & (own == 0) & (density >= cfg.herder_state_density) & self._horses(state)
        if herders.any() and rng.random() < 1 - np.exp(-cfg.herder_state_rate * dt):
            cells = np.flatnonzero(herders)
            cell = int(rng.choice(cells, p=pop.flat[cells] / pop.flat[cells].sum()))
            sid = self._found(state, cell, radius=max(1, round(2 / self.scale)))
            if sid is not None:
                self.records[sid]["nomadic"] = True

    def ranking_pressure(self, state):
        """0..~1.5 per cell: what pushes a people toward ranks and chiefs (see the module notes)."""
        cfg = state.config
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        cap = state.cells["capacity"]
        filling = np.clip(pop / np.maximum(cap, 1e-6), 0, 1)
        dense = np.clip(pop / np.maximum(self.area, 1e-6) / cfg.rank_density, 0, 1)
        store = np.ones(pop.shape, np.float32)
        farming = state.tables.get("farming")
        if farming is not None and hasattr(farming, "storable_share"):
            store = np.where(mode == FARMING, farming.storable_share(state), 1.0)
        store = np.where(mode == FORAGING, cfg.rank_foragers, store)
        size = state.cells.get("settlement")
        town = np.clip(size / cfg.rank_town, 0, 1) if size is not None else 0.0
        trade = state.tables.get("trade")
        busy = trade.busy(state) if trade is not None and hasattr(trade, "busy") else 0.0
        p = store * (filling * dense + cfg.rank_town_weight * town + cfg.rank_trade_weight * busy)
        p = p * (1 + cfg.rank_circumscription * self.circumscribed)
        return np.where(pop > 0, p, 0.0).astype(np.float32)

    def _ranking(self, state):
        """Ranking moves toward the pressure (rising over ~`rank_years`, fading over
        ~`rank_fade_years`) and passes to neighbours of the same culture (x `rank_carry`)."""
        cfg = state.config
        r = state.cells["ranking"]
        pop = state.cells["population"]
        p = self.ranking_pressure(state)
        dt = self.every
        up = 1 - np.exp(-dt / cfg.rank_years)
        down = 1 - np.exp(-dt / cfg.rank_fade_years)
        r += np.where(p > r, (p - r) * up, (p - r) * down)
        cult = state.cells.get("culture")
        if cfg.rank_carry > 0:
            nb = np.zeros_like(r)
            for dy, dx in DIRECTIONS4:
                same = shift(cult, dy, dx) == cult if cult is not None else True
                np.maximum(nb, np.where(same, shift(r, dy, dx), 0), out=nb)
            np.maximum(r, cfg.rank_carry * nb, out=r)
        r[pop <= 0] = 0
        np.clip(r, 0, 1, out=r)

    def _found(self, state, cell, radius, culture=None, parent=None, cells=None, cohesion=None):
        """A new state with its capital at `cell`, holding the stateless people around it
        (or exactly `cells`)."""
        records = state.tables["states"]
        if len(records) >= MAX_STATES:
            return None
        own = state.cells["state"]
        pop = state.cells["population"]
        r, c = divmod(cell, self.w)
        if cells is None:
            rows = slice(max(r - radius, 0), r + radius + 1)
            cols = [(c + k) % self.w for k in range(-radius, radius + 1)]
            block = np.zeros(own.shape, bool)
            block[rows, cols] = True
            if self.scale > 1:      # coarse cells: a plus, not a square three cells wide
                dr = np.abs(np.arange(own.shape[0]) - r)[:, None]
                dc = np.abs((np.arange(self.w) - c + self.w // 2) % self.w - self.w // 2)[None, :]
                block &= dr + dc <= radius
            cells = np.flatnonzero(block & (own == 0) & (pop > 0))
        sid = len(records)
        if culture is None:
            cult = state.cells.get("culture")
            culture = int(cult.flat[cell]) if cult is not None else 0
        name, capital_name = self._name(state, culture, cell)
        h, s, v = (self.rng.random(), self.rng.uniform(0.5, 0.85), self.rng.uniform(0.6, 0.92))
        if parent is not None and records[parent]:
            ph, ps, pv = colorsys.rgb_to_hsv(*records[parent]["colour"])
            h = (ph + self.rng.uniform(-0.12, 0.12)) % 1
        records.append({
            "id": sid, "name": name, "kind": "chiefdom", "title": TITLES["chiefdom"].format(name),
            "culture": culture, "capital": int(cell), "capital_name": capital_name,
            "founded": state.year, "ended": None, "fate": None, "parent": parent,
            "colour": [round(float(x), 3) for x in colorsys.hsv_to_rgb(h, s, v)],
            "peak_people": 0.0, "peak_cells": 0, "peak_year": state.year,
            "kinds": [[state.year, "chiefdom"]],                # (year, kind) as it changes
        })
        self._grow_arrays(len(records))
        self.cohesion[sid] = cohesion if cohesion is not None else self.rng.uniform(0.5, 0.8)
        self.aggression[sid] = float(np.exp(self.rng.normal(0, 0.45)))
        self.drive[sid] = self.rng.uniform(0.5, 1.0)         # a new state (or dynasty) is eager
        self.gained[sid] = 0.0
        self.ruler_culture[sid] = culture
        # A breakaway keeps its parent's ways of war (its soldiers were the parent's).
        self.tactics[sid] = self.tactics[parent] if parent is not None and parent < len(self.tactics) else 0
        self.adapted[sid] = self.adapted[parent] if parent is not None and parent < len(self.adapted) else 0
        own.flat[cells] = sid
        own.flat[cell] = sid if pop.flat[cell] > 0 else own.flat[cell]
        self._distances(state, only=sid)
        return sid

    def _grow_arrays(self, n):
        if len(self.cohesion) < n:
            extra = n - len(self.cohesion) + 64
            self.cohesion = np.concatenate([self.cohesion, np.zeros(extra)])
            self.aggression = np.concatenate([self.aggression, np.ones(extra)])
            self.drive = np.concatenate([self.drive, np.zeros(extra)])
            self.gained = np.concatenate([self.gained, np.zeros(extra)])
            self.ruler_culture = np.concatenate([self.ruler_culture, np.zeros(extra, np.int64)])
            self.surge_until = np.concatenate([self.surge_until, np.zeros(extra)])
            self.depleted = np.concatenate([self.depleted, np.zeros(extra)])
            self.tactics = np.concatenate([self.tactics, np.zeros(extra, np.int64)])
            self.adapted = np.concatenate([self.adapted, np.zeros(extra, np.int64)])
            self.treasury = np.concatenate([self.treasury, np.zeros(extra)])
            self.reputation = np.concatenate([self.reputation, np.zeros(extra)])
            self.revenue = np.concatenate([self.revenue, np.zeros(extra)])
            self._funded = np.concatenate([self._funded, np.zeros(extra, bool)])
        if len(self.overlord) < n:
            extra = n - len(self.overlord) + 64
            self.overlord = np.concatenate([self.overlord, np.zeros(extra, np.int64)])
            self.vassal_since = np.concatenate([self.vassal_since, np.zeros(extra)])
            self.hold = np.concatenate([self.hold, np.full(extra, 1e12)])

    def _name(self, state, culture, cell):
        """A short name for a new state, in its rulers' language, and its capital's name."""
        places = state.tables.get("settlements") or []
        ids = state.cells.get("settlement_id")
        capital_name = None
        if ids is not None and 0 < ids.flat[cell] < len(places) and places[ids.flat[cell]]:
            capital_name = places[ids.flat[cell]]["name"]
        namer = state.tables.get("naming")
        lang = namer.language_of(state, culture) if namer is not None and culture else None
        cultures = state.tables.get("cultures") or []
        records = state.tables["states"]     # (a state keeps its name, so only new ones are added)
        if getattr(self, "_taken_of", None) is not records:
            self._taken_of, self._taken, self._taken_seen = records, set(), 1
        self._taken.update(s["name"] for s in records[self._taken_seen:] if s)
        self._taken_seen = len(records)
        taken = self._taken
        rng = self.name_rng
        for attempt in range(12):
            pick = rng.random()
            if capital_name and pick < 0.5 and attempt == 0:
                name = capital_name
            elif culture and pick < 0.75 and attempt < 2 and culture < len(cultures) and cultures[culture]:
                name = cultures[culture]["name"]
            elif lang is not None:
                name = lang.place_name(rng, ("land", "plain", "river", "hill"))
            else:
                name = f"State {len(state.tables['states'])}"
            if name not in taken:
                break
        if capital_name is None:
            capital_name = name
        return name, capital_name

    # ------------------------------------------------------------ absorption
    def _absorb(self, state, rounds=1):
        """Strong states take in stateless villages next to them."""
        cfg = state.config
        dt = self.every
        own = state.cells["state"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        free = (own == 0) & (pop > 0)
        if not free.any() or not (own > 0).any():
            return
        # For each stateless village: the strongest neighbouring state, and the chance it
        # takes the village in (compiled, cell by cell):
        # - resistance grows with how many people live there per km2 (the same at any map
        #   resolution), and falls with their ranking (`rank_absorb`);
        # - land is taken in for what it is worth (farmers to tax), by states eager to grow:
        #   sparse foragers' and herders' land, tundra, desert and deep forest stay outside;
        # - borders fill in rather than reach out: a village half surrounded by a state joins
        #   readily, one at the tip of a thin finger hardly at all (no stringy borders); a
        #   state of a few cells grows outward all round (it has no borders to fill in yet).
        # The kernel looks these up by state id without checking bounds, so they must cover every
        # state, including those founded since the last _summary (by migrations): too short, and
        # it reads whatever lies in memory after them, which differs from run to run. Such new
        # states are not counted yet, so they take in no land until the next summary (room 0).
        n, counted = len(self.records), len(self.cell_count)
        expanding = self._expanding(np.arange(n)).astype(np.float64)
        creep = self._creep(state)
        best_owner = np.zeros_like(own)
        chance = np.zeros(own.shape)
        nbr8 = self._nbr8(own.shape)
        # Ranked villages resist less: their headmen can be bound as tributaries (by gifts,
        # marriages, feasts and fear) where equal households would scatter or fight.
        resistance = cfg.absorb_resistance * (1 - cfg.rank_absorb * state.cells["ranking"])
        # A chief takes in only as many villages as he can hold (`hold_chief`): beyond that a
        # chiefdom grows only by war, as paramount chiefdoms did (Carneiro).
        room = np.zeros(n)
        chief = self.chief[:counted] if len(self.chief) >= counted else np.zeros(counted, bool)
        span = np.array([cfg.hold_nomad if (s < len(self.records) and self.records[s] is not None
                                            and self.records[s].get("nomadic")) else cfg.hold_chief
                         for s in range(len(chief))])
        room[:len(chief)] = np.where(chief, np.clip(1 - self.people[:len(chief)] / span, 0, 1), 1.0)
        _absorb_kernel(own.ravel(), pop.ravel(), self.local.ravel(), self.area.ravel(), self.worth.ravel(),
                       expanding, room, creep.ravel(), self.cell_count, cells_for(4, self.scale), nbr8,
                       resistance.ravel().astype(np.float64),
                       cfg.absorb_rate / (self.scale * rounds) * dt, best_owner.ravel(), chance.ravel())
        take = hits(self.rng, free & (best_owner > 0), chance)
        if take.any():
            own[take] = best_owner[take]
            self._gain(best_owner[take])
            self._patch_distances(state, take)

    def _gain(self, winners):
        """Cells just gained, per state: still to be digested."""
        n = len(self.records)
        got = np.bincount(np.asarray(winners, np.int64).ravel(), minlength=n)[:n]
        held = np.zeros(n)
        m = min(n, len(self.cell_count))
        held[:m] = self.cell_count[:m]
        self.gained[:n] += got / np.maximum(held, 1)

    # ------------------------------------------------------------------ war
    # ------------------------------------------------------- vassals, peace
    def _make_vassal(self, state, weak, strong, how):
        """`weak` becomes a vassal of `strong` (keeping its ruler, people and faith; paying
        tribute and fighting in its wars). Its own vassals pass to the overlord."""
        records = state.tables["states"]
        if records[weak]["ended"] is not None or records[strong]["ended"] is not None or weak == strong:
            return
        if self.overlord[strong] == weak:                 # no circles
            return
        if any(weak in w["attackers"] + w["defenders"] for w in self.wars.values()):
            return
        top = int(self.overlord[strong]) or strong        # a vassal's vassal serves the overlord above
        self.overlord[np.flatnonzero(self.overlord == weak)] = top
        self.overlord[weak] = top
        self.vassal_since[weak] = state.year
        records[weak].setdefault("overlords", []).append([state.year, int(top)])
        if self._notable(top, weak) and self.people[weak] >= NOTABLE:
            verb = {"submits": "submits to", "defeated": "is beaten and becomes a vassal of"}.get(how, "becomes a vassal of")
            state.event("state", f"The {records[weak]['title']} {verb} the {records[top]['title']}, "
                                 f"paying tribute and sending levies.", state_id=int(top), vassal=int(weak))

    def union(self, state, junior, senior):
        """A personal union: `junior` comes under the ruler of `senior` (like a vassal, but by
        inheritance; it lasts while `senior`'s house holds its throne)."""
        records = state.tables["states"]
        if records[junior]["ended"] is not None or records[senior]["ended"] is not None or junior == senior:
            return
        self.overlord[np.flatnonzero(self.overlord == junior)] = senior
        self.overlord[junior] = senior
        self.vassal_since[junior] = state.year
        records[junior].setdefault("overlords", []).append([state.year, int(senior)])
        records[junior].setdefault("unions", []).append([state.year, int(senior)])
        for pair in [p for p in self.pair_war if junior in p and senior in p]:
            self.pair_war.pop(pair, None)

    def end_unions(self, state, senior):
        """A new house in `senior`: the realms it held in personal union go their own ways."""
        records = state.tables["states"]
        for v in np.flatnonzero(self.overlord[:len(records)] == senior):
            u = records[v].get("unions") or []
            if u and u[-1][1] == senior:
                self._free(state, int(v), "leaves its union with")

    def _free(self, state, v, why):
        records = state.tables["states"]
        top = int(self.overlord[v])
        if not top:
            return
        self.overlord[v] = 0
        if records[v]["ended"] is None:
            records[v].setdefault("overlords", []).append([state.year, 0])
            if why and self._notable(top, v) and self.people[v] >= NOTABLE:
                state.event("state", f"The {records[v]['title']} {why} the {records[top]['title']}.",
                            state_id=int(v), overlord=top)

    def _vassals(self, state):
        """Vassals are absorbed once their overlord can hold them, or break free when it is
        weak (low cohesion, overextended)."""
        cfg = state.config
        records = state.tables["states"]
        own = state.cells["state"]
        n = len(records)
        for v in np.flatnonzero(self.overlord[:n] > 0):
            o = int(self.overlord[v])
            if records[o]["ended"] is not None:
                self._free(state, int(v), "is free again after the fall of")
                continue
            if records[v]["ended"] is not None:
                self.overlord[v] = 0
                continue
            years = state.year - self.vassal_since[v]
            people = self.people[o] + self.people[v] if o < len(self.people) and v < len(self.people) else 0
            weak = 1 - self.cohesion[o]
            over = people / max(self.hold[o], 1.0)
            revolt = cfg.vassal_revolt * weak ** 2 * (0.5 + over)
            if self.rng.random() < 1 - np.exp(-revolt * cfg.admin_years):
                self._free(state, int(v), "breaks free from")
                continue
            # A vassal seated in a land its overlord claims whole is absorbed sooner (the land is one).
            rate = cfg.vassal_integrate * (cfg.unity_integrate if (int(o), int(v)) in self._unity_now else 1.0)
            if years >= cfg.vassal_integrate_years and over <= 1.0 and not self._sea_only((min(o, int(v)), max(o, int(v)))) \
                    and self._kin(state, o, int(v)) and \
                    self.rng.random() < 1 - np.exp(-rate * cfg.admin_years / 100):
                mask = own == v
                own[mask] = o
                self._end_state(state, int(v), f"absorbed into the {records[o]['title']}")
                self._patch_distances(state, mask)
                if self._notable(o, int(v)) and self.people[v] >= NOTABLE:
                    state.event("state", f"The {records[v]['title']}, long a vassal, is absorbed into the "
                                         f"{records[o]['title']}.", state_id=o, absorbed=int(v))

    def _peace(self, state, war, winner, loser, net):
        """Terms of peace: a clear win takes border districts, a crushing one makes the loser a
        vassal (or annexes it, if the winner can hold it); winning feeds a rising power."""
        cfg = state.config
        records = state.tables["states"]
        if records[winner]["ended"] is not None or records[loser]["ended"] is not None:
            return
        own = state.cells["state"]
        lost = int((own == loser).sum())
        share = net / max(lost + net, 1)
        self.memory.spend(int(loser), int(winner), state.year, cfg)   # its claims on the winner are spent
        self.cohesion[winner] = min(1.0, self.cohesion[winner] + cfg.win_cohesion)
        self.drive[winner] = min(1.0, self.drive[winner] + cfg.win_drive)
        self.cohesion[loser] = max(0.02, self.cohesion[loser] - cfg.win_cohesion)
        gov = state.tables.get("government")
        if gov is not None:
            gov.crisis(int(loser), 1.0)
        # A war for the whole land: a rival seated in a land the winner claims whole yields as
        # a vassal at a smaller loss (Thebes over the nomarchs and Herakleopolis).
        unity = self._unity_now.get((int(winner), int(loser)))
        if (unity is not None and share >= cfg.unity_vassal_share and share < cfg.peace_crush
                and not (war.get("capital_fell") or war.get("decisive"))
                and self.lands.flat[records[loser]["capital"]] == unity[1] and self.overlord[winner] == 0):
            self._make_vassal(state, int(loser), int(winner), "defeated")
            return
        if share >= cfg.peace_crush or war.get("capital_fell") or war.get("decisive"):
            whole = self.people[winner] + self.people[loser] if max(winner, loser) < len(self.people) else 1e18
            if whole <= self.hold[winner] * cfg.peace_annex_hold and self.overlord[winner] == 0 \
                    and not self._sea_only((min(winner, loser), max(winner, loser))):
                mask = own == loser
                own[mask] = winner
                self._end_state(state, int(loser), f"annexed by the {records[winner]['title']}")
                self._patch_distances(state, mask)
                if self._notable(winner, loser):
                    state.event("war", f"The {records[winner]['title']} annexes the {records[loser]['title']}.",
                                war=war["id"])
            elif cfg.treasury and cfg.peace_money and max(winner, loser) < len(self.people) and (
                    records[winner].get("nomadic") or self.people[loser] > self.people[winner]
                    or self._far_capital(winner, loser, records)):
                # A winner who cannot rule the beaten (riders over farmers, a small realm over
                # a great one) takes tribute instead (the Xiongnu and the Han, the Liao and the Song).
                self._tribute(state, war, int(loser), int(winner))
            else:
                self._make_vassal(state, int(loser), int(winner), "defeated")
            return
        aim = war.get("aim", "conquest") if winner == war["attackers"][0] else "defence"
        taken = 0.0
        if share >= cfg.peace_cede or war.get("battle_won"):
            # Border districts: the loser's land within a few days' march of the winner's.
            r = max(1, int(round(cfg.cede_km / (state.world.grid.km_per_px))))
            near = own == winner
            ring = np.where(near, 0, r + 1)          # marches from the winner's land
            for k in range(1, r + 1):
                grow = near.copy()
                for dy, dx in DIRECTIONS4:
                    grow |= shift(near, dy, dx)
                ring[grow & ~near] = k
                near = grow
            take = near & (own == loser)
            # ... and the mines a little beyond (the winner marched for them).
            far = near.copy()
            for _ in range(r):
                grow = far.copy()
                for dy, dx in DIRECTIONS4:
                    grow |= shift(far, dy, dx)
                far = grow
            mines = state.cells.get("mines")
            if mines is not None and cfg.resource_war > 0:
                won_mines = far & (own == loser) & (mines > 0)
                take |= won_mines
            else:
                won_mines = np.zeros_like(take)
            # ... and land that remembers the winner's realm (it marched to win it back).
            if self._claimed.get(winner):
                take |= far & (own == loser) & self.memory.realm_cells(self._claimed[winner]).reshape(own.shape)
            if unity is not None:                    # ... and the rest of the land it claims whole
                take |= far & (own == loser) & (self.lands == unity[1])
            if cfg.treasury and cfg.peace_money and aim in ("mines", "claim"):   # ... and, for mines or a claim, overseas
                take |= self._provinces(state, int(winner), int(loser), aim, own, mines)
            take.flat[records[loser]["capital"]] = False
            # A small loser cedes the districts nearest the winner, never half its land.
            most = int(np.ceil(0.5 * lost)) - 1
            if take.sum() > most:
                cells = np.flatnonzero(take.ravel())
                keep = cells[np.argsort(ring.ravel()[cells], kind="stable")[:max(most, 0)]]
                take = np.zeros_like(take)
                take.flat[keep] = True
            if take.any():
                taken = float(state.cells["population"][take].sum()) / max(float(self.people[loser]), 1.0) \
                    if loser < len(self.people) else 0.0
                war.setdefault("terms", []).append("land")
                if cfg.reputation_conquest > 0 and aim in ("conquest", "border", "rivalry"):
                    self.reputation[winner] -= cfg.reputation_conquest * taken     # an unprovoked conquest
                own[take] = winner
                self._gain(np.full(int(take.sum()), winner))
                self._patch_distances(state, take)
                towns = [self._place_name(state, int(c)) for c in np.flatnonzero(take.ravel())]
                towns = [t for t in towns if t][:3]
                if self._notable(winner, loser) and (won_mines & take).any():
                    state.event("war", f"The {records[winner]['title']} seizes the mines of the {records[loser]['title']}.",
                                war=war["id"])
                if self._notable(winner, loser):
                    where = (" " + ", ".join(towns[:-1]) + (" and " if len(towns) > 1 else "") + towns[-1]) if towns else " border districts"
                    state.event("war", f"By the peace of {real_label(state.year)}, the {records[loser]['title']} cedes"
                                       f"{where} to the {records[winner]['title']}.", war=war["id"])
        if cfg.treasury and cfg.peace_money:
            self._money_terms(state, war, int(winner), int(loser), share, taken, aim)

    # ------------------------------------------------------------- treasury
    def _money(self, state, n, flat, pop, mode, knows, way):
        """Each state's revenue (taxable people, more with coinage and officials, tolls and
        mines) and what its treasury and its payments do to its strength."""
        cfg = state.config
        self._grow_arrays(n)
        taxable = np.bincount(flat, weights=(pop * way[mode]).ravel(), minlength=n)[:n]
        rev = taxable * (1 + cfg.treasury_coinage * knows["coinage"]) * (1 + cfg.treasury_bureaucracy * knows["bureaucracy"])
        p_share = self.people / max(float(self.people.sum()), 1e-9)
        tr = np.ones(n)
        trade = state.cells.get("trade")
        if trade is not None and float(trade.sum()) > 0:
            tr = np.bincount(flat, weights=trade.ravel(), minlength=n)[:n] / float(trade.sum()) / np.maximum(p_share, 1e-9)
        self.trade_ratio = tr
        self._toll_f = 1 + 0.5 * np.clip(tr - 1, -0.5, 2.0)        # tolls and markets
        rev = rev * self._toll_f
        mines = state.cells.get("mines")
        if mines is not None and float(mines.sum()) > 0:
            ms = np.bincount(flat, weights=mines.ravel(), minlength=n)[:n] / float(mines.sum())
            rev = rev * (1 + 0.5 * np.clip(ms / np.maximum(p_share, 1e-9) - 1, -0.5, 2.0))
        rev[0] = 0.0
        self.revenue[:n] = rev
        r = np.maximum(rev, 1e-9)
        full = np.clip(self.treasury[:n] / (cfg.treasury_cap_years * r), 0, 1)
        chief = self._lookups(n)[1][:n]
        # Soldiers for hire: a state with a full treasury is as strong as before, an empty one less.
        boost = np.where(chief, 1.0, (1 + cfg.treasury_soldiers * full) / (1 + cfg.treasury_soldiers))
        pin, pout = self._flows(n)
        boost *= 1 - cfg.pay_power * np.clip(pout / r, 0, 0.9)
        boost *= 1 + np.minimum(cfg.receive_power * pin / r, 0.5)
        self.power = self.power * boost

    def _far_capital(self, winner, loser, records):
        """The loser's court lies beyond the winner's reach: it cannot be governed from afar."""
        if winner >= len(self.reach):
            return False
        a, b = records[winner]["capital"], records[loser]["capital"]
        return float(great_circle_km(self.xyz[a:a + 1], self.xyz[b:b + 1])[0]) > self.reach[winner]

    def _flows(self, n):
        """Money paid and received a year, by state."""
        pin, pout = np.zeros(n), np.zeros(n)
        for p in self.payments:
            if p["payer"] < n:
                pout[p["payer"]] += p["per_year"]
            if p["payee"] < n:
                pin[p["payee"]] += p["per_year"]
        return pin, pout

    def _treasury(self, state):
        """Put by in peace, spend in war, pay and receive; a payer that cannot pay squeezes its
        subjects and loses cohesion. Payments end when paid, when either side falls, or when
        the payer has grown strong enough to refuse (and its payee then has a grievance)."""
        cfg = state.config
        dt, year = self.every, state.year
        records = state.tables["states"]
        n = len(self.people)
        self._grow_arrays(n)
        rev = self.revenue[:n]
        for s in self.alive_ids():
            if s < n and not self._funded[s] and rev[s] > 0:
                self.treasury[s] = rev[s]          # a new state starts with a year's revenue
                self._funded[s] = True
        for p in list(self.payments):
            a, b = p["payer"], p["payee"]
            if records[a]["ended"] is not None or records[b]["ended"] is not None or self.overlord[a] == b:
                self._end_payment(state, p, None)
            elif p["until"] is not None and year >= p["until"]:
                self._end_payment(state, p, "paid")
            elif a < n and b < n and self.power[a] >= (cfg.tributary_refuse if p["kind"] == "tribute"
                                                       else cfg.indemnity_refuse) * self.power[b]:
                self.owed[(b, a)] = year + cfg.default_years
                self.truces.pop((min(a, b), max(a, b)), None)    # refusing ends the peace that went with it
                self.reputation[a] -= cfg.reputation_refuse
                self._end_payment(state, p, "refused")
        for k in [k for k, (w, until) in self.bound.items()
                  if until <= year or records[k]["ended"] is not None or records[w]["ended"] is not None]:
            del self.bound[k]
        for k in [k for k, until in self.owed.items() if until <= year]:
            del self.owed[k]
        pin, pout = self._flows(n)
        at_war = np.zeros(n, bool)
        for war in self.wars.values():
            for s in war["attackers"] + war["defenders"]:
                if s < n:
                    at_war[s] = True
        flow = np.where(at_war, -cfg.treasury_war_cost, cfg.treasury_save) * rev + pin - pout
        t = self.treasury[:n] + dt * flow
        unpaid = np.minimum(np.clip(-t, 0, None), dt * pout)      # what it owes and cannot pay
        self.treasury[:n] = np.clip(t, 0, cfg.treasury_cap_years * rev)
        short = unpaid / np.maximum(dt * rev, 1e-9)
        hit = (short > 0) & ~self._lookups(n)[1][:n]
        if hit.any():
            c = self.cohesion[:n]
            c[hit] = np.maximum(0.02, c[hit] - dt * cfg.treasury_broke_cohesion * np.minimum(short[hit], 1.0))

    def _pay(self, state, war, payer, payee, per_year, years, kind):
        if per_year <= 0 or payer == payee:
            return
        records = state.tables["states"]
        rev = max(float(self.revenue[payer]), 1e-9)
        rec = {"year": state.year, "war": war["id"] if war else None, "kind": kind, "payer": int(payer),
               "payee": int(payee), "share": round(per_year / rev, 4), "years": years, "ended": None, "how": None}
        state.tables["treaties"].append(rec)
        self.payments.append({"payer": int(payer), "payee": int(payee), "per_year": float(per_year),
                              "until": None if years is None else state.year + years, "kind": kind, "rec": rec})
        if war is not None:
            war.setdefault("terms", []).append(kind)
        if self._notable(payee, payer):
            p, q = records[payer]["title"], records[payee]["title"]
            if kind == "indemnity":
                text = f"The {p} must pay the {q} an indemnity over {years:.0f} years."
            elif kind == "tribute":
                text = f"The {p} pays tribute to the {q}."
            else:
                text = f"The {p} yields a share of its ports' tolls to the {q}."
            state.event("war", text, **({"war": war["id"]} if war else {}))

    def _tribute(self, state, war, payer, payee):
        """Tribute without vassalage: the payer keeps its ruler, its wars and its land (the
        Greek cities to the Persian kings, the Han to the Xiongnu, the Song to the Liao)."""
        if any(p["payer"] == payer and p["payee"] == payee and p["kind"] == "tribute" for p in self.payments):
            return
        self._pay(state, war, payer, payee, state.config.tributary_share * float(self.revenue[payer]), None, "tribute")

    def _end_payment(self, state, p, how):
        if p in self.payments:
            self.payments.remove(p)
        p["rec"]["ended"], p["rec"]["how"] = state.year, how
        if how == "refused" and self._notable(p["payee"], p["payer"]):
            records = state.tables["states"]
            what = {"tribute": "tribute", "indemnity": "its indemnity", "tolls": "the tolls it owes"}[p["kind"]]
            state.event("war", f"The {records[p['payer']]['title']} stops paying {what} to the "
                               f"{records[p['payee']]['title']}.")

    def _provinces(self, state, winner, loser, aim, own, mines):
        """A war for mines or a claim takes them wherever the winner can reach: within
        `province_reach` x its reach of its capital, on the sea if it has a coast (Rome took
        Sicily, Sardinia and Spain's silver mines from Carthage)."""
        cfg = state.config
        none = np.zeros(own.shape, bool)
        if not (self.coast & (own == winner)).any() or winner >= len(self.reach):
            return none
        cells = np.flatnonzero(((own == loser) & self.coast).ravel())
        if not len(cells):
            return none
        if aim == "mines":
            if mines is None:
                return none
            want = mines.ravel()[cells] > 0
        else:
            want = np.zeros(len(cells), bool)
            if self._claimed.get(winner):
                want |= self.memory.realm_cells(self._claimed[winner])[cells]
            u = self._unity_now.get((winner, loser))
            if u is not None:
                want |= self.lands.ravel()[cells] == u[1]
        cells = cells[want]
        if not len(cells):
            return none
        cap = state.tables["states"][winner]["capital"]
        d = great_circle_km(self.xyz[cells], np.broadcast_to(self.xyz[cap], (len(cells), 3)))
        none.flat[cells[d <= cfg.province_reach * self.reach[winner]]] = True
        return none

    def _money_terms(self, state, war, winner, loser, share, taken, aim):
        """Money and service: an indemnity for a clear win (less for land ceded), tribute for
        riders who cannot rule farmland, a forced alliance on a much weaker loser, and a share
        of a trade-rich loser's tolls."""
        cfg = state.config
        records = state.tables["states"]
        if (share < cfg.indemnity_min and not war.get("battle_won")) or max(winner, loser) >= len(self.revenue):
            return
        rev = float(self.revenue[loser])
        if records[winner].get("nomadic") and not records[loser].get("nomadic"):
            self._tribute(state, war, loser, winner)
        else:
            w = float(np.clip(share / cfg.peace_crush, 0.1, 1.0))
            if war.get("battle_won"):
                w = max(w, 0.3)
            w *= max(0.0, 1 - taken / cfg.peace_crush)
            if w > 0 and rev > 0:
                self._pay(state, war, loser, winner, cfg.indemnity_years * rev * w / cfg.indemnity_term,
                          cfg.indemnity_term, "indemnity")
        if (cfg.forced_alliance and aim in ("conquest", "rivalry", "border", "defence") and loser not in self.bound
                and max(winner, loser) < len(self.power)
                and self.power[winner] >= cfg.forced_alliance_ratio * self.power[loser]
                and self.overlord[loser] == 0 and self.overlord[winner] == 0):
            until = state.year + int(self.rng.integers(*cfg.forced_alliance_years))
            self.bound[loser] = (winner, until)
            pair = (min(winner, loser), max(winner, loser))
            self.alliances[pair] = max(self.alliances.get(pair, -1), until)
            war.setdefault("terms", []).append("alliance")
            if self._notable(winner, loser):
                state.event("war", f"The {records[loser]['title']} must send its armies to the wars of the "
                                   f"{records[winner]['title']}.", war=war["id"])
        if cfg.trade_rights > 0 and aim != "claim" and loser < len(self.trade_ratio) and self.trade_ratio[loser] > 1.2:
            own = state.cells["state"]
            if (self.coast & (own == winner)).any() and (self.coast & (own == loser)).any():
                f = float(self._toll_f[loser])
                self._pay(state, war, loser, winner, cfg.trade_rights * rev * (f - 1) / f,
                          cfg.trade_rights_years, "tolls")

    def _unity_update(self, holds, land_total, year, cfg):
        """A natural land held whole (`unity_share` of its people) by one realm for
        `unity_hold_years` remembers being one country; rival kingdoms do not efface it."""
        top = {}
        for sid, lands in holds.items():
            for land, (share, _) in lands.items():
                if share >= cfg.unity_share and land_total[land] >= cfg.claim_min_people:
                    top[land] = sid
        for land in list(self._uniting):
            if top.get(land) != self._uniting[land][0]:
                del self._uniting[land]
        for land, sid in top.items():
            if land not in self._uniting:
                self._uniting[land] = (sid, year)
            elif year - self._uniting[land][1] >= cfg.unity_hold_years:
                self.united[land] = year

    def _unity_claims(self, holds, records, alive, written, year, cfg):
        """The Two Lands: every state seated in a land once held whole, holding `unity_claim_from`
        of its people, claims the rest from the others there (Egypt's Intermediate Periods, the
        Warring States), as strongly as the share it holds x how fresh the memory is (fading
        e-fold over `unity_fade_years`, `unity_fade_written_years` where the claimant writes);
        spent for a while by a war lost to the holder, as other claims."""
        out = {}
        if not self.united:
            return out
        by_land = {}
        for sid, lands in holds.items():
            for land, (share, _) in lands.items():
                if land in self.united:
                    by_land.setdefault(land, []).append((sid, share))
        for land, rows in by_land.items():
            age = max(year - self.united[land], 0)
            for c, ours in rows:
                if (ours < cfg.unity_claim_from or c not in alive
                        or self.lands.flat[records[c]["capital"]] != land):
                    continue
                fade = cfg.unity_fade_written_years if written.get(c) else cfg.unity_fade_years
                fresh = float(np.exp(-age / fade))
                for h, theirs in rows:
                    if h == c or theirs < cfg.claim_min_held:
                        continue
                    v = ours * fresh * self.memory.factor(c, h, year, cfg)
                    if v > out.get((c, h), (0.0, 0))[0]:
                        out[(c, h)] = (v, land)
        return out

    def _restorations(self, state, held_share, realm_total):
        """A state seated in a fallen realm's land that holds most of its people restores it
        (the Middle and New Kingdoms of Egypt, the Sui and Song): its rulers gain legitimacy."""
        cfg = state.config
        records = state.tables["states"]
        mem = self.memory
        for (c, r), ours in held_share.items():
            if (c == r or ours < cfg.claim_restore_share or r in mem.restored
                    or records[r]["ended"] is None or mem.realm[records[c]["capital"]] != r
                    or realm_total.get(r, 0.0) < cfg.claim_min_people):
                continue
            mem.restored[r] = state.year
            back = mem.realm == r
            mem.realm[back] = c
            mem.until[back] = state.year
            mem.size[back] = np.maximum(mem.size[back], self.people[c])
            self.cohesion[c] = min(1.0, self.cohesion[c] + cfg.claim_restore_cohesion)
            state.tables["restorations"].append({"year": state.year, "state": int(c), "realm": int(r),
                                                 "share": round(float(ours), 3)})
            if self._notable(c, c):
                state.event("state", f"The {records[c]['title']} restores the realm of the "
                                     f"{records[r]['title']}.", state_id=int(c), realm=int(r))

    def _war_keys(self):
        """Attacker-defender keys of every pair at war (both ways), sorted, and the push the
        war's last battles give the first of each pair against the second."""
        if not self.pair_war:
            return np.zeros(0, np.int64), np.zeros(0)
        pairs = np.array(list(self.pair_war.keys()), np.int64)
        mom = np.zeros(len(pairs))
        for i, (a, b) in enumerate(self.pair_war.keys()):
            war = self.wars.get(self.pair_war[(a, b)])
            if war is None:
                continue
            sign = 1 if a in war["attackers"] else -1
            if war["_momentum"]:
                mom[i] = war["_momentum"] * sign
            if war.get("_claim") and {a, b} == {war["attackers"][0], war["defenders"][0]}:
                mom[i] += war["_claim"] * sign
        keys = np.concatenate([pairs[:, 0] * 65536 + pairs[:, 1], pairs[:, 1] * 65536 + pairs[:, 0]])
        mom = np.concatenate([mom, -mom])
        order = np.argsort(keys)
        return keys[order], mom[order]

    def _battles(self, state):
        """Pitched battles. Now and then in each war the main armies of two enemies meet on
        their front; the side that breaks loses much of its army, and the winner's men push
        the front for some years after (a won battle opens the land behind it). Armies lost
        are made good over years. Also used by the game's field armies (histsim.battle)."""
        cfg = state.config
        dt = self.every
        n = len(self.people)
        rate = 1.0
        if cfg.treasury and len(self.treasury) >= n:   # money makes armies good; an empty treasury slowly
            full = np.clip(self.treasury[:n] / np.maximum(cfg.treasury_cap_years * self.revenue[:n], 1e-9), 0, 1)
            rate = (1 + cfg.treasury_refill * full) / (1 + cfg.treasury_refill)
        self.depleted[:n] *= np.exp(-dt * rate / cfg.battle_recovery_years)
        if not self.wars or cfg.battle_years <= 0:
            return
        own = state.cells["state"]
        records = state.tables["states"]
        rulers = state.tables.get("rulers_system")
        dist = state.cells["state_distance"]
        for war in self.wars.values():
            war["_momentum"] *= np.exp(-dt / cfg.battle_momentum_years)
            if self.rng.random() >= 1 - np.exp(-dt / cfg.battle_years):
                continue
            pairs = [(a, d) for a in war["attackers"] for d in war["defenders"]
                     if records[a]["ended"] is None and records[d]["ended"] is None and a < n and d < n]
            if not pairs:
                continue
            a, d = pairs[int(self.rng.integers(len(pairs)))]
            # The field: a cell of the defender's on its border with the attacker.
            mine = own == d
            front = np.zeros_like(mine)
            theirs = own == a
            for dy, dx in DIRECTIONS4:
                front |= mine & shift(theirs, dy, dx)
            cells = np.flatnonzero(front)
            if not len(cells):
                continue
            c = int(cells[int(self.rng.integers(len(cells)))])
            # Each army's march: the travel distance from its capital to its side of the field.
            nb = self._nbr8(own.shape)[:4, c]
            far_a = min((float(dist.flat[j]) for j in nb if own.flat[j] == a), default=float(dist.flat[c]))
            fa = self._force(a, far_a, rulers)
            fd = self._force(d, float(dist.flat[c]), rulers)
            ground = Ground(open=float(np.clip(1 - self.hill_defence.flat[c] / max(cfg.hill_defence, 1e-9), 0, 1)),
                            defence=float(self.defence.flat[c]))
            if war.get("broke_truce"):              # the wronged side stands the firmer
                fd = dc_replace(fd, morale=min(1.0, fd.morale + cfg.truce_break_morale))
            res = battle(fa, fd, ground, self.battle_rules, self.rng)
            self._learn(state, a, d, res.attacker_won)
            war["battles"] += 1
            war["battles_won"] += int(res.attacker_won)
            # The winner's push along the war's fronts, the more the worse the loser broke.
            sign = 1 if a in war["attackers"] else -1
            war["_momentum"] = sign * (1 if res.attacker_won else -1) * cfg.battle_momentum * np.tanh(res.margin)
            war["_weariness"] += cfg.battle_weariness * np.tanh(res.margin)
            war["_score"] += sign * (1 if res.attacker_won else -1) * res.margin
            for s, loss in ((a, res.attacker_loss), (d, res.defender_loss)):
                self.depleted[s] = 1 - (1 - self.depleted[s]) * (1 - cfg.battle_army_share * loss)
            if res.margin > cfg.battle_notable_margin and self._notable(a, d):
                win, lose = (a, d) if res.attacker_won else (d, a)
                place = self._place_name(state, c)
                where = f" at {place}" if place else ""
                state.event("war", f"The {records[win]['title']} routs the {records[lose]['title']}{where}.",
                            war=war["id"])

    def _force(self, s, far, rulers):
        """A state's main army on a field `far` km of travel from its capital: its men thinned
        with that distance (as its strength is along its borders), their quality (weapons, a
        martial people and ruler), its general and its will to stand."""
        men = float(self.men[s]) * (1 - float(self.depleted[s]))
        quality = float(self.military[s] / max(men, 1e-9))
        commander = 1.0
        if rulers is not None and s < len(rulers.general):
            commander = float(rulers.general[s])
            quality /= commander
        if not np.isfinite(far):
            far = 1e9
        men *= float(np.exp(-far / max(float(self.reach[s]), 1.0)))
        return Force(men=men, quality=quality, commander=commander, morale=float(self.cohesion[s]),
                     tactics=tactic_set(self.tactics[s]), adapted=tactic_set(self.adapted[s]))

    def _can_use(self, s, t):
        """Whether state s has what tactic t needs."""
        tac = TACTICS[t]
        if any(not (k in self.knows and s < len(self.knows[k]) and self.knows[k][s] > 0) for k in tac.needs):
            return False
        if tac.horse > 0 and (s >= len(self.horse_share) or self.horse_share[s] < tac.horse):
            return False
        return bin(int(self.tactics[s]) & ~(1 << t)).count("1") >= tac.others

    def _take_up(self, state, s, t, how, other=None):
        """State s fights with tactic t from now on (found, copied); or, if it cannot, learns
        at least to meet it."""
        if self._can_use(s, t):
            self.tactics[s] |= 1 << t
            if how == "found":
                state.tables["tactics"].append({"tactic": TACTICS[t].key, "state": int(s), "year": state.year})
                if self._notable(s, s):
                    rec = state.tables["states"][s]
                    state.event("war", f"The armies of the {rec['title']} {TACTICS[t].verb}.")
        else:
            self.adapted[s] |= 1 << t

    def _learn(self, state, a, d, attacker_won):
        """After a battle: either side may find a new way of fighting (war is where tactics are
        found), and each may learn the other's: the beaten side readily, the victor less."""
        cfg = state.config
        for s, won in ((a, attacker_won), (d, not attacker_won)):
            for t, tac in enumerate(TACTICS):
                if not (self.tactics[s] >> t) & 1 and self.rng.random() < 1 / tac.rarity and self._can_use(s, t):
                    self._take_up(state, s, t, "found")
        for s, o, won in ((a, d, attacker_won), (d, a, not attacker_won)):
            new = int(self.tactics[o]) & ~int(self.tactics[s]) & ~int(self.adapted[s])
            for t in range(len(TACTICS)):
                if (new >> t) & 1 and self.rng.random() < (cfg.tactic_learn_won if won else cfg.tactic_learn_lost):
                    self._take_up(state, s, t, "copied")

    def _spread_tactics(self, state, borders):
        """In peace too, ways of war cross borders (mercenaries, envoys, watching a neighbour's
        wars), slowly: each tactic a neighbour has is taken up (or learnt to meet) over about
        tactic_spread_years."""
        cfg = state.config
        if cfg.tactic_spread_years <= 0:
            return
        p = 1 - np.exp(-cfg.decision_years / cfg.tactic_spread_years)
        for (a, b) in borders:
            for s, o in ((a, b), (b, a)):
                new = int(self.tactics[o]) & ~int(self.tactics[s]) & ~int(self.adapted[s])
                for t in range(len(TACTICS)):
                    if (new >> t) & 1 and self.rng.random() < p:
                        self._take_up(state, s, t, "copied")

    def _fight(self, state, rounds=1):
        """Along every front, cells may change hands."""
        if not self.wars:
            return
        cfg = state.config
        dt = self.every
        own = state.cells["state"]
        pop = state.cells["population"]
        keys, momentum = self._war_keys()
        size = state.cells.get("settlement")
        town = np.log1p(size / 2000) if size is not None else 0
        records = state.tables["states"]
        capitals = np.zeros(own.shape, bool)
        for sid in self.alive_ids():
            capitals.flat[records[sid]["capital"]] = True
        # Walls (if the defender builds them) make towns and capitals harder to take;
        # siegecraft (if the attacker knows it) undoes much of that.
        walls = self.knows["walls"][own] if len(self.knows["walls"]) else 0
        works = (cfg.town_defence * town + cfg.capital_defence * capitals) * (1 + cfg.walls_defence * walls)
        base_defence = self.defence
        gov = state.tables.get("government")
        if gov is not None and cfg.gov_confed_defence > 0:   # a league's people fight hard at home
            bonus = gov.by_state([0, 0, 0, 0, 0, 0, cfg.gov_confed_defence], len(records)).astype(np.float32)
            base_defence = (base_defence + bonus[own]).astype(np.float32)
        siege = self.knows["siegecraft"]
        open_defence = self.hill_defence
        # For each cell next to an enemy at war with its state: the chance each attacker
        # takes it (local strength against defence; on coarse maps the front crosses open
        # country and then the defended core: see _coarse_take), more where the attacker
        # half surrounds it (fronts move as lines, not diamonds along the map grid); the
        # likeliest attacker is kept. Compiled, cell by cell.
        best_p = np.zeros(own.shape, np.float32)
        best_owner = np.zeros_like(own)
        _front_kernel(own.ravel(), self.local.ravel(), keys, momentum, np.ascontiguousarray(base_defence).ravel(),
                      np.ascontiguousarray(works, np.float64).ravel(), np.ascontiguousarray(open_defence).ravel(),
                      capitals.ravel(), siege.astype(np.float64), cfg.siege_breach, cfg.war_edge,
                      cfg.war_rate * dt, cfg.war_rate / (self.scale * rounds) * dt, self.scale, self._nbr8(own.shape),
                      best_p.ravel(), best_owner.ravel())
        flip = hits(self.rng, best_owner > 0, best_p)
        if not flip.any():
            return
        cells = np.flatnonzero(flip)
        losers, winners = own.flat[cells].copy(), best_owner.flat[cells]
        dead = pop.flat[cells] * cfg.conquest_loss
        pop.flat[cells] -= dead
        intensity = state.cells.get("intensity")
        if intensity is not None:          # fields and works damaged in the fighting
            intensity.flat[cells] *= 1 - cfg.conquest_intensity_loss
        self._deaths += float(dead.sum())
        own.flat[cells] = winners
        self._gain(winners)
        for a, b in zip(winners, losers):
            war = self.wars.get(self.pair_war.get((min(a, b), max(a, b))))
            if war is not None:
                side = 1 if a in war["attackers"] else -1
                war["net"] += side
                war["cells"] += 1
        for b in np.unique(losers):
            cap = records[b]["capital"]
            if own.flat[cap] != b:
                self._capital_falls(state, int(b), int(own.flat[cap]))
        self._patch_distances(state, flip)

    def _coarse_take(self, rate, push, open_defence, defence, capitals=None):
        """Chance a coarse cell falls this step. It is `scale` ~50 km cells deep: the front
        crosses open country first and then the defended core (river, walls, capital), so
        the time to take it is the sum of the two, as on the 800-px map. A capital falls
        when the front reaches its town, on average halfway through the open part."""
        q_open = rate / (1 + np.exp(np.clip(-3 * (push - open_defence), -50, 50)))
        q_core = rate / (1 + np.exp(np.clip(-3 * (push - defence), -50, 50)))
        depth = np.full(np.shape(push), self.scale - 1, np.float32)
        if capitals is not None:
            depth = np.where(capitals, (self.scale - 1) / 2, depth)
        return np.minimum(1 / (depth / np.maximum(q_open, 1e-12) + 1 / np.maximum(q_core, 1e-12)), 1.0)

    @staticmethod
    def _surrounded(own, owner):
        """How many of each cell's 8 neighbours belong to `owner` (an array of state ids).
        (Compiled; neighbours as `shift` sees them.)"""
        count = np.zeros(own.shape, np.float32)
        _surrounded_kernel(np.ascontiguousarray(own).ravel(), np.ascontiguousarray(owner).ravel(),
                           States._nbr8(own.shape), count.ravel())
        return count

    @staticmethod
    def _nbr8(shape):
        """Each cell's 8 neighbours (flat indices, DIRECTIONS8 order, as `shift` sees them)."""
        if shape not in _NEIGHBOURS8:
            h, w = shape
            index = np.arange(h * w).reshape(h, w)
            _NEIGHBOURS8[shape] = np.stack([shift(index, dy, dx).ravel() for dy, dx in DIRECTIONS8])
        return _NEIGHBOURS8[shape]

    def _capital_falls(self, state, loser, winner):
        records = state.tables["states"]
        own = state.cells["state"]
        lose, win = records[loser], records[winner]
        people_left = float(state.cells["population"][own == loser].sum())
        cells_left = int((own == loser).sum())
        # (a state founded since the last summary isn't in `people` yet: count its land now)
        winner_people = (float(self.people[winner]) if winner < len(self.people)
                         else float(state.cells["population"][own == winner].sum()))
        if cells_left == 0 or people_left < 0.3 * winner_people or cells_left < cells_for(8, self.scale):
            own[own == loser] = winner          # the whole state is taken
            self._end_state(state, loser, f"conquered by {win['title']}")
            self._patch_distances(state, own == winner)
            if self._notable(loser, winner):
                state.event("war", f"The {win['title']} conquers the {lose['title']}.",
                            winner=winner, loser=loser)
            return
        old = lose["capital_name"]
        cell = self._best_capital(state, loser)
        lose["capital"] = cell
        self._rec_version += 1
        lose["capital_name"] = self._place_name(state, cell) or lose["capital_name"]
        self.cohesion[loser] = max(0.02, self.cohesion[loser] - 0.15)
        gov = state.tables.get("government")
        if gov is not None:
            gov.crisis(int(loser), 1.0)
        rulers = state.tables.get("rulers_system")
        if rulers is not None:
            rulers.capital_falls(state, self, loser)
        self._distances(state, only=loser)
        for war in self.wars.values():
            if loser in war["attackers"] + war["defenders"]:
                war["capital_fell"] = True
        if self._notable(loser, winner):
            state.event("war", f"The {win['title']} takes {old}, capital of the {lose['title']}; "
                               f"its rulers flee to {lose['capital_name']}.", winner=winner, loser=loser)

    def _reseat(self, state):
        """A state whose capital has emptied (famine, plague, flight) and so gone back to no one
        moves its seat to its greatest place left, without the shock of a capital taken in war."""
        own = state.cells["state"]
        records = state.tables["states"]
        for sid in self.alive_ids():
            rec = records[sid]
            if own.flat[rec["capital"]] == sid or not (own == sid).any():
                continue
            cell = self._best_capital(state, sid)
            rec["capital"] = cell
            rec["capital_name"] = self._place_name(state, cell) or rec["capital_name"]
            self._rec_version += 1

    def _move_capitals(self, state):
        """Rulers weigh moving their seat to the best site of their realm (capital_* config)."""
        cfg = state.config
        own = state.cells["state"]
        flat = own.ravel()
        pop = state.cells["population"].ravel()
        size = state.cells.get("settlement")
        size = np.zeros(self.n) if size is None else size.ravel()
        trade = state.cells.get("trade")
        trade = np.zeros(self.n) if trade is None else trade.ravel()
        culture = state.cells.get("culture")
        culture = np.zeros(self.n, np.int64) if culture is None else culture.ravel()
        records = state.tables["states"]
        polity_recs = records
        water = (self.coast.ravel() | (self.river_side.ravel() > 0))
        defence = np.clip(self.defence.ravel(), 0, 1)
        seen = self.__dict__.setdefault("_cap_house", {})
        borders = None
        order = np.argsort(flat, kind="stable")
        bounds = np.searchsorted(flat[order], np.arange(len(records) + 1))
        for sid in list(self.alive_ids()):
            if sid >= len(self.people) or self.people[sid] < cfg.capital_min_people:
                continue
            rec = records[sid]
            if rec["kind"] == "chiefdom" or rec.get("nomadic"):
                continue
            house = rec.get("dynasty")
            new_house = sid in seen and seen[sid] != house
            seen[sid] = house
            moves = rec.get("capital_moves") or []
            if moves and state.year - moves[-1][0] < cfg.capital_move_years:
                continue
            cells = order[bounds[sid]:bounds[sid + 1]]
            cells = cells[pop[cells] > 0]
            if len(cells) < 4:
                continue
            cap = int(rec["capital"])
            pull = cfg.capital_share * self.people[sid] * np.sqrt(max(self.cohesion[sid], 0.0))
            unfed = size[cap] < cfg.capital_move_unfed_share * pull
            # The main threat: the strongest neighbour at least half our strength.
            if borders is None:
                borders = self._borders(state)
            rival, rp = 0, 0.5 * float(self.power[sid])
            for (a, b) in borders:
                o = b if a == sid else a if b == sid else 0
                if o and o < len(self.power) and self.power[o] > rp:
                    rival, rp = o, float(self.power[o])
            front = None
            if rival:
                m = np.zeros(self.n, bool)
                m[cells] = True
                g = own
                near = np.zeros(own.shape, bool)
                for dy, dx in DIRECTIONS4:
                    near |= shift(g, dy, dx) == rival
                fc = np.flatnonzero(near.ravel() & m)
                if len(fc):
                    front = fc[np.linspace(0, len(fc) - 1, min(len(fc), 100)).astype(int)]
            far = False
            if front is not None:
                far = great_circle_km(self.xyz[front], self.xyz[cap]).min() > cfg.capital_threat_km
            chance = cfg.capital_move_chance * (cfg.capital_move_new_house if new_house else 1.0) \
                * (cfg.capital_move_unfed if unfed else 1.0) * (cfg.capital_move_far_threat if far else 1.0)
            if self.rng.random() >= min(chance, 1.0):
                continue
            # Candidate sites: its towns, and busy places on the water among well-peopled land
            # (a new city must be fed: Baghdad, Constantinople - not an empty shore).
            towns = cells[size[cells] >= state.config.town_min]
            wet = cells[water[cells] & (trade[cells] >= cfg.trade_half) & (pop[cells] >= np.median(pop[cells]))]
            if len(wet) > 20:
                wet = wet[np.argsort(trade[wet])[-20:]]
            cand = np.unique(np.concatenate([towns[np.argsort(size[towns])[-30:]], wet, [cap]]))
            if len(cand) < 2:
                continue
            smax = max(float(size[cand].max()), 1.0)
            food = 0.4 * water[cand] + 0.3 * trade[cand] / (trade[cand] + cfg.trade_half) + 0.3 * size[cand] / smax
            sample = cells[np.linspace(0, len(cells) - 1, min(len(cells), 300)).astype(int)]
            wts = pop[sample] / max(pop[sample].sum(), 1.0)
            d = np.array([(great_circle_km(self.xyz[sample], self.xyz[c]) * wts).sum() for c in cand])
            centre = (d.max() - d) / max(d.max() - d.min(), 1e-9)
            if front is not None:
                dt_ = np.array([great_circle_km(self.xyz[front], self.xyz[c]).min() for c in cand])
                threat = np.clip(1 - dt_ / cfg.capital_threat_km, 0, 1)
            else:
                threat = np.zeros(len(cand))
            rc = self.ruler_culture[sid] if sid < len(self.ruler_culture) else 0
            home = (culture[cand] == rc).astype(float) if rc else np.ones(len(cand))
            score = (cfg.capital_site_food * food + cfg.capital_site_centre * centre + cfg.capital_site_threat * threat
                     + cfg.capital_site_defence * defence[cand] + cfg.capital_site_home * home)
            i = int(np.argmax(score))
            j = int(np.flatnonzero(cand == cap)[0])
            if cand[i] == cap or score[i] < score[j] + cfg.capital_move_margin:
                continue
            new = int(cand[i])
            old_name = rec["capital_name"]
            rec["capital"] = new
            name = self._place_name(state, new)
            if name is None:                      # a new seat: named for the nearest named place
                places = [p for p in (state.tables.get("settlements") or []) if p]
                if places:
                    r0, c0 = divmod(new, own.shape[1])
                    la0, lo0 = float(state.world.grid.lat[r0, c0]), float(state.world.grid.lon[r0, c0])
                    near = min(places, key=lambda p: (p["lat"] - la0) ** 2 + ((p["lon"] - lo0) * np.cos(np.radians(la0))) ** 2)
                    name = f"a new seat near {near['name']}"
            rec["capital_name"] = name or rec["capital_name"]
            rec.setdefault("capital_moves", []).append([state.year, cap, new])
            self.cohesion[sid] *= cfg.capital_move_cohesion
            self._rec_version += 1
            if self._notable(sid, sid):
                state.event("state", f"The {rec['title']} moves its capital from {old_name} to {rec['capital_name']}.",
                            state_id=sid)

    def _best_capital(self, state, sid):
        own = state.cells["state"]
        cells = np.flatnonzero(own == sid)
        size = state.cells.get("settlement")
        score = state.cells["population"].flat[cells] + (size.flat[cells] * 10 if size is not None else 0)
        return int(cells[np.argmax(score)])

    def _place_name(self, state, cell):
        places = state.tables.get("settlements") or []
        ids = state.cells.get("settlement_id")
        if ids is not None and 0 < ids.flat[cell] < len(places) and places[ids.flat[cell]]:
            return places[ids.flat[cell]]["name"]
        return None

    # ------------------------------------------------------------ decisions
    def _borders(self, state):
        """Pairs of neighbouring states: border length, each side's strength on it, and the
        people in each side's border cells (counted once per neighbouring cell across)."""
        own = state.cells["state"]
        # Mines within a few days' march of each border cell (what a war there could win).
        mines = state.cells.get("mines")
        if mines is not None and float(mines.max()) > 0:
            # ... the richest mine of the border cell's own state within `cede_km` of it.
            r = max(1, int(round(self.cfg.cede_km / state.world.grid.km_per_px)))
            near = np.where(own > 0, mines, 0).astype(np.float32)
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if (dy or dx) and dy * dy + dx * dx <= r * r:
                        near = np.maximum(near, np.where(shift(own, dy, dx) == own, shift(mines, dy, dx), 0))
        else:
            near = np.zeros(own.shape, np.float32)
        a_list, b_list, la, lb, pa, ma, mb = [], [], [], [], [], [], []
        for dy, dx in ((0, 1), (1, 0)):
            other = shift(own, dy, dx)
            m = (own > 0) & (other > 0) & (own != other)
            if m.any():
                a_list.append(own[m]); b_list.append(other[m])
                la.append(self.local[m]); lb.append(shift(self.local, dy, dx)[m])
                pa.append(self._edge_barrier(dy, dx)[m])
                ma.append(near[m]); mb.append(shift(near, dy, dx)[m])
        if a_list:
            k0 = np.unique(np.minimum(np.concatenate(a_list), np.concatenate(b_list)).astype(np.int64) * 65536
                           + np.maximum(np.concatenate(a_list), np.concatenate(b_list)).astype(np.int64))
            self._land_pairs = set(int(k) for k in k0)
        else:
            self._land_pairs = set()
        sea = self._sea_border_parts(state, own, near) if self.cfg.sea_rule else None
        if sea is not None:
            a_list.append(sea[0]); b_list.append(sea[1]); la.append(sea[2]); lb.append(sea[3])
            pa.append(sea[4]); ma.append(sea[5]); mb.append(sea[6])
        if not a_list:
            return {}
        a, b = np.concatenate(a_list).astype(np.int64), np.concatenate(b_list).astype(np.int64)
        la, lb = np.concatenate(la), np.concatenate(lb)
        pa = np.concatenate(pa)
        ma, mb = np.concatenate(ma), np.concatenate(mb)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        l_lo = np.where(a == lo, la, lb)
        l_hi = np.where(a == lo, lb, la)
        m_lo = np.where(a == lo, ma, mb)
        m_hi = np.where(a == lo, mb, ma)
        key = lo * 65536 + hi
        uniq, inv, count = np.unique(key, return_inverse=True, return_counts=True)
        s_lo = np.bincount(inv, weights=l_lo)
        s_hi = np.bincount(inv, weights=l_hi)
        bar = np.bincount(inv, weights=pa)
        g_lo = np.zeros(len(uniq)); np.maximum.at(g_lo, inv, m_lo)
        g_hi = np.zeros(len(uniq)); np.maximum.at(g_hi, inv, m_hi)
        return {(int(k // 65536), int(k % 65536)): (int(n), float(x), float(y), float(z), float(u), float(v))
                for k, n, x, y, z, u, v in zip(uniq, count, s_lo, s_hi, bar, g_lo, g_hi)}

    def _edge_barrier(self, dy, dx):
        """0..1 per cell: how much of a barrier its edge with the cell `shift(.., dy, dx)` is:
        hills on either side, a great river between them (one side on it, the other not: a
        border across a valley is no river line), or a steep rise between them."""
        cfg = self.cfg
        hills = np.maximum(self.hill_defence, shift(self.hill_defence, dy, dx))
        river = np.abs(self.river_defence - shift(self.river_defence, dy, dx))
        d = np.maximum(hills, river) / cfg.border_barrier_defence
        rise = np.abs(self.elev - shift(self.elev, dy, dx)) / cfg.border_barrier_rise_m
        return np.clip(np.maximum(d, rise), 0, 1).astype(np.float32)

    def _edges(self, state, n):
        """Per state: its outer edge (cell edges onto anything not its own), and how much of
        that edge is natural (sea counts in full, land edges by _edge_barrier)."""
        own = state.cells["state"]
        edges = np.zeros(n)
        natural = np.zeros(n)
        for dy, dx in DIRECTIONS4:
            other = shift(own, dy, dx)
            m = (own > 0) & (other != own)
            if not m.any():
                continue
            sea = shift(self.water, dy, dx)
            val = np.where(sea, 1.0, self._edge_barrier(dy, dx))
            edges += np.bincount(own[m], minlength=n)[:n]
            natural += np.bincount(own[m], weights=val[m], minlength=n)[:n]
        return edges, natural

    def _decide(self, state):
        cfg = state.config
        self._summary(state)              # include states founded this step
        borders = self._borders(state)
        self._spread_tactics(state, borders)
        records = state.tables["states"]
        families = {}
        cultures = state.tables.get("cultures") or []
        for sid in self.alive_ids():
            c = records[sid]["culture"]
            families[sid] = cultures[c]["family"] if c and c < len(cultures) and cultures[c] else -sid
        neighbours = {}
        for (a, b), (count, s_a, s_b, bar, mine_a, mine_b) in borders.items():
            neighbours.setdefault(a, []).append((b, count, s_a / max(s_b, 1e-9), bar, mine_b))
            neighbours.setdefault(b, []).append((a, count, s_b / max(s_a, 1e-9), bar, mine_a))
        # Metals a state uses but does not mine (copper for copper workers, tin for bronze).
        mining = state.tables.get("mining")
        worked = mining.worked(state, len(self.people)) if mining is not None else np.zeros(len(self.people), np.int64)
        from .mining import BIT as MINE_BIT
        uses = (np.where(self.knows["copper"] > 0, 1 << MINE_BIT["copper"], 0)
                | np.where(self.knows["bronze"] > 0, 1 << MINE_BIT["tin"], 0)).astype(np.int64)
        uses = np.concatenate([uses, np.zeros(max(0, len(worked) - len(uses)), np.int64)])[:len(worked)]
        lacks = uses & ~worked
        # Natural lands: who holds how much of each (people), and each state's natural edge.
        n_all = len(self.people)
        held, land_total = land_shares(self.lands, state.cells["state"], state.cells["population"])
        holds = {}                                   # state -> {land: share of the land's people}
        for (land, sid_), v in held.items():
            if sid_ and land_total[land] > 0:
                holds.setdefault(sid_, {})[land] = (v / land_total[land], v)
        edges, natural = self._edges(state, n_all)
        # Claims: who wants back land its realm (or the realm it succeeds) once ruled.
        own_flat = state.cells["state"].ravel()
        self.memory.update(own_flat.astype(np.int32), state.year, self.people, cfg)
        alive = set(self.alive_ids())
        writing = self.knows["writing"]
        written = {c: bool(c < len(writing) and writing[c] > 0) for c in alive}
        restore, restore_in, self._claimed, held_share, realm_total = self.memory.claims(
            own_flat, state.cells["population"].ravel(), state.year, records, alive, written, cfg)
        if cfg.unity_claims:
            self._unity_update(holds, land_total, state.year, cfg)
            self._unity_now = self._unity_claims(holds, records, alive, written, state.year, cfg)
            for k, (v, land) in self._unity_now.items():
                if v > restore.get(k, 0.0):
                    restore[k] = v
                    restore_in[k] = holds[k[1]][land][1]
        self._claim_now = restore
        self._restorations(state, held_share, realm_total)
        wars_of = {}
        for war in self.wars.values():
            for sid in war["attackers"] + war["defenders"]:
                wars_of[sid] = wars_of.get(sid, 0) + 1
        year = state.year
        # Famine refugees this step: who left each state, and who arrived in it.
        flight = state.tables.get("flight")
        n = len(self.people)
        if flight is not None:
            flat = state.cells["state"].ravel()
            left = np.bincount(flat, weights=flight[0].ravel(), minlength=n)[:n]
            came = np.bincount(flat, weights=flight[1].ravel(), minlength=n)[:n]
        else:
            left = came = np.zeros(n)
        religion = state.tables.get("religion")
        naming = state.tables.get("naming")
        rulers = state.tables.get("rulers_system")
        for sid, nbs in neighbours.items():
            if sid < len(self.overlord) and self.overlord[sid]:
                continue        # a vassal's wars are its overlord's
            if self.people[sid] < cfg.min_war_people:
                continue
            # Temper x eagerness: a young, unsated dynasty attacks readily, an old or busy one
            # rarely; chiefs raid more than they conquer.
            temper = float(self.aggression[sid] * self._eagerness(np.array([sid]))[0])
            if naming is not None:   # a martial people goes to war more readily
                temper *= 1 + cfg.trait_martial_war * (float(naming.trait_of("martial", [self.ruler_culture[sid]])[0]) - 0.5) * 2
            if self.chief[sid] if sid < len(self.chief) else False:
                temper *= cfg.chiefdom_war
            gov = state.tables.get("government")
            if gov is not None:      # councils, citizens and leagues are slower to war
                temper *= float(gov.restraint([sid])[0])
            rulers = state.tables.get("rulers_system")
            sit = Situation(id=sid, year=year, power=float(self.power[sid]), cohesion=float(self.cohesion[sid]),
                            aggression=temper, wars=wars_of.get(sid, 0),
                            diplomacy=float(rulers.factor("diplomacy", [sid], cfg.ruler_diplomacy)[0])
                            if rulers is not None else 1.0,
                            rep=float(self.reputation[sid]) if sid < len(self.reputation) else 0.0)
            mine = holds.get(sid, {})
            for other, count, ratio, bar, their_mines in nbs:
                pair = (min(sid, other), max(sid, other))
                if self._sea_only(pair):        # a war across the water looks as hard as it is
                    ratio = ratio / (1 + cfg.sea_defence) * float(np.sqrt(self._fleet_of(np.array([sid]))[0]))
                # The whole land: the largest share we hold of a land they also hold part of.
                claim, inside = 0.0, False
                for land, (theirs, people) in holds.get(other, {}).items():
                    ours = mine.get(land, (0.0, 0.0))[0]
                    if ours >= cfg.land_claim_from and theirs >= 0.02 and ours > claim:
                        claim = ours
                        inside = people >= cfg.land_inside * max(self.people[other], 1.0)
                # Natural borders: how open our border with them is, and how closed in their
                # other edges are (taking them would give us a defensible line).
                barrier = bar / max(count, 1)
                rest = edges[other] - count if other < n_all else 0
                closed = (natural[other] - bar) / rest if rest > 0 else 0.0
                sit.neighbours.append(Neighbour(
                    claim=claim, inside=inside, barrier=float(barrier), mines=float(their_mines),
                    restore=float(restore.get((sid, other), 0.0)),
                    restore_inside=bool(restore_in.get((sid, other), 0.0)
                                        >= cfg.land_inside * max(self.people[other], 1.0)),
                    lack=bool(sid < len(lacks) and other < len(worked) and lacks[sid] & worked[other]),
                    pull=float((1 - barrier) * np.clip(closed, 0, 1)),
                    id=other, border=count * self.scale, ratio=ratio, at_war=pair in self.pair_war,
                    truce=self.truces.get(pair, -1) > year,
                    allied=(self.alliances.get(pair, -1) > year and self.bound.get(other, (0, 0))[0] != sid) or bool(
                        other < len(self.overlord) and self.overlord[other] == sid),
                    their_wars=wars_of.get(other, 0), same_family=families.get(sid) == families.get(other),
                    threat=float(self.power[other] / max(self.power[sid], 1e-9)),
                    refugees=float(max(min(left[other], came[sid]), min(left[sid], came[other]))
                                   / max(min(self.people[sid], self.people[other]), 1.0)),
                    faith=religion.relation(sid, other) if religion is not None else 0,
                    vassal=bool(other < len(self.overlord) and self.overlord[other] > 0),
                    married=bool(rulers is not None and rulers.married(sid, other, year)),
                    owed=self.owed.get((sid, other), -1) > year,
                    restraint=self._restraint(sid, other, pair, rulers, religion, cfg)
                    if self.truces.get(pair, -1) > year else 1.0,
                    rep=float(self.reputation[other]) if other < len(self.reputation) else 0.0))
            for action, target in self.ai.decide(sit, cfg.decision_years):
                pair = (min(sid, target), max(sid, target))
                if action == "war" and pair not in self.pair_war:
                    self._declare(state, sid, target, self.ai.aims.get(target, "conquest"))
                elif action == "annex" and pair not in self.pair_war:
                    if self._sea_only(pair) or not self._kin(state, sid, target):
                        self._make_vassal(state, target, sid, "submits")
                    else:
                        self._submit(state, target, sid)
                elif action == "vassal" and pair not in self.pair_war:
                    self._make_vassal(state, target, sid, "submits")
                elif action == "ally" and pair not in self.pair_war:
                    self.alliances[pair] = year + int(self.rng.integers(40, 150))

    def _set_truce(self, state, pair, span, least=0):
        """A truce between `pair` for a term drawn from `span` (at least `least` years),
        remembering when it was sworn and how strong each side was then."""
        years = max(int(self.rng.integers(*span)), int(least))
        self.truces[pair] = max(self.truces.get(pair, -1) if least else -1, state.year + years)
        n = len(self.power)
        self.truce_info[pair] = {"year": state.year,
                                 "pa": float(self.power[pair[0]]) if pair[0] < n else 0.0,
                                 "pb": float(self.power[pair[1]]) if pair[1] < n else 0.0}

    def _restraint(self, sid, other, pair, rulers, religion, cfg):
        """How much a truce still holds `sid` back from war on `other` (1 = not at all, 0 =
        forbids): less under a new ruler, after a shift in strength, between differing faiths,
        and toward a state in bad standing; more within one universal faith."""
        if not cfg.truce_breakable:
            return 0.0
        if any(p["payer"] == sid and p["payee"] == other for p in self.payments):
            return 0.0                           # a payer refuses first
        r = cfg.truce_restraint
        info = self.truce_info.get(pair)
        if info is not None:
            since = rulers.since if rulers is not None else None
            if since is not None and max(since[sid] if sid < len(since) else 0,
                                         since[other] if other < len(since) else 0) > info["year"]:
                r *= cfg.truce_new_ruler
            p_s, p_o = (info["pa"], info["pb"]) if sid == pair[0] else (info["pb"], info["pa"])
            if p_s > 0 and p_o > 0 and max(sid, other) < len(self.power):
                now = self.power[sid] / max(self.power[other], 1e-9)
                r *= max(1.0, now / (p_s / p_o))
        if religion is not None:
            f = religion.relation(sid, other)
            r *= cfg.truce_faith_differ if f < 0 else (cfg.truce_faith_shared if f > 0 else 1.0)
        if other < len(self.reputation):
            r *= np.exp(-cfg.reputation_truce * min(self.reputation[other], 0.0))
        return float(min(r, 1.0))

    def _submit(self, state, weak, strong):
        """A small neighbour bows to an overwhelming power and is absorbed without war."""
        records = state.tables["states"]
        if records[weak]["ended"] is not None or records[strong]["ended"] is not None:
            return
        if any(weak in w["attackers"] + w["defenders"] for w in self.wars.values()):
            return
        own = state.cells["state"]
        mask = own == weak
        own[mask] = strong
        self._end_state(state, weak, f"submitted to the {records[strong]['title']}")
        self._patch_distances(state, mask)
        if self._notable(strong, weak) and self.people[weak] >= NOTABLE:
            state.event("state", f"The {records[weak]['title']} submits to the {records[strong]['title']}.",
                        state_id=strong, absorbed=weak)

    def _declare(self, state, attacker, defender, aim="conquest"):
        records = state.tables["states"]
        year = state.year
        allies = [s for s in self.alive_ids()
                  if s not in (attacker, defender)
                  and self.alliances.get((min(s, defender), max(s, defender)), -1) > year
                  and (min(s, attacker), max(s, attacker)) not in self.pair_war]
        # A vassal's overlord defends it; vassals fight in their overlord's wars.
        top = int(self.overlord[defender]) if defender < len(self.overlord) else 0
        if top and top != attacker and records[top]["ended"] is None and top not in allies:
            allies.append(top)
        side_a = [int(attacker)] + [int(v) for v in np.flatnonzero(self.overlord[:len(records)] == attacker)
                                    if records[v]["ended"] is None and v != defender]
        # ... and a beaten neighbour bound by a peace to fight in its victor's wars.
        side_a += [int(s) for s, (w, until) in self.bound.items() if w == attacker and until > year
                   and records[s]["ended"] is None and s != defender and s not in side_a]
        side_d = [int(defender)] + [int(s) for s in allies]
        side_d += [int(v) for d in list(side_d) for v in np.flatnonzero(self.overlord[:len(records)] == d)
                   if records[v]["ended"] is None and v not in side_a and v not in side_d]
        side_d = [int(defender)] + [x for x in side_d[1:] if x not in side_a and x != defender]
        side_a = [x for x in side_a if x not in side_d]
        war = {"id": len(state.tables["wars"]), "attackers": side_a,
               "defenders": side_d,
               "started": year, "ended": None, "outcome": None, "net": 0, "cells": 0,
               "capital_fell": False, "_weariness": 0.0, "battles": 0, "battles_won": 0, "_momentum": 0.0, "_score": 0.0,
               "claim": round(float(self._claim_now.get((attacker, defender), 0.0)), 3), "aim": aim, "terms": []}
        # Land that remembers the attacker's realm welcomes it back: its fronts push harder.
        war["_claim"] = state.config.claim_front * war["claim"]
        state.tables["wars"].append(war)
        self.wars[war["id"]] = war
        pair = (min(attacker, defender), max(attacker, defender))
        if self.truces.get(pair, -1) > year:     # a sworn truce broken: perjury, and a just cause for the wronged
            war["broke_truce"] = True
            self.truces.pop(pair, None)
            cfg = state.config
            self.cohesion[attacker] = max(0.02, self.cohesion[attacker] - cfg.truce_break_cohesion)
            self.reputation[attacker] -= cfg.reputation_break
            if self._notable(attacker, defender):
                state.event("war", f"The {records[attacker]['title']} breaks its truce with the "
                                   f"{records[defender]['title']}.", war=war["id"])
        for a in war["attackers"]:
            for d in war["defenders"]:
                self.pair_war[(min(a, d), max(a, d))] = war["id"]
        if self._notable(attacker, defender):
            names = [records[s]["name"] for s in allies[:3]]
            joined = ""
            if len(names) == 1:
                joined = f", whose ally {names[0]} joins in"
            elif names:
                joined = ", whose allies " + ", ".join(names[:-1]) + f" and {names[-1]} join in"
            state.event("war", f"The {records[attacker]['title']} goes to war against the "
                               f"{records[defender]['title']}{joined}.", war=war["id"])

    def _end_wars(self, state):
        cfg = state.config
        records = state.tables["states"]
        own = state.cells["state"]
        dt = self.every
        for wid in list(self.wars):
            war = self.wars[wid]
            sides = war["attackers"] + war["defenders"]
            alive = all(records[s]["ended"] is None for s in war["attackers"]) and \
                any(records[s]["ended"] is None for s in war["defenders"])
            pace = 1.0
            rulers = state.tables.get("rulers_system")
            if rulers is not None:
                a0, d0 = war["attackers"][0], war["defenders"][0]
                pace = (rulers.factor("martial", [a0], -0.5 * cfg.ruler_martial)[0]
                        * max(rulers.factor("diplomacy", [a0, d0], cfg.ruler_diplomacy)))
            war["_weariness"] += dt / cfg.war_years * pace
            if cfg.treasury:          # unpaid soldiers: a war led from an empty treasury ends sooner
                lead = (war["attackers"][0], war["defenders"][0])
                if any(s < len(self.revenue) and self.treasury[s] <= 0.01 * self.revenue[s]
                       and not (s < len(self.chief) and self.chief[s]) for s in lead):
                    war["_weariness"] += dt / cfg.war_years * cfg.treasury_broke_weariness
            chance = 1 - np.exp(-dt / cfg.war_years * war["_weariness"])
            if alive and not war["capital_fell"] and self.rng.random() >= chance:
                continue
            war["ended"] = state.year
            net = war["net"]
            # Where the fronts hardly moved, the battles set the terms: a beaten army leaves its
            # land open, and the beaten king treats (Narmer, Mentuhotep and Ahmose won Egypt
            # in the field; so did the Sumerian kings their rivals' cities).
            # So too where the front moved a little the same way (a narrow valley's front is a
            # district or two wide: its share of the loser's land never makes a clear win).
            score = war.get("_score", 0.0)
            if abs(score) >= cfg.battle_terms and net * score >= 0:
                net = net if net != 0 else (1 if score > 0 else -1)
                war["net"] = net
                war["battle_won"] = True        # won in the field: terms as for a clear win
                war["decisive"] = abs(score) >= cfg.battle_crush
            a, d = war["attackers"][0], war["defenders"][0]
            war["outcome"] = "attacker" if net > 0 else "defender" if net < 0 else "stalemate"
            for x in war["attackers"]:
                for s in war["defenders"]:
                    pair = (min(x, s), max(x, s))
                    self.pair_war.pop(pair, None)
                    self._set_truce(state, pair, cfg.truce_draw if cfg.truce_terms else cfg.truce_years)
            del self.wars[wid]
            if alive and net != 0:
                self._peace(state, war, a if net > 0 else d, d if net > 0 else a, abs(net))
                # Terms that gave something keep a longer peace (at least while an indemnity is paid).
                if cfg.truce_terms and set(war.get("terms") or []) & {"land", "indemnity", "tribute", "tolls"}:
                    least = cfg.indemnity_term if "indemnity" in war["terms"] else 0
                    for x in war["attackers"]:
                        for s in war["defenders"]:
                            self._set_truce(state, (min(x, s), max(x, s)), cfg.truce_won, least)
            if alive and war["cells"] > 0 and self._notable(a, d):
                ra, rd = records[a], records[d]
                if net > 0:
                    text = f"Peace: the {ra['title']} wins land from the {rd['title']}."
                elif net < 0:
                    text = f"Peace: the {rd['title']} beats off the {ra['title']} and wins land from it."
                else:
                    text = f"The war between the {ra['title']} and the {rd['title']} ends in a draw."
                state.event("war", text, war=wid)

    # --------------------------------------------------- administration
    def _distances(self, state, only=None):
        """Travel distance from every cell to its own state's capital (km, weighted by terrain)."""
        own = state.cells["state"].ravel()
        records = state.tables["states"]
        ids = [only] if only is not None else list(self.alive_ids())
        if not ids:
            return
        caps = [records[s]["capital"] for s in ids if own[records[s]["capital"]] == s]
        if not caps:
            return
        if only is None:
            sub = self._same_state_graph(own)
            dist = dijkstra(sub, directed=False, indices=caps, min_only=True)
            out = np.where(own > 0, dist, np.inf)
            self._overseas = (own.ravel() > 0) & ~np.isfinite(out.ravel())
            if state.config.sea_rule:
                out = self._sea_distances(state, own, sub, caps, out)
        else:
            cells = np.flatnonzero(own == only)
            g = self.graph[cells][:, cells]
            local = {int(c): i for i, c in enumerate(cells)}
            if records[only]["capital"] not in local:
                return
            d = dijkstra(g, directed=False, indices=local[records[only]["capital"]])
            out = state.cells["state_distance"].ravel().copy()
            out[cells] = d
        # Cut-off pockets (no land route to the capital): a long way, as the crow flies.
        lost = (own > 0) & ~np.isfinite(out)
        if lost.any():
            cap_xyz = self.xyz[np.array([records[s]["capital"] if records[s] else 0 for s in range(len(records))])]
            out[lost] = 2 * great_circle_km(self.xyz[lost], cap_xyz[own[lost]])
        state.cells["state_distance"] = out.reshape(state.shape).astype(np.float32)

    # ------------------------------------------------------ the sea as a highway
    def _sailing(self, state):
        tech = state.cells.get("tech")
        if tech is None:
            return np.zeros(self.n, bool)
        from ..tech import bit
        return (tech.ravel() & np.uint64(bit("sailing"))) != 0

    def _sea_distances(self, state, own, sub, caps, out):
        """Distance to the capital by land or by sea from the state's port (its coastal cell
        nearest the capital by land), whichever is shorter, for states whose port sails: the
        voyage as the crow flies x sea_rule_cost, then overland from where it lands."""
        cfg = state.config
        flat = own.ravel()
        coast = self.coast.ravel() & (flat > 0)
        cc = np.flatnonzero(coast & np.isfinite(out))
        if not len(cc):
            return out
        sc = flat[cc]
        order = np.lexsort((out[cc], sc))          # per state, its coastal cells nearest the capital first
        first = np.ones(len(order), bool)
        first[1:] = sc[order][1:] != sc[order][:-1]
        port_of = {int(s): int(c) for s, c in zip(sc[order][first], cc[order][first])}
        sailing = self._sailing(state)
        ports = np.array([port_of.get(int(s), -1) for s in range(int(flat.max()) + 1)], np.int64)
        allc = np.flatnonzero(coast)
        s_all = flat[allc]
        p = ports[s_all]
        ok = (p >= 0)
        ok[ok] &= sailing[p[ok]]
        if not ok.any():
            return out
        allc, p = allc[ok], p[ok]
        # The voyage along the sea lanes from the port (not as the crow flies across land).
        g_sea = getattr(self, "_sea_graph", None)
        if g_sea is None:
            return out
        voy = np.full(len(allc), np.inf)
        order2 = np.argsort(p, kind="stable")
        ps = p[order2]
        starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
        ends = np.r_[starts[1:], len(ps)]
        for a, b in zip(starts, ends):
            idx = order2[a:b]
            if b - a < 2:
                continue
            dd = dijkstra(g_sea, directed=False, indices=int(ps[a]), limit=cfg.sea_rule_km)
            voy[idx] = dd[allc[idx]]
        keep = np.isfinite(voy)
        if not keep.any():
            return out
        allc, p, voy = allc[keep], p[keep], voy[keep]
        d_sea = out[p] + voy * cfg.sea_rule_cost
        n = self.n
        caps = np.asarray(caps, np.int64)
        rows = np.concatenate([np.full(len(caps), n), np.full(len(allc), n)])
        cols = np.concatenate([caps, allc])
        data = np.concatenate([np.full(len(caps), 1e-6), np.maximum(d_sea, 1e-6)])
        s = sub.tocoo()
        g = coo_matrix((np.concatenate([s.data, data, data]),
                        (np.concatenate([s.row, rows, cols]), np.concatenate([s.col, cols, rows]))),
                       shape=(n + 1, n + 1)).tocsr()
        d = dijkstra(g, directed=False, indices=n)[:n]
        return np.where(flat > 0, np.minimum(out, d), np.inf)

    def _sea_links(self, state):
        """Who faces whom across the water (worked out each admin step): coastal districts of
        different states within sea_front_km of sailing of each other, and stateless peopled
        coasts within that of a state's sailing coast. The sea is crossed at the trade lanes'
        costs relative to coastal sailing (open water by seagoing ships x3, paddling x15)."""
        cfg = state.config
        self._sea_pairs = np.zeros((0, 2), np.int64)
        self._sea_free = np.zeros((0, 2), np.int64)
        trade = state.tables.get("trade")
        if trade is None:
            return
        own = state.cells["state"].ravel()
        pop = state.cells["population"].ravel()
        cost = trade._costs(state, state.cells.get("tech")) / max(cfg.sea_cost_sail, 1e-9)
        sea = trade.mask.ravel() & ~trade.land.ravel()
        cl = self.coast.ravel()
        ea, eb, km = trade.ea, trade.eb, trade.ekm
        both = sea[ea] & sea[eb]
        land_a = cl[ea] & sea[eb]
        land_b = sea[ea] & cl[eb]
        f = np.where(both, 0.5 * (np.maximum(cost[ea], 1) + np.maximum(cost[eb], 1)),
                     np.where(land_a, np.maximum(cost[eb], 1), np.maximum(cost[ea], 1)))
        keep = (both | land_a | land_b) & (f < 1e4)
        ea, eb, w = ea[keep], eb[keep], km[keep] * f[keep]
        both, land_a, land_b = both[keep], land_a[keep], land_b[keep]
        g = coo_matrix((np.concatenate([w, w]), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))),
                       shape=(self.n, self.n)).tocsr()
        self._sea_graph = g
        src_cells = np.flatnonzero(cl & (own > 0) & (pop > 0) & self._sailing(state))
        if not len(src_cells):
            return
        dist, _, src = dijkstra(g, directed=False, indices=src_cells, min_only=True,
                                return_predecessors=True, limit=cfg.sea_front_km)
        lim = cfg.sea_front_km
        pairs = []
        # Across open water between two states' sailing coasts.
        ok = both & np.isfinite(dist[ea]) & np.isfinite(dist[eb]) & (src[ea] >= 0) & (src[eb] >= 0)
        ok &= dist[ea] + w + dist[eb] <= lim
        ok &= own[np.maximum(src[ea], 0)] != own[np.maximum(src[eb], 0)]
        pairs.append(np.stack([src[ea][ok], src[eb][ok]], 1))
        # Onto any coast (sailing or not) a voyage from a state's sailing coast.
        for s_side, l_side, m in ((eb, ea, land_a), (ea, eb, land_b)):
            ok = m & np.isfinite(dist[s_side]) & (src[s_side] >= 0) & (dist[s_side] + w <= lim)
            sv, lv = src[s_side][ok], l_side[ok]
            o_s, o_l = own[np.maximum(sv, 0)], own[lv]
            hit = (o_l > 0) & (o_l != o_s)
            pairs.append(np.stack([sv[hit], lv[hit]], 1))
            free = (o_l == 0) & (pop[lv] > 0)
            if free.any():
                self._sea_free = np.concatenate([self._sea_free, np.stack([lv[free], sv[free]], 1)])
        p = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
        if len(p):
            p = np.unique(np.sort(p, 1), axis=0)
        self._sea_pairs = p
        if len(self._sea_free):
            self._sea_free = np.unique(self._sea_free, axis=0)

    def _sea_current(self, own):
        """Sea-front cell pairs whose two sides are (still) different states."""
        p = getattr(self, "_sea_pairs", None)
        if p is None or not len(p):
            return None
        flat = own.ravel()
        a, b = flat[p[:, 0]], flat[p[:, 1]]
        ok = (a > 0) & (b > 0) & (a != b)
        return p[ok] if ok.any() else None

    def _fleets(self, state):
        """Each state's fleet: the share (0..1) of its strength it can carry by sea (fleet_* config)."""
        cfg = state.config
        n = len(self.people)
        own = state.cells["state"].ravel()
        pop = state.cells["population"].ravel()
        wet = self.coast.ravel() & self._sailing(state) & (own > 0)
        naming = state.tables.get("naming")
        sea = naming.trait_cells(state, "seafaring").ravel() if naming is not None and hasattr(naming, "trait_cells") \
            else np.full(self.n, 0.5)
        sailors = np.bincount(own[wet], weights=pop[wet] * 2 * sea[wet], minlength=n)[:n]
        f = np.clip(cfg.fleet_sailors * sailors / np.maximum(self.people[:n], 1.0), 0, 1)
        if cfg.treasury and len(self.treasury) >= n and len(self.revenue) >= n:
            full = np.clip(self.treasury[:n] / np.maximum(cfg.treasury_cap_years * self.revenue[:n], 1e-9), 0, 1)
            f = f * (1 - cfg.fleet_money + cfg.fleet_money * full)
        self._fleet = f                    # (battle losses are already in its strength)

    def _fleet_of(self, sids):
        f = getattr(self, "_fleet", None)
        sids = np.asarray(sids, np.int64)
        if f is None:
            return np.ones(len(sids))
        ok = sids < len(f)
        return np.where(ok, f[np.where(ok, sids, 0)], 0.0)

    def _kin(self, state, a, b):
        """May `b` be taken in whole by `a` without war: one language family, or ruling houses
        married (submit_kin; always True when that is off)."""
        if not state.config.submit_kin:
            return True
        records = state.tables["states"]
        cultures = state.tables.get("cultures") or []
        def fam(s):
            c = records[s]["culture"] if records[s] else 0
            return cultures[c]["family"] if c and c < len(cultures) and cultures[c] else -s
        if fam(a) == fam(b):
            return True
        rulers = state.tables.get("rulers_system")
        return bool(rulers is not None and rulers.married(a, b, state.year))

    def _sea_only(self, pair):
        """True if two states touch only across the sea (no land border at the last count)."""
        if not self.cfg.sea_rule or self.cfg.sea_whole:
            return False
        lp = getattr(self, "_land_pairs", None)
        return lp is not None and (int(pair[0]) * 65536 + int(pair[1])) not in lp

    def _sea_border_parts(self, state, own, near):
        """Sea fronts as border parts for _borders (each pair counts sea_front_weight, the
        water a full barrier)."""
        p = self._sea_current(own)
        if p is None:
            return None
        flat, loc, mines = own.ravel(), self.local.ravel(), near.ravel()
        w = self.cfg.sea_front_weight
        keep = self.rng.random(len(p)) < w            # each pair counts sea_front_weight of a land edge
        p = p[keep]
        if not len(p):
            return None
        i, j = p[:, 0], p[:, 1]
        return (flat[i], flat[j], loc[i], loc[j], np.ones(len(p), np.float32), mines[i], mines[j])

    def _sea_fight(self, state, rounds=1):
        """At war across a sea front, coastal districts fall to fleets and landings."""
        if not self.wars:
            return
        own = state.cells["state"]
        p = self._sea_current(own)
        if p is None:
            return
        cfg = state.config
        dt = self.every / rounds
        flat, loc = own.ravel(), self.local.ravel()
        tgt, att = [], []
        for x, y in ((0, 1), (1, 0)):
            a, d = p[:, x], p[:, y]
            sa, sd = flat[a], flat[d]
            at_war = np.array([(min(u, v), max(u, v)) in self.pair_war for u, v in zip(sa, sd)], bool)
            if at_war.any():
                tgt.append(d[at_war]); att.append(a[at_war])
        if not tgt:
            return
        tgt, att = np.concatenate(tgt), np.concatenate(att)
        la, ld = loc[att] * np.sqrt(self._fleet_of(flat[att])), loc[tgt]
        share = la / np.maximum(la + ld * (1 + cfg.sea_defence), 1e-12)
        prob = 1 - np.exp(-cfg.sea_war_rate * 2 * share * dt)
        best = np.zeros(self.n); who = np.zeros(self.n, np.int64)
        order = np.argsort(prob)
        best[tgt[order]] = prob[order]; who[tgt[order]] = flat[att[order]]
        mask = np.zeros(self.n, bool); mask[tgt] = True
        flip = hits(self.rng, mask, best).reshape(own.shape)
        if not flip.any():
            return
        cells = np.flatnonzero(flip)
        losers, winners = flat[cells].copy(), who[cells]
        pop = state.cells["population"]
        dead = pop.flat[cells] * cfg.conquest_loss
        pop.flat[cells] -= dead
        self._deaths += float(dead.sum())
        flat[cells] = winners
        self._gain(winners)
        records = state.tables["states"]
        for a, b in zip(winners, losers):
            war = self.wars.get(self.pair_war.get((min(a, b), max(a, b))))
            if war is not None:
                war["net"] += 1 if a in war["attackers"] else -1
                war["cells"] += 1
        for b in np.unique(losers):
            cap = records[b]["capital"]
            if own.flat[cap] != b:
                self._capital_falls(state, int(b), int(own.flat[cap]))
        self._patch_distances(state, flip)

    def _sea_settle(self, state, rounds=1):
        """Seafaring states plant themselves on stateless coasts a voyage away (Phoenician
        and Greek colonies, Carthage's Spain, the Norse in the isles): by what the coast is
        worth and how much the state lives by the sea."""
        f = getattr(self, "_sea_free", None)
        if f is None or not len(f):
            return
        cfg = state.config
        own = state.cells["state"]
        flat = own.ravel()
        pop = state.cells["population"].ravel()
        v, s = f[:, 0], flat[f[:, 1]]
        n = len(self.people)
        # A state founded since the last _summary isn't counted yet, so what it lives by isn't
        # known: it settles nothing until it is (as in _absorb).
        ok = (flat[v] == 0) & (pop[v] > 0) & (s > 0) & (s < n)
        if not ok.any():
            return
        v, s = v[ok], s[ok]
        coastal = np.bincount(flat[self.coast.ravel()], weights=pop[self.coast.ravel()], minlength=n)[:n]
        share = np.clip(2 * coastal / np.maximum(self.people[:n], 1.0), 0, 1)
        worth = np.clip(self._creep(state).ravel()[v] / max(cfg.creep_pace, 1e-9), 0, 1)
        prob = 1 - np.exp(-cfg.sea_settle_rate * worth * share[s] * self.every / rounds)
        best = np.zeros(self.n); who = np.zeros(self.n, np.int64)
        order = np.argsort(prob)
        best[v[order]] = prob[order]; who[v[order]] = s[order]
        mask = np.zeros(self.n, bool); mask[v] = True
        take = hits(self.rng, mask, best).reshape(own.shape)
        if take.any():
            flat[take.ravel()] = who[take.ravel()]
            self._gain(who[take.ravel()])
            self._patch_distances(state, take)

    def _same_state_graph(self, own):
        a, b = self.edges
        same = (own[a] == own[b]) & (own[a] > 0)
        data = np.asarray(self.graph[a[same], b[same]], dtype=np.float64).ravel() if same.any() else np.zeros(0)
        return coo_matrix((np.concatenate([data, data]), (np.concatenate([a[same], b[same]]),
                                                         np.concatenate([b[same], a[same]]))),
                          shape=(self.n, self.n)).tocsr()

    def _patch_distances(self, state, changed):
        """Newly gained cells: distance through their nearest cell of the same state."""
        own = state.cells["state"]
        dist = state.cells["state_distance"]
        best = np.full(own.shape, np.inf, np.float32)
        step = (state.world.grid.km_per_px * self.cost).astype(np.float32)
        for dy, dx in DIRECTIONS4:
            same = shift(own, dy, dx) == own
            best = np.where(changed & same, np.minimum(best, shift(dist, dy, dx) + step), best)
        if state.config.sea_rule and not np.isfinite(best[changed]).all():
            # Gained overseas: as far as the sea voyage from the capital, until the next count.
            cells = np.flatnonzero(changed.ravel() & ~np.isfinite(best.ravel()))
            records = state.tables["states"]
            caps = np.array([records[s]["capital"] for s in own.ravel()[cells]], np.int64)
            far = great_circle_km(self.xyz[cells], self.xyz[caps]) * state.config.sea_rule_cost * 2
            best.ravel()[cells] = far
        dist[changed] = np.where(np.isfinite(best[changed]), best[changed], 1e5)

    def _admin(self, state):
        cfg = state.config
        records = state.tables["states"]
        self._tidy(state)
        if cfg.sea_rule:
            self._sea_links(state)
            self._fleets(state)
        if cfg.capital_moves:
            self._move_capitals(state)
        self._distances(state)
        self._summary(state)
        self._secessions(state)
        self._steppe_breakaways(state)
        self._collapses(state)
        self._fall_back(state)
        self._summary(state)
        n = len(records)
        cult = state.cells.get("culture")
        ruled_by_own = None
        if cult is not None:
            own = state.cells["state"]
            match = cult == self.ruler_culture[own]
            ruled_by_own = np.bincount(own.ravel(), weights=(state.cells["population"] * match).ravel(),
                                       minlength=n)
        # Whom each state rules: other peoples (each 10%+ of its people), other language
        # families, vassals and realms in union.
        others, fams = self._peoples_ruled(state, n)
        subjects = np.bincount(self.overlord[1:n], minlength=n)[:n] if n > 1 else np.zeros(n, np.int64)
        realm = self.people[:n].copy()
        vs = np.flatnonzero(self.overlord[:n] > 0)
        if len(vs):
            np.add.at(realm, self.overlord[vs], self.people[vs])
        size = state.cells.get("settlement")
        # Each state's biggest town: where power sits (a chiefdom's first seat may be a
        # village while a city grows elsewhere in its land, as on the Mesopotamian plain).
        biggest = np.zeros(n)
        if size is not None:
            np.maximum.at(biggest, state.cells["state"].ravel(), size.ravel().astype(np.float64))
        if cfg.kingdom_tiers:   # a kingdom: three tiers of rule above the village, among ranked people
            centres = self._centres(state, n, self._lookups(n)[0])
            ranked = np.bincount(state.cells["state"].ravel(), weights=(state.cells["population"]
                                 * state.cells["ranking"]).ravel(), minlength=n)[:n]
            rank = ranked / np.maximum(self.people[:n], 1e-9)
        for sid in range(1, n):
            rec = records[sid]
            if rec is None or rec["ended"] is not None:
                continue
            if self.cell_count[sid] == 0:
                self._end_state(state, sid, rec["fate"] or "absorbed by its neighbours")
                continue
            people = float(self.people[sid])
            if people > rec["peak_people"]:
                rec["peak_people"], rec["peak_cells"], rec["peak_year"] = round(people), int(self.cell_count[sid]), state.year
            own_share = ruled_by_own[sid] / max(people, 1e-9) if ruled_by_own is not None else 1.0
            cap_size = max(float(size.flat[rec["capital"]]), float(biggest[sid])) if size is not None else 0.0
            kind = rec["kind"]
            # Promotions at the thresholds; demotions only well below them (no flickering).
            officials = self.knows["bureaucracy"][sid] > 0 if sid < len(self.knows["bureaucracy"]) else False
            # An empire rules others (other peoples or families, or many vassals), is big and
            # rules through officials; a big realm of one people stays a kingdom.
            # (Peoples here are fine-grained, near dialects: a kingdom of one language holds
            # several; ruling mostly others, another family or many vassals is what counts.)
            rules = ((own_share < cfg.empire_own_share and others[sid] >= cfg.empire_peoples) or fams[sid] >= 2
                     or subjects[sid] >= cfg.empire_subjects)
            still = own_share < cfg.empire_keep_share or fams[sid] >= 2 or subjects[sid] >= 1
            if officials and realm[sid] >= cfg.empire_min_people and rules:
                kind = "empire"
            elif kind == "empire" and realm[sid] >= cfg.empire_min_people * cfg.empire_keep and still:
                pass
            elif people >= cfg.kingdom_people and (
                    (centres[sid] >= cfg.kingdom_centres and rank[sid] >= cfg.kingdom_rank) if cfg.kingdom_tiers
                    else (cap_size >= cfg.kingdom_capital_min or people >= 2 * cfg.kingdom_people
                          or rec.get("nomadic"))):     # a steppe realm needs no city
                kind = "kingdom"
            elif kind in ("kingdom", "empire") and people >= cfg.kingdom_people / 2:
                kind = "kingdom"
            elif self.cell_count[sid] <= cells_for(3, self.scale) and cap_size >= 5000:
                kind = "city-state"
            else:
                kind = "chiefdom"
            if kind != rec["kind"]:
                self._new_kind(state, sid, kind)
        self._largest_event(state)

    def _fallen_empires(self, state):
        """An empire that loses most of its realm (lands conquered, vassals gone) is no empire
        from then on, not at the next review: Assyria after Nineveh fell in 612 BCE. It
        drops to a kingdom (or a chiefdom if too small even for that); the next review
        settles the rest."""
        cfg = state.config
        n = min(len(self.records), len(self.people))
        if n <= 1:
            return
        keep = cfg.empire_min_people * cfg.empire_keep
        ov = self.overlord[:n]
        for sid in self.alive_ids():
            rec = self.records[sid]
            if sid >= n or rec["kind"] != "empire":
                continue
            realm = float(self.people[sid]) + float(self.people[:n][ov == sid].sum())
            if realm < keep:
                self._new_kind(state, sid, "kingdom" if self.people[sid] >= cfg.kingdom_people / 2 else "chiefdom")

    def _peoples_ruled(self, state, n):
        """By state: how many other peoples (cultures) and language families each make up at
        least empire_people_share of its people."""
        others, fams = np.zeros(n, np.int64), np.zeros(n, np.int64)
        cult = state.cells.get("culture")
        if cult is None or n <= 1:
            return others, fams
        cfg = state.config
        own = state.cells["state"].ravel()
        c = cult.ravel()
        pop = state.cells["population"].ravel()
        sel = (own > 0) & (pop > 0)
        families = self._family_lookup(state)
        nc = max(int(c.max()) + 1, len(families))
        for codes, ruler_code, out, distinct in ((c, self.ruler_culture, others, True),
                                                 (families[np.minimum(c, len(families) - 1)],
                                                  families[np.minimum(self.ruler_culture, len(families) - 1)], fams, False)):
            key = own[sel].astype(np.int64) * nc + codes[sel]
            keys, inv = np.unique(key, return_inverse=True)
            w = np.bincount(inv, weights=pop[sel])
            s_of, k_of = keys // nc, keys % nc
            ok = (s_of < n) & (w >= cfg.empire_people_share * np.maximum(self.people[np.minimum(s_of, n - 1)], 1e-9))
            if distinct:
                ok &= k_of != ruler_code[np.minimum(s_of, len(ruler_code) - 1)]
            np.add.at(out, s_of[ok], 1)
        return others, fams

    def _new_kind(self, state, sid, kind):
        rec = state.tables["states"][sid]
        old = rec["title"]
        if kind == "empire" and rec.get("empire_from") is None:
            rec["empire_from"] = state.year
        if rec["kind"] == "empire" and kind != "empire":
            rec["empire_to"] = state.year
        rec["kind"] = kind
        self._rec_version += 1
        self.retitle(state, sid)
        rec.setdefault("kinds", []).append([state.year, kind])
        if kind == "kingdom" and not self._first_kingdom:
            self._first_kingdom = True
            state.event("state", f"The {rec['title']}, ruled from {rec['capital_name']}, is the world's first kingdom.",
                        state_id=sid)
        elif kind == "empire":
            first = "" if self._first_empire else " the world's first empire,"
            self._first_empire = True
            state.event("state", f"The {old} becomes the {rec['title']},{first} ruling "
                                 f"{_people(self.people[sid])}.", state_id=sid)

    def retitle(self, state, sid):
        """A state's title from its kind and government (systems/government.py)."""
        rec = state.tables["states"][sid]
        gov = state.tables.get("government")
        herd = bool(gov.herders[sid]) if gov is not None and sid < len(gov.herders) else False
        rec["title"] = title_of(rec["kind"], rec.get("government"), rec["name"], herd)

    def _largest_event(self, state):
        alive = list(self.alive_ids())
        if not alive:
            return
        top = max(alive, key=lambda s: self.people[s])
        if (top != self._largest and self.people[top] >= 1e6
                and state.year - self._largest_year >= state.config.largest_state_event_years):
            self._largest, self._largest_year = top, state.year
            rec = state.tables["states"][top]
            state.event("state", f"The {rec['title']} is now the largest state in the world, "
                                 f"ruling {_people(self.people[top])}.", state_id=top)

    def _end_state(self, state, sid, fate):
        rulers = state.tables.get("rulers_system")
        if rulers is not None:
            rulers.state_ends(state, sid)
        rec = state.tables["states"][sid]
        if rec["ended"] is None:
            rec["ended"] = state.year
            rec["fate"] = fate
            if rec["kind"] == "empire" and rec.get("empire_to") is None:
                rec["empire_to"] = state.year
        for pair in [p for p in self.pair_war if sid in p]:
            war = self.wars.get(self.pair_war[pair])
            if war is not None:
                war["capital_fell"] = True
        if sid < len(self.overlord):
            for v in np.flatnonzero(self.overlord == sid):
                self._free(state, int(v), None)
            if self.overlord[sid]:
                self.overlord[sid] = 0

    def _tidy(self, state):
        """Enclaves surrounded by one state join it, and tiny statelets (a cell or two, not a
        real city-state) are swallowed by their strongest neighbour."""
        cfg = state.config
        own = state.cells["state"]
        records = state.tables["states"]
        surround = np.zeros_like(own)
        count = np.zeros(own.shape, np.int8)
        for dy, dx in DIRECTIONS4:
            nb = shift(own, dy, dx)
            same = (nb > 0) & (nb != own)
            first = same & (surround == 0)
            surround = np.where(first, nb, surround)
            count += same & (nb == surround)
        enclave = hits(self.rng, (own > 0) & (count >= 3), cfg.enclave_absorb)
        capitals = np.zeros(own.shape, bool)
        for sid in self.alive_ids():
            capitals.flat[records[sid]["capital"]] = True
        enclave &= ~capitals
        if enclave.any():
            own[enclave] = surround[enclave]
        n = len(records)
        cells = np.bincount(own.ravel(), minlength=n)
        size = state.cells.get("settlement")
        for sid in list(self.alive_ids()):
            rec = records[sid]
            if not 0 < cells[sid] <= cells_for(2, self.scale) or (size is not None and size.flat[rec["capital"]] >= 10_000):
                continue
            if self.rng.random() >= cfg.statelet_absorb:
                continue
            mask = own == sid
            best, best_power = 0, 0.0
            for dy, dx in DIRECTIONS4:
                nb = shift(own, dy, dx)[mask]
                for other in np.unique(nb[(nb > 0) & (nb != sid)]):
                    p = self.power[other] if other < len(self.power) else 0
                    if p > best_power:
                        best, best_power = int(other), p
            if best and best_power > 3 * (self.power[sid] if sid < len(self.power) else 0):
                own[mask] = best
                self._end_state(state, sid, f"absorbed by the {records[best]['title']}")

    def _fall_back(self, state):
        """Chiefdoms whose chiefs have lost their hold dissolve back into villages (they rise
        and fall within a few generations); weak states lose poor land beyond their reach,
        which goes back to governing itself."""
        cfg = state.config
        own = state.cells["state"]
        records = state.tables["states"]
        self._summary(state)             # include states born in this check
        for sid in list(self.alive_ids()):
            if self.chief[sid] and self.cohesion[sid] < cfg.chiefdom_dissolve:
                own[own == sid] = 0
                self._end_state(state, sid, "dissolved")
        dist = state.cells["state_distance"]
        beyond = np.where(np.isfinite(dist), dist, 1e6) / np.maximum(self.reach[own], 1) - 1
        weak = 1 - self.cohesion[own]
        poor = self.worth < cfg.fallback_worth
        capitals = np.zeros(own.shape, bool)
        for sid in self.alive_ids():
            capitals.flat[records[sid]["capital"]] = True
        hazard = cfg.admin_years / cfg.fallback_years * np.clip(beyond, 0, 2) * weak
        drop = hits(self.rng, (own > 0) & poor & ~capitals, 1 - np.exp(-hazard))
        if drop.any():
            own[drop] = 0

    # --------------------------------------------------------- secessions
    def _collapses(self, state):
        """A big state whose cohesion has run out falls apart at once: it keeps its heartland,
        and its other provinces go their own ways as a few successor states, each around one
        of its great towns (as empires broke up into kingdoms)."""
        cfg = state.config
        own = state.cells["state"]
        records = state.tables["states"]
        size = state.cells.get("settlement")
        pop = state.cells["population"].ravel()
        for sid in list(self.alive_ids()):
            if (sid >= len(self.cell_count) or self.cell_count[sid] < cells_for(cfg.collapse_min_cells, self.scale)
                    or self.cohesion[sid] >= cfg.collapse_cohesion):
                continue
            cells = np.flatnonzero(own.ravel() == sid)
            # Poor outlying land goes back to governing itself; the rest splits among successors.
            freed = cells[(self.worth.ravel()[cells] < cfg.fallback_worth) & (cells != records[sid]["capital"])]
            own.ravel()[freed] = 0
            cells = np.setdiff1d(cells, freed)
            if not len(cells):
                continue
            score = pop[cells] + (size.ravel()[cells] * 10 if size is not None else 0)
            # The heartland holds: the old state keeps the land nearest its capital (or, if it
            # has been lost, its greatest town left) up to `collapse_keep` of its people, as
            # the Zhou kings kept their royal domain, the Abbasids Iraq, the Thebans Upper Egypt.
            capital = int(records[sid]["capital"])
            if not np.isin(capital, cells):
                capital = int(cells[np.argmax(score)])
            sub = self.graph[cells][:, cells]
            local = {int(c): i for i, c in enumerate(cells)}
            far = dijkstra(sub, directed=False, indices=local[capital])
            # (provinces cut off from it, overseas or beyond others' land, are not heartland)
            near = np.flatnonzero(np.isfinite(far))
            order = near[np.argsort(far[near], kind="stable")]
            held = np.cumsum(pop[cells][order])
            n_keep = int(np.searchsorted(held, cfg.collapse_keep * pop[cells].sum())) + 1
            keep = np.zeros(len(cells), bool)
            keep[order[:n_keep]] = True
            rest = cells[~keep]
            if not len(rest):
                continue
            # The rest splits among a few successors (1-4), each around a great town far from
            # the others and from the old capital.
            k = int(np.clip(len(rest) * self.scale ** 2 / cfg.collapse_cells_per_successor, 1, cfg.collapse_max_successors))
            r_score = pop[rest] + (size.ravel()[rest] * 10 if size is not None else 0)
            gap = great_circle_km(self.xyz[rest], self.xyz[capital])
            seeds = []
            for _ in range(k):
                pick = rest[np.argmax(r_score * gap)] if (gap > 0).any() else None
                if pick is None or (seeds and gap[rest == pick][0] < 250):
                    break
                seeds.append(int(pick))
                gap = np.minimum(gap, great_circle_km(self.xyz[rest], self.xyz[pick]))
            if not seeds:
                continue
            sub = self.graph[rest][:, rest]
            local = {int(c): i for i, c in enumerate(rest)}
            dist, _, src = dijkstra(sub, directed=False, indices=[local[s] for s in seeds],
                                    min_only=True, return_predecessors=True)
            cult = state.cells.get("culture")
            born = []
            for seed in seeds:
                part = rest[(src == local[seed]) & np.isfinite(dist)]
                if len(part) == 0:
                    continue
                culture = int(np.argmax(np.bincount(cult.ravel()[part], weights=pop[part]))) if cult is not None else 0
                new = self._found(state, seed, 0, culture=culture, parent=sid, cells=part,
                                  cohesion=self.rng.uniform(0.5, 0.8))
                if new is None:
                    break
                if pop[part].sum() >= 2 * cfg.kingdom_people:
                    rec = records[new]
                    rec["kind"] = "kingdom"
                    self.retitle(state, new)
                    rec["kinds"] = [[state.year, "kingdom"]]
                    self._rec_version += 1
                pair = (min(sid, new), max(sid, new))
                self._set_truce(state, pair, cfg.truce_breakaway if cfg.truce_terms else cfg.truce_years)
                born.append(new)
            # Stray pockets with no route to any seat stay with the old state.
            self.cohesion[sid] = self.rng.uniform(0.35, 0.55)
            rec = records[sid]
            rec["collapses"] = rec.get("collapses", 0) + 1
            if born and (self._notable(sid, sid) or len(born) >= 3):
                names = [records[b]["name"] for b in born[:4]]
                state.event("state", f"The {rec['title']} falls apart: {', '.join(names)}"
                                     f"{' and others' if len(born) > 4 else ''} go their own way.",
                            state_id=sid, successors=born)
            self._distances(state, only=sid)

    def _steppe_breakaways(self, state):
        """Herders on open steppe, ruled by a farming state from far off, break away as a
        nomad confederation: farmers' armies could beat the riders but not hold the grass
        (Kievan Rus never held the steppe; the Han and Tang ruled it only briefly, through
        its own chiefs) until forts and guns (Russia and the Qing, after ~1700)."""
        cfg = state.config
        farming = state.tables.get("farming")
        if cfg.steppe_breakaway_years <= 0 or farming is None or getattr(farming, "raid_open", None) is None:
            return
        from scipy.ndimage import uniform_filter
        own = state.cells["state"]
        mode = state.cells["subsistence"]
        pop = state.cells["population"]
        records = state.tables["states"]
        nomadic = np.array([r is not None and bool(r.get("nomadic")) for r in records], bool)
        grass = (mode == HERDING) & (farming.raid_open >= cfg.steppe_open) & (own > 0) & ~nomadic[own] & (pop > 0)
        if not grass.any():
            return
        min_rebel = max(cells_for(cfg.min_rebel_cells, self.scale), cells_for(2, self.scale) + 1)
        # Herders' country: within steppe_hold_km, herders hold most of the settled land (a
        # farming state's river towns and forts dotted over the steppe don't make it theirs;
        # counted by land, not heads: farmers live ten times as thick).
        r = max(1, int(round(cfg.steppe_hold_km / state.world.grid.km_per_px)))
        size = 2 * r + 1
        herd = uniform_filter(((mode == HERDING) & (pop > 0)).astype(np.float32), size=size, mode=("nearest", "wrap"))
        settled = uniform_filter((pop > 0).astype(np.float32), size=size, mode=("nearest", "wrap"))
        far = grass & (herd >= cfg.steppe_herd_land * np.maximum(settled, 1e-6))
        if not far.any():
            return
        flat_own, flat_far = own.ravel(), far.ravel()
        a, b = self.edges
        keep = flat_far[a] & flat_far[b] & (flat_own[a] == flat_own[b])
        g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(self.n, self.n))
        _, comp = connected_components(g, directed=False)
        idx = np.flatnonzero(flat_far)
        labels, inverse, counts = np.unique(comp[idx], return_inverse=True, return_counts=True)
        chance = 1 - np.exp(-cfg.admin_years / cfg.steppe_breakaway_years)
        cult = state.cells.get("culture")
        fpop = pop.ravel()
        for k in np.flatnonzero(counts >= min_rebel):
            cells = idx[inverse == k]
            sid = int(flat_own[cells[0]])
            if (sid >= len(self.cell_count) or records[sid]["ended"] is not None
                    or self.cell_count[sid] - len(cells) < 1):
                continue
            if self.rng.random() >= chance:
                continue
            capital = int(cells[np.argmax(fpop[cells])])
            culture = int(np.argmax(np.bincount(cult.ravel()[cells], weights=fpop[cells]))) if cult is not None else None
            new = self._found(state, capital, 0, culture=culture, parent=sid, cells=cells, cohesion=0.8)
            if new is None:
                return
            rec = records[new]
            rec["nomadic"] = True
            if fpop[cells].sum() >= 2 * cfg.kingdom_people:
                rec["kind"] = "kingdom"
                self.retitle(state, new)
                rec["kinds"] = [[state.year, "kingdom"]]
            self._rec_version += 1
            pair = (min(sid, new), max(sid, new))
            self._set_truce(state, pair, cfg.truce_breakaway if cfg.truce_terms else cfg.truce_years)
            if fpop[cells].sum() >= NOTABLE / 3:
                state.event("state", f"The herders of the steppe around {rec['capital_name']} throw off the rule of the "
                                     f"{records[sid]['title']} as the {rec['title']}.", state_id=new, parent=sid)

    def _secessions(self, state):
        """Distant provinces, above all of other peoples, break away from weak states."""
        cfg = state.config
        own = state.cells["state"]
        cult = state.cells.get("culture")
        if cult is None or not (own > 0).any():
            return
        records = state.tables["states"]
        dist = state.cells["state_distance"]
        reach = self.reach[own]
        families = self._family_lookup(state)
        ruler = self.ruler_culture[own]
        gap = np.where(cult == ruler, 0.0, np.where(families[cult] == families[ruler], cfg.related_gap,
                                                    cfg.foreign_gap))
        sep = (np.where(np.isfinite(dist), dist, 1e6) / np.maximum(reach, 1) + gap) * (1.5 - self.cohesion[own])
        sep = sep - cfg.law_loyalty * self.knows["law"][own]          # written law: fewer revolts
        gov = state.tables.get("government")
        if gov is not None:                                            # a league's members leave readily
            sep = sep * gov.by_state([1, 1, 1, 1, 1, 1, cfg.gov_confed_secede], len(records))[own]
        # (never so small that the new state counts as a statelet, on coarse maps too)
        min_rebel = max(cells_for(cfg.min_rebel_cells, self.scale), cells_for(2, self.scale) + 1)
        restless = (own > 0) & (sep > cfg.secession_threshold) & (self.cell_count[own] >= min_rebel * 2)
        if not restless.any():
            return
        flat_own = own.ravel()
        flat_rest = restless.ravel()
        a, b = self.edges
        keep = flat_rest[a] & flat_rest[b] & (flat_own[a] == flat_own[b])
        g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(self.n, self.n))
        _, comp = connected_components(g, directed=False)
        idx = np.flatnonzero(flat_rest)
        labels, inverse, counts = np.unique(comp[idx], return_inverse=True, return_counts=True)
        p_years = cfg.admin_years / cfg.rebellion_years
        pop = state.cells["population"].ravel()
        for k in np.flatnonzero(counts >= min_rebel):
            cells = idx[inverse == k]
            sid = int(flat_own[cells[0]])
            if records[sid]["ended"] is not None or self.cell_count[sid] - len(cells) < 1:
                continue
            strength = float(sep.ravel()[cells].mean())
            if self.rng.random() >= 1 - np.exp(-p_years * strength):
                continue
            size = state.cells.get("settlement")
            score = pop[cells] + (size.ravel()[cells] * 10 if size is not None else 0)
            capital = int(cells[np.argmax(score)])
            local = np.bincount(cult.ravel()[cells], weights=pop[cells])
            culture = int(np.argmax(local))
            new = self._found(state, capital, 0, culture=culture, parent=sid, cells=cells,
                              cohesion=min(1.0, self.cohesion[sid] + 0.35))
            if new is None:
                return
            if pop[cells].sum() >= 2 * cfg.kingdom_people:    # a big province breaks away as a kingdom
                rec = records[new]
                rec["kind"] = "kingdom"
                self.retitle(state, new)
                rec["kinds"] = [[state.year, "kingdom"]]
                self._rec_version += 1
            pair = (min(sid, new), max(sid, new))
            self._set_truce(state, pair, cfg.truce_breakaway if cfg.truce_terms else cfg.truce_years)
            if self._notable(sid, sid) or pop[cells].sum() >= max(NOTABLE, self._world_people * self._notable_share) / 3:
                rec = records[new]
                state.event("state", f"The lands around {rec['capital_name']} break away from the "
                                     f"{records[sid]['title']} as the {rec['title']}.", state_id=new, parent=sid)

    # ------------------------------------------------------------- helpers
    def alive_ids(self):
        """Ids of the states that haven't ended, in order. A state never comes back once ended,
        so only those alive at the last call, and the ones founded since, are looked at."""
        recs = self.records
        seen, live = getattr(self, "_live", (1, ()))
        if seen > len(recs) or getattr(self, "_live_of", None) is not recs:
            seen, live = 1, ()
            self._live_of = recs
        live = [s for s in live if recs[s]["ended"] is None]
        live += [s for s in range(seen, len(recs)) if recs[s] is not None and recs[s]["ended"] is None]
        self._live = (len(recs), live)
        return (s for s in live if recs[s]["ended"] is None)      # one may end while the caller goes on

    def _notable(self, a, b):
        """Worth a line in the chronicle: a big state (in absolute terms and in its world)."""
        bar = max(NOTABLE, self._world_people * self._notable_share)
        n = len(self.people)                 # a state founded since the last summary counts as small
        return (a < n and self.people[a] >= bar) or (b < n and self.people[b] >= bar)

    # ----------------------------------------------------------------- stats
    def _stats(self, state):
        own = state.cells["state"]
        pop = state.cells["population"]
        total = max(float(pop.sum()), 1e-9)
        records = state.tables["states"]
        alive = [s for s in self.alive_ids() if s < len(self.cell_count) and self.cell_count[s] > 0]
        people = self.people if len(self.people) == len(records) else np.bincount(own.ravel(), weights=pop.ravel(), minlength=len(records))
        vassals = {}                         # people in each overlord's vassals
        for v in alive:
            if v < len(self.overlord) and self.overlord[v] > 0:
                over = int(self.overlord[v])
                vassals[over] = vassals.get(over, 0) + people[v]
        state.stats.update({
            "states": len(alive),
            "kingdoms": sum(1 for s in alive if records[s]["kind"] in ("kingdom", "empire")),
            "empires": sum(1 for s in alive if records[s]["kind"] == "empire"),
            "people_in_states": float(pop[own > 0].sum() / total),
            "largest_state_share": float(max((people[s] for s in alive), default=0) / total),
            "largest_realm_share": float(max((people[s] + vassals.get(s, 0) for s in alive
                                              if s >= len(self.overlord) or self.overlord[s] == 0), default=0) / total),
            "vassals": int(sum(1 for s in alive if s < len(self.overlord) and self.overlord[s] > 0)),
            "tributaries": sum(1 for p in self.payments if p["kind"] == "tribute"),
            "indemnities": sum(1 for p in self.payments if p["kind"] == "indemnity"),
            "wars": len(self.wars),
            "wars_started": len(state.tables["wars"]),
            "war_deaths_per_year": self._deaths / self.every,
        })


def _people(n):
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.1f} million people"
    return f"{round(n, -3):,.0f} people"
