"""Cultures and languages: who people are, what they speak, and how that changes.

At year 0 the land people reached long ago is a patchwork of many small cultures (old
homelands are the most diverse), grouped into a few dozen language families; lands
reached late are more uniform. Each culture speaks its own language, a daughter of its
family's proto-language, and has a generated name.

Every step:
  arrivals      newly settled cells take the culture planned for them at year 0 (late
                settlement) or that of their strongest neighbour
  expansion     when farming or herding reaches foragers, the newcomers often bring their
                culture too (demic spread, like the Bantu or early Indo-European
                expansions); otherwise the locals adopt farming and keep their own
  assimilation  strong neighbours (dense, farming or herding, with towns) slowly absorb
                weaker ones; small enclaves surrounded by one culture are absorbed fastest

Every `culture_check_years`:
  splits        a culture spread too wide for its people to stay in touch splits in two
                (along natural barriers); a piece cut off by sea or other peoples
                becomes its own culture after a while. The new culture's language is a
                daughter of the old one: regular sound changes and some new words.
  extinction    cultures left with no people end
  traits        each culture's six traits (0..1, 0.5 ordinary) drift toward what its people's
                life rewards, slowly, so a trait outlasts what made it (Rome stays martial
                after its frontier wars are won): see TRAITS and `_drift_traits`. Daughter
                cultures start from their parent's. Other systems read them through
                `trait_of` / `trait_cells` (states, rulers, trade, technology, religion).
"""
import colorsys

import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from worldgen.generator import distance_to

from .geo import shift
from worldgen.noise import Perlin3, fbm

from ..core.rng import draws_at, hits
from ..core.simulation import System
from ..names import Language
from .geo import (DIRECTIONS4, cell_scale, cells_for, rounds_for, ShelfSource, cell_area_km2, cell_graph, great_circle_km, land_now,
                  nearest_seed, spaced_sample, subgraph)
from .population import FARMING, FORAGING, HERDING, TRAVEL, _by_biome

MAX_CULTURES = 65_000          # the culture layer is uint16
# martial: war and armies; mercantile: trade through its towns; seafaring: sea links cheap
# (low: overland routes cheap instead); centralised: cohesion and reach; pious: holds its
# faith; open: takes up neighbours' technology and faiths.
TRAITS = ("martial", "mercantile", "seafaring", "centralised", "pious", "open")


class Cultures(System):
    name = "cultures"

    def __init__(self):
        self.every = None

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.scale = cell_scale(state.world, cfg)
        self.rng = state.rng.get("cultures")
        self.name_rng = state.rng.get("names")
        h, w = world.ocean.shape
        self.n = h * w
        self.area = cell_area_km2(world)
        self.km_per_px = world.grid.km_per_px
        self.xyz = np.stack(world.grid.xyz, axis=-1).reshape(-1, 3)
        # Travel effort between cells: the biome, slope and some local noise (so borders
        # follow ridges and rough country rather than straight lines).
        shelf = ShelfSource(world)
        travel = shelf.fill(_by_biome(world.biome, TRAVEL, 1.5), world)
        slope = shelf.fill(world.slope_m_per_km.astype(np.float32), world)
        noise = np.exp(1.1 * fbm(Perlin3(world.cfg.seed * 7919 + state.seed * 131 + 4242), world.grid.xyz, 9, 5))
        cost = (travel * (1 + slope / 10) * noise).astype(np.float64)
        # Great rivers carry people, goods and speech along them, whatever the land beside
        # (the Nile through the desert): one people along a valley, not two (culture_river_travel).
        if cfg.culture_river_travel > 0:
            from worldgen.hydrology import cell_river_flow
            boats = (cell_river_flow(world) > cfg.river_travel_flow) & ~world.ocean
            cost = np.where(boats, np.minimum(cost, cfg.culture_river_travel), cost)
        ever_land = land_now(world, cfg.glacial_sea_level_m) | (~world.ocean & ~world.lake)
        self.graph, self.edges = cell_graph(world, cost, ever_land)

        state.add_layer("culture", np.uint16, record="changes")
        state.tables["cultures"] = [None]       # id 0 = nobody
        state.tables["languages"] = self.language_table = []
        state.saved_tables.update({"cultures", "languages"})
        state.tables["naming"] = self           # other systems name things through the cultures
        self.langs = []                         # Language objects, by language id
        self.traits = np.full((64, len(TRAITS)), 0.5)   # by culture id
        self._trait_noted = set()               # (culture, trait) already in the chronicle
        self.used_names = set()
        self._prev_mode = state.cells["subsistence"].copy()
        self._initial_cultures(state)
        self._stats(state)

    def _initial_cultures(self, state):
        cfg = state.config
        arrival = state.cells["arrival_year"].ravel()
        reach = np.isfinite(arrival)
        pop = state.cells["population"].ravel()
        area = self.area.ravel()
        forage = state.cells["forager_capacity"].ravel()
        span = max(state.year - cfg.out_of_homeland_year, 1)
        depth = np.where(reach, np.clip((state.year - np.where(reach, arrival, 0)) / span, 0, 1), 0)
        area_mkm2 = float(area[reach].sum()) / 1e6

        # Language families: a few large regions, more of them in long-settled lands.
        n_fam = max(1, round(area_mkm2 * cfg.families_per_mkm2))
        fam_seeds = spaced_sample(self.rng, np.where(reach, area * (0.3 + depth), 0), n_fam,
                                  self.xyz, cfg.family_min_km)
        family = nearest_seed(self.graph, fam_seeds, self.n)
        family = np.where(reach, family, -1)
        family, fam_seeds = self._cover_unreached(family, reach, fam_seeds, pop, join_km=600)

        # Cultures: many more, small where people are many and settlement is old.
        n_cul = max(len(fam_seeds), round(area_mkm2 * cfg.cultures_per_mkm2))
        dens = forage / np.maximum(area, 1e-6)
        rel = np.sqrt(dens / max(np.median(dens[reach]) if reach.any() else 1, 1e-9))
        cul_seeds = spaced_sample(self.rng, np.where(reach, area * (0.4 + 1.6 * depth) * rel, 0), n_cul,
                                  self.xyz, cfg.culture_seed_min_km)
        cul_seeds = list(dict.fromkeys(fam_seeds + cul_seeds))   # every family has at least one
        same_family = subgraph(self.graph, self.edges, lambda a, b: (family[a] == family[b]) & (family[a] >= 0))
        label = nearest_seed(same_family, cul_seeds, self.n)
        label = np.where(reach, label, -1)
        label, cul_seeds = self._cover_unreached(label, reach, cul_seeds, pop, join_km=0)

        # Name them: one proto-language per family, each culture speaks a daughter of it.
        protos = {}
        planned = np.zeros(self.n, np.int32)
        fam_hues = {}
        for i, seed_cell in enumerate(cul_seeds):
            f = int(family[seed_cell])
            if f not in protos:
                protos[f] = self._new_language(None)
                fam_hues[f] = (len(fam_hues) * 0.618034 + self.rng.random() * 0.1) % 1
            cid = self._new_culture(state, protos[f], seed_cell, parent=None,
                                    hue=fam_hues[f] + self.rng.uniform(-0.06, 0.06))
            planned[label == i] = cid
        # Family names come from their most populous culture.
        tally = np.bincount(planned, weights=pop, minlength=len(state.tables["cultures"]))
        for f, proto in protos.items():
            members = [c for c in state.tables["cultures"][1:] if c["family"] == proto.id]
            best = max(members, key=lambda c: tally[c["id"]])
            proto.name = best["name"]
            state.tables["languages"][proto.id]["name"] = f"Proto-{best['name']}"
            state.tables["languages"][proto.id]["family_name"] = f"{best['name']} languages"
        self.planned = planned.reshape(state.shape)
        state.cells["culture"][:] = np.where(state.cells["population"] > 0, self.planned, 0)

    def _cover_unreached(self, label, reach, seeds, pop, join_km):
        """Reached cells no seed could reach overland (islands): join a nearby region, or
        found a new one in each piece."""
        missing = reach & (label < 0)
        if not missing.any():
            return label, seeds
        shape = self.area.shape
        if join_km > 0:
            dist, iy, ix = distance_to((label >= 0).reshape(shape))
            near = (dist.ravel() * self._kpp() <= join_km) & missing
            src = (iy * shape[1] + ix).ravel()
            label = label.copy()
            label[near] = label[src[near]]
            missing = reach & (label < 0)
        if missing.any():
            only = subgraph(self.graph, self.edges, lambda a, b: missing[a] & missing[b])
            n_comp, comp = connected_components(only, directed=False)
            seeds = list(seeds)
            for k in np.unique(comp[missing]):
                cells = np.flatnonzero(missing & (comp == k))
                seed_cell = int(cells[np.argmax(pop[cells] + 1e-3)])
                label[cells] = len(seeds)
                seeds.append(seed_cell)
        return label, seeds

    def _kpp(self):
        return self.km_per_px

    # -------------------------------------------------------------- entities
    def _new_language(self, parent):
        """A new language (a proto-language if no parent), recorded in the languages table
        (row = language id)."""
        lang = Language(len(self.langs), seed=int(self.rng.integers(2 ** 31)), parent=parent, rng=self.rng)
        self.langs.append(lang)
        self.language_table.append(lang.to_dict())
        return lang

    def _new_culture(self, state, family_lang, seed_cell, parent, hue=None, colour=None, year=None):
        cultures = state.tables["cultures"]
        if len(cultures) >= MAX_CULTURES:
            return None
        lang = self._new_language(family_lang)
        name = self._unique(lambda: lang.people_name(self.name_rng))
        lang.name = name
        self.language_table[lang.id]["name"] = name
        if colour is None:
            colour = colorsys.hsv_to_rgb(hue % 1, self.rng.uniform(0.45, 0.85), self.rng.uniform(0.62, 0.95))
        r, c = divmod(int(seed_cell), self.area.shape[1])
        cid = len(cultures)
        if cid >= len(self.traits):
            self.traits = np.concatenate([self.traits, np.full((cid + 256 - len(self.traits), len(TRAITS)), 0.5)])
        cfg = state.config
        if parent is not None and parent < len(self.traits):
            t = self.traits[parent] + self.rng.normal(0, cfg.trait_split_noise, len(TRAITS))
        else:
            t = 0.5 + self.rng.normal(0, cfg.trait_start_spread, len(TRAITS))
        self.traits[cid] = np.clip(t, 0.02, 0.98)
        cultures.append({
            "id": cid, "name": name, "language": lang.id, "family": lang.family,
            "parent": parent, "founded": state.year if year is None else year, "ended": None,
            "colour": [round(float(v), 3) for v in colour], "origin": [r, c],
            "peak_population": 0.0,
            "traits": {k: round(float(v), 2) for k, v in zip(TRAITS, self.traits[cid])},
        })
        return cid

    def _unique(self, make):
        for _ in range(30):
            name = make()
            if name not in self.used_names:
                break
        self.used_names.add(name)
        return name

    def language_of(self, state, culture_id):
        """The Language object a culture speaks (for naming places)."""
        rec = state.tables["cultures"][int(culture_id)]
        return self.langs[rec["language"]] if rec else None

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        dt = self.every
        rng = self.rng
        cult = state.cells["culture"]
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        people = pop > 0
        cult[~people] = 0

        strength = self._strength(state)
        # Newly settled cells.
        new = people & (cult == 0)
        if new.any():
            best_c, _, _ = _strongest_neighbour(cult, strength, new)
            take = np.where(self.planned > 0, self.planned, best_c)
            cult[new] = take[new]

        # Farming or herding arriving among foragers: often the newcomers' culture too.
        converted = (self._prev_mode == FORAGING) & (mode >= HERDING)
        if converted.any():
            farmer_strength = np.where(mode >= HERDING, strength, 0)
            best_c, _, _ = _strongest_neighbour(cult, farmer_strength, converted)
            take = hits(rng, converted & (best_c > 0), cfg.farmers_replace)
            cult[take] = best_c[take]
        self._prev_mode = mode.copy()

        # Assimilation by stronger neighbours; enclaves absorbed (fronts move as many km at
        # any map size: more rounds on fine maps).
        rounds = rounds_for(self.scale)
        for _ in range(rounds):
            best_c, best_s, count = _strongest_neighbour(cult, strength, people, different=True)
            # Pressure to give way: how much stronger the strongest neighbouring culture is,
            # plus being surrounded by it (compiled, only where it can happen).
            chance = np.zeros(cult.shape)
            _assimilation_chance(best_c.ravel(), best_s.ravel(), strength.ravel(), count.ravel(),
                                 people.ravel(), cfg.assimilation_rate, cfg.cohesion_rate,
                                 self.scale * rounds, dt, chance.ravel())
            # A people sharing the newcomers' faith gives way more readily (systems/religion.py).
            religion = state.tables.get("religion")
            if religion is not None and cfg.faith_assimilation > 0 and len(religion.culture_faith) > int(best_c.max()):
                cf = religion.culture_faith[best_c]
                chance *= np.where((best_c > 0) & (cf > 0) & (state.cells["faith"] == cf), 1 + cfg.faith_assimilation, 1.0)
            flip = hits(rng, people & (best_c > 0), chance)
            cult[flip] = best_c[flip]

        if (state.year - getattr(self, "_last_check", -10 ** 9)) >= cfg.culture_check_years:
            years = state.year - getattr(self, "_last_check", state.year)
            self._last_check = state.year
            if years > 0 and cfg.speech_rule:
                self._rule(state, years)
            self._splits(state)
            if years > 0:
                self._drift_traits(state, years)
        self._stats(state)

    def _strength(self, state):
        """How strongly each cell's culture holds and spreads: people per km2, raised for
        herders and farmers (organisation, prestige) and for towns."""
        cfg = state.config
        pop = state.cells["population"]
        mode = state.cells["subsistence"]
        prestige = np.array([0, cfg.forager_prestige, cfg.herder_prestige, cfg.farmer_prestige], np.float32)
        town = state.cells.get("settlement")
        polity = state.tables.get("polity")
        own = state.cells.get("state")
        ruled = polity is not None and own is not None and len(polity.ruler_culture) > int(own.max())
        out = np.empty(pop.shape)
        _strength_kernel(pop.ravel(), np.ascontiguousarray(mode).ravel(), self.area.ravel(), prestige,
                         town.ravel() if town is not None else np.zeros(1, np.float32), town is not None,
                         own.ravel() if ruled else np.zeros(1, np.uint16),
                         polity.ruler_culture if ruled else np.zeros(1, np.int64), ruled,
                         state.cells["culture"].ravel(), cfg.ruling_prestige, out.ravel())
        return out

    # ---------------------------------------------------------------- splits
    def _splits(self, state):
        cfg = state.config
        cult = state.cells["culture"].ravel()
        pop = state.cells["population"].ravel()
        mode = state.cells["subsistence"].ravel()
        records = state.tables["cultures"]
        n_ids = len(records)
        alive_cells = cult > 0
        counts = np.bincount(cult, minlength=n_ids)
        people = np.bincount(cult, weights=pop, minlength=n_ids)

        # Endings, and peaks.
        for cid in range(1, n_ids):
            rec = records[cid]
            if rec["ended"] is None:
                if counts[cid] == 0 and rec.get("_seen"):
                    rec["ended"] = state.year
                    if rec["peak_population"] > 50_000:
                        state.event("culture", f"The {rec['name']} are no more: their last communities "
                                               f"have merged into neighbouring peoples.", culture=cid)
                elif counts[cid] > 0:
                    rec["_seen"] = True
                    rec["peak_population"] = max(rec["peak_population"], round(float(people[cid])))

        # Too wide to hold together: split along the easiest line between core and edge.
        w = np.where(alive_cells, pop + 1e-3, 0)
        centre = np.zeros((n_ids, 3))
        for k in range(3):
            centre[:, k] = np.bincount(cult, weights=w * self.xyz[:, k], minlength=n_ids)
        norm = np.linalg.norm(centre, axis=1, keepdims=True)
        centre = centre / np.maximum(norm, 1e-12)
        idx = np.flatnonzero(alive_cells)
        dist = great_circle_km(self.xyz[idx], centre[cult[idx]])
        reach = np.zeros(n_ids)
        np.maximum.at(reach, cult[idx], dist)
        herders = np.bincount(cult, weights=np.where(mode == HERDING, pop, 0), minlength=n_ids)
        limit = cfg.culture_radius_km * (1 + herders / np.maximum(people, 1e-9))
        if cfg.speech_rule:
            hold = getattr(self, "_hold_cells", None)
            river = getattr(self, "_river_cells", None)
            if river is not None:
                on = np.bincount(cult, weights=pop * river, minlength=n_ids)
                limit = limit * (1 + cfg.culture_river_reach * on / np.maximum(people, 1e-9))
            if hold is not None:
                held = np.bincount(cult, weights=pop * hold, minlength=n_ids)
                limit = limit * (1 + cfg.culture_rule_reach * held / np.maximum(people, 1e-9))
        p_split = 1 - np.exp(-cfg.culture_check_years / cfg.culture_split_years)
        wide = np.flatnonzero((reach > limit) & (counts >= cells_for(6, self.scale)))
        for cid in wide:
            if self.rng.random() < p_split:
                cells = idx[cult[idx] == cid]
                d = dist[cult[idx] == cid]
                self._split_wide(state, int(cid), cells, d, pop)

        # Pieces cut off from the rest of their people.
        cult = state.cells["culture"].ravel()
        a, b = self.edges
        same = (cult[a] == cult[b]) & (cult[a] > 0)
        g = coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(self.n, self.n))
        _, comp = connected_components(g, directed=False)
        idx = np.flatnonzero(cult > 0)
        if not len(idx):
            return
        key = cult[idx].astype(np.int64) * (self.n + 1) + comp[idx]
        uniq, inverse, size = np.unique(key, return_inverse=True, return_counts=True)
        piece_cult = uniq // (self.n + 1)
        # The biggest piece of each culture is its homeland; others may break away.
        order = np.lexsort((-size, piece_cult))
        main = np.zeros(len(uniq), bool)
        first = np.ones(len(order), bool)
        first[1:] = piece_cult[order][1:] != piece_cult[order][:-1]
        main[order[first]] = True
        p_iso = 1 - np.exp(-cfg.culture_check_years / cfg.isolation_split_years)
        for k in np.flatnonzero(~main & (size >= cells_for(cfg.min_culture_cells, self.scale))):
            if self.rng.random() < p_iso:
                cells = idx[inverse == k]
                self._break_away(state, int(piece_cult[k]), cells, pop)

    def _rule(self, state, years):
        """Speech under rule: the court's speech may shift to its subjects'; cohesive, lettered
        states pull subject speech toward the court's; sister speeches merge (speech_* config)."""
        cfg = state.config
        polity = state.tables.get("polity")
        own_l = state.cells.get("state")
        self._hold_cells = self._river_cells = None
        if polity is None or own_l is None:
            return
        n = len(polity.records)
        if len(polity.ruler_culture) < n or len(polity.cohesion) < n:
            return
        from ..tech import bit
        cult = state.cells["culture"].ravel()
        pop = state.cells["population"].ravel().astype(np.float64)
        own = own_l.ravel().astype(np.int64)
        records = state.tables["cultures"]
        fam = np.array([r["family"] if r else -1 for r in records], np.int64)
        rc = polity.ruler_culture
        tech = state.cells.get("tech")
        writing = ((tech.ravel() & np.uint64(bit("writing"))) != 0) if tech is not None else np.zeros(self.n, bool)
        roads = ((tech.ravel() & np.uint64(bit("roads"))) != 0) if tech is not None else np.zeros(self.n, bool)
        rs = getattr(polity, "river_side", None)
        river = (rs.ravel() > 0) if rs is not None else np.zeros(self.n, bool)
        size = state.cells.get("settlement")
        town = (size.ravel() >= cfg.town_min) if size is not None else np.zeros(self.n, bool)
        religion = state.tables.get("religion")
        cell_faith = state.cells.get("faith")
        coh = np.clip((polity.cohesion[:n] - cfg.speech_cohesion_from)
                      / max(cfg.speech_cohesion_full - cfg.speech_cohesion_from, 1e-9), 0, 1)
        coh[0] = 0
        m = (own > 0) & (own < n) & (cult > 0) & (pop > 0)
        K = np.int64(len(records) + 1)
        key = own[m] * K + cult[m]
        uniq, inv = np.unique(key, return_inverse=True)
        w = np.bincount(inv, weights=pop[m])
        wl = np.bincount(inv, weights=pop[m] * writing[m])
        s_of, c_of = uniq // K, uniq % K
        tot = np.bincount(own[m], weights=pop[m], minlength=n)[:n]
        lookup = {(int(s), int(c)): i for i, (s, c) in enumerate(zip(s_of, c_of))}
        # The court's speech.
        order = np.lexsort((-w, s_of))
        first = np.ones(len(order), bool)
        first[1:] = s_of[order][1:] != s_of[order][:-1]
        for i in order[first]:
            s, maj = int(s_of[i]), int(c_of[i])
            r = int(rc[s])
            if tot[s] < cfg.court_min_people or maj == r or not polity.records[s] or polity.records[s]["ended"] is not None:
                continue
            j = lookup.get((s, r))
            share = w[j] / tot[s] if j is not None else 0.0
            if share >= cfg.court_shift_share:
                continue
            lit_r = wl[j] / max(w[j], 1e-9) if j is not None else 0.0
            lit_m = wl[i] / max(w[i], 1e-9)
            f = 1.0 if lit_m >= lit_r - 0.1 else cfg.court_shift_literate
            if religion is not None and len(religion.culture_faith) > maj and len(religion.state_faith) > s \
                    and religion.culture_faith[maj] == religion.state_faith[s] and religion.state_faith[s] > 0:
                f *= 1 + cfg.faith_assimilation
            if self.rng.random() < 1 - np.exp(-years * f / cfg.court_shift_years):
                old = records[r]["name"] if r and records[r] else None
                rc[s] = maj
                polity.records[s]["culture"] = maj
                polity._rec_version += 1
                if tot[s] >= 1e6 and old:
                    state.event("culture", f"The court of the {polity.records[s]['title']} has taken up the speech "
                                           f"of the {records[maj]['name']}, leaving that of the {old}.",
                                state_id=s, culture=maj)
        # Pull toward the court's speech.
        r_cell = np.where(own < n, rc[np.minimum(own, n - 1)], 0)
        r_cell = np.where(own > 0, r_cell, 0)
        r_share = np.zeros(n); r_lit = np.zeros(n)
        for s in np.flatnonzero(tot > 0):
            j = lookup.get((int(s), int(rc[s])))
            if j is not None:
                r_share[s] = w[j] / tot[s]
                r_lit[s] = wl[j] / max(w[j], 1e-9)
        sc = np.minimum(own, n - 1)
        pull = np.where(own > 0, coh[sc], 0.0) * (0.25 + 0.75 * writing) * (1 + cfg.speech_contact * (roads | river | town))
        self._hold_cells = pull * (own > 0)
        self._river_cells = river.astype(np.float64)
        subj = m & (r_cell > 0) & (cult != r_cell)
        if subj.any():
            same = fam[cult] == fam[np.minimum(r_cell, len(fam) - 1)]
            half = np.where(same, cfg.speech_converge_years, cfg.speech_shift_years)
            f = np.where(same, 1.0, np.clip(r_share[sc] / cfg.speech_settlers, 0.2, 1.0) * (0.3 + 0.7 * r_lit[sc]))
            if religion is not None and cell_faith is not None and len(religion.state_faith) >= n:
                sf = religion.state_faith[sc]
                f = f * np.where((sf > 0) & (cell_faith.ravel() == sf), 1 + cfg.faith_assimilation, 1.0)
            rate = np.log(2) / half * pull * f
            flip = subj & (self.rng.random(self.n) < 1 - np.exp(-rate * years))
            cult[flip] = r_cell[flip]
        # Sister speeches merge: under one cohesive state, a lesser speech beside a greater one of
        # its family (not the court's: that pull is above).
        big = {}
        for s, c, ww in zip(s_of, c_of, w):
            k = (int(s), int(fam[c]))
            if ww > big.get(k, (0, 0.0))[1]:
                big[k] = (int(c), float(ww))
        sis = m & (cult != r_cell)
        if sis.any():
            cells = np.flatnonzero(sis)
            target = np.array([big.get((int(own[x]), int(fam[cult[x]])), (0, 0))[0] for x in cells], np.int64)
            ok = (target > 0) & (target != cult[cells])
            cells, target = cells[ok], target[ok]
            if len(cells):
                rate = np.log(2) / cfg.speech_merge_years * pull[cells]
                go = self.rng.random(len(cells)) < 1 - np.exp(-rate * years)
                cult[cells[go]] = target[go]

    def _split_wide(self, state, cid, cells, dist, pop):
        core = cells[np.argmin(dist)]
        far_pool = cells[dist >= 0.75 * dist.max()]
        weights = pop[far_pool] + 1e-3
        far = int(self.rng.choice(far_pool, p=weights / weights.sum()))
        sub = self.graph[cells][:, cells]
        local = {int(c): i for i, c in enumerate(cells)}
        _, _, src = dijkstra(sub, directed=False, indices=[local[int(core)], local[far]],
                             min_only=True, return_predecessors=True)
        new_cells = cells[src == local[far]]
        if 0 < len(new_cells) < len(cells):
            self._break_away(state, cid, new_cells, pop, seed_cell=far, reason="spread")

    def _break_away(self, state, cid, cells, pop, seed_cell=None, reason="cut_off"):
        records = state.tables["cultures"]
        parent = records[cid]
        lang = self.langs[parent["language"]]
        if seed_cell is None:
            seed_cell = int(cells[np.argmax(pop[cells])])
        h, s, v = colorsys.rgb_to_hsv(*parent["colour"])
        colour = colorsys.hsv_to_rgb((h + self.rng.uniform(-0.05, 0.05)) % 1,
                                     np.clip(s + self.rng.uniform(-0.2, 0.2), 0.35, 0.95),
                                     np.clip(v + self.rng.uniform(-0.2, 0.2), 0.5, 0.98))
        new = self._new_culture(state, lang, seed_cell, parent=cid, colour=colour)
        if new is None:
            return
        state.cells["culture"].ravel()[cells] = new
        people = float(pop[cells].sum())
        records[new]["peak_population"] = round(people)
        if people > 30_000:
            r, c = divmod(int(seed_cell), self.area.shape[1])
            lat, lon = float(state.world.grid.lat[r, c]), float(state.world.grid.lon[r, c])
            why = " have grown apart from" if reason == "spread" else ", long cut off, have become a people apart from"
            state.event("culture", f"The {records[new]['name']}{why} the {parent['name']}; "
                                   f"their speech is now a language of its own.", culture=new, parent=cid,
                        lat=lat, lon=lon)

    # ---------------------------------------------------------------- traits
    def trait_of(self, name, cultures):
        """A trait (0..1) of culture ids `cultures` (0.5 for nobody or unknown)."""
        cultures = np.asarray(cultures)
        col = TRAITS.index(name)
        ok = (cultures > 0) & (cultures < len(self.traits))
        return np.where(ok, self.traits[np.where(ok, cultures, 0), col], 0.5)

    def trait_cells(self, state, name):
        """A trait per map cell, by the culture living there."""
        return self.trait_of(name, state.cells["culture"])

    def _drift_traits(self, state, years):
        """Each culture's traits move toward what its people's life rewards (see TRAITS)."""
        cfg = state.config
        cult = state.cells["culture"].ravel()
        pop = state.cells["population"].ravel().astype(np.float64)
        n = len(state.tables["cultures"])
        people = np.bincount(cult, weights=pop, minlength=n)
        live = people > 0
        def share(mask):
            return np.bincount(cult, weights=pop * mask.ravel(), minlength=n) / np.maximum(people, 1e-9)
        mode = state.cells["subsistence"]
        herding = share(mode == HERDING)
        polity = state.tables.get("polity")
        own = state.cells.get("state")
        at_war = np.zeros(mode.shape, bool)
        big = np.zeros(mode.shape, bool)
        if polity is not None and own is not None:
            fighting = {s for w in polity.wars.values() for s in w["attackers"] + w["defenders"]}
            if fighting:
                at_war = np.isin(own, np.array(sorted(fighting)))
            kinds = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in polity.records], bool)
            big = kinds[np.minimum(own, len(kinds) - 1)] & (own > 0)
        war = share(at_war)
        trade = state.cells.get("trade")
        if trade is not None and (trade > 0).any():
            busy = share(trade > np.median(trade[trade > 0]))
            routes = trade > 0
        else:
            busy = np.zeros(n)
            routes = np.zeros(mode.shape, bool)
        world = state.world
        coast = ~world.ocean & (shift(world.ocean, 1, 0) | shift(world.ocean, -1, 0)
                                | shift(world.ocean, 0, 1) | shift(world.ocean, 0, -1))
        tech = state.cells.get("tech")
        if tech is not None:
            from ..tech import bit
            sail = (tech & np.uint64(bit("sailing"))) != 0
        else:
            sail = np.zeros(mode.shape, bool)
        sea = share(coast & sail)
        kingdoms = share(big)
        faith = state.cells.get("faith")
        organised = share(faith > 0) if faith is not None else np.zeros(n)
        cg = state.cells["culture"]
        border = np.zeros(cg.shape, bool)
        for dy, dx in DIRECTIONS4:
            nb = shift(cg, dy, dx)
            border |= (nb != cg) & (nb > 0) & (cg > 0)
        contact = share(border | routes)
        signal = np.stack([
            0.5 * herding + 0.6 * war,                  # martial
            0.6 * busy,                                 # mercantile
            0.6 * sea,                                  # seafaring (low: a people of the land)
            0.6 * kingdoms,                             # centralised
            0.5 * organised,                            # pious
            0.6 * contact,                              # open
        ], axis=1)
        # Relative to peoples generally at the time: a people is martial if it lives more
        # by herding and war than peoples do on the whole (so 0.5 stays ordinary).
        typical = (signal[live] * people[live, None]).sum(axis=0) / max(float(people[live].sum()), 1e-9)
        target = np.clip(0.5 + cfg.trait_gain * (signal - typical), 0, 1)
        k = 1 - np.exp(-years / cfg.trait_years)
        t = self.traits[:n]
        noise = self.rng.normal(0, cfg.trait_noise * np.sqrt(years / 50), t.shape)
        t[live] = np.clip(t[live] + (target[live] - t[live]) * k + noise[live], 0.02, 0.98)
        records = state.tables["cultures"]
        for c in np.flatnonzero(live):
            rec = records[c]
            if rec is None:
                continue
            rec["traits"] = {name: round(float(v), 2) for name, v in zip(TRAITS, t[c])}
            if people[c] < cfg.trait_event_people:
                continue
            for j, name in enumerate(("martial", "mercantile", "seafaring")):
                if t[c, j] >= cfg.trait_event_value and (c, name) not in self._trait_noted:
                    self._trait_noted.add((c, name))
                    word = {"martial": "a warlike people", "mercantile": "a people of merchants",
                            "seafaring": "a seafaring people"}[name]
                    state.event("culture", f"The {rec['name']} have become {word}.", culture=int(c), trait=name)

    # ----------------------------------------------------------------- stats
    def _stats(self, state):
        cult = state.cells["culture"]
        pop = state.cells["population"]
        records = state.tables["cultures"]
        people = np.bincount(cult.ravel(), weights=pop.ravel(), minlength=len(records))
        alive = np.flatnonzero(people[1:] > 0) + 1
        families = {records[c]["family"] for c in alive}
        total = max(float(pop.sum()), 1e-9)
        state.stats.update({
            "cultures": len(alive),
            "language_families": len(families),
            "largest_culture_share": float(people[1:].max() / total) if len(alive) else 0.0,
        })


@njit(cache=True, parallel=True)
def _strength_kernel(pop, mode, area, prestige, town, has_town, own, ruler_culture, ruled, culture,
                     ruling_prestige, out):
    """People per km2, raised for herders and farmers (organisation, prestige), for towns,
    and for the rulers' own culture in their state."""
    for i in prange(pop.shape[0]):
        v = pop[i] / max(area[i], 1e-6) * prestige[mode[i]]
        if has_town:
            v *= 1 + np.log1p(town[i] / 1000)
        if ruled and own[i] > 0 and culture[i] == ruler_culture[own[i]]:
            v *= 1 + ruling_prestige
        out[i] = v


@njit(cache=True, parallel=True)
def _assimilation_chance(best_c, best_s, strength, count, people, assimilation_rate, cohesion_rate, divide,
                         dt, out):
    for i in prange(best_c.shape[0]):
        if not people[i] or best_c[i] == 0:
            continue
        ratio = best_s[i] / max(strength[i], 1e-9)
        pressure = assimilation_rate * min(max(np.log(max(ratio, 1.0)), 0.0), 3.0)
        if count[i] >= 3:
            pressure += cohesion_rate
        pressure /= divide
        out[i] = 1 - np.exp(-pressure * dt)


def _strongest_neighbour(cult, strength, where, different=False):
    """For each cell: the culture of its strongest neighbour (optionally only neighbours of
    another culture), that neighbour's strength, and how many neighbours share that culture.
    (Compiled; the same results as comparing the four shifted maps in turn.)"""
    from .geo import neighbour_index
    key = cult.shape
    if key not in _NEIGHBOURS:
        _NEIGHBOURS[key] = np.ascontiguousarray(neighbour_index(cult.shape))
    strength = np.ascontiguousarray(strength)
    best_s = np.zeros(cult.shape, np.result_type(np.float32, strength.dtype))
    best_c = np.zeros_like(cult)
    count = np.zeros(cult.shape, np.int8)
    _strongest_kernel(cult.ravel(), strength.ravel(), np.ascontiguousarray(where).ravel(), different,
                      _NEIGHBOURS[key], best_c.ravel(), best_s.ravel(), count.ravel())
    return best_c, best_s, count


_NEIGHBOURS = {}


@njit(cache=True)
def _strongest_kernel(cult, strength, where, different, nbr, best_c, best_s, count):
    n = cult.shape[0]
    for i in range(n):
        if not where[i]:
            continue
        for k in range(4):
            j = nbr[k, i]
            nc = cult[j]
            ns = strength[j]
            if nc > 0 and ns > best_s[i] and (not different or nc != cult[i]):
                best_c[i] = nc
                best_s[i] = ns
        if best_c[i] > 0:
            c = 0
            for k in range(4):
                if cult[nbr[k, i]] == best_c[i]:
                    c += 1
            count[i] = c
