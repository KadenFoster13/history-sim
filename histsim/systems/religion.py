"""Religion: folk faiths, temple cults and universal faiths (phase 5 step 1).

Three kinds of faith:
  folk       every culture has its own (gods of the land, ancestors, spirits). Not stored:
             a cell whose `faith` is 0 follows its culture's folk faith, so it splits and
             merges with the culture.
  cult       a state with writing and monuments turns its rulers' folk faith into a temple
             cult with priests, a pantheon and great sanctuaries (Egypt's, Sumer's, the
             Shang's). It spreads with the state that keeps it (subjects slowly take up
             their rulers' gods) but hardly wins converts beyond.
  universal  founded by a prophet or teacher in a town of a literate, crowded, trading
             society, more often in hard times (crowding, famine, plague and conquest wear
             down a state's cohesion); each has a zeal (how hard its followers spread it).
             It spreads to neighbours (by how many and how close-packed its followers are,
             against how firmly the people hold their own faith: folk faiths give way most
             readily, other universal faiths hardly at all), along trade routes (merchants
             and missionaries reach far towns first), and through rulers: a ruler adopts a
             faith many of his people or his court follow, and then his subjects slowly
             follow him. A faith ruling several states may split: one of them breaks away
             as a sect of its own.

Every `faith_every` years. Effects elsewhere (read from `state.tables["religion"]`):
  states     an organised faith shared by ruler and people slows the loss of cohesion; people
             of another universal faith than their rulers' wear it down; neighbours of
             one universal faith fight a little less, of different faiths a little more
             (systems/states.py, agents/ai.py).
  cultures   a people sharing its neighbours' faith is absorbed by them more readily
             (systems/culture.py).

Layer `faith` (uint16; 0 = folk). Table `faiths` (saved). Stats: `faiths`,
`universal_share`, `organised_share`, `largest_faith_share`.
"""
import colorsys

import numpy as np
from numba import njit

from ..core.rng import hits
from ..core.simulation import System
from .culture import _strongest_neighbour
from .geo import cell_area_km2, cell_scale, rounds_for

FOLK, CULT, UNIVERSAL = 0, 1, 2
KIND_NAMES = {CULT: "cult", UNIVERSAL: "universal"}
DEITIES = ("one god", "one god", "many gods", "a high god over many", "no gods: a teaching")
VALUES = ("mercy", "purity", "justice", "detachment", "charity", "learning", "asceticism",
          "obedience", "harmony", "holy war", "the end of days", "ancestors honoured")


class Religion(System):
    name = "religion"

    def __init__(self):
        self.every = None

    # ----------------------------------------------------------------- setup
    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.faith_every
        self.scale = cell_scale(world, cfg)
        self.rng = state.rng.get("religion")
        self.name_rng = state.rng.get("faith_names")
        self.area = cell_area_km2(world).astype(np.float32)
        state.add_layer("faith", np.uint16, record="changes")
        state.tables["faiths"] = self.records = [None]       # id 0 = folk faiths
        state.saved_tables.add("faiths")
        state.tables["religion"] = self
        self.kind = np.zeros(1, np.int8)          # by faith id
        self.zeal = np.zeros(1, np.float32)
        self.state_faith = np.zeros(1, np.int64)  # by state id: 0 = its rulers' folk faith
        self.cult_of = {}                         # culture id -> its temple cult
        self.state_same = np.zeros(1)             # by state: share of people sharing its faith
        self.state_other = np.zeros(1)            # by state: share of another universal faith
        self.culture_faith = np.zeros(1, np.int64)  # by culture: its people's main faith (0 folk)
        self._last_schism = state.year
        self._stats(state)

    # ------------------------------------------------------------- entities
    def _new_faith(self, state, kind, cell, culture, parent=None, zeal=None, name=None):
        naming = state.tables.get("naming")
        lang = naming.language_of(state, culture) if naming is not None and culture else None
        rng = self.name_rng
        founder = None
        if lang is not None:
            founder = _person(lang, rng)
            if name is None:
                if kind == CULT:
                    name = f"the cult of {lang.spell(lang.word('god'))}"
                elif rng.random() < 0.5:
                    name = f"{founder}ism"
                else:
                    name = _word(lang, rng)
        if name is None:
            name = f"faith {len(self.records)}"
        fid = len(self.records)
        if parent is not None:
            h, s, v = colorsys.rgb_to_hsv(*self.records[parent]["colour"])
            colour = colorsys.hsv_to_rgb((h + rng.uniform(-0.06, 0.06)) % 1, s, np.clip(v + rng.uniform(-0.15, 0.15), 0.45, 1))
        else:
            colour = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.55, 0.9), rng.uniform(0.6, 0.95))
        if zeal is None:
            zeal = float(np.exp(rng.normal(0, state.config.faith_zeal_spread))) if kind == UNIVERSAL else 1.0
        r, c = divmod(int(cell), self.area.shape[1])
        rec = {"id": fid, "name": name, "kind": KIND_NAMES[kind], "parent": parent,
               "family": self.records[parent]["family"] if parent is not None else fid,
               "founded": state.year, "ended": None, "origin": [r, c], "culture": int(culture),
               "founder": founder if kind == UNIVERSAL else None, "zeal": round(zeal, 3),
               "colour": [round(float(x), 3) for x in colour], "peak_followers": 0.0}
        if kind == UNIVERSAL:
            if parent is not None:
                rec["deities"] = self.records[parent]["deities"]
                rec["values"] = list(self.records[parent]["values"])
                if rng.random() < 0.5:
                    rec["values"][int(rng.integers(len(rec["values"])))] = VALUES[int(rng.integers(len(VALUES)))]
            else:
                rec["deities"] = DEITIES[int(rng.integers(len(DEITIES)))]
                rec["values"] = [str(v) for v in rng.choice(VALUES, 2, replace=False)]
        else:
            rec["deities"] = "many gods"
            rec["values"] = []
        self.records.append(rec)
        if len(self.kind) <= fid:
            grow = fid + 64
            self.kind = np.concatenate([self.kind, np.zeros(grow - len(self.kind), np.int8)])
            self.zeal = np.concatenate([self.zeal, np.zeros(grow - len(self.zeal), np.float32)])
        self.kind[fid] = kind
        self.zeal[fid] = zeal
        return fid

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        faith = state.cells["faith"]
        pop = state.cells["population"]
        faith[pop <= 0] = 0
        polity = state.tables.get("polity")
        self._sync_states(state, polity)
        if polity is not None:
            self._cults(state, polity)
            self._found(state, polity)
        self._spread(state)
        self._trade(state)
        if polity is not None:
            self._rulers(state, polity)
            if state.year - self._last_schism >= cfg.faith_schism_years:
                self._last_schism = state.year
                self._schisms(state, polity)
        self._summaries(state, polity)
        self._stats(state)

    def _sync_states(self, state, polity):
        """New states take the faith of their capital (organised) or their rulers' folk faith."""
        if polity is None:
            return
        records = polity.records
        n = len(records)
        old = len(self.state_faith)
        if n > old:
            self.state_faith = np.concatenate([self.state_faith, np.zeros(n - old + 64, np.int64)])
        faith = state.cells["faith"].ravel()
        for sid in range(getattr(self, "_known_states", 1), n):
            rec = records[sid]
            if rec is None:
                continue
            f = int(faith[rec["capital"]])
            self.state_faith[sid] = f
            rec["faith"] = f
        self._known_states = n

    def _set_state_faith(self, polity, sid, f):
        self.state_faith[sid] = f
        polity.records[sid]["faith"] = int(f)

    def _cults(self, state, polity):
        """States with writing and monuments raise their rulers' gods into a temple cult."""
        knows = polity.knows
        n = min(len(knows["writing"]), len(polity.records))
        if n <= 1:
            return
        ready = (knows["writing"][:n] > 0) & (knows["monuments"][:n] > 0)
        faith = state.cells["faith"]
        own = state.cells["state"]
        cult = state.cells["culture"]
        for sid in np.flatnonzero(ready):
            rec = polity.records[sid]
            if rec is None or rec["ended"] is not None or rec["kind"] == "chiefdom" or self.state_faith[sid] != 0:
                continue
            c = int(rec["culture"] or 0)
            if c <= 0:
                continue
            fid = self.cult_of.get(c)
            if fid is None or self.records[fid]["ended"] is not None:
                fid = self._new_faith(state, CULT, rec["capital"], c)
                self.cult_of[c] = fid
                if polity._notable(sid, sid):
                    state.event("faith", f"In the {rec['title']} priests raise great temples: "
                                         f"{self.records[fid]['name']} becomes the faith of the realm.",
                                faith=fid, state_id=int(sid))
            self._set_state_faith(polity, sid, fid)
            mask = (own == sid) & (cult == c) & (faith == 0)
            faith[mask] = fid

    def _found(self, state, polity):
        """Prophets and teachers in literate towns found universal faiths."""
        cfg = state.config
        from ..tech import INDEX
        town = state.cells.get("settlement")
        tech = state.cells.get("tech")
        if town is None or tech is None:
            return
        own = state.cells["state"]
        writing = ((tech >> np.uint64(INDEX["writing"])) & np.uint64(1)).astype(bool)
        cand = (town >= cfg.town_min) & writing & (own > 0)
        if not cand.any():
            return
        idx = np.flatnonzero(cand.ravel())
        sids = own.ravel()[idx]
        chief = polity.chief
        ok = ~chief[np.minimum(sids, len(chief) - 1)]
        idx, sids = idx[ok], sids[ok]
        if not len(idx):
            return
        coh = polity.cohesion[sids]
        faith = state.cells["faith"].ravel()
        weight = town.ravel()[idx] * (cfg.faith_found_calm + (1 - coh))
        weight = weight * np.where(self.kind[faith[idx]] == UNIVERSAL, cfg.faith_found_in_universal, 1.0)
        trade = state.cells.get("trade")
        if trade is not None:
            t = trade.ravel()[idx]
            ref = max(float(np.median(t[t > 0])) if (t > 0).any() else 1.0, 1e-9)
            weight = weight * (1 + cfg.faith_found_trade * np.minimum(t / ref, 3) / 3)
        expect = cfg.faith_found_rate * self.every * float(weight.sum()) / 1e6
        k = self.rng.poisson(expect)
        if not k:
            return
        cult = state.cells["culture"].ravel()
        for cell in self.rng.choice(idx, size=min(k, len(idx)), replace=False, p=weight / weight.sum()):
            fid = self._new_faith(state, UNIVERSAL, cell, int(cult[cell]))
            faith[cell] = fid
            rec = self.records[fid]
            place = polity._place_name(state, int(cell)) or "a town"
            r, c = divmod(int(cell), self.area.shape[1])
            state.event("faith", f"In {place}, {rec['founder'] or 'a teacher'} preaches a new faith, "
                                 f"{rec['name']}: {rec['deities']}, {rec['values'][0]} and {rec['values'][1]}.",
                        faith=fid, lat=float(state.world.grid.lat[r, c]), lon=float(state.world.grid.lon[r, c]))

    def _spread(self, state):
        """Organised faiths spread to neighbours; subjects take up their rulers' faith."""
        cfg = state.config
        faith = state.cells["faith"]
        pop = state.cells["population"]
        own = state.cells["state"] if "state" in state.cells else np.zeros(faith.shape, np.uint16)
        people = pop > 0
        dens = (pop / np.maximum(self.area, 1e-6)).astype(np.float32)
        kindw = np.array([0.0, cfg.cult_spread, 1.0], np.float32)
        recept = np.array([1.0, cfg.cult_receptive, cfg.universal_receptive], np.float32)
        sf = self.state_faith[np.minimum(own, len(self.state_faith) - 1)]
        rounds = rounds_for(self.scale)
        dt = self.every / rounds
        rmult = self._receptive(state)
        gov = state.tables.get("government")
        theo = (gov.forms(own) == 5) if gov is not None else np.zeros(faith.shape, bool)
        for _ in range(rounds):
            k = self.kind[faith]
            backed = (sf == faith) & (faith > 0)
            strength = dens * kindw[k] * self.zeal[faith] * np.where(backed, 1 + cfg.faith_backing, 1.0) \
                * np.where(backed & theo, 1 + cfg.gov_theo_backing, 1.0)
            best_f, best_s, _ = _strongest_neighbour(faith, strength, people, different=True)
            chance = np.zeros(faith.shape)
            _spread_kernel(faith.ravel(), best_f.ravel(), best_s.ravel(), dens.ravel(), k.ravel(),
                           recept, self.kind, sf.ravel(), people.ravel(), cfg.faith_spread, cfg.faith_ruler_pull,
                           dt, rmult, chance.ravel())
            flip = hits(self.rng, chance > 0, chance)
            # Contact first; where the rulers' faith is not next door, they still convert
            # their subjects slowly (flip toward the state faith).
            contact = flip & (best_s > 0)
            to_state = flip & ~contact
            faith[contact] = best_f[contact]
            faith[to_state] = sf[to_state]

    def _receptive(self, state):
        """Per cell: how readily its people take up a new faith, from their culture's traits
        (pious peoples hold their own, open peoples take up others')."""
        cfg = state.config
        naming = state.tables.get("naming")
        if naming is None or not hasattr(naming, "trait_cells"):
            return np.ones(state.shape[0] * state.shape[1], np.float32)
        pious = naming.trait_cells(state, "pious")
        open_ = naming.trait_cells(state, "open")
        out = (1 - cfg.trait_pious_hold * (pious - 0.5) * 2) * (1 + cfg.trait_open_faith * (open_ - 0.5) * 2)
        gov = state.tables.get("government")
        if gov is not None and "state" in state.cells:     # a priestly realm's people hold their faith
            theo = (gov.forms(state.cells["state"]) == 5).reshape(np.shape(out))
            out = np.where(theo, out * (1 - cfg.gov_theo_hold), out)
        return np.ascontiguousarray(out, np.float32).ravel()

    def _trade(self, state):
        """Merchants and missionaries carry universal faiths along trade routes to far towns."""
        cfg = state.config
        trade = state.tables.get("trade")
        links = getattr(trade, "links", None)
        if not links:
            return
        faith = state.cells["faith"].ravel()
        vols = np.array([v for _, _, v in links])
        ref = max(float(np.median(vols)), 1e-9)
        recept = np.array([1.0, cfg.cult_receptive, cfg.universal_receptive])
        rmult = self._receptive(state)
        rng = self.rng
        for a, b, v in links:
            for x, y in ((a, b), (b, a)):
                f = faith[x]
                if self.kind[f] != UNIVERSAL or faith[y] == f:
                    continue
                p = 1 - np.exp(-cfg.faith_trade * self.every * self.zeal[f] * min(v / ref, 3)
                               * recept[self.kind[faith[y]]] * rmult[y])
                if rng.random() < p:
                    faith[y] = f

    def _shares(self, state, n):
        """People per (state, faith) among organised faiths: (state ids, faith ids, people)."""
        own = state.cells["state"].ravel()
        faith = state.cells["faith"].ravel()
        pop = state.cells["population"].ravel()
        sel = (own > 0) & (faith > 0) & (pop > 0)
        key = own[sel].astype(np.int64) * len(self.records) + faith[sel]
        keys, inv = np.unique(key, return_inverse=True)
        people = np.bincount(inv, weights=pop[sel])
        return keys // len(self.records), keys % len(self.records), people

    def _rulers(self, state, polity):
        """Rulers adopt a universal faith many of their people (or their court) follow."""
        cfg = state.config
        n = len(polity.records)
        if n <= 1:
            return
        sids, fids, people = self._shares(state, n)
        total = np.bincount(state.cells["state"].ravel(), weights=state.cells["population"].ravel(), minlength=n)
        faith = state.cells["faith"].ravel()
        best = {}
        for s, f, p in zip(sids, fids, people):
            if self.kind[f] == UNIVERSAL and f != self.state_faith[s] and p > best.get(s, (0, 0))[1]:
                best[s] = (f, p)
        for s, (f, p) in best.items():
            rec = polity.records[s]
            if rec is None or rec["ended"] is not None:
                continue
            share = p / max(total[s], 1.0)
            court = faith[rec["capital"]] == f
            pull = share + (cfg.faith_court if court else 0.0)
            current = self.state_faith[s]
            if self.kind[current] == UNIVERSAL:
                pull *= cfg.faith_ruler_switch
            chance = 1 - np.exp(-cfg.faith_ruler_conversion * self.every * pull)
            if self.rng.random() < chance:
                self._set_state_faith(polity, s, f)
                if polity._notable(s, s):
                    state.event("faith", f"The ruler of the {rec['title']} embraces {self.records[f]['name']}.",
                                faith=int(f), state_id=int(s))

    def _schisms(self, state, polity):
        """A universal faith ruling several states may split: one breaks away as a sect."""
        cfg = state.config
        alive = polity.alive_ids()
        by_faith = {}
        for s in alive:
            f = self.state_faith[s]
            if self.kind[f] == UNIVERSAL:
                by_faith.setdefault(int(f), []).append(s)
        faith = state.cells["faith"]
        own = state.cells["state"]
        totals = np.bincount(own.ravel(), weights=state.cells["population"].ravel(), minlength=len(polity.records))
        for f, states in by_faith.items():
            if len(states) < 2:
                continue
            chance = min(0.6, cfg.faith_schism_rate * (len(states) - 1))
            if self.rng.random() >= chance:
                continue
            order = np.argsort(totals[states])[::-1]
            pick = states[int(order[1 + int(self.rng.integers(len(states) - 1))])]
            rec = polity.records[pick]
            if totals[pick] < cfg.faith_schism_people:
                continue
            new = self._new_faith(state, UNIVERSAL, rec["capital"], int(rec["culture"] or 0), parent=f,
                                  zeal=float(self.zeal[f]) * float(self.rng.uniform(0.8, 1.25)))
            self.records[new]["name"] = _sect_name(self.records[f]["name"], state, rec, self.name_rng)
            faith[(own == pick) & (faith == f)] = new
            self._set_state_faith(polity, pick, new)
            state.event("faith", f"In the {rec['title']} {self.records[new]['name']} breaks away from "
                                 f"{self.records[f]['name']}.", faith=new, parent=f, state_id=int(pick))

    # ------------------------------------------------------------- summaries
    def _summaries(self, state, polity):
        """What other systems read: per state, the share of its people sharing its faith and
        the share following another universal faith; per culture, its main faith."""
        faith = state.cells["faith"].ravel()
        pop = state.cells["population"].ravel()
        cult = state.cells["culture"].ravel()
        nc = len(state.tables["cultures"])
        # A culture's main faith (0 = its folk faith).
        sel = faith > 0
        key = cult[sel].astype(np.int64) * len(self.records) + faith[sel]
        keys, inv = np.unique(key, return_inverse=True)
        people = np.bincount(inv, weights=pop[sel])
        folk = np.bincount(cult[~sel], weights=pop[~sel], minlength=nc)
        main = np.zeros(nc, np.int64)
        best = folk.copy()
        for k, p in zip(keys, people):
            c, f = divmod(int(k), len(self.records))
            if p > best[c]:
                best[c], main[c] = p, f
        self.culture_faith = main
        if polity is None:
            return
        n = len(polity.records)
        own = state.cells["state"].ravel()
        sf = self.state_faith[np.minimum(own, len(self.state_faith) - 1)]
        same = np.bincount(own, weights=pop * ((faith == sf) & (sf > 0)), minlength=n)[:n]
        other = np.bincount(own, weights=pop * ((self.kind[faith] == UNIVERSAL) & (faith != sf)), minlength=n)[:n]
        tot = np.maximum(np.bincount(own, weights=pop, minlength=n)[:n], 1e-9)
        self.state_same = same / tot
        self.state_other = other / tot

    def relation(self, a, b):
        """Between two states' faiths: 1 = one universal faith, -1 = differing organised
        faiths at least one of them universal, 0 = otherwise."""
        fa = self.state_faith[a] if a < len(self.state_faith) else 0
        fb = self.state_faith[b] if b < len(self.state_faith) else 0
        ka, kb = self.kind[fa], self.kind[fb]
        if fa == fb and ka == UNIVERSAL:
            return 1
        if fa != fb and fa > 0 and fb > 0 and max(ka, kb) == UNIVERSAL:
            return -1
        return 0

    def _stats(self, state):
        faith = state.cells["faith"].ravel()
        pop = state.cells["population"].ravel()
        total = max(float(pop.sum()), 1e-9)
        followers = np.bincount(faith, weights=pop, minlength=len(self.records))
        for fid in range(1, len(self.records)):
            rec = self.records[fid]
            rec["peak_followers"] = round(max(rec["peak_followers"], float(followers[fid])))
            if rec["ended"] is None and followers[fid] <= 0 and state.year > rec["founded"]:
                rec["ended"] = state.year
        alive = followers[1:] > 0
        uni = self.kind[:len(followers)] == UNIVERSAL
        state.stats.update({
            "faiths": int(alive.sum()),
            "universal_share": float(followers[uni].sum() / total),
            "organised_share": float(followers[1:].sum() / total),
            "largest_faith_share": float(followers[1:].max() / total) if len(followers) > 1 else 0.0,
        })


def _person(lang, rng):
    for _ in range(20):
        name = lang.spell(lang.root(rng, syllables=int(rng.integers(2, 4))))
        if len(name) >= 3:
            return name
    return name


def _word(lang, rng):
    for _ in range(20):
        name = lang.spell(lang.root(rng, syllables=int(rng.integers(2, 4))))
        if len(name) >= 4:
            return name
    return name


def _sect_name(parent, state, rec, rng):
    naming = state.tables.get("naming")
    lang = naming.language_of(state, rec["culture"]) if naming is not None and rec["culture"] else None
    if lang is None or rng.random() < 0.4:
        return f"{rec['name']} {parent}"
    return f"{_word(lang, rng)} {parent}"


@njit(cache=True)
def _spread_kernel(faith, best_f, best_s, dens, kind, recept, kinds, sf, people, rate, ruler_pull, dt, rmult, out):
    """Chance each cell changes faith this round: to its strongest neighbouring faith, by that
    faith's pressure against how firmly the cell holds its own (and more readily when the
    rulers share the newcomer), or else toward its rulers' faith."""
    for i in range(faith.shape[0]):
        if not people[i]:
            continue
        r = recept[kind[i]] * rmult[i]
        p = 0.0
        if best_s[i] > 0:
            press = best_s[i] / (best_s[i] + dens[i] + 1e-6)
            boost = 1.0 + (ruler_pull if sf[i] == best_f[i] else 0.0)
            p = rate * r * press * boost
        elif sf[i] > 0 and sf[i] != faith[i]:
            p = rate * r * 0.5 * ruler_pull * (1.0 if kinds[sf[i]] == 2 else 0.5)
        if p > 0:
            out[i] = 1.0 - np.exp(-p * dt)
