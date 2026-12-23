"""Rulers, dynasties and great generals (phase 5 step 2).

Every state has a ruler; city-states, kingdoms and empires name theirs (chiefdoms' chiefs
are kept as values only). A ruler has an age and four values (0..1, 0.5 typical):

  administration  cohesion slips more slowly, big realms hold together better, rule
                  reaches a little further, succession crises bite less
  martial         armies fight better, war-weariness builds more slowly
  diplomacy       alliances come more readily, small neighbours submit more readily,
                  wars end sooner
  ambition        a disposition, not a skill: how eagerly the ruler goes to war (the
                  state's temper, which was a random draw per state before)

Values are correlated (some rulers are simply abler) and an heir takes after a parent
only in part (regression to the mean). Reigns end by death (likelier with age), by being
overthrown (likelier when cohesion is low), or with a fallen capital. An heir usually
succeeds; with none, a relative may, or a succession crisis breaks out (cohesion falls,
provinces break away more readily) and a new house may take the throne. Overthrows,
fallen capitals and new states found new houses, and a new house is eager to expand (the
renewal that was a random draw before). A reign that showed an outstanding value earns
an epithet (the Great, the Conqueror, the Lawgiver, the Wise).

In wars a great general now and then rises on one side and lifts its armies until the
war ends.

Allied houses marry (`marriages`); married houses are slower to fight each other. When a
ruler dies with no heir, the throne may pass to a house it married into: a personal union,
two realms under one ruler (Castile and Aragon, Poland and Lithuania, the Kalmar Union). The
inheriting realm leads; the union holds while that house keeps its throne, and like a vassal
the junior realm may in time be merged into it or break away.

Governments (systems/government.py) shape all this: bound kings' and elected magistrates'
values count for less; republics elect magistrates for short terms and theocracies choose
priest-rulers, neither founding houses, marrying or inheriting thrones; an overthrow in a
republic is faction strife.

States read these values from `state.tables["rulers"]` (systems/states.py, agents/ai.py).
Tables (saved): `rulers`, `dynasties`, `generals`.
"""
import numpy as np

from ..core.simulation import System
from .government import HOUSES, LIMITED, MONARCHY, REPUBLICS, THEOCRACY

NAMED_KINDS = ("city-state", "kingdom", "empire")
EPITHETS = {"administration": "the Lawgiver", "martial": "the Conqueror", "diplomacy": "the Wise",
            "ambition": "the Bold"}


class Rulers(System):
    name = "rulers"

    def __init__(self):
        self.every = None

    def setup(self, state):
        cfg = state.config
        self.every = cfg.step_years
        self.rng = state.rng.get("rulers")
        self.name_rng = state.rng.get("ruler_names")
        state.tables["rulers"] = self.records = [None]
        state.tables["dynasties"] = self.houses = [None]
        state.tables["generals"] = self.generals = []
        state.tables["marriages"] = self.marriages = []
        state.saved_tables.update({"rulers", "dynasties", "generals", "marriages"})
        self._married = {}                          # (house, house) -> year of the latest marriage
        state.tables["rulers_system"] = self
        self.gov = None
        self.cfg = cfg
        n = 1
        self.values = np.full((n, 4), 0.5)          # by state: administration, martial, diplomacy, ambition
        self.age = np.zeros(n)
        self.since = np.zeros(n)
        self.ruler = np.zeros(n, np.int64)          # by state: current named ruler's record (0 = none)
        self.house = np.zeros(n, np.int64)
        self.house_since = np.zeros(n)
        self.start_people = np.zeros(n)
        self.general = np.ones(n)                   # by state: military factor from a great general
        self.general_war = np.full(n, -1, np.int64)
        self._known = 1
        self._names_used = {}                       # state -> {name: count} (regnal numbers)

    # ------------------------------------------------------------- factors
    def factor(self, which, sids, strength):
        """1 + strength x (value - 0.5) x 2 for states `sids` (1 for unknown states)."""
        col = ("administration", "martial", "diplomacy", "ambition").index(which)
        sids = np.asarray(sids)
        v = np.where(sids < len(self.values), self.values[np.minimum(sids, len(self.values) - 1), col], 0.5)
        w = self.gov.ruler_weight(sids) if self.gov is not None else 1.0
        return 1 + strength * w * (v - 0.5) * 2

    def temper(self, sid):
        """The state's temper from its ruler's ambition: the same spread as the random draw
        it replaces (lognormal, sigma 0.45)."""
        a = self.values[sid, 3] if sid < len(self.values) else 0.5
        w = float(self.gov.ruler_weight([sid])[0]) if self.gov is not None else 1.0
        return float(np.exp(0.45 * w * (a - 0.5) / 0.18))

    # --------------------------------------------------------------- draws
    def _draw(self, parent=None):
        cfg = self.cfg
        talent = self.rng.normal()
        z = cfg.ruler_talent_share ** 0.5 * talent + (1 - cfg.ruler_talent_share) ** 0.5 * self.rng.normal(size=4)
        z[3] = self.rng.normal()                     # ambition is a temper, not a talent
        v = 0.5 + cfg.ruler_spread * z
        if parent is not None:
            v = cfg.heir_likeness * parent + (1 - cfg.heir_likeness) * v
        return np.clip(v, 0.02, 0.98)

    def _lean(self, state, polity, sid):
        """A ruler leans toward their people's traits: martial peoples breed ambitious rulers,
        centralised ones able administrators."""
        naming = state.tables.get("naming")
        if naming is None or not hasattr(naming, "trait_of"):
            return
        c = [polity.records[sid]["culture"] or 0]
        shift = self.cfg.trait_ruler_lean
        self.values[sid, 3] = np.clip(self.values[sid, 3] + shift * (naming.trait_of("martial", c)[0] - 0.5), 0.02, 0.98)
        self.values[sid, 0] = np.clip(self.values[sid, 0] + shift * (naming.trait_of("centralised", c)[0] - 0.5), 0.02, 0.98)

    def _grow(self, n):
        old = len(self.values)
        if n <= old:
            return
        extra = n - old + 64
        self.values = np.concatenate([self.values, np.full((extra, 4), 0.5)])
        for name in ("age", "since", "house_since", "start_people"):
            setattr(self, name, np.concatenate([getattr(self, name), np.zeros(extra)]))
        self.ruler = np.concatenate([self.ruler, np.zeros(extra, np.int64)])
        self.house = np.concatenate([self.house, np.zeros(extra, np.int64)])
        self.general = np.concatenate([self.general, np.ones(extra)])
        self.general_war = np.concatenate([self.general_war, np.full(extra, -1, np.int64)])

    # ----------------------------------------------------------------- step
    def step(self, state):
        self.cfg = cfg = state.config
        self.gov = state.tables.get("government")
        polity = state.tables.get("polity")
        if polity is None:
            return
        records = polity.records
        n = len(records)
        self._grow(n)
        year = state.year
        # New states: a founder and a new house.
        for sid in range(self._known, n):
            if records[sid] is not None and records[sid]["ended"] is None:
                self._new_house(state, polity, sid, founder=True)
        self._known = n
        alive = np.array([s for s in polity.alive_ids()], np.int64)
        if not len(alive):
            return
        dt = self.every
        self.age[alive] += dt
        people = polity.people if len(polity.people) >= n else np.zeros(n)
        # Reigns end: death, likelier with age; overthrow, likelier with low cohesion.
        mort = cfg.ruler_death_base + cfg.ruler_death_old * np.exp((self.age[alive] - 30) / cfg.ruler_death_years)
        coh = polity.cohesion[alive]
        coup = cfg.ruler_overthrow * (1 - coh) ** 2 * self.factor("administration", alive, -0.5)
        dies = self.rng.random(len(alive)) < 1 - np.exp(-mort * dt)
        falls = ~dies & (self.rng.random(len(alive)) < 1 - np.exp(-coup * dt))
        # Republics' magistrates serve short terms.
        term = np.zeros(len(alive), bool)
        if self.gov is not None:
            rep = np.isin(self.gov.forms(alive), REPUBLICS)
            term = rep & ~dies & ~falls & (self.rng.random(len(alive)) < 1 - np.exp(-dt / cfg.gov_term_years))
        for k in np.flatnonzero(dies | falls | term):
            self._end_reign(state, polity, int(alive[k]),
                            "overthrown" if falls[k] else ("term" if term[k] else "died"))
        # Named rulers for states that became more than chiefdoms.
        for sid in alive:
            if self.ruler[sid] == 0 and records[sid]["kind"] in NAMED_KINDS:
                self._name_ruler(state, polity, int(sid))
        # Temper follows the ruler.
        polity.aggression[alive] = [self.temper(int(s)) for s in alive]
        self._generals(state, polity, people)
        self._marriages(state, polity)
        self._dynasty_stats(state)

    # ------------------------------------------------------------- reigns
    def _new_house(self, state, polity, sid, founder=False, reason=None):
        """A new ruling house takes the throne of `sid` (its founder rules)."""
        cfg = self.cfg
        house = len(self.houses)
        name = self._house_name(state, polity, sid)
        self.houses.append({"id": house, "name": name, "state": int(sid), "founded": state.year, "ended": None,
                            "rulers": 0, "reason": reason or ("founded the state" if founder else "seized the throne")})
        old = self.house[sid]
        if old and self.houses[old]["ended"] is None:
            self.houses[old]["ended"] = state.year
        if old and hasattr(polity, "end_unions"):    # a new house: unions it led come apart
            polity.end_unions(state, sid)
        self.house[sid] = house
        self.house_since[sid] = state.year
        self.values[sid] = self._draw()
        self._lean(state, polity, sid)
        self.age[sid] = self.rng.uniform(*cfg.usurper_age)
        self.since[sid] = state.year
        self.ruler[sid] = 0
        self.start_people[sid] = polity.people[sid] if sid < len(polity.people) else 0.0
        if not founder:   # a new house is eager to expand (the drive a dynasty brings)
            polity.drive[sid] = max(polity.drive[sid], self.rng.uniform(0.3, 1.0))
        polity.records[sid]["dynasty"] = house
        if polity.records[sid]["kind"] in NAMED_KINDS:
            self._name_ruler(state, polity, sid)

    def _heir(self, state, polity, sid):
        cfg = self.cfg
        self.values[sid] = self._draw(parent=self.values[sid])
        self._lean(state, polity, sid)
        self.age[sid] = self.rng.uniform(*cfg.heir_age)
        self.since[sid] = state.year
        self.ruler[sid] = 0
        self.start_people[sid] = polity.people[sid] if sid < len(polity.people) else 0.0
        polity.drive[sid] = max(polity.drive[sid], cfg.reign_drive * self.values[sid, 3])
        if polity.records[sid]["kind"] in NAMED_KINDS:
            self._name_ruler(state, polity, sid)

    def _end_reign(self, state, polity, sid, how):
        """The reign in `sid` ends (`how`: died, overthrown, capital); who comes next."""
        cfg = self.cfg
        old = int(self.ruler[sid])
        rec = polity.records[sid]
        notable = polity._notable(sid, sid)
        prev = self.records[old] if old else None
        if prev is not None:
            prev["to"] = state.year
            prev["end"] = how
            prev["epithet"] = self._epithet(polity, sid, prev)
            if prev["epithet"]:
                prev["name"] = f"{prev['name']} {prev['epithet']}"
        who = prev["name"] if prev else None
        if how == "overthrown" and self.gov is not None:
            self.gov.crisis(sid, 0.5)
        if self.gov is not None and not self.gov.is_(sid, *HOUSES):
            self._successor(state, polity, sid, how, who, notable)
            return
        if how in ("overthrown", "capital") and self.rng.random() >= self.cfg.coup_new_house:
            # A kinsman takes over: the house keeps the throne.
            self._heir(state, polity, sid)
            if notable and who:
                verb = "is overthrown by a kinsman" if how == "overthrown" else "falls with the capital"
                state.event("ruler", f"{who} of the {rec['title']} {verb}; {self._current_name(sid)} "
                                     f"takes the throne.", state_id=int(sid), ruler=int(self.ruler[sid]))
            return
        if how in ("overthrown", "capital"):
            self._new_house(state, polity, sid, reason="overthrew the old house" if how == "overthrown"
                            else "took the throne after the capital fell")
            if notable and who:
                verb = "is overthrown" if how == "overthrown" else "falls with the capital"
                state.event("ruler", f"{who} of the {rec['title']} {verb}; "
                                     f"{self._current_name(sid)} of the house of {self.houses[self.house[sid]]['name']} "
                                     f"takes the throne.", state_id=int(sid), ruler=int(self.ruler[sid]))
            return
        coh = polity.cohesion[sid]
        if self.rng.random() < cfg.heir_chance:
            self._heir(state, polity, sid)
            if notable and who:
                state.event("ruler", f"{who} of the {rec['title']} dies after "
                                     f"{state.year - int(prev['from'])} years on the throne; "
                                     f"{self._current_name(sid)} succeeds.", state_id=int(sid),
                            ruler=int(self.ruler[sid]))
            return
        # No direct heir: the throne may pass to a house this one married into (a personal
        # union), else to a relative, or a crisis breaks out.
        if self._union(state, polity, sid, who):
            return
        crisis_p = cfg.crisis_chance * (1.5 - coh) * self.factor("administration", [sid], -cfg.ruler_admin)[0]
        if self.rng.random() < min(crisis_p, 1.0):
            polity.cohesion[sid] = max(0.02, polity.cohesion[sid] - cfg.crisis_cohesion)
            if self.gov is not None:
                self.gov.crisis(sid, 1.0)
            if self.rng.random() < cfg.crisis_new_house:
                self._new_house(state, polity, sid, reason="won a war of succession")
            else:
                self._heir(state, polity, sid)
            if notable:
                state.event("ruler", f"{who or 'The ruler'} of the {rec['title']} dies without an heir; "
                                     f"a war of succession ends with {self._current_name(sid)} "
                                     f"of the house of {self.houses[self.house[sid]]['name']} on the throne.",
                            state_id=int(sid), ruler=int(self.ruler[sid]))
        elif self.rng.random() < cfg.relative_new_house:
            self._new_house(state, polity, sid, reason="inherited through a daughter or a cousin")
        else:
            self._heir(state, polity, sid)

    # ------------------------------------------- republics and theocracies
    def _successor(self, state, polity, sid, how, who, notable):
        """A new magistrate (republics) or priest-ruler (theocracies): chosen, not born to it."""
        cfg = self.cfg
        self.values[sid] = self._draw()
        self._lean(state, polity, sid)
        self.age[sid] = self.rng.uniform(*cfg.magistrate_age)
        self.since[sid] = state.year
        self.ruler[sid] = 0
        self.start_people[sid] = polity.people[sid] if sid < len(polity.people) else 0.0
        rec = polity.records[sid]
        if rec["kind"] in NAMED_KINDS:
            self._name_ruler(state, polity, sid)
        if how == "overthrown":     # faction strife, not a war of succession
            polity.cohesion[sid] = max(0.02, polity.cohesion[sid] - cfg.gov_strife_cohesion)
            if notable and who:
                state.event("ruler", f"Faction strife in the {rec['title']}: {who} is driven out and "
                                     f"{self._current_name(sid)} takes the lead.", state_id=int(sid),
                            ruler=int(self.ruler[sid]))

    def government_changes(self, state, polity, sid, old, new, why):
        """Called by systems/government.py when a state's government changes."""
        self._grow(len(polity.records))
        if (old in HOUSES) == (new in HOUSES):
            return
        r = int(self.ruler[sid])
        if r and self.records[r]["to"] is None:
            self.records[r]["to"] = state.year
            self.records[r]["end"] = "deposed"
        if new in HOUSES:          # a strongman, warlord or war leader founds a house
            self._new_house(state, polity, sid, reason=why or "took the throne")
            return
        h = int(self.house[sid])
        if h and self.houses[h]["ended"] is None:
            self.houses[h]["ended"] = state.year
        if h and hasattr(polity, "end_unions"):
            polity.end_unions(state, sid)
        self.house[sid] = 0
        polity.records[sid]["dynasty"] = 0
        self._successor(state, polity, sid, "new", None, False)

    # ---------------------------------------------------------- marriages
    def _marriages(self, state, polity):
        """Allied ruling houses marry now and then."""
        cfg = self.cfg
        p = 1 - np.exp(-cfg.marriage_rate * self.every)
        for (a, b), until in list(polity.alliances.items()):
            if until <= state.year or max(a, b) >= len(self.house):
                continue
            if self.gov is not None and not (self.gov.is_(a, MONARCHY, LIMITED) and self.gov.is_(b, MONARCHY, LIMITED)):
                continue
            if polity.records[a]["kind"] not in NAMED_KINDS or polity.records[b]["kind"] not in NAMED_KINDS:
                continue                                     # chiefs' marriages are not recorded
            ha, hb = int(self.house[a]), int(self.house[b])
            if not ha or not hb or ha == hb or self.rng.random() >= p:
                continue
            key = (min(ha, hb), max(ha, hb))
            if state.year - self._married.get(key, -10 ** 9) < cfg.marriage_years / 2:
                continue
            self._married[key] = state.year
            self.marriages.append({"id": len(self.marriages), "year": state.year, "houses": [ha, hb],
                                   "states": [int(a), int(b)]})
            if polity._notable(a, b):
                ra, rb = polity.records[a], polity.records[b]
                state.event("ruler", f"The houses of {self.houses[ha]['name']} and {self.houses[hb]['name']} are joined "
                                     f"by marriage: the {ra['title']} and the {rb['title']} draw closer.",
                            state_id=int(a), other=int(b))

    def married(self, a, b, year):
        """Whether the houses now ruling states a and b married within marriage_years."""
        if max(a, b) >= len(self.house):
            return False
        ha, hb = int(self.house[a]), int(self.house[b])
        if not ha or not hb or ha == hb:
            return False
        y = self._married.get((min(ha, hb), max(ha, hb)))
        return y is not None and year - y < self.cfg.marriage_years

    def _union(self, state, polity, sid, who):
        """With no heir in `sid`, a house it married into may inherit: a personal union."""
        cfg = self.cfg
        h = int(self.house[sid])
        if not h or polity.records[sid]["kind"] not in NAMED_KINDS or self.rng.random() >= cfg.union_chance:
            return False
        if self.gov is not None and not self.gov.is_(sid, MONARCHY, LIMITED):
            return False
        claims = []
        for (x, y), year in self._married.items():
            if state.year - year >= cfg.marriage_years or h not in (x, y):
                continue
            other = y if x == h else x
            for s in polity.alive_ids():
                if (s != sid and s < len(self.house) and self.house[s] == other and polity.overlord[s] != sid
                        and polity.records[s]["kind"] in NAMED_KINDS):
                    claims.append(s)
        if not claims:
            return False
        heir = max(claims, key=lambda s: polity.people[s] if s < len(polity.people) else 0)
        top = int(polity.overlord[heir]) or heir
        polity.union(state, sid, top)
        rec = polity.records[sid]
        self.house[sid] = self.house[heir]
        self.values[sid] = self.values[heir]
        self.age[sid] = self.age[heir]
        self.since[sid] = state.year
        r = int(self.ruler[heir])
        self.ruler[sid] = 0
        if rec["kind"] in NAMED_KINDS:
            base = self.records[r]["base"] if r else None
            self._name_ruler(state, polity, sid)
            if r:   # the same person: the heir realm's ruler
                new = self.records[int(self.ruler[sid])]
                new["name"], new["base"], new["union"] = self.records[r]["name"], base, int(heir)
        if polity._notable(sid, heir):
            ruler = self.records[r]["name"] if r else "the ruler"
            state.event("ruler", f"{who or 'The ruler'} of the {rec['title']} dies without an heir; the throne passes to "
                                 f"{ruler} of the {polity.records[heir]['title']}, of the house of "
                                 f"{self.houses[self.house[heir]]['name']}: the two realms now share one ruler.",
                        state_id=int(sid), union=int(heir))
        return True

    def capital_falls(self, state, polity, sid):
        """Called by the states system: a fallen capital may take its ruler with it."""
        self.cfg = state.config
        if self.gov is not None:
            self.gov.crisis(sid, 0.5)
        if sid < len(self.values) and self.rng.random() < self.cfg.capital_ruler_falls:
            self._end_reign(state, polity, sid, "capital")

    def state_ends(self, state, sid):
        if sid < len(self.ruler):
            r = int(self.ruler[sid])
            if r and self.records[r]["to"] is None:
                self.records[r]["to"] = state.year
                self.records[r]["end"] = "the state ended"
            h = int(self.house[sid])
            if h and self.houses[h]["ended"] is None:
                self.houses[h]["ended"] = state.year

    def _epithet(self, polity, sid, rec):
        cfg = self.cfg
        years = rec.get("to", 0) - rec["from"]
        if years < cfg.epithet_years:
            return None
        grew = (polity.people[sid] if sid < len(polity.people) else 0) / max(self.start_people[sid], 1.0)
        vals = dict(zip(("administration", "martial", "diplomacy", "ambition"),
                        (rec["administration"], rec["martial"], rec["diplomacy"], rec["ambition"])))
        best = max(vals, key=vals.get)
        if vals[best] < cfg.epithet_value:
            return None
        if grew >= cfg.great_growth and vals[best] >= cfg.epithet_value and best != "ambition":
            return "the Great"
        if best in ("martial", "ambition") and grew < 1.2:   # conquerors and the bold must show it
            return None
        return EPITHETS[best]

    # ------------------------------------------------------------- names
    def _lang(self, state, polity, sid):
        naming = state.tables.get("naming")
        c = polity.records[sid]["culture"]
        return naming.language_of(state, c) if naming is not None and c else None

    def _person(self, lang):
        rng = self.name_rng
        for _ in range(20):
            name = lang.spell(lang.root(rng, syllables=int(rng.integers(2, 4))))
            if 3 <= len(name) <= 11:
                return name
        return name

    def _house_name(self, state, polity, sid):
        lang = self._lang(state, polity, sid)
        return self._person(lang) if lang is not None else f"House {len(self.houses)}"

    def _name_ruler(self, state, polity, sid):
        lang = self._lang(state, polity, sid)
        used = self._names_used.setdefault(sid, {})
        h = int(self.house[sid])
        # Houses reuse their names (Louis, Henry): an heir often takes one already borne.
        if getattr(self, "_borne_of", None) is not self.records:
            self._borne_of, self._borne, self._borne_seen = self.records, {}, 1
        for r in self.records[self._borne_seen:]:
            if r:
                self._borne.setdefault(r["dynasty"], []).append(r)
        self._borne_seen = len(self.records)
        house_names = [r["base"] for r in self._borne.get(h, [])[-6:]] if h else []
        if house_names and self.rng.random() < self.cfg.name_reuse:
            base = house_names[int(self.rng.integers(len(house_names)))]
        else:
            base = self._person(lang) if lang is not None else f"Ruler {len(self.records)}"
        if h:
            used[base] = used.get(base, 0) + 1
        name = f"{base} {_roman(used[base])}" if h and used[base] > 1 else base
        if h and used[base] == 2:   # the first of the name becomes "I" in hindsight
            for r in self.records[1:]:
                if r and r["state"] == sid and r["base"] == base and r["name"] == base:
                    r["name"] = f"{base} I"
        rid = len(self.records)
        v = self.values[sid]
        self.records.append({"id": rid, "name": name, "base": base, "state": int(sid),
                             "dynasty": int(self.house[sid]), "born": int(state.year - self.age[sid]),
                             "from": int(state.year), "to": None, "end": None, "epithet": None,
                             "administration": round(float(v[0]), 2), "martial": round(float(v[1]), 2),
                             "diplomacy": round(float(v[2]), 2), "ambition": round(float(v[3]), 2)})
        if not h and self.gov is not None:
            self.records[-1]["office"] = "high priest" if self.gov.is_(sid, THEOCRACY) else "magistrate"
        self.ruler[sid] = rid
        if h:
            self.houses[h]["rulers"] += 1
        polity.records[sid]["ruler"] = rid

    def _current_name(self, sid):
        r = int(self.ruler[sid])
        return self.records[r]["name"] if r else "a new ruler"

    # ------------------------------------------------------------ generals
    def _generals(self, state, polity, people):
        """Great generals rise now and then in wars and lift their side until it ends."""
        cfg = self.cfg
        active = set(polity.wars)
        for sid in np.flatnonzero(self.general_war >= 0):
            if int(self.general_war[sid]) not in active:
                self.general[sid] = 1.0
                self.general_war[sid] = -1
        for wid, war in polity.wars.items():
            for side in (war["attackers"], war["defenders"]):
                sid = side[0]
                if sid >= len(self.general) or self.general_war[sid] >= 0:
                    continue
                chance = 1 - np.exp(-cfg.general_rate * self.every * self.factor("martial", [sid], 1.0)[0])
                if self.rng.random() >= chance:
                    continue
                self.general[sid] = 1 + cfg.general_boost * self.rng.uniform(0.5, 1.0)
                self.general_war[sid] = wid
                lang = self._lang(state, polity, sid)
                name = self._person(lang) if lang is not None else "a general"
                self.generals.append({"id": len(self.generals), "name": name, "state": int(sid), "war": int(wid),
                                      "year": state.year, "boost": round(float(self.general[sid]), 2)})
                if polity._notable(sid, sid):
                    state.event("ruler", f"{name}, a great general, leads the armies of the "
                                         f"{polity.records[sid]['title']}.", state_id=int(sid), war=int(wid))

    def _dynasty_stats(self, state):
        recs = [r for r in self.records[1:] if r and r["to"] is not None and r["end"] != "the state ended"]
        if recs:
            state.stats["reign_years_mean"] = float(np.mean([r["to"] - r["from"] for r in recs[-200:]]))


def _roman(n):
    out = ""
    for v, s in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out += s
            n -= v
    return out
