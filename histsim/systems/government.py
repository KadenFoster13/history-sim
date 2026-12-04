"""Governments (phase 5): who rules a state and how power passes, apart from its size.

A state's kind (chiefdom, city-state, kingdom, empire) says how big it is and whom it rules;
its government says who rules it:

  chieftainship     a chief (chiefdoms)
  monarchy          a ruler and a ruling house; heirs, wars of succession
  limited monarchy  a ruler bound by nobles, a council or a parliament: the ruler's own
                    values count for half, cohesion is steadier, the realm slower to war
  republic          magistrates chosen by citizens or great families, in short terms: no
                    houses and no succession wars, but faction strife
  merchant republic a republic of merchant families: trades more, slower still to war
  theocracy         priests or a priest-king: the state faith holds hard and converts more;
                    no heirs (successors are chosen within the faith)
  confederation     a league of chiefs, tribes or cantons under a council and a war leader:
                    hard to conquer at home, slow to attack, members break away readily

What a state starts as leans on its people's traits (merchant city-states become
republics, a pious people with an organised faith may be ruled by its priests, herders
form leagues). Every `gov_every` years a government may change: nobles bind a weak or
beaten king, a republic grown large or led by a victorious general gets a master, a king
falls in a crisis, priests take power, a league's war leader makes himself king.

Records: each state's `government` and `governments` ([[year, form], ...]). Other systems
read `state.tables["government"]` (this object): `form`, `ruler_weight`, `restraint`,
`crisis()` and the title helper `title_of`.
"""
import numpy as np

from ..core.simulation import System
from .population import HERDING

FORMS = ("chieftainship", "monarchy", "limited monarchy", "republic", "merchant republic", "theocracy",
         "confederation")
CHIEF, MONARCHY, LIMITED, REPUBLIC, MERCHANT, THEOCRACY, CONFED = range(len(FORMS))
CODE = {f: i for i, f in enumerate(FORMS)}
REPUBLICS = (REPUBLIC, MERCHANT)
HOUSES = (CHIEF, MONARCHY, LIMITED, CONFED)          # forms whose rulers found houses and marry


def title_of(kind, government, name, herders=False):
    """A state's title from its kind and government."""
    g = government or ("chieftainship" if kind == "chiefdom" else "monarchy")
    if g == "confederation":
        return f"{name} Horde" if herders else (f"{name} League" if kind == "city-state" else f"{name} Confederacy")
    if kind == "chiefdom":
        return f"Chiefdom of {name}"
    if g in ("republic", "merchant republic"):
        return f"{name} Republic" if kind == "empire" else f"Republic of {name}"
    if g == "theocracy":
        if kind == "city-state":
            return f"Temple-state of {name}"
        return f"Holy Empire of {name}" if kind == "empire" else f"Holy Realm of {name}"
    if kind == "city-state":
        return f"City of {name}"
    if kind == "empire":
        return f"{name} Empire"
    return f"Kingdom of {name}"


class Government(System):
    name = "government"

    def __init__(self):
        self.every = None

    def setup(self, state):
        cfg = state.config
        self.every = cfg.step_years
        self.cfg = cfg
        self.rng = state.rng.get("government")
        self.form = np.zeros(1, np.int8)
        self.crises = np.zeros(1)                   # by state: recent crises (decaying)
        self.herders = np.zeros(1, bool)            # by state: mostly herders (for titles)
        self._last = -10 ** 9
        state.tables["government"] = self

    # --------------------------------------------------------------- lookups
    def _grow(self, n):
        old = len(self.form)
        if n <= old:
            return
        extra = n - old + 64
        self.form = np.concatenate([self.form, np.zeros(extra, np.int8)])
        self.crises = np.concatenate([self.crises, np.zeros(extra)])
        self.herders = np.concatenate([self.herders, np.zeros(extra, bool)])

    def forms(self, sids):
        sids = np.asarray(sids)
        return np.where(sids < len(self.form), self.form[np.minimum(sids, len(self.form) - 1)], MONARCHY)

    def is_(self, sid, *forms):
        return sid < len(self.form) and int(self.form[sid]) in forms

    def ruler_weight(self, sids):
        """How much a ruler's own values count, by state (bound kings and elected magistrates
        less than monarchs)."""
        cfg = self.cfg
        w = np.array([1.0, 1.0, cfg.gov_limited_weight, cfg.gov_republic_weight, cfg.gov_republic_weight, 1.0,
                      cfg.gov_confed_weight])
        return w[self.forms(sids)]

    def restraint(self, sids):
        """War desire (x) by state."""
        cfg = self.cfg
        w = np.array([1.0, 1.0, cfg.gov_limited_war, cfg.gov_republic_war, cfg.gov_merchant_war, 1.0,
                      cfg.gov_confed_war])
        return w[self.forms(sids)]

    def cohesion_terms(self, n, faith_same):
        """(loss multiplier, floor added) by state, for states.py's cohesion."""
        cfg = self.cfg
        f = self.forms(np.arange(n))
        loss = np.ones(n)
        loss[f == LIMITED] = cfg.gov_limited_loss
        loss[f == CONFED] = cfg.gov_confed_loss
        floor = np.where(f == LIMITED, cfg.gov_limited_floor, 0.0)
        floor = floor + np.where(f == THEOCRACY, cfg.gov_theo_floor * faith_same[:n], 0.0)
        return loss, floor

    def by_state(self, values, n):
        """A per-state array from a value per form."""
        return np.asarray(values, np.float64)[self.forms(np.arange(n))]

    def crisis(self, sid, amount=1.0):
        """Something shook the state (a lost war, an overthrow, a war of succession)."""
        if sid < len(self.crises):
            self.crises[sid] += amount

    # ------------------------------------------------------------------ step
    def step(self, state):
        self.cfg = cfg = state.config
        polity = state.tables.get("polity")
        if polity is None:
            return
        records = polity.records
        n = len(records)
        self._grow(n)
        self.crises[:n] *= np.exp(-self.every / cfg.gov_crisis_years)
        alive = list(polity.alive_ids())
        if any(records[s].get("government") is None or (records[s]["kind"] != "chiefdom"
                                                         and records[s]["government"] == "chieftainship")
               for s in alive):
            self._herders(state, polity, n)
        # States that just rose above chiefdoms (or were born as kingdoms) take a form;
        # fallen ones go back to chiefs.
        for sid in alive:
            rec = records[sid]
            g = rec.get("government")
            if g is None:
                self._set(state, polity, sid, self._first(state, polity, sid), quiet=True)
            elif rec["kind"] != "chiefdom" and g == "chieftainship":
                self._set(state, polity, sid, self._first(state, polity, sid), quiet=True)
            elif rec["kind"] == "chiefdom" and g not in ("chieftainship", "confederation"):
                self._set(state, polity, sid, "chieftainship", quiet=True)
        if state.year - self._last >= cfg.gov_every:
            self._last = state.year
            self._herders(state, polity, n)
            self._changes(state, polity, alive)
        state.stats.update(self._stats(polity, alive))

    def _herders(self, state, polity, n):
        own = state.cells["state"].ravel()
        pop = state.cells["population"].ravel()
        herd = np.bincount(own, weights=np.where(state.cells["subsistence"].ravel() == HERDING, pop, 0), minlength=n)
        tot = np.bincount(own, weights=pop, minlength=n)
        self.herders[:n] = herd[:n] > 0.5 * np.maximum(tot[:n], 1e-9)

    def _traits(self, state, polity, sid):
        naming = state.tables.get("naming")
        c = [int(polity.ruler_culture[sid]) if sid < len(polity.ruler_culture) else 0]
        if naming is None or not hasattr(naming, "trait_of") or not c[0]:
            return dict(mercantile=0.5, centralised=0.5, pious=0.5, open=0.5, martial=0.5)
        return {t: float(naming.trait_of(t, c)[0]) for t in ("mercantile", "centralised", "pious", "open", "martial")}

    def _organised_faith(self, state, sid):
        religion = state.tables.get("religion")
        if religion is None or sid >= len(religion.state_faith):
            return False
        f = int(religion.state_faith[sid])
        return f > 0

    def _first(self, state, polity, sid):
        """The form a state takes when it becomes more than a chiefdom."""
        cfg = self.cfg
        rec = polity.records[sid]
        k = polity.knows
        knows = (lambda key: sid < len(k[key]) and k[key][sid] > 0)
        herd = self.herders[sid] if sid < len(self.herders) else False
        if rec.get("nomadic") or (herd and rec["kind"] == "chiefdom"):
            return "confederation"
        if rec["kind"] == "chiefdom":
            return "chieftainship"
        t = self._traits(state, polity, sid)
        city = rec["kind"] == "city-state"
        w = {"monarchy": 0.5 + t["centralised"]}
        if knows("law") and knows("writing"):
            w["republic"] = cfg.gov_first_republic * (2 * t["open"]) ** 2 * (1.0 if city else cfg.gov_big_republic)
            if knows("coinage"):
                w["merchant republic"] = (cfg.gov_first_merchant * (2 * t["mercantile"]) ** 3
                                          * (1.0 if city else cfg.gov_big_republic))
        if self._organised_faith(state, sid):
            w["theocracy"] = cfg.gov_first_theocracy * (2 * t["pious"]) ** 3
        if herd:
            w["confederation"] = cfg.gov_first_confed
        names = list(w)
        p = np.array([w[x] for x in names])
        return names[int(self.rng.choice(len(names), p=p / p.sum()))]

    # ------------------------------------------------------------- changes
    def _changes(self, state, polity, alive):
        cfg = self.cfg
        dt = cfg.gov_every
        rulers = state.tables.get("rulers_system")
        k = polity.knows
        for sid in alive:
            rec = polity.records[sid]
            if rec["kind"] == "chiefdom" and rec.get("government") != "confederation":
                continue
            f = int(self.form[sid])
            t = self._traits(state, polity, sid)
            crisis = min(self.crises[sid], 3.0)
            knows = (lambda key: sid < len(k[key]) and k[key][sid] > 0)
            vals = rulers.values[sid] if rulers is not None and sid < len(rulers.values) else np.full(4, 0.5)
            general = rulers is not None and sid < len(rulers.general_war) and rulers.general_war[sid] >= 0
            people = float(polity.people[sid]) if sid < len(polity.people) else 0.0
            new, rate = None, 0.0
            if f == MONARCHY and rec["kind"] in ("kingdom", "empire"):
                # Nobles, towns or a council bind the king: after defeats, overthrows and
                # weak kings, where law, money and towns give the great families a voice.
                # (Assemblies of estates are needed; rulers served by examined officials
                # need their consent less: Stasavage, The Decline and Rise of Democracy.)
                if knows("estates") and knows("writing"):
                    trade = self._trade_ratio(state, polity, sid)
                    # (great lords: vassals of the crown are the nobles who bind it)
                    lords = int((polity.overlord[:len(polity.records)] == sid).sum())
                    rate = (cfg.gov_limit_rate * (1 + crisis) * (1.5 - vals[0]) * (1.5 - t["centralised"])
                            * min(trade, 3.0) * min(1 + lords, 4)
                            * (cfg.gov_official_limit if knows("examinations") else 1.0))
                    new = "limited monarchy"
                # A king falls and a republic is proclaimed (rarely; in crisis, among open,
                # mercantile peoples).
                if knows("law") and self._roll(cfg.gov_fall_rate * crisis * (2 * t["open"]) * (2 * t["mercantile"]), dt):
                    new, rate = ("merchant republic" if t["mercantile"] > 0.55 and knows("coinage") else "republic"), 1e9
            elif f == MONARCHY and rec["kind"] == "city-state":
                if knows("law") and self._roll(cfg.gov_fall_rate * cfg.gov_city_fall * (1 + crisis)
                                               * (2 * t["open"]) * (2 * t["mercantile"]), dt):
                    new, rate = ("merchant republic" if t["mercantile"] > 0.55 and knows("coinage") else "republic"), 1e9
            elif f == LIMITED:
                # A strong king throws off the council (absolutism).
                rate = cfg.gov_absolute_rate * (vals[0] + vals[3]) * (1 + t["centralised"]) / (1 + crisis)
                new = "monarchy"
            elif f in REPUBLICS:
                # The republic gets a master: a victorious general, or one grown into an empire.
                big = 1 + people / cfg.gov_republic_big
                rate = cfg.gov_master_rate * big * (1 + crisis) * (cfg.gov_general_master if general else 1.0) \
                    * (cfg.gov_empire_master if rec["kind"] == "empire" else 1.0)
                new = "monarchy"
            elif f == THEOCRACY:
                rate = cfg.gov_secular_rate * (1 + crisis)
                new = "monarchy"
            elif f == CONFED and rec["kind"] != "chiefdom":
                # The league's war leader makes his power lasting.
                at_war = any(sid in w["attackers"] or sid in w["defenders"] for w in polity.wars.values())
                rate = cfg.gov_unite_rate * (0.5 + vals[1]) * (2.0 if at_war else 1.0) \
                    * (cfg.gov_general_master if general else 1.0)
                new = "monarchy"
            # Priests take power in a long crisis of a pious people with an organised faith.
            if (f in (MONARCHY, LIMITED) and crisis > 0.5 and self._organised_faith(state, sid)
                    and self._roll(cfg.gov_priest_rate * crisis * (2 * t["pious"]) ** 2, dt)):
                new, rate = "theocracy", 1e9
            if new is not None and rate > 0 and self._roll(rate, dt):
                self._set(state, polity, sid, new, why=self._why(f, CODE[new], general, crisis))

    def _roll(self, rate, dt):
        return self.rng.random() < 1 - np.exp(-rate * dt)

    def _trade_ratio(self, state, polity, sid):
        """Trade through the state's towns relative to its share of people (towns, burghers)."""
        trade = state.cells.get("trade")
        if trade is None or float(trade.sum()) <= 0:
            return 1.0
        if getattr(self, "_trade_year", None) != state.year:
            n = len(polity.records)
            own = state.cells["state"].ravel()
            t = np.bincount(own, weights=trade.ravel(), minlength=n)[:n] / float(trade.sum())
            p = polity.people[:n] / max(float(polity.people[:n].sum()), 1e-9)
            self._trade = t / np.maximum(p, 1e-9)
            self._trade_year = state.year
        return float(self._trade[sid]) if sid < len(self._trade) else 1.0

    def _why(self, old, new, general, crisis):
        if new == LIMITED:
            return "the nobles bind their king"
        if old == LIMITED and new == MONARCHY:
            return "the king throws off his council and rules alone"
        if old in REPUBLICS and new == MONARCHY:
            return "a victorious general makes himself ruler" if general else "a strongman makes himself ruler"
        if old == THEOCRACY:
            return "a warlord takes power from the priests"
        if old == CONFED:
            return "the league's war leader makes himself king"
        if new in REPUBLICS:
            return "the king is overthrown and a republic proclaimed"
        if new == THEOCRACY:
            return "the priests take power"
        return "the government changes"

    def _set(self, state, polity, sid, form, why=None, quiet=False):
        rec = polity.records[sid]
        old = rec.get("government")
        if old == form:
            return
        rec["government"] = form
        rec.setdefault("governments", []).append([state.year, form])
        self.form[sid] = CODE[form]
        title = rec["title"]
        polity.retitle(state, sid)
        rulers = state.tables.get("rulers_system")
        if rulers is not None:
            rulers.government_changes(state, polity, sid, CODE.get(old, CHIEF), CODE[form], why)
        if not quiet and why and polity._notable(sid, sid):
            after = f": it is now the {rec['title']}" if rec["title"] != title else ""
            state.event("state", f"In the {title}, {why}{after}.", state_id=int(sid), government=form)
        self.crises[sid] = 0.0

    def _stats(self, polity, alive):
        out = {}
        named = [s for s in alive if polity.records[s]["kind"] != "chiefdom"]
        for f in FORMS[1:]:
            out[f"gov_{f.replace(' ', '_')}"] = sum(1 for s in named if polity.records[s].get("government") == f)
        return out
