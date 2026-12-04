"""The chronicle: a written history of a saved run, built from its events and tables
(phase 5 step 4).

The world's history is told in ages, named from what happened in that run (the first
farmers, the first kingdoms, bronze, iron, prophets, empires); each age in chapters
(millennia early on, shorter later); each chapter opens with the world as a whole and goes
on region by region (each large land mass in parts, the smaller ones as isles), events
told in paragraphs and like ones summed up ("three cities were deserted"). Events of a
realm are dated in its rulers' years as well ("in the 12th year of Odi IV").

Also the history of one state (founding, houses and rulers, wars, height, end) and of one
people (origin, language, traits, faith, fate).

Everything is written from the saved run with fixed templates (several phrasings each,
chosen by the event itself), so a run always reads the same.

    histsim chronicle RUN [--from YEAR --to YEAR] [--region NAME] [--out FILE.md]
    histsim chronicle RUN --state NAME        (or --people NAME)
"""
import re
import zlib

import numpy as np

from ..core.calendar import real_label

AGE_RULES = (  # (key, title): when each first happened in the run
    ("farming", "The Age of the First Farmers"),
    ("kingdom", "The Age of the First Kingdoms"),
    ("bronze", "The Age of Bronze"),
    ("iron", "The Age of Iron"),
    ("prophets", "The Age of Prophets"),
    ("empire", "The Age of Empires"),
)
NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _n(k):
    return NUMBERS[k] if 0 <= k < len(NUMBERS) else f"{k:,}"


def _people(x):
    x = float(x)
    if x >= 1e6:
        return f"{x / 1e6:.1f} million".replace(".0 million", " million")
    if x >= 1e4:
        return f"{round(x, -3):,.0f}"
    return f"{round(x, -2):,.0f}"


def _pick(options, *key):
    """One of `options`, chosen by `key` (the same every time)."""
    h = zlib.crc32(repr(key).encode())
    return options[h % len(options)]


def _ordinal(k):
    suffix = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suffix}"


class Chronicle:
    def __init__(self, run, world=None):
        self.run = run
        self.tables = run.tables()
        self.events = run.events()
        self.stats = run.stats()
        self.width = int(run.meta["world_width"])
        self.height = self.width // 2
        self.world = world
        self.dpp = 360.0 / self.width
        self._regions()
        self._rulers_by_state = {}
        for r in self.tables.get("rulers", [])[1:]:
            if r:
                self._rulers_by_state.setdefault(r["state"], []).append(r)

    # ------------------------------------------------------------- places
    def _latlon_of_cell(self, cell):
        r, c = divmod(int(cell), self.width)
        return 90 - (r + 0.5) * self.dpp, -180 + (c + 0.5) * self.dpp

    def _regions(self):
        """Regions: each large land mass in parts (north, south, east, west, heart), the
        small ones together as isles near the nearest large one."""
        self.region_of = None
        world = self.world
        if world is None:
            return
        lm = world.landmass_id
        area = np.bincount(lm.ravel(), minlength=int(lm.max()) + 1).astype(float)
        area[0] = 0
        big = [int(i) for i in np.argsort(-area) if area[i] >= 0.004 * lm.size][:8]
        self._big = big
        lat, lon = world.grid.lat, world.grid.lon
        names = self._landmass_names(big)
        label = np.full(lm.shape, "", object)
        for i in big:
            m = lm == i
            la, lo = lat[m], lon[m]
            # longitudes around the land mass's own middle (it may straddle the date line)
            mid = np.degrees(np.arctan2(np.sin(np.radians(lo)).mean(), np.cos(np.radians(lo)).mean()))
            dlo = (lon - mid + 180) % 360 - 180
            cla, slat, slon = la.mean(), max(la.std(), 1.0), max(np.abs(dlo[m]).std(), 1.0)
            y = (lat - cla) / slat
            x = dlo / slon
            part = np.where(np.hypot(x, y) < 0.6, "the heart of",
                            np.where(np.abs(y) >= np.abs(x), np.where(y > 0, "the north of", "the south of"),
                                     np.where(x > 0, "the east of", "the west of")))
            label[m] = np.char.add(np.char.add(part[m].astype(str), " "), names[i])
        # small land masses: the isles near the closest large one
        from scipy.ndimage import distance_transform_edt
        bigmask = np.isin(lm, big)
        if bigmask.any():
            _, (ri, ci) = distance_transform_edt(~bigmask, return_indices=True)
            near = lm[ri, ci]
            small = (lm > 0) & ~bigmask
            for i in big:
                label[small & (near == i)] = f"the isles off {names[i]}"
        self.region_of = label
        self.region_names = sorted(set(label.ravel()) - {""})

    def _landmass_names(self, big):
        """Each large land mass named for the people who rose highest there."""
        names = {}
        cultures = self.tables.get("cultures") or []
        lm = self.world.landmass_id
        best = {}
        for c in cultures[1:]:
            if not c:
                continue
            r, col = c["origin"]
            i = int(lm[r, col]) if 0 <= r < lm.shape[0] and 0 <= col < lm.shape[1] else 0
            if i in big and c["peak_population"] > best.get(i, (0, ""))[0]:
                best[i] = (c["peak_population"], c["name"])
        used = set()
        for k, i in enumerate(big):
            name = best.get(i, (0, None))[1]
            if not name or name in used:
                name = f"land {k + 1}"
            used.add(name)
            names[i] = f"the {name} lands"
        return names

    def region(self, e):
        """The region an event happened in ("" if unknown)."""
        if self.region_of is None:
            return ""
        lat = e.get("lat")
        lon = e.get("lon")
        if lat is None:
            states = self.tables.get("states") or []
            for key in ("state_id", "winner", "loser"):
                sid = e.get(key)
                if sid is not None and 0 < sid < len(states) and states[sid]:
                    lat, lon = self._latlon_of_cell(states[sid]["capital"])
                    break
            else:
                wid = e.get("war")
                wars = self.tables.get("wars") or []
                if wid is not None and wid < len(wars) and wars[wid]:
                    sid = wars[wid]["attackers"][0]
                    if 0 < sid < len(states) and states[sid]:
                        lat, lon = self._latlon_of_cell(states[sid]["capital"])
                cid = e.get("culture")
                cultures = self.tables.get("cultures") or []
                if lat is None and cid is not None and 0 < cid < len(cultures) and cultures[cid]:
                    r, c = cultures[cid]["origin"]
                    lat, lon = 90 - (r + 0.5) * self.dpp, -180 + (c + 0.5) * self.dpp
                fid = e.get("faith")
                faiths = self.tables.get("faiths") or []
                if lat is None and fid is not None and 0 < fid < len(faiths) and faiths[fid]:
                    r, c = faiths[fid]["origin"]
                    lat, lon = 90 - (r + 0.5) * self.dpp, -180 + (c + 0.5) * self.dpp
        if lat is None:
            return ""
        r = int(np.clip((90 - lat) / self.dpp, 0, self.height - 1))
        c = int(np.clip((lon + 180) / self.dpp, 0, self.width - 1))
        name = self.region_of[r, c]
        if not name:   # at sea: the nearest land's region
            for d in range(1, 6):
                block = self.region_of[max(r - d, 0):r + d + 1, max(c - d, 0):c + d + 1]
                vals = [v for v in block.ravel() if v]
                if vals:
                    return max(set(vals), key=vals.count)
        return name

    # --------------------------------------------------------------- dates
    def when(self, year):
        return real_label(year)

    def reign_date(self, sid, year):
        """'the 12th year of Odi IV' for state `sid` in `year`, if a named ruler reigned."""
        for r in self._rulers_by_state.get(sid, []):
            if r["from"] <= year and (r["to"] is None or r["to"] > year):
                k = year - r["from"] + 1
                return f"the {_ordinal(k)} year of {r['name']}"
        return None

    # ---------------------------------------------------------------- ages
    def ages(self):
        """(start year, title) of each age, in order, from when things first happened."""
        firsts = {}
        dom = [e["year"] for e in self.events if e["kind"] == "domestication"]
        if dom:
            firsts["farming"] = min(dom)
        for s in (self.tables.get("states") or [])[1:]:
            if not s:
                continue
            for y, k in s.get("kinds", []):
                if k == "kingdom":
                    firsts["kingdom"] = min(firsts.get("kingdom", 10 ** 9), y)
                if k == "empire":
                    firsts["empire"] = min(firsts.get("empire", 10 ** 9), y)
        for inv in self.tables.get("inventions") or []:
            if inv and inv.get("first") and inv["tech"] in ("bronze", "iron"):
                firsts[inv["tech"]] = inv["founded"]
        uni = [f["founded"] for f in (self.tables.get("faiths") or [])[1:] if f and f["kind"] == "universal"]
        if uni:
            firsts["prophets"] = min(uni)
        ages = [(self.run.first_year, "The Age of Foragers")]
        for key, title in AGE_RULES:
            if key in firsts:
                ages.append((firsts[key], title))
        ages.sort()
        out = []
        for y, t in ages:   # an age needs room before the next
            if out and y - out[-1][0] < 100:
                out[-1] = (out[-1][0], t)
            else:
                out.append((y, t))
        return out

    def chapters(self, start, end):
        """Chapter spans: millennia before 5000 BCE, five centuries to 1000 BCE, two
        centuries to 1 CE, then centuries."""
        out = []
        y = start
        while y < end:
            step = 1000 if y < 5000 else 500 if y < 9000 else 200 if y < 10000 else 100
            nxt = min((y // step + 1) * step, end)
            out.append((y, nxt))
            y = nxt
        return out

    # ------------------------------------------------------------- writing
    def write(self, start=None, end=None, region=None):
        start = self.run.first_year if start is None else start
        end = self.run.last_year + 1 if end is None else end
        lines = [f"# A chronicle of the world", "",
                 f"*{self.when(start)} to {self.when(end - 1)}. World {self.run.meta['world_seed']}, "
                 f"history seed {self.run.meta['sim_seed']}.*", ""]
        ages = self.ages()
        for k, (a0, title) in enumerate(ages):
            a1 = ages[k + 1][0] if k + 1 < len(ages) else self.run.last_year + 1
            lo, hi = max(a0, start), min(a1, end)
            if lo >= hi:
                continue
            lines += [f"## {title}", "", f"*From {self.when(a0)}.*", ""]
            for c0, c1 in self.chapters(lo, hi):
                lines += self.chapter(c0, c1, region)
        return "\n".join(lines) + "\n"

    def chapter(self, y0, y1, region=None):
        evs = [e for e in self.events if y0 <= e["year"] < y1]
        out = [f"### {self.when(y0)} to {self.when(y1 - 1)}", ""]
        if region is None:
            out += [self.overview(y0, y1, evs), ""]
        by_region = {}
        for e in evs:
            by_region.setdefault(self.region(e), []).append(e)
        for name in sorted(by_region, key=lambda n: (n == "", n)):
            if region is not None and region.lower() not in name.lower():
                continue
            paragraph = self.region_text(by_region[name])
            if paragraph:
                head = name[:1].upper() + name[1:] if name else "Elsewhere"
                out += [f"**{head}.** {paragraph}", ""]
        return out if len(out) > 2 else []

    def overview(self, y0, y1, evs):
        st = self.stats
        years = st.get("year")
        parts = []
        if years is not None and len(years):
            i = int(np.clip(np.searchsorted(years, y1 - 1), 0, len(years) - 1))
            j = int(np.clip(np.searchsorted(years, y0), 0, len(years) - 1))
            pop1, pop0 = st["world_population"][i], st["world_population"][j]
            trend = "grew" if pop1 > pop0 * 1.1 else "fell" if pop1 < pop0 * 0.9 else "held"
            parts.append(_pick([f"The world's people {trend} from {_people(pop0)} to {_people(pop1)}.",
                                f"In these years the world's people {trend} from {_people(pop0)} to "
                                f"{_people(pop1)}."], y0, "pop") if trend != "held" else
                         f"The world's people held at about {_people(pop1)}.")
            states, kingdoms, empires = st.get("states"), st.get("kingdoms"), st.get("empires")
            if states is not None and states[i] > 0:
                k, emp = int(kingdoms[i] - empires[i]), int(empires[i])
                bits = [f"{int(states[i]):,} states"]
                if k or emp:
                    bits.append(f"{k:,} of them kingdoms" + (f" and {emp:,} empires" if emp else ""))
                parts.append("By the end there were " + ", ".join(bits) + ".")
            uni = st.get("universal_share")
            if uni is not None and uni[i] > 0.01:
                parts.append(f"{uni[i] * 100:.0f}% of people followed a universal faith.")
        largest = [e for e in self.events if e["kind"] == "state" and "largest state in the world" in e["text"]
                   and e["year"] < y1]
        if largest:
            parts.append(largest[-1]["text"].replace("is now", "was by then"))
        firsts = [e for e in evs if e["kind"] == "technology" and e.get("first")]
        if firsts:
            names = [_tech_phrase(e) for e in firsts]
            parts.append("First in the world: " + _join(names) + ".")
        deaths = sum(_deaths(e) for e in evs if e["kind"] == "disease")
        if deaths > 0:
            parts.append(f"Plagues killed about {_people(deaths)}.")
        return " ".join(parts)

    def region_text(self, evs):
        """A paragraph for one region in one chapter."""
        say = []
        by = {}
        for e in evs:
            by.setdefault(e["kind"], []).append(e)
        dom = by.get("domestication", [])
        if dom:
            say.append(_pick(["People here began to tame ", "Here people tamed "], dom[0]["year"])
                       + _join(sorted({_species(e) for e in dom})) + ".")
        tech = [e for e in by.get("technology", [])]
        if tech:
            say.append(" ".join(self._dated(e, e["text"]) for e in tech[:4])
                       + (f" Other peoples here learned {_n(len(tech) - 4)} more things by themselves." if len(tech) > 4 else ""))
        for e in by.get("environment", []) + by.get("drought", [])[:2] + by.get("migration", []):
            say.append(self._dated(e, e["text"]))
        if len(by.get("drought", [])) > 2:
            say.append(f"{_n(len(by['drought']) - 2).capitalize()} more great droughts struck.")
        for e in by.get("culture", [])[:4]:
            say.append(self._dated(e, e["text"]))
        if len(by.get("culture", [])) > 4:
            say.append(f"{_n(len(by['culture']) - 4).capitalize()} more peoples changed or parted.")
        sett = by.get("settlement", [])
        if sett:
            gone = [e for e in sett if "deserted" in e["text"]]
            rest = [e for e in sett if "deserted" not in e["text"]]
            for e in rest[:3]:
                say.append(self._dated(e, e["text"]))
            if gone:
                names = [e["text"].split(",")[0] for e in gone]
                say.append(f"{_n(len(gone)).capitalize()} {'city was' if len(gone) == 1 else 'cities were'} "
                           f"deserted: {_join(names[:5])}{' and others' if len(names) > 5 else ''}.")
        for e in by.get("state", [])[:6]:
            say.append(self._dated(e, e["text"]))
        if len(by.get("state", [])) > 6:
            say.append(f"{_n(len(by['state']) - 6).capitalize()} more states rose, fell or changed.")
        wars = by.get("war", [])
        if wars:
            say.append(self._wars_text(wars))
        rulers = by.get("ruler", [])
        if rulers:
            say.append(self._rulers_text(rulers))
        for e in by.get("faith", [])[:4]:
            say.append(self._dated(e, e["text"]))
        for e in by.get("disease", []):
            say.append(self._dated(e, e["text"]))
        # Dated sentences in order of time; sums and counts after them.
        dated = sorted((x for x in say if x and x.startswith(("In ", "About ", "By "))), key=_year_of)
        rest = [x for x in say if x and not x.startswith(("In ", "About ", "By "))]
        return " ".join(dated + rest)

    def _dated(self, e, text):
        sid = e.get("state_id") or e.get("winner")
        local = self.reign_date(sid, e["year"]) if sid else None
        when = self.when(e["year"])
        lead = _pick([f"In {when}", f"About {when}", f"By {when}"], e["year"], e["kind"]) \
            if e["kind"] in ("technology", "domestication", "culture", "settlement") else f"In {when}"
        if local:
            lead += f", {local}"
        first = text.split()[0] if text.split() else ""
        if first in ("The", "A", "An", "People", "Farmers", "Rising", "Driven", "In", "Peace:"):
            text = text[:1].lower() + text[1:]
        return f"{lead}, {text}"

    def _wars_text(self, wars):
        if len(wars) <= 3:
            return " ".join(self._dated(e, e["text"]) for e in wars)
        starts = [e for e in wars if "goes to war" in e["text"]]
        ends = [e for e in wars if e["text"].startswith("Peace") or "draw" in e["text"]]
        other = [e for e in wars if e not in starts and e not in ends]
        attackers = {}
        for e in starts:
            who = e["text"].split(" goes to war")[0].replace("The ", "the ", 1)
            attackers[who] = attackers.get(who, 0) + 1
        bits = []
        for who, k in sorted(attackers.items(), key=lambda kv: -kv[1])[:3]:
            bits.append(f"{who} began {_n(k)} {'war' if k == 1 else 'wars'}")
        text = (_pick(["These were years of war: ", "War was seldom far off: "], wars[0]["year"])
                + _join(bits) + ".") if bits else ""
        for e in (ends + other)[:4]:
            text += " " + self._dated(e, e["text"])
        return text.strip()

    def _rulers_text(self, evs):
        if len(evs) <= 3:
            return " ".join(self._dated(e, e["text"]) for e in evs)
        overthrown = [e for e in evs if "overthrown" in e["text"]]
        crises = [e for e in evs if "war of succession" in e["text"]]
        generals = [e for e in evs if "great general" in e["text"]]
        text = []
        if overthrown:
            text.append(f"{_n(len(overthrown)).capitalize()} {'ruler was' if len(overthrown) == 1 else 'rulers were'} "
                        f"overthrown here.")
        for e in crises[:2]:
            text.append(self._dated(e, e["text"]))
        for e in generals[:2]:
            text.append(self._dated(e, e["text"]))
        great = self._great_rulers(evs)
        if great:
            text.append(_join(great) + (" reigned in these years." if len(great) > 1 else " reigned in these years."))
        return " ".join(text)

    def _great_rulers(self, evs):
        ids = {e.get("ruler") for e in evs if e.get("ruler")}
        rulers = self.tables.get("rulers") or []
        states = self.tables.get("states") or []
        out = []
        for rid in sorted(i for i in ids if i):
            r = rulers[rid] if rid < len(rulers) else None
            if r and r.get("epithet"):
                s = states[r["state"]] if r["state"] < len(states) else None
                out.append(f"{r['name']} of the {s['title']}" if s else r["name"])
        return out[:4]

    # ------------------------------------------------- one state, one people
    def state_history(self, name):
        states = [s for s in (self.tables.get("states") or [])[1:] if s and name.lower() in s["title"].lower()]
        if not states:
            return f"No state called {name} in this run.\n"
        s = max(states, key=lambda s: s["peak_people"])
        sid = s["id"]
        lines = [f"# The {s['title']}", ""]
        founded, ended = self.when(s["founded"]), self.when(s["ended"]) if s["ended"] is not None else None
        parent = (self.tables["states"][s["parent"]] or {}).get("title") if s.get("parent") else None
        culture = (self.tables["cultures"][s["culture"]] or {}).get("name") if s.get("culture") else None
        intro = f"Founded in {founded}" + (f" by the {culture}" if culture else "") \
            + (f", out of the {parent}" if parent else "") + f", with its seat at {s['capital_name']}."
        kinds = s.get("kinds", [])
        if len(kinds) > 1:
            intro += " It became " + _join([f"{'an' if k[0] in 'aeiou' else 'a'} {k} in {self.when(y)}" for y, k in kinds[1:]]) + "."
        govs = [g for g in s.get("governments", []) if g[1] != "chieftainship"]
        if govs:
            first = govs[0][1]
            intro += f" It was {'an' if first[0] in 'aeiou' else 'a'} {first}" + (
                "; later " + _join([f"{'an' if g[0] in 'aeiou' else 'a'} {g} from {self.when(y)}" for y, g in govs[1:]])
                if len(govs) > 1 else "") + "."
        intro += f" At its height, in {self.when(s['peak_year'])}, it ruled {_people(s['peak_people'])} people."
        if ended:
            intro += f" It ended in {ended}: {s.get('fate') or 'its people went their own ways'}."
        lines += [intro, ""]
        rulers = self._rulers_by_state.get(sid, [])
        houses = self.tables.get("dynasties") or []
        if rulers:
            lines += ["## Rulers", ""]
            current = None
            chosen = 0
            for r in rulers:
                if r.get("office") and not r.get("epithet"):   # magistrates and priests: only the notable
                    chosen += 1
                    current = None
                    continue
                if chosen:
                    lines.append(f"- ({chosen} magistrates or priest-rulers)")
                    chosen = 0
                h = houses[r["dynasty"]] if r["dynasty"] < len(houses) else None
                if h and r["dynasty"] != current:
                    current = r["dynasty"]
                    lines += (["", ] if lines[-1] != "" else []) + [
                        f"*The house of {h['name']} ({h['reason']}, {self.when(h['founded'])}).*", ""]
                end = self.when(r["to"]) if r["to"] is not None else "on"
                how = {"died": "", "overthrown": ", overthrown", "capital": ", fell with the capital",
                       "the state ended": "", "term": "", "deposed": ", deposed"}.get(r.get("end") or "", "")
                if r.get("office"):
                    how = f" ({r['office']}){how}"
                lines.append(f"- {r['name']}, {self.when(r['from'])} to {end}{how}")
            if chosen:
                lines.append(f"- ({chosen} magistrates or priest-rulers)")
            lines.append("")
        wars = [w for w in (self.tables.get("wars") or []) if w and (sid in w["attackers"] or sid in w["defenders"])]
        if wars:
            won = sum(1 for w in wars if (w["outcome"] == "attacker") == (sid in w["attackers"])
                      and w["outcome"] != "stalemate")
            lines += ["## Wars", "", f"It fought {_n(len(wars))} wars and came out ahead in {_n(won)}.", ""]
        evs = [e for e in self.events if e.get("state_id") == sid or e.get("winner") == sid or e.get("loser") == sid]
        if evs:
            lines += ["## Events", ""] + [f"- {self._dated(e, e['text'])}" for e in evs] + [""]
        return "\n".join(lines) + "\n"

    def people_history(self, name):
        cultures = [c for c in (self.tables.get("cultures") or [])[1:] if c and c["name"].lower() == name.lower()]
        if not cultures:
            return f"No people called {name} in this run.\n"
        c = cultures[0]
        langs = self.tables.get("languages") or []
        fam = langs[c["family"]].get("family_name") if c["family"] < len(langs) and langs[c["family"]] else None
        parent = (self.tables["cultures"][c["parent"]] or {}).get("name") if c.get("parent") else None
        lines = [f"# The {c['name']}", ""]
        text = (f"The {c['name']} first appear in {self.when(c['founded'])}"
                + (f", parting from the {parent}" if parent else "")
                + (f"; they speak one of the {fam}" if fam else "") + ".")
        text += f" At their height they numbered {_people(c['peak_population'])}."
        traits = c.get("traits") or {}
        words = {"martial": ("warlike", "peaceable"), "mercantile": ("given to trade", None),
                 "seafaring": ("a seafaring people", "a people of the land"),
                 "centralised": ("used to strong rule", "wary of kings"), "pious": ("devout", None),
                 "open": ("open to strangers' ways", "keeping to their own ways")}
        marks = []
        for k, v in traits.items():
            hi, lo = words.get(k, (None, None))
            if v >= 0.65 and hi:
                marks.append(hi)
            elif v <= 0.35 and lo:
                marks.append(lo)
        if marks:
            text += " They were " + _join(marks) + "."
        if c.get("ended") is not None:
            text += f" They were no more by {self.when(c['ended'])}."
        lines += [text, ""]
        states = [s for s in (self.tables.get("states") or [])[1:] if s and s["culture"] == c["id"]
                  and s["kind"] != "chiefdom"]
        if states:
            top = sorted(states, key=lambda s: -s["peak_people"])[:5]
            lines += ["Their greatest realms: " + _join([f"the {s['title']} ({self.when(s['founded'])})" for s in top]) + ".", ""]
        evs = [e for e in self.events if e.get("culture") == c["id"]]
        if evs:
            lines += [f"- {self._dated(e, e['text'])}" for e in evs] + [""]
        return "\n".join(lines) + "\n"


def _year_of(sentence):
    """The year a dated sentence opens with, for sorting (BCE negative)."""
    m = re.match(r"(?:In|About|By) (\d+) (BCE|CE)", sentence)
    if not m:
        return 10 ** 9
    y = int(m.group(1))
    return -y if m.group(2) == "BCE" else y


def _join(items):
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _tech_phrase(e):
    t = e.get("tech", "")
    return {"pottery": "pottery", "plough": "the plough", "copper": "copper working", "bronze": "bronze",
            "iron": "iron", "writing": "writing", "wheel": "the wheel", "sailing": "sails",
            "coinage": "coins"}.get(t, t.replace("_", " "))


def _species(e):
    text = e["text"]
    if " tame the " in text:
        return re.sub(r" \(.*?\)", "", text.split(" tame the ")[-1].rstrip("."))
    return re.sub(r" \(.*?\)", "", e.get("species", "a wild species").replace("_", " "))


def _deaths(e):
    import re
    m = re.search(r"kills about ([0-9.]+) (million|thousand)?", e["text"])
    if not m:
        return 0.0
    x = float(m.group(1))
    return x * (1e6 if m.group(2) == "million" else 1e3 if m.group(2) == "thousand" else 1)


def chronicle_text(run, world=None, start=None, end=None, region=None, state=None, people=None):
    c = Chronicle(run, world)
    if state:
        return c.state_history(state)
    if people:
        return c.people_history(people)
    return c.write(start, end, region)
