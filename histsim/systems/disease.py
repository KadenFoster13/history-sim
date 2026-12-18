"""Disease: epidemics of crowd diseases, and the immunity they leave behind.

Crowd diseases (smallpox, measles, plague) live only where many people are packed
together and keep passing them on: towns. Each step, outbreaks break out at a rate per
million townspeople, in a town drawn by its size. Each outbreak gets a deadliness from a
heavy-tailed spread: most kill a few per cent of those they reach, a rare one a third or
more (the Antonine plague, Justinian's, the Black Death).

An outbreak runs its course within the decade it breaks out, in rounds: it passes to
neighbouring cells where people live densely enough to keep it going (sparse foragers and
herders stop it), and along trade routes between towns, by land and sea (the Black Death
came west along the silk roads and the sea lanes). Where it passes it kills its share of
those without immunity, more where people are packed tighter. Survivors stay immune for a
few generations (`immunity` halves every `immunity_half_life` years), so the next outbreak
kills fewer; long-isolated peoples have none (the first-contact epidemics, phase 7).

Layers: `immunity` (0..1). Tables: `epidemics` (one record per outbreak). Stats:
`epidemic_deaths_per_year`, `epidemics_active`.
"""
import numpy as np

from ..core.simulation import System
from .geo import DIRECTIONS4, cell_area_km2, neighbour_index


class Disease(System):
    name = "disease"

    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.area = cell_area_km2(world).astype(np.float32)
        self._nbr = neighbour_index(world.ocean.shape)
        state.add_layer("immunity", np.float32, record="none")
        state.tables["epidemics"] = []
        state.saved_tables.add("epidemics")
        state.stats["epidemic_deaths_per_year"] = 0.0
        state.stats["epidemics_active"] = 0
        self.plagues = []     # plagues that took root: their land, deadliness, next wave

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg = state.config
        dt = self.every
        rng = state.rng.get("disease")
        imm = state.cells["immunity"]
        imm *= np.float32(0.5 ** (dt / cfg.immunity_half_life))     # new generations without it
        deaths = 0.0
        outbreaks = 0
        towns = state.cells.get("settlement")
        if towns is not None and cfg.epidemic_rate > 0:
            townspeople = towns[towns >= cfg.town_min]
            hazard = float(townspeople.sum()) / 1e6 * cfg.epidemic_rate      # outbreaks per year
            n = rng.poisson(hazard * dt) if hazard > 0 else 0
            for _ in range(min(int(n), cfg.epidemics_max_per_step)):
                deaths += self._outbreak(state, rng, towns)
                outbreaks += 1
            deaths += self._waves(state, rng, towns)
        state.stats["epidemic_deaths_per_year"] = deaths / dt
        state.stats["epidemics_active"] = outbreaks

    # ------------------------------------------------------------ outbreak
    def _land_busy(self, state, towns, land):
        """Townspeople and trade (route volume touching its towns) in a plague's land."""
        flat = towns.ravel()
        tw = flat[land]
        people = float(tw[tw >= state.config.town_min].sum())
        trade = state.tables.get("trade")
        volume = 0.0
        if trade is not None:
            inland = np.zeros(flat.size, bool)
            inland[land] = True
            for a, b, v in trade.links:
                if inland[a] or inland[b]:
                    volume += float(v)
        return people, volume

    def _waves(self, state, rng, towns):
        """Plagues that took root come back as the rats breed back, from a town in their
        land, until they die out: more likely the more its towns and trade have shrunk."""
        cfg = state.config
        deaths, keep = 0.0, []
        for p in self.plagues:
            if state.year < p["next"]:
                keep.append(p)
                continue
            people, volume = self._land_busy(state, towns, p["land"])
            ratio = people / p["people"] if p["people"] > 0 else 0.0
            if p["trade"] > 0:
                ratio = 0.5 * ratio + 0.5 * volume / p["trade"]
            end = cfg.plague_end + cfg.plague_town_end * max(0.0, 1 - min(ratio, 1.0))
            flat = towns.ravel()
            seats = p["land"][flat[p["land"]] >= cfg.town_min]
            if not len(seats) or rng.random() < end:
                continue
            start = int(seats[rng.choice(len(seats), p=flat[seats] / flat[seats].sum())])
            p["waves"] += 1
            deaths += self._outbreak(state, rng, towns, start=start,
                                     deadly=p["deadly"] * cfg.plague_wave_deadliness, plague=p)
            p["next"] = state.year + rng.uniform(cfg.plague_wave_min, cfg.plague_wave_max)
            keep.append(p)
        self.plagues = keep
        return deaths

    def _outbreak(self, state, rng, towns, start=None, deadly=None, plague=None):
        cfg, world = state.config, state.world
        pop = state.cells["population"]
        imm = state.cells["immunity"]
        flat_towns = towns.ravel()
        big = np.flatnonzero(flat_towns >= cfg.town_min)
        if not len(big):
            return 0.0
        if start is None:
            start = int(big[rng.choice(len(big), p=flat_towns[big] / flat_towns[big].sum())])
        # Deadliness: a heavy tail (Pareto), most mild, a rare one devastating.
        if deadly is None:
            deadly = min(cfg.epidemic_deadliness_min * float(rng.random()) ** (-1 / cfg.epidemic_deadliness_tail),
                         cfg.epidemic_deadliness_max)
        density = pop.ravel() / self.area.ravel()
        # How readily it passes into a cell: from 0 among scattered people to 1 where they
        # are packed at `epidemic_density` per km2 or more.
        catch = np.clip(density / cfg.epidemic_density, 0, 1).astype(np.float32)
        reached = np.zeros(pop.size, bool)
        reached[start] = True
        frontier = np.array([start])
        # Trade routes from each town (both ways), for jumps.
        trade = state.tables.get("trade")
        routes = {}
        if trade is not None:
            for a, b, v in trade.links:
                routes.setdefault(a, []).append(b)
                routes.setdefault(b, []).append(a)
        for _ in range(cfg.epidemic_rounds):
            if not len(frontier):
                break
            nb = self._nbr[:, frontier].ravel()
            cand = nb[~reached[nb]]
            if cfg.epidemic_trade and routes:
                jumps = [routes.get(int(c), ()) for c in frontier]
                hop = np.fromiter((x for j in jumps for x in j), np.int64)
                if len(hop):
                    hop = hop[~reached[hop]]
                    cand = np.concatenate([cand, hop[rng.random(len(hop)) < cfg.epidemic_trade]])
            cand = np.unique(cand)
            if not len(cand):
                break
            take = cand[rng.random(len(cand)) < cfg.epidemic_spread * catch[cand]]
            reached[take] = True
            frontier = take
        cells = np.flatnonzero(reached)
        p = pop.ravel()
        im = imm.ravel()
        crowd = 0.5 + 0.5 * catch[cells]                 # packed places suffer more
        # A plague's waves strike whatever people's immunity: it lives in the rats.
        killed = p[cells] * deadly * (1 - (0 if plague is not None else im[cells])) * crowd
        p[cells] -= killed
        im[cells] = 1.0
        total = float(killed.sum())
        self._record(state, start, deadly, cells, total, plague)
        if plague is None and deadly >= cfg.plague_deadliness and cfg.plague_wave_max > 0:
            people, volume = self._land_busy(state, towns, cells)
            self.plagues.append({"id": state.tables["epidemics"][-1]["id"], "land": cells, "deadly": deadly,
                                 "people": people, "trade": volume, "waves": 0,
                                 "next": state.year + rng.uniform(cfg.plague_wave_min, cfg.plague_wave_max)})
        return total

    def _record(self, state, cell, deadly, cells, killed, plague=None):
        world = state.world
        r, c = divmod(cell, world.ocean.shape[1])
        lat, lon = round(float(world.grid.lat[r, c]), 2), round(float(world.grid.lon[r, c]), 2)
        culture = int(state.cells["culture"].flat[cell]) if "culture" in state.cells else 0
        namer = state.tables.get("naming")
        lang = namer.language_of(state, culture) if namer is not None and culture else None
        local = lang.spell(lang.word("plague"), capital=False) if lang is not None else None
        cultures = state.tables.get("cultures") or [None]
        people = cultures[culture]["name"] if culture and cultures[culture] else None
        recs = state.tables["epidemics"]
        rec = {"id": len(recs), "year": state.year, "founded": state.year, "ended": state.year,
               "row": r, "col": c, "lat": lat, "lon": lon,
               "deadliness": round(deadly, 3), "cells": int(len(cells)), "deaths": round(killed),
               "culture": culture, "local_name": local,
               "plague": plague["id"] if plague is not None else None,
               "wave": plague["waves"] if plague is not None else 0}
        recs.append(rec)
        if killed >= state.config.epidemic_event_deaths:
            where = f" among the {people}" if people else ""
            word = f" ({local}, they call it)" if local else ""
            area = len(cells) * float(self.area.ravel()[cell])
            state.event("disease", f"A deadly sickness breaks out{where}{word} near {abs(lat):.0f}"
                        f"{'N' if lat >= 0 else 'S'} {abs(lon):.0f}{'E' if lon >= 0 else 'W'}; it kills about "
                        f"{killed / 1e6:.1f} million people across some {area / 1e6:.1f} million km2.",
                        epidemic=rec["id"], deaths=round(killed), lat=lat, lon=lon)
