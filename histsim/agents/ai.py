"""Decisions: every state chooses its actions through one step, `decide(situation)`.

The built-in AI below is the only decider for now; a human player will later be
another implementation of the same step for one state, through the viewer.

A Situation is everything a ruler can see when deciding: its own strength and wars,
and each neighbour's relative strength along the shared border, whether they are at war,
under a truce or allied. Actions are tuples:
    ("war", target_state_id)
    ("annex", target_state_id)   a much weaker neighbour submits without war
    ("ally", other_state_id)
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Neighbour:
    id: int
    border: float               # shared border length, in ~50 km cells (800-px map cells)
    ratio: float                # our strength / theirs along that border
    at_war: bool                # we are at war with them
    truce: bool                 # a truce forbids war for now
    allied: bool
    their_wars: int             # wars they are fighting (with anyone)
    same_family: bool           # their rulers' language is related to ours
    threat: float               # how much stronger they are than us overall (their power / ours)
    refugees: float = 0.0       # famine refugees between us lately, as a share of the smaller's people
    faith: int = 0              # 1 = one universal faith, -1 = differing organised faiths, 0 = neither
    vassal: bool = False        # they are already someone's vassal
    married: bool = False       # our ruling houses married lately
    claim: float = 0.0          # we hold this share of a natural land they hold part of (0 = none)
    inside: bool = False        # ... and they live mostly in that land
    barrier: float = 0.0        # how much our border with them runs along a natural barrier (0..1)
    pull: float = 0.0           # taking them would give us a natural border (their other edges closed in, ours open)
    mines: float = 0.0          # the richest mine of theirs within a few days' march of our border (yield)
    lack: bool = False          # they work a metal we use but do not mine (tin for our bronze)
    restore: float = 0.0        # our claim on land of theirs that our realm (or the one we succeed) once ruled
    restore_inside: bool = False  # ... and they live mostly in that land
    owed: bool = False          # they stopped paying us tribute or an indemnity lately
    restraint: float = 1.0      # under a truce: how much it still holds back war on them (0 = forbids)
    rep: float = 0.0            # their reputation (0 = neutral, below = bad standing)


@dataclass
class Situation:
    id: int
    year: int
    power: float
    cohesion: float
    aggression: float           # this state's temper, 0.2 (cautious) .. 2 (warlike)
    wars: int                   # wars we are fighting now
    diplomacy: float = 1.0      # our ruler's skill at diplomacy (x alliances and submissions)
    rep: float = 0.0            # our reputation
    neighbours: list = field(default_factory=list)


class StateAI:
    """Rulers who go to war when they are clearly stronger along a border, more readily
    when the enemy is busy elsewhere, and who seek allies against a much stronger
    neighbour."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.aims = {}              # target -> what the last war declared on it was for

    def decide(self, s: Situation, years: float):
        cfg = self.cfg
        actions = []
        self.aims = {}
        if s.wars < cfg.max_wars_per_state:
            best, best_desire, best_aim = None, 0.0, "conquest"
            for nb in s.neighbours:
                if nb.at_war or nb.allied or (nb.truce and nb.restraint <= 0):
                    continue
                desire = max(0.0, np.log(max(nb.ratio, 1e-9)) - cfg.war_margin)
                if nb.ratio > 0.8:                         # rivals of similar strength fight too
                    desire += cfg.rivalry
                # Famine refugees crossing a border breed war: hosts push them back, the
                # newcomers seize land (the Goths after 376).
                desire += cfg.refugee_war * min(nb.refugees / cfg.refugee_war_share, 1.0)
                desire *= s.aggression * (1.6 if nb.their_wars else 1.0) * (0.7 if nb.same_family else 1.0)
                desire *= cfg.holy_war if nb.faith < 0 else (cfg.faith_peace if nb.faith > 0 else 1.0)
                desire *= cfg.marriage_peace if nb.married else 1.0
                desire *= min(1.0, nb.border / 4)          # a few border cells: little to gain
                # What the war is for (it sets the terms sought at the peace): the largest pull.
                parts = {"rivalry" if 0.8 < nb.ratio < 1.25 else "conquest": desire}
                # Rivals for supremacy: neighbours of one people (language family) and like
                # strength contend for the mastery of their land, however short the border (Upper
                # and Lower Egypt, the Sumerian cities, the Warring States, the Greek leagues).
                if (cfg.peer_rivalry > 0 and nb.same_family
                        and 1 / cfg.peer_band <= nb.ratio <= cfg.peer_band):
                    desire += cfg.peer_rivalry * s.aggression
                    parts["rivalry"] = parts.get("rivalry", 0.0) + cfg.peer_rivalry * s.aggression
                # The whole land: a ruler who holds most of a natural land wants the rest (the Two
                # Lands of Egypt, Sumer and Akkad, all under heaven), however short the border.
                # Claims: land our realm (or the realm we succeed) once ruled (the reunifications
                # of Egypt and China, Justinian's reconquest). Whichever pull is stronger counts.
                if nb.claim > 0 or nb.restore > 0:
                    desire += max(cfg.land_claim * nb.claim, cfg.claim_war * nb.restore) * s.aggression
                    parts["claim"] = max(cfg.land_claim * nb.claim, cfg.claim_war * nb.restore) * s.aggression
                # A natural border: a weaker neighbour whose land runs up to sea, mountains or
                # desert is worth taking to hold that line (Rome to the Rhine and Danube).
                if nb.pull > 0 and nb.ratio >= 1:
                    desire += cfg.border_pull * nb.pull * s.aggression
                    parts["border"] = cfg.border_pull * nb.pull * s.aggression
                # Mines: silver, gold, copper and tin near the border are worth a war (Laurion,
                # Spain's silver, Cyprus's copper), the more if we have none of that metal.
                if nb.mines > 0:
                    v = (cfg.resource_war * min(1.0, nb.mines / cfg.resource_war_value)
                         * (1 + cfg.resource_lack * nb.lack) * s.aggression)
                    desire += v
                    parts["mines"] = v
                # A neighbour who stopped paying what it owed us (the Persian Wars began so).
                if nb.owed:
                    desire += cfg.default_war * s.aggression
                    parts["money"] = cfg.default_war * s.aggression
                # ... and a border already on such a line is seldom crossed (the Pyrenees).
                desire *= 1 - cfg.border_restraint * nb.barrier
                if nb.truce:                               # a truce holds back, but may be broken
                    desire *= nb.restraint
                if desire > best_desire:
                    best, best_desire = nb, desire
                    best_aim = max(parts, key=parts.get)
            if best is not None:
                chance = 1 - np.exp(-best_desire * years / cfg.war_interval_years)
                if self.rng.random() < chance:
                    actions.append(("war", best.id))
                    self.aims[best.id] = best_aim
        for nb in s.neighbours:                           # small neighbours may submit
            # A neighbour living inside a land we mostly hold submits sooner (the land is ours).
            need = (cfg.land_submit_ratio if ((nb.inside and nb.claim >= cfg.land_claim_from)
                                              or (nb.restore_inside and nb.restore >= cfg.claim_from))
                    else cfg.submit_ratio)
            if (not nb.at_war and nb.ratio >= need and nb.threat <= 1 / need
                    and self.rng.random() < cfg.submit_chance * s.diplomacy):
                actions.append(("annex", nb.id))
                break
        for nb in s.neighbours:                           # weaker neighbours may become vassals
            if (not nb.at_war and not nb.truce and not nb.vassal and cfg.vassal_ratio <= nb.ratio < cfg.submit_ratio
                    and nb.threat <= 1 / cfg.vassal_ratio and self.rng.random() < cfg.vassal_chance * s.diplomacy):
                actions.append(("vassal", nb.id))
                break
        for nb in s.neighbours:                           # seek protection against a giant
            # ... sooner against one in bad standing; a state in bad standing finds fewer friends.
            if nb.threat > cfg.alliance_threat * np.exp(cfg.reputation_coalition * min(nb.rep, 0.0)) and not nb.at_war:
                for friend in s.neighbours:
                    if (friend.id != nb.id and not friend.at_war and not friend.allied
                            and friend.ratio > 0.3
                            and self.rng.random() < cfg.alliance_chance * s.diplomacy * (2 if friend.married else 1)
                            * np.exp(cfg.reputation_alliance * (min(s.rep, 0.0) + min(friend.rep, 0.0)))):
                        actions.append(("ally", friend.id))
                        break
                break
        return actions
