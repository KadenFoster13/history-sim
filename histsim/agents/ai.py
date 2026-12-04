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


@dataclass
class Situation:
    id: int
    year: int
    power: float
    cohesion: float
    aggression: float           # this state's temper, 0.2 (cautious) .. 2 (warlike)
    wars: int                   # wars we are fighting now
    diplomacy: float = 1.0      # our ruler's skill at diplomacy (x alliances and submissions)
    neighbours: list = field(default_factory=list)


class StateAI:
    """Rulers who go to war when they are clearly stronger along a border, more readily
    when the enemy is busy elsewhere, and who seek allies against a much stronger
    neighbour."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng

    def decide(self, s: Situation, years: float):
        cfg = self.cfg
        actions = []
        if s.wars < cfg.max_wars_per_state:
            best, best_desire = None, 0.0
            for nb in s.neighbours:
                if nb.at_war or nb.truce or nb.allied:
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
                if desire > best_desire:
                    best, best_desire = nb, desire
            if best is not None:
                chance = 1 - np.exp(-best_desire * years / cfg.war_interval_years)
                if self.rng.random() < chance:
                    actions.append(("war", best.id))
        for nb in s.neighbours:                           # small neighbours may submit
            if (not nb.at_war and nb.ratio >= cfg.submit_ratio and nb.threat <= 1 / cfg.submit_ratio
                    and self.rng.random() < cfg.submit_chance * s.diplomacy):
                actions.append(("annex", nb.id))
                break
        for nb in s.neighbours:                           # weaker neighbours may become vassals
            if (not nb.at_war and not nb.truce and not nb.vassal and cfg.vassal_ratio <= nb.ratio < cfg.submit_ratio
                    and nb.threat <= 1 / cfg.vassal_ratio and self.rng.random() < cfg.vassal_chance * s.diplomacy):
                actions.append(("vassal", nb.id))
                break
        for nb in s.neighbours:                           # seek protection against a giant
            if nb.threat > cfg.alliance_threat and not nb.at_war:
                for friend in s.neighbours:
                    if (friend.id != nb.id and not friend.at_war and not friend.allied
                            and friend.ratio > 0.3
                            and self.rng.random() < cfg.alliance_chance * s.diplomacy * (2 if friend.married else 1)):
                        actions.append(("ally", friend.id))
                        break
                break
        return actions
