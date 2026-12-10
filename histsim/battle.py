"""Battles: two forces meet on a field and one breaks.

This is the one battle model of the project. The history simulation calls it a few times
in each war, for the main armies of the two sides along their front (see
States._battles); the game's field armies will call it whenever two armies meet. Keeping
one function means the two can never disagree about how battles go.

A battle is decided by each side's fighting worth, in log terms:
    numbers        log(men)                     (linear: ancient and medieval battles were
                                                 fought line against line, not all at once)
    quality        log(quality)                 weapons, drill, a martial people and ruler
    command        log(commander)               a great general
    morale         morale_weight * log(morale)  will to stand (the state's cohesion)
    horse          horse share x open ground    riders rule the open plain, not the hills
    tactics        + tactic_edge for each tactic one side has that the other has not
                   adapted to (the phalanx, the legion, horse archery ...)
    ground         the defender's hills and river line; walls if it is a siege
    fortune        a random draw: weather, a flank that held or broke, a leader killed

The side with the larger total wins; the margin says how badly the other side broke. The
loser loses far more than the winner, and more the worse it broke (Cannae: Rome lost most
of its army, Hannibal about a tenth of his).
"""
from dataclasses import dataclass, field
import math


@dataclass
class Force:
    men: float                       # soldiers in the field (any consistent unit)
    quality: float = 1.0             # per-man fighting worth: weapons, drill, a martial people
    commander: float = 1.0           # a great general: > 1
    morale: float = 0.5              # will to stand, 0..1
    horse: float = 0.0               # share of the force mounted, 0..1
    tactics: frozenset = field(default_factory=frozenset)   # tactics it fights with
    adapted: frozenset = field(default_factory=frozenset)   # enemy tactics it has learnt to meet


@dataclass
class Ground:
    open: float = 0.5                # 0 = mountains, forest, marsh; 1 = open plain or steppe
    defence: float = 0.0             # the defender's hills and river line (log strength)
    walls: float = 0.0               # walls, if it is a siege (log strength, before siegecraft)


@dataclass
class BattleRules:
    morale_weight: float = 0.5
    horse_open: float = 0.6          # a mounted force on open ground: + this x horse share x (open - 0.5) x 2
    tactic_edge: float = 0.4         # each tactic the enemy has not adapted to (log strength)
    luck: float = 0.4                # fortune of battle (standard deviation, log strength)
    winner_loss: float = 0.08        # share of the winner's men lost in an even fight
    loser_loss: float = 0.15         # ... the loser's, in a narrow defeat
    rout_loss: float = 0.35          # ... more the worse it broke (up to this extra)


@dataclass
class BattleResult:
    attacker_won: bool
    margin: float                    # how badly the loser broke (log strength, >= 0)
    attacker_loss: float             # share of each side's men lost
    defender_loss: float
    edge: float                      # the attacker's edge before fortune (log strength)


def worth(force: Force, enemy: Force, ground: Ground, rules: BattleRules) -> float:
    """A force's fighting worth against this enemy on this ground (log strength)."""
    w = math.log(max(force.men, 1e-9)) + math.log(max(force.quality, 1e-9)) \
        + math.log(max(force.commander, 1e-9)) + rules.morale_weight * math.log(max(force.morale, 1e-3))
    w += rules.horse_open * force.horse * (ground.open - 0.5) * 2
    w += rules.tactic_edge * len(force.tactics - enemy.tactics - enemy.adapted)
    return w


def battle(attacker: Force, defender: Force, ground: Ground, rules: BattleRules, rng,
           siegecraft: float = 0.0) -> BattleResult:
    """Fight one battle. `rng` is a numpy Generator; `siegecraft` (0..1) is the share of
    the walls' worth the attacker's engines take away."""
    edge = worth(attacker, defender, ground, rules) - worth(defender, attacker, ground, rules) \
        - ground.defence - ground.walls * (1 - siegecraft)
    x = edge + rules.luck * float(rng.standard_normal())
    margin = abs(x)
    broke = math.tanh(margin)
    win_loss = rules.winner_loss * math.exp(-margin)
    lose_loss = rules.loser_loss + rules.rout_loss * broke
    if x >= 0:
        return BattleResult(True, margin, win_loss, lose_loss, edge)
    return BattleResult(False, margin, lose_loss, win_loss, edge)


# ------------------------------------------------------------------------- tactics
@dataclass(frozen=True)
class Tactic:
    """A way of fighting. A state finds it in war, if it has what it needs; it gives an
    edge in battle (BattleRules.tactic_edge) against any enemy that neither fights that way
    nor has learnt to meet it. Enemies learn mostly by being beaten by it, and copy it if
    they can (else they only learn to meet it), so the edge wears off as it spreads: the
    phalanx ruled for some two centuries until the legion beat it; the Swiss pike for fifty
    years until the Landsknechts copied it."""
    key: str
    name: str
    verb: str                     # "fight in close order with long spears": the chronicle's phrase
    needs: tuple = ()             # technologies its state must know (States.knows)
    horse: float = 0.0            # share of its people who must be mounted herders
    others: int = 0               # other tactics it must already fight with
    rarity: float = 30.0          # battles fought, on average, before one is found
    earth: int = 0                # first on Earth (real year), for comparison


TACTICS = (
    # Sumerian infantry in shield-locked ranks with spears (the Stele of the Vultures, ~2450 BCE).
    Tactic("close_order", "close-order spearmen", "fight in close order behind locked shields",
           needs=("bronze",), rarity=40, earth=-2450),
    # Massed chariots with archers (Hyksos, Mitanni, the New Kingdom; Kadesh 1274 BCE).
    Tactic("chariots", "chariot warfare", "fight with massed chariots and archers",
           needs=("chariot",), rarity=15, earth=-1700),
    # Mounted archers who shoot and wheel away (Scythians ~800 BCE; later the Huns and Mongols).
    Tactic("horse_archers", "horse archery", "fight as mounted archers",
           needs=("riding",), horse=0.3, rarity=25, earth=-850),
    # Armoured horsemen who charge home (Assyrian, Persian and Macedonian heavy cavalry).
    Tactic("shock_cavalry", "heavy cavalry", "charge with armoured horsemen",
           needs=("riding", "iron"), rarity=40, earth=-650),
    # Paid, drilled heavy infantry fighting in small handy units (the Roman maniple, Qin's armies).
    Tactic("drilled_infantry", "drilled infantry", "fight in drilled, paid regiments",
           needs=("armies", "iron"), rarity=25, earth=-350),
    # Foot holding the line while horse strikes the flank (Philip and Alexander; Han against the Xiongnu).
    Tactic("combined_arms", "combined arms", "fight with foot, horse and missiles together",
           needs=("armies",), others=2, rarity=30, earth=-340),
)
TACTIC_INDEX = {t.key: i for i, t in enumerate(TACTICS)}


def tactic_set(bits: int) -> frozenset:
    """Tactic indices in a bit mask."""
    return frozenset(i for i in range(len(TACTICS)) if (int(bits) >> i) & 1)
