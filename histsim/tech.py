"""The web of technologies (phase 4: roughly to the end of the ancient world).

Each technology has prerequisites (other technologies), needs (what a place must have to
find, take up or keep it) and a rarity (how hard it is to find). Knowledge is kept per
cell as a bit mask (bit i = TECHS[i] known), so it has a geography: it is found where
the needs are met and many connected people live, spreads to neighbours that can use it,
and fades where what keeps it alive is gone. See systems/technology.py.

Needs (per cell, recomputed every step; `_near` ones are fixed facts of the land):
  people        anyone living there
  farming       farmers                      settled     settled (not shifting) farming
  herds         cattle or horses kept        cattle      cattle kept
  horse         horses kept
  towns         a town within ~150 km        state       part of a state
  kingdom       part of a kingdom or empire
  water         on a coast or a big river    hills       steep land nearby
  copper_near / tin_near / iron_near / precious_near (gold or silver)   ore within reach
  irrigable_near                             river land that canals could water
  dry_irrigable_near                         ... in dry country, where canals are worth digging
                                             (first dug by villagers on the Mesopotamian plain,
                                             before towns: Samarra, Choga Mami ~6000 BCE)
  smiths        people who already work copper (iron is first smelted by smiths, near rich
                ore, after long practice: see LAG; once known it is smelted anywhere, as bog
                iron and laterite are nearly everywhere: sub-Saharan Africa went from stone
                to iron)
  Wet-rice farmers count as irrigable_near, and on river land as dry_irrigable_near too:
  a paddy is a canal work (bunds, levelled fields, channels), first built on the lower
  Yangtze by villagers who also had rain.
The plough is used by farmers, but cattle herders keep and pass it on (ox-drawn ploughs
crossed the herding country between the farming valleys of the Near East and India).
Manuring and rotation need no plough: hoe farmers manured, composted and rotated too
(Mesoamerica's milpa with beans and chinampa muck, Andean llama dung, West African
compound fields).
Canal and paddy works are found on river land, but any farmers pass the knowledge on: it
waters only irrigable land and paddies (systems/farming.py), so it does nothing where
there is neither, yet it crosses dry-field country between them (paddies went from the
Yangtze through Shandong and Liaodong to Korea, and on to Japan).

`needs` are what a place must have to use it (and so to take it up from neighbours),
`finds` what it must have as well to find it first (iron is found in towns, then smelted
by villagers wherever there is ore), `keeps` what keeps it alive (default: the needs);
knowledge whose keepers are gone fades within a few centuries (writing lost in Greece's
dark age, Tasmania).

`earth` is the first date on Earth (real year, negative = BCE), for calibration; `effect`
says what it will do (from phase 4 step 2 on; step 1 adds no effects).
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Tech:
    key: str
    name: str                 # English name, for graphs and the chronicle
    verb: str                 # "learn to smelt bronze": the chronicle's phrase
    group: str                # farming, metals, transport, rule, building
    prereqs: tuple = ()
    needs: tuple = ("people",)   # to use it (and so to take it up from neighbours)
    keeps: tuple = None       # to keep it (None = same as needs)
    finds: tuple = ()         # needed as well to find it in the first place
    rarity: float = 1.0       # higher = rarer (waiting time for a reference population)
    crowd: float = 0.0        # how much finding it needs many connected people (0 = not at all)
    lag: float = 0.0          # years it takes at the least, however many could find it (see LAG)
    earth: int = 0
    effect: str = ""

    @property
    def keep_needs(self):
        return self.needs if self.keeps is None else self.keeps

    @property
    def find_needs(self):
        return self.needs + self.finds


T = Tech
TECHS = (
    # ---- farming
    T("pottery", "pottery", "learn to fire pottery", "farming", needs=("people",), rarity=8,
      earth=-14000, effect="storage: famine milder"),
    T("plough", "the plough", "learn to plough with oxen", "farming", needs=("herds",),
      finds=("farming",), rarity=4, crowd=0.3, earth=-4000, effect="rain-fed intensification ceiling up"),
    T("terraces", "terracing", "learn to terrace their hillsides", "farming", needs=("farming", "hills"),
      keeps=("farming",), rarity=2, crowd=0.3, earth=-3000, effect="steep land can be intensified"),
    # Found by farmers by dry, irrigable land; passed on by farmers and herders alike, so it
    # reaches oases held by herders (who turn to the watered fields once they have it).
    T("canals", "irrigation canals", "dig irrigation canals", "farming", needs=("tillers_or_herders",),
      finds=("farming", "dry_irrigable_near"), rarity=2, crowd=0.3, earth=-5000,
      effect="dry irrigable land watered (canal_irrigation per cell)"),
    T("manuring", "manuring and crop rotation", "learn to manure and rotate their fields", "farming",
      needs=("farming",), finds=("settled",), rarity=12, crowd=0.5, earth=-1000,
      effect="rain-fed ceiling up again"),
    # ---- metals
    # Herders mined and smelted too (Sinai, the Iranian highlands, the Zeravshan, the steppe:
    # Maikop, Sintashta), and carried the craft across country no farmer held (0.56).
    T("copper", "copper working", "learn to work copper", "metals", needs=("tillers_or_herders", "copper_near"),
      keeps=("tillers_or_herders",), rarity=3, crowd=0.3, earth=-5000, effect="small war and tool bonus"),
    T("bronze", "bronze", "learn to smelt bronze", "metals", ("copper",),
      needs=("tillers_or_herders", "copper_near", "tin_near"), finds=("towns",), rarity=4, crowd=0.8, earth=-3300,
      effect="war bonus; drives the tin trade"),
    T("iron", "iron working", "learn to smelt iron", "metals", needs=("people",),
      finds=("farming", "towns", "smiths", "iron_near"), rarity=60, crowd=1.0, earth=-1200, effect="cheap metal: war, ploughs, clearing"),
    # ---- transport
    T("wheel", "the wheel and cart", "build the first wheeled carts", "transport", needs=("herds",),
      finds=("farming",), rarity=10, crowd=0.5, earth=-3500, effect="travel on open land cheaper"),
    # Found by people who live off their herds (Botai and the Pontic-Caspian steppe), not by
    # farmers who keep a few horses; anyone with horses can learn it from neighbours. Rarity 2:
    # the steppe's 1-2 million herders find it ~1,500 years after they first keep horses.
    T("riding", "riding", "learn to ride horses", "transport", needs=("horse",), finds=("herders",), rarity=2,
      earth=-3500, effect="herder and state reach up; raids"),
    T("chariot", "the war chariot", "build war chariots", "transport", ("wheel", "bronze"), needs=("horse",),
      finds=("towns",), rarity=6, crowd=0.8, earth=-2000, effect="war bonus on open land"),
    T("sailing", "boats and sailing", "learn to sail", "transport", needs=("water",), finds=("farming",),
      rarity=8, crowd=0.3, earth=-3500, effect="river and coastal travel and trade"),
    T("roads", "built roads", "build roads", "transport", ("wheel",), needs=("state",), finds=("kingdom",),
      rarity=10, crowd=0.8, earth=-2000, effect="travel inside a state cheaper: reach up"),
    # ---- rule
    T("counting", "counting and the calendar", "keep counts and a calendar", "rule", needs=("towns",),
      rarity=3, crowd=0.5, earth=-3500, effect="needed for bureaucracy"),
    T("writing", "writing", "invent writing", "rule", ("counting",), needs=("towns",), finds=("state",),
      rarity=4, crowd=1.8, earth=-3200, effect="records: cohesion lasts, reach up"),
    T("bureaucracy", "bureaucracy", "rule through scribes and officials", "rule", ("writing",),
      needs=("state",), finds=("kingdom",), rarity=5, crowd=1.0, earth=-2500,
      effect="overextension from a larger size"),
    T("law", "written law", "write down their laws", "rule", ("writing",), needs=("state",),
      finds=("kingdom",), rarity=15, crowd=0.8, earth=-1800, effect="rebellions rarer"),
    T("coinage", "coinage", "strike coins", "rule", ("bronze", "counting"), needs=("towns",),
      finds=("kingdom", "precious_near"), rarity=60, crowd=1.0, earth=-600, effect="trade volume up; taxes"),
    # ---- building and war
    T("walls", "city walls", "wall their towns", "building", needs=("towns",), rarity=2, crowd=0.3,
      earth=-8000, effect="town defence up"),
    T("monuments", "monumental building", "raise great monuments", "building", needs=("towns",),
      finds=("state",), rarity=5, crowd=0.8, earth=-3000, effect="prestige: cohesion"),
    T("siegecraft", "siegecraft", "master siegecraft", "building", ("walls", "bureaucracy"), needs=("state",),
      finds=("kingdom",), rarity=20, crowd=1.0, earth=-900, effect="town defence down for attackers"),
    T("armies", "professional armies", "raise professional armies", "building", ("bureaucracy", "iron"),
      needs=("state",), finds=("kingdom",), rarity=15, crowd=1.0, earth=-700, effect="war bonus, longer wars"),
    # ---- secondary products (Sherratt): animals kept for milk and wool, not only meat.
    # Milk residues in pots: Anatolia and the Balkans by ~6500 BCE, much of Europe by ~5000.
    # A milked herd feeds several times what a herd killed for meat does: it made herding a
    # whole way of life on the steppe and in dry lands.
    T("dairying", "dairying", "learn to milk their herds", "farming", needs=("milkers",), rarity=4,
      crowd=0.3, earth=-6500, effect="herds and flocks feed more"),
    # Woolly sheep spread ~4000-3000 BCE: cloth to wear and to trade (Mesopotamia's temple
    # workshops wove wool by the ton).
    T("wool", "woolly sheep", "breed sheep for wool", "farming", needs=("sheep",), rarity=6, crowd=0.3,
      earth=-4000, effect="flocks worth more (cloth)"),
    # ---- later farming methods: rungs of the ladder of intensification (farming.ceiling).
    # Water-lifting wheels (the noria and saqiya, Hellenistic Egypt and Persia ~300 BCE)
    # water fields above the canals.
    T("water_lift", "water-lifting wheels", "lift water with wheels", "farming", ("wheel", "canals"),
      needs=("farming",), finds=("towns", "dry_irrigable_near"), rarity=20, crowd=0.8, earth=-300,
      effect="more dry land watered"),
    # The heavy mouldboard plough turns the wet clays of the north (Slavic and Frankish
    # lands ~600 CE): it needs iron and oxen.
    T("heavy_plough", "the heavy plough", "plough heavy soils with the mouldboard plough", "farming",
      ("plough", "iron"), needs=("farming", "cattle", "heavy_soil"), rarity=20, crowd=0.5, earth=600,
      effect="heavy, wet soils farmed far harder"),
    # Field rotation with fodder and legumes (the three-field system ~800 CE; Roman and
    # Chinese rotations before it).
    T("rotation", "field rotation", "rotate their fields with fodder and legumes", "farming",
      ("manuring", "iron"), needs=("farming", "settled", "summer_rain"), rarity=20, crowd=0.8, earth=800,
      effect="rain-fed land worked harder"),
    # Two harvests a year on watered land: quick-ripening rice (Champa rice in China ~1000 CE),
    # summer crops in the Islamic world, double-cropped fields in India.
    T("double_crop", "double cropping", "grow two harvests a year", "farming", ("canals", "water_lift"),
      needs=("farming",), finds=("towns", "irrigable_near"), rarity=20, crowd=0.8, earth=1000,
      effect="watered land feeds more"),
    # Methods of hoe farmers without ploughs or iron (the Americas above all).
    # Raised fields and chinampas: wet lowlands drained and heaped into fields between
    # channels (Olmec and Maya lowlands ~1500 BCE, Lake Titicaca, the Basin of Mexico).
    T("raised_fields", "raised fields", "build raised fields in the wetlands", "farming",
      needs=("farming",), finds=("settled", "irrigable_near"), rarity=6, crowd=0.5, earth=-1500,
      effect="wet lowlands farmed like watered land"),
    # Grain and pulses grown together, the pulse feeding the soil (the milpa of maize, beans
    # and squash ~1500 BCE; mixed cropping in Africa and Asia).
    T("intercropping", "intercropping", "grow grain and pulses together", "farming",
      needs=("farming", "pulses"), rarity=6, crowd=0.5, earth=-1500,
      effect="land worked harder without rotation"),
    # Seagoing ships cross open water out of sight of land: Austronesian outriggers
    # (~1500 BCE), Phoenician ships (~1000 BCE), monsoon dhows across the Indian Ocean.
    T("seagoing", "seagoing ships", "build ships that cross the open sea", "transport", ("sailing",),
      needs=("water",), finds=("towns",), rarity=15, crowd=0.8, earth=-1200,
      effect="trade across open water"),
    # ---- the ladder of rule (states.py): each lets a state hold more people before size
    # breaks it. Provinces under appointed governors (Assyria ~850 BCE, Persia's satrapies).
    T("provinces", "provinces and governors", "rule through provinces and governors", "rule",
      ("bureaucracy",), needs=("state",), finds=("kingdom",), rarity=15, crowd=1.0, earth=-850,
      effect="a state holds more people"),
    # Registers of people and land for tax and levies (Persia, Qin, Rome's census).
    T("census", "census and land registers", "count their people and register their land", "rule",
      ("bureaucracy", "counting"), needs=("state",), finds=("kingdom",), rarity=15, crowd=1.0, earth=-500,
      effect="a state holds more people"),
    # Royal roads and relays of riders (the Persian royal road, the Chinese post).
    T("post", "royal roads and post", "carry orders by relays of riders", "rule", ("roads", "writing"),
      needs=("state",), finds=("kingdom",), rarity=15, crowd=1.0, earth=-550,
      effect="a state holds more people; rule reaches further"),
    # Officials chosen by examination (Han China ~130 BCE, fully under the Sui ~605 CE).
    T("examinations", "examined officials", "choose officials by examination", "rule", ("bureaucracy", "law"),
      needs=("state",), finds=("kingdom",), rarity=20, crowd=1.0, earth=-130,
      effect="a state holds more people"),
    # Assemblies of estates - nobles, clergy, towns - that grant the crown its taxes and
    # bind it (the Cortes of Leon 1188, the English parliament, the Hungarian diets): the
    # ground of limited monarchy (systems/government.py).
    T("estates", "assemblies of estates", "summon assemblies of the estates to grant taxes", "rule",
      ("law", "coinage"), needs=("kingdom", "towns"), finds=("kingdom",), rarity=15, crowd=1.0, earth=1188,
      effect="nobles and towns can bind their king (limited monarchy)"),
)

# Years a technology's methods take to mature: nobody finds it until this long after
# anyone first could (its prerequisites known where its needs are met). Then the more
# people, the sooner. Set from Earth's gaps: copper ~5000 BCE to smelted iron ~1200;
# towns to counting and the calendar ~3500 BCE; the first farmers to sails ~3500 BCE.
# For the metals and the field methods (config tech_local_lag_groups, tech_local_keys) it is
# years of experience instead (0.54): gained by practising the groundwork, a year a year
# where enough people practise it, more slowly where few do, fading where nobody can.
# Finding it by chance then takes a few centuries more: on Earth (twelve seeds) bronze
# ~3300 BCE, iron ~1300 BCE, manuring ~1150 BCE, the heavy plough ~430 CE, rotation ~890 CE.
LAG = {"plough": 2500, "terraces": 6000, "canals": 2500, "manuring": 5000, "copper": 300, "bronze": 600,
       "iron": 3000, "wheel": 3000, "riding": 200, "chariot": 400, "sailing": 5000, "roads": 700,
       "counting": 2000, "writing": 400, "bureaucracy": 600, "law": 800, "coinage": 2500, "walls": 200,
       "monuments": 2000, "siegecraft": 1000, "armies": 800, "dairying": 1000, "wool": 3000,
       "water_lift": 3000, "heavy_plough": 1800, "rotation": 2000, "double_crop": 1300,
       "raised_fields": 6000, "intercropping": 7000, "seagoing": 2000,
       "provinces": 1600, "census": 2000, "post": 1400, "examinations": 2300, "estates": 1400}
TECHS = tuple(replace(t, lag=float(LAG.get(t.key, 0))) for t in TECHS)

INDEX = {t.key: i for i, t in enumerate(TECHS)}
GROUPS = ("farming", "metals", "transport", "rule", "building")
NEEDS = ("people", "farming", "settled", "herders", "tillers_or_herders", "herds", "cattle", "horse", "towns", "state", "kingdom",
         "water", "hills", "copper_near", "tin_near", "iron_near", "precious_near", "irrigable_near",
         "dry_irrigable_near", "smiths", "milkers", "sheep", "pulses", "heavy_soil", "summer_rain")
assert len(TECHS) <= 64
for _t in TECHS:
    assert all(p in INDEX and INDEX[p] < INDEX[_t.key] for p in _t.prereqs), _t.key
    assert all(n in NEEDS for n in _t.find_needs + _t.keep_needs), _t.key


def bit(key):
    return 1 << INDEX[key]


def mask_of(keys):
    m = 0
    for k in keys:
        m |= bit(k)
    return m


# Ages of metal, for maps and graphs: the best metal a place works.
STONE, COPPER, BRONZE, IRON = 0, 1, 2, 3
AGE_NAMES = {STONE: "stone", COPPER: "copper", BRONZE: "bronze", IRON: "iron"}


def age_of(known):
    """The metal age of each cell (numpy array of bit masks, or one int)."""
    import numpy as np
    known = np.asarray(known, np.uint64)
    age = np.zeros(known.shape, np.int8)
    for value, key in ((COPPER, "copper"), (BRONZE, "bronze"), (IRON, "iron")):
        age[(known & np.uint64(bit(key))) != 0] = value
    return age


def known_list(mask):
    """The technologies in one cell's bit mask, in web order."""
    mask = int(mask)
    return [t for i, t in enumerate(TECHS) if mask >> i & 1]
