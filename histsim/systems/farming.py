"""Farming and herding: where wild species are tamed, and how farming spreads.

- Domestication: where a wild species lives and its foragers are crowded, people may
  start taming it. Easy species are tamed sooner, hard ones (the maize-like grain) much
  later; farmers tame new species more readily than foragers. Nothing is tamed in the
  unstable climate before the Holocene settles.
- Improvement: a newly tamed crop yields little at first and improves over centuries.
- River water: on floodplains crops grow on the receding flood whatever the rain (the
  Nile, Mesopotamia, the Indus), and the yearly silt makes them yield up to twice as
  much. Where people know canals (histsim/tech.py) this extends to dry irrigable land.
- Farming technology raises what land can be intensified to: the plough and manuring on
  rain-fed fields, canals on dry irrigable land, terraces on steep land.
- Spread: each tamed species spreads to neighbouring cells where it can grow, at
  roughly the real pace (about 1 km a year on average) but unevenly, as on Earth:
  * fast along rivers and coasts and over good soil (the first farmers crossed central
    Europe's loess valleys in two or three centuries);
  * by pioneers who settle good river or coast land 50-300 km ahead of the front;
  * by boat, from the coast of the front to good coast 50-300 km away on any land mass
    (the Cardial farmers along the Mediterranean, across the Aegean);
  * slowly where foragers live well (rich coasts, lakes, rivers): farming stalls at
    such frontiers, sometimes for a thousand years, until its crops clearly beat
    foraging (as on the edge of northern Europe).
  Climate changes more north-south than east-west, so farming spreads along latitudes
  more easily. Tsetse zones keep cattle, horses and camels out. The sea stops it (until
  seafaring, in a later phase).
- Food: farming feeds many more people per km2 than foraging; herding suits open,
  dry land. Each cell lives by whichever feeds the most people.
- Shifting and settled farming: farming begins as shifting (slash-and-burn) fields with
  long fallows, feeding few people per km2. Where farmers grow dense and their land
  fills up they work it harder over the centuries (Boserup: shorter fallow, ploughs,
  manure, terraces, irrigation), so `intensity` (0..1) rises and the land feeds more: up
  to 6x on rain-fed fields, 30x on floodplains and on dry irrigable land a state holds
  (canals), and more again for rice-like paddies. The denser the farmers, the faster it
  goes, so dense places run ahead while thin land stays shifting; methods spread from
  neighbours, and states speed it up. Intensity fades where land empties or is
  abandoned, and a little when it is fought over, so collapses lower what the land can
  feed for centuries.
"""
from types import SimpleNamespace

import numpy as np
from numba import njit, prange
from worldgen import BIOME_ID, SPECIES
from worldgen.generator import distance_to

from ..core.calendar import label
from ..core.rng import draws_at, hits
from ..core.simulation import System
from .geo import coast as geo_coast
from .geo import DIRECTIONS4, band, cell_area_km2, cell_scale, neighbour_count, neighbour_index, rounds_for, touches
from .population import FARMING, FORAGING, HERDING, OPENNESS, _by_biome

KEYS = [sp.key for sp in SPECIES]
# How open a cell's land lies to mounted raiders: the grass steppe most (the horse nomads'
# own country); scrub, desert edge and savanna less (raided, but farmed: the Levant, the
# Sahel); forest, marsh and hills give cover.
# Animals kept by settled farmers, not herded: their food counts toward farming.
FARMYARD = ("pig", "fowl")
# Short-day tropical grains, bred only slowly for the long summer days away from the tropics.
SHORT_DAY = ("slow_grain", "tropical_grain")
# Crops grown from seed, whose flowering follows day length (roots, tubers and trees are grown
# from cuttings): tamed in the tropics, they flower by its short days and must be bred again to
# grow far from it (beans and squash from Mexico, like maize, reached the eastern woodlands late).
SEED_CROPS = ("temperate_grain", "cold_grain", "wet_grain", "tropical_grain", "slow_grain", "legume", "fibre",
              "millet")
RAID_OPEN = {"Grassland": 1.0, "Scrubland": 0.4, "Desert": 0.4, "Savanna": 0.3, "Tundra": 0.3,
             "Salt flat": 0.4}
RAID_OPEN_COVER = 0.25     # every other biome: forest, marsh and hills give cover

TSETSE_SENSITIVE = {"cattle", "horse", "camel"}
INDEPENDENT_KM = 1000      # a domestication this far from any farming counts as a new origin
# Crops that keep and can be counted and taxed: the grains, pulses and highland tubers (freeze-
# dried, as chuno in the Andes). Not tropical roots and tree crops (see Farming.storable_share).
STORABLE = {"temperate_grain", "cold_grain", "wet_grain", "tropical_grain", "slow_grain", "millet", "legume",
            "highland_tuber"}


@njit(cache=True)
def _ceiling_cell(i, tech, has_tech, bits, tamed, wet, suit_wet, irrigable, dryness, canal_dry, flood, flood_dry, slope,
                  stream, heavy, arable_eff, works, lakeside, dry_rain, tank, consts):
    """The intensification ceiling of one cell (see Farming.ceiling)."""
    steep_slope, hoe, plough_c, manure_c, irrigated, paddy_c = (consts[0], consts[1], consts[2], consts[3],
                                                                consts[4], consts[5])
    iron_c, heavy_c, heavy_light, rotation_c, lift_c, double_c = (consts[10], consts[11], consts[12], consts[13],
                                                                  consts[14], consts[15])
    one = np.uint64(1)
    if has_tech:
        t = tech[i]
        canals = (t >> np.uint64(bits[0])) & one
        terraces = (t >> np.uint64(bits[1])) & one
        plough = (t >> np.uint64(bits[2])) & one
        manure = (t >> np.uint64(bits[3])) & one
        iron = (t >> np.uint64(bits[4])) & one
        heavy_p = (t >> np.uint64(bits[5])) & one
        rotation = (t >> np.uint64(bits[6])) & one
        lift = (t >> np.uint64(bits[7])) & one
        double = (t >> np.uint64(bits[8])) & one
        raised = (t >> np.uint64(bits[9])) & one
        intercrop = (t >> np.uint64(bits[10])) & one
    else:   # no technology system (tests, older runs): every method known
        canals = terraces = plough = manure = iron = heavy_p = rotation = lift = double = raised = intercrop = one
    # A flood waters fields where rain is short (the Nile, the Euphrates); where rain is
    # plenty (the Amazon, the Congo) it adds silt but no water worth having, unless the
    # crop is paddy rice, which is water control in any climate. Paddies are works (bunds,
    # levelled fields, channels): they need the canals technology (without a technology
    # system, they are assumed).
    paddy = False
    if wet >= 0 and (canals or not has_tech):
        paddy = ((tamed[i] >> np.uint32(wet)) & np.uint32(1)) != 0
    use = flood_dry[i]
    if paddy and suit_wet[i] > use:
        use = min(suit_wet[i], 1.0)
    water = min(max(flood[i] / 0.4, 0.0), 1.0) * use
    dug = irrigable[i] * canal_dry[i] * canals     # villages where rain fails; kingdoms further (Farming._canal_dry)
    if lift:      # water-lifting wheels (noria, saqiya) water land canals can't reach
        dug = min(dug * (1 + lift_c), 1.0)
    if dug > water:
        water = dug
    # Raised fields and chinampas: wet river and lake land in rainy country, drained and
    # heaped into fields between channels by hand (the Maya lowlands, the Basin of Mexico,
    # Lake Titicaca): farmed like watered land.
    if raised:
        # Lake beds count whatever the rain: the chinampas of the semi-arid Basin of Mexico.
        wet = irrigable[i] * max(1 - dryness[i], lakeside[i]) * consts[18]
        if wet > water:
            water = wet
    # Paddies on level land are watered by streams, ponds and the monsoon rain held in
    # their bunds (Japan, Korea, the Yangtze hills, Bengal): up to stream[i] of the way to
    # the irrigated ceiling, on the level share of the cell.
    level = min(max(1 - slope[i] / (20.0 if terraces else 10.0), 0.0), 1.0)
    # Tanks: earth-bunded reservoirs that catch the monsoon's runoff and water paddies into
    # the dry season where streams are weak (the hard-rock plateaus of south India and Sri
    # Lanka's dry zone: the Pallava, Chola and Vijayanagara tanks, Anuradhapura's).
    if paddy:
        src = stream[i]
        if tank[i] > src:
            src = tank[i]
        fed = src * level * min(max(suit_wet[i], 0.0), 1.0)
        if fed > water:
            water = fed
    steep = slope[i] / (2 * steep_slope if terraces else steep_slope)
    # The better the land, the harder it repays working (deep alluvium and loess against thin
    # or stony soil): (arable / ceiling_quality_ref) ** ceiling_quality_power, within limits.
    good = (max(arable_eff[i], 0.0) / consts[6]) ** consts[7]
    quality = min(max(good, consts[8]), consts[9]) * min(max(1 - steep, 0.3), 1.0)
    # The ladder of methods: hoe and fallow alone reach `hoe`; each method farmers know
    # adds its rung (the heavy plough mostly on wet, heavy northern soils).
    # Rungs are what farmers achieve, by whichever method their land and history allow:
    # tillage by the ox plough on open land or by terraces on hills (the Andes, Ethiopia,
    # south China); cropping by rotation or by growing grain and pulses together (the milpa).
    hilly = min(max(slope[i] / consts[17], 0.0), 1.0)
    till = max(float(plough), float(terraces) * hilly)
    cropping = max(float(rotation), float(intercrop) * consts[19])
    rain = (hoe - 1) + plough_c * till + manure_c * manure + iron_c * iron \
        + heavy_c * heavy_p * (heavy_light + (1 - heavy_light) * heavy[i]) + rotation_c * cropping
    # Watered land climbs its own ladder: canals or a flood with simple tools reach
    # `irrigated_early` of the irrigated ceiling; iron tools (levelling, bunding, clearing
    # valley floors) and water-lifting (wheels, chain pumps) the rest. (A farmed
    # floodplain is cropped every year from the start: see flood_floor.)
    # Without iron, a kingdom's corvee labour does the same levelling, bunding and digging
    # (the Aztec dikes and canals, the Chimu's coastal canals, Ur III before iron).
    tools = max(float(iron), works[i])
    irrigated = irrigated * (consts[16] + (1 - consts[16]) * 0.5 * (tools + lift))
    if rain > irrigated - 1:
        rain = irrigated - 1
    top = (rain + (irrigated - 1 - rain) * water) * quality
    if double:    # two harvests a year on watered land (quick-ripening rice, summer crops)
        # The second crop grows in the dry season, so it needs water then: rain in the dry
        # months (the Yangtze's winter wheat after rice, Japan, Java) or canals and lifted
        # water from a river (the Ganges, Sichuan). A monsoon flood, or rain held in bunds,
        # waters one crop: mainland Southeast Asia's long dry season kept its rice lands to
        # one harvest until modern irrigation, as basin irrigation did Egypt's.
        second = dry_rain[i]
        if dug > second:
            second = dug
        if second > water:
            second = water
        top = top * (1 + (double_c - 1) * second)
    if paddy:
        # Paddies are level fields: valley floors, plains and deltas (terraced hillsides
        # with terracing); hill rice elsewhere is dry-field rice.
        top = top * (1 + (paddy_c - 1) * min(max(suit_wet[i], 0.0), 1.0) * level)
    return 1 + top


# Who tames each animal: big herd animals were tamed by settled crop farmers, who could pen
# captured young and feed them through the dry season on crop waste for many generations
# (aurochs ~8500 BCE in the upper Tigris and Euphrates, ~1,000 years after the first crops
# there, and zebu at Mehrgarh; sheep and goats in the Zagros and eastern Anatolia; pigs in
# Anatolia and China; chickens among Southeast Asia's rice and millet farmers). Foragers hunted
# aurochs from Spain to China but did not tame them: Europe's cattle came from the Near East
# with its farmers. Horses and camels were tamed by peoples who already herded (the steppe,
# Arabia). Llamas are the exception: Andean hunters of guanaco and vicuna tamed them.
# Species not listed may be tamed by anyone.
# Staple crops, which carry farming into foragers' land. Beans, squash, cotton, fruit and oil
# trees were tamed early but alone fed few; they went where farmers already were (beans and
# squash reached eastern North America with maize, ~1000 years after maize; Mesoamerican
# farming was a sideline to foraging until maize grew fat cobs, ~2000 BCE).
STAPLES = ("temperate_grain", "cold_grain", "wet_grain", "tropical_grain", "slow_grain", "millet",
           "highland_tuber", "tropical_tuber")

KEEPERS = {"cattle": "farmers", "sheep_goat": "farmers", "pig": "farmers", "fowl": "farmers",
           "horse": "herders", "camel": "herders", "silkworm": "farmers"}


@njit(cache=True, parallel=True)
def _within_kernel(sums, where, half, reach, near):
    """For farming's _within: each cell of `where` is near if any cell of the rows within
    `reach` (half-width `half[band, dy]` in columns, wrapping east-west) is set; `sums`
    holds the running sums of the source along each row."""
    h = where.shape[0]
    w = where.shape[1]
    for y in prange(h):
        b = y // 16
        for x in range(w):
            if not where[y, x]:
                continue
            for k in range(2 * reach + 1):
                yy = y + k - reach
                hw = half[b, k]
                if yy < 0 or yy >= h or hw < 0:
                    continue
                if 2 * hw + 1 >= w:
                    found = sums[yy, w] > 0
                else:
                    a = x - hw
                    e = x + hw + 1
                    if a < 0:
                        found = (sums[yy, w] - sums[yy, a + w]) + sums[yy, e] > 0
                    elif e > w:
                        found = (sums[yy, w] - sums[yy, a]) + sums[yy, e - w] > 0
                    else:
                        found = sums[yy, e] - sums[yy, a] > 0
                if found:
                    near[y, x] = True
                    break


@njit(cache=True)
def _carry_pressure(near, ew, ns, steps):
    """Pressure passed to the four neighbours, fading by `ew` and `ns`, for up to `steps` rounds:
    each round starts from the last round's values (longitude wraps)."""
    h, w = near.shape
    p, q = near.copy(), near.copy()
    # Rows a value could have changed in last round: only they and their neighbours can change.
    busy = np.ones(h, np.bool_)
    for _ in range(steps):
        moved = np.zeros(h, np.bool_)
        for y in range(h):
            if not (busy[y] or (y > 0 and busy[y - 1]) or (y < h - 1 and busy[y + 1])):
                for x in range(w):
                    q[y, x] = p[y, x]
                continue
            up, down = max(y - 1, 0), min(y + 1, h - 1)
            now, above, below, e, n, then = p[y], p[up], p[down], ew[y], ns[y], q[y]
            for x in (0, w - 1):
                side = max(now[x - 1 if x > 0 else w - 1], now[x + 1 if x < w - 1 else 0]) * e[x]
                then[x] = max(max(max(side, above[x] * n[x]), below[x] * n[x]), now[x])
            for x in range(1, w - 1):            # (plain choices, so the compiler can do 8 at once)
                side = now[x - 1] if now[x - 1] > now[x + 1] else now[x + 1]
                side = side * e[x]
                pole = above[x] if above[x] > below[x] else below[x]
                pole = pole * n[x]
                best = side if side > pole else pole
                then[x] = best if best > now[x] else now[x]
            count = 0
            for x in range(w):
                count += then[x] != now[x]
            moved[y] = count > 0
        p, q = q, p
        busy = moved
        if not moved.any():
            break
    return p


@njit(cache=True, parallel=True)
def _ceiling_kernel(tech, has_tech, bits, tamed, wet, suit_wet, irrigable, dryness, canal_dry, flood, flood_dry, slope,
                    stream, heavy, arable_eff, works, lakeside, dry_rain, tank, consts, at, out):
    for k in prange(at.shape[0]):
        i = at[k]
        out[i] = _ceiling_cell(i, tech, has_tech, bits, tamed, wet, suit_wet, irrigable, dryness, canal_dry, flood, flood_dry,
                               slope, stream, heavy, arable_eff, works, lakeside, dry_rain, tank, consts)


@njit(cache=True, parallel=True)
def _capacity_kernel(land, crop_best, crop_sum, herd, forage, precip, cold,
                     tech, has_tech, bits, tamed, wet, suit_wet, irrigable, dryness, canal_dry, flood_c, flood_dry, slope,
                     stream, heavy, arable_eff, works, lakeside, dry_rain, tank, consts, intensity, has_intensity, arable, flood, grazing, fish, area,
                     farmer_density, herder_density, flood_yield, mixed_herds, fish_density, fish_intensive, cap, mode):
    for i in prange(land.shape[0]):
        if not land[i]:
            continue
        weather = min(max(precip[i], 0.3), 1.2) * (1 - 0.08 * max(0.0, -cold[i]))
        crops = crop_best[i] + 0.25 * (crop_sum[i] - crop_best[i])
        farm = farmer_density * crops * arable[i] * weather * (1 + flood_yield * flood[i])
        if has_intensity:
            ceil = _ceiling_cell(i, tech, has_tech, bits, tamed, wet, suit_wet, irrigable, dryness, canal_dry, flood_c,
                                 flood_dry, slope, stream, heavy, arable_eff, works, lakeside, dry_rain, tank, consts)
            farm = farm * (1 + (ceil - 1) * intensity[i])
        if farm > 0:
            # Settled coasts and lakeshores fish as well as farm (Japan, Java, the Aegean):
            # the same fish as the foragers there had, and more as farming intensifies.
            farm += fish[i] * (fish_density + (fish_intensive * intensity[i] if has_intensity else 0.0))
        herding = herder_density * min(herd[i], 2.0) * grazing[i] * weather
        a = max(area[i], 1e-6)
        # Foragers' capacity already counts the fish (population.forager_capacity); the
        # same shore feeds farmers no more.
        best, m = forage[i] / a, 1
        if herding > best:
            best, m = herding, 2
        if farm + mixed_herds[i] * herding > best:
            best, m = farm + mixed_herds[i] * herding, 3
        c = best * area[i]
        cap[i] = c
        mode[i] = m if c > 0 else 0


@njit(cache=True, parallel=True)
def _intensify_kernel(intensity, pop, cap, mode, area, own, has_own, farming_mode, dt, intensify_pressure,
                      intensify_density, intensity_neighbour, state_intensify, intensify_years, intensity_start,
                      decay_years, push_floor, known, borrow, raided, raid_burden):
    h, w = intensity.shape
    old = intensity.copy()
    for yy in prange(h):
        y = np.int64(yy)
        up = y - 1 if y > 0 else y
        down = y + 1 if y < h - 1 else y
        for x in range(w):
            i0 = old[y, x]
            p, c = pop[y, x], cap[y, x]
            farming = mode[y, x] == farming_mode and p > 0
            pressure = p / max(c, 1e-6) if c > 0 else 0.0
            if farming:
                filling = min(max((pressure - intensify_pressure) / 0.1 + 0.5, 0.0), 1.0)
                density = p / max(area[y, x], 1e-6)
                # Denser farmland intensifies faster; land that is full but thin still does,
                # slowly (push_floor): Andean and Mesoamerican farmers built terraces and
                # raised fields without ever being as dense as the Ganges.
                push = filling * min(max(density / intensify_density, push_floor), 3.0)
                lead = 0.0
                for n in (old[y, x + 1 if x < w - 1 else 0], old[y, x - 1 if x > 0 else w - 1],
                          old[down, x], old[up, x]):
                    if n - i0 > lead:
                        lead = n - i0
                speed = 1 + intensity_neighbour * min(lead, 1.0)
                if has_own and own[y, x] > 0:
                    speed *= 1 + state_intensify
                # Compounding from what the farmers know: their own methods, or a share of the
                # best worked within reach (methods travel with migrants and traders: Yayoi
                # rice farmers brought Korea's paddies to Japan ready-made).
                base = max(i0, borrow * known[y, x])
                gain = dt / intensify_years * push * speed * (intensity_start + base)
                # Raids take the surplus that builds terraces, ditches and barns, and empty
                # the open land (the Wild Fields): raided farmland gains less and slips back.
                hit = min(max((1 - raided[y, x]) / raid_burden, 0.0), 1.0) if raid_burden > 0 else 0.0
                gain *= 1 - hit
                v = i0 + min(gain, 1.0) * (1 - i0)
                slack = max(min(max((0.5 - pressure) / 0.5, 0.0), 1.0), hit)
            else:
                v = i0
                slack = 1.0
            intensity[y, x] = v * 0.5 ** (dt / decay_years * slack)


@njit(cache=True)
def _food_kernel(tamed, suit, maturity, food, is_crop, farmyard, crop_best, crop_sum, herd):
    """Food per km2 from each cell's tamed species: the best crop, all crops, and herds.
    Farmyard animals (pigs, fowl) live on settled farmers' scraps and stubble, not with
    herders: they add to the farm's food like a second crop, not to herding."""
    n = suit.shape[0]
    for c in range(tamed.shape[0]):
        bits = tamed[c]
        if bits == 0:
            continue
        for i in range(n):
            if (bits >> np.uint32(i)) & np.uint32(1):
                v = suit[i, c] * maturity[i, c] * food[i]
                if is_crop[i]:
                    if v > crop_best[c]:
                        crop_best[c] = v
                    crop_sum[c] += v
                elif farmyard[i]:
                    crop_sum[c] += v
                else:
                    herd[c] += v


@njit(cache=True)
def _mature_kernel(tamed, maturity, gains):
    """Tamed crops and animals improve toward full maturity."""
    n = maturity.shape[0]
    for c in range(tamed.shape[0]):
        bits = tamed[c]
        if bits == 0:
            continue
        for i in range(n):
            if (bits >> np.uint32(i)) & np.uint32(1):
                m = maturity[i, c]
                maturity[i, c] = m + (1 - m) * gains[i]


@njit(cache=True)
def _frontier(tamed, i, people, suit, nbr):
    """Cells species `i` could spread into (not grown there, a neighbour grows it, people
    live there, it can grow there) and how many neighbours grow it."""
    bit = np.uint32(1) << np.uint32(i)
    n = tamed.shape[0]
    out = np.empty(n, np.int64)
    near = np.empty(n, np.int8)
    k = 0
    for c in range(n):
        if (tamed[c] & bit) or not people[c] or not suit[c] > 0.3:
            continue
        cnt = 0
        for d in range(4):
            if tamed[nbr[d, c]] & bit:
                cnt += 1
        if cnt > 0:
            out[k] = c
            near[k] = cnt
            k += 1
    return out[:k], near[:k]


@njit(cache=True)
def _edge_cells(here, corridor, nbr):
    """Cells on a river or coast corridor where a species is grown and at least one
    neighbour isn't (pioneers set out from these)."""
    n = here.shape[0]
    out = np.empty(n, np.int64)
    k = 0
    for c in range(n):
        if not here[c] or not corridor[c]:
            continue
        cnt = 0
        for d in range(4):
            if here[nbr[d, c]]:
                cnt += 1
        if cnt < 4:
            out[k] = c
            k += 1
    return out[:k]


@njit(cache=True)
def _all_fronts(tamed, people, suit_ok, corridor, nbr, n):
    """For every species at once: its frontier cells (where it could spread, as `_frontier`)
    with how many neighbours grow it, and its pioneer cells (as `_edge_cells`), each sorted
    by cell and grouped by species (`*_start[i]` .. `*_start[i + 1]`)."""
    cells = tamed.shape[0]
    f_count = np.zeros(n, np.int64)
    e_count = np.zeros(n, np.int64)
    for pass_ in range(2):
        if pass_ == 1:
            f_start = np.zeros(n + 1, np.int64)
            e_start = np.zeros(n + 1, np.int64)
            for i in range(n):
                f_start[i + 1] = f_start[i] + f_count[i]
                e_start[i + 1] = e_start[i] + e_count[i]
            f_cell = np.empty(f_start[n], np.int64)
            f_near = np.empty(f_start[n], np.int8)
            e_cell = np.empty(e_start[n], np.int64)
            f_fill = f_start[:n].copy()
            e_fill = e_start[:n].copy()
        for c in range(cells):
            bits = tamed[c]
            n0 = tamed[nbr[0, c]]
            n1 = tamed[nbr[1, c]]
            n2 = tamed[nbr[2, c]]
            n3 = tamed[nbr[3, c]]
            around = n0 | n1 | n2 | n3
            if bits == 0 and around == 0:
                continue
            for i in range(n):
                b = np.uint32(1) << np.uint32(i)
                if bits & b:
                    if corridor[c]:
                        cnt = (n0 & b != 0) + (n1 & b != 0) + (n2 & b != 0) + (n3 & b != 0)
                        if cnt < 4:
                            if pass_ == 0:
                                e_count[i] += 1
                            else:
                                e_cell[e_fill[i]] = c
                                e_fill[i] += 1
                elif around & b and people[c] and suit_ok[i, c]:
                    cnt = (n0 & b != 0) + (n1 & b != 0) + (n2 & b != 0) + (n3 & b != 0)
                    if pass_ == 0:
                        f_count[i] += 1
                    else:
                        f_cell[f_fill[i]] = c
                        f_near[f_fill[i]] = cnt
                        f_fill[i] += 1
    return f_start, f_cell, f_near, e_start, e_cell


def longest_day_hours(lat):
    """Hours of daylight on the longest day of the year at latitude `lat` (degrees; 24 within
    the polar circles)."""
    x = -np.tan(np.radians(np.clip(np.abs(lat), 0, 89.9))) * np.tan(np.radians(23.44))
    return 24 / np.pi * np.arccos(np.clip(x, -1, 1))


def rng_index(t, take):
    """Positions of the (sorted) cells `take` within the sorted cells `t`."""
    return np.searchsorted(t, take)


class Farming(System):
    name = "farming"

    def __init__(self):
        self.every = None

    def setup(self, state):
        cfg, world = state.config, state.world
        self.every = cfg.step_years
        self.scale = cell_scale(world, cfg)
        self.n = len(SPECIES)
        self._tended = np.zeros((self.n, world.ocean.size), np.float32)   # years each species was tended wild, per cell
        self._tame_cells, self._tame_cells_of = None, None
        self.is_crop = np.array([s.kind == "crop" for s in SPECIES])
        self.farmyard = np.array([s.key in FARMYARD for s in SPECIES])
        self._short_day = np.array([s.key in SHORT_DAY for s in SPECIES])
        self._seed_crop = np.array([s.key in SEED_CROPS for s in SPECIES])
        self.food = np.array([s.food for s in SPECIES], np.float32)
        self.difficulty = np.array([s.difficulty for s in SPECIES], np.float32)
        self.area = cell_area_km2(world)
        land = ~world.ocean & ~world.lake
        # Where each species can be kept, once tamed.
        self.suit = world.species_suitability.astype(np.float32).copy()
        # Crops are sown for a season: rice and maize in the warm half of the year (Japan,
        # Korea, the American corn belt), winter wheat in the cool half (the Mediterranean).
        self.suit = np.maximum(self.suit, _seasonal_suitability(world, self.is_crop, land))
        for i, sp in enumerate(SPECIES):
            if sp.key in TSETSE_SENSITIVE:
                self.suit[i][world.tsetse > cfg.tsetse_block] = 0
        self.suit[:, ~land] = 0
        self.grazing = _by_biome(world.biome, OPENNESS, 0.5)
        fish = getattr(world, "fish", None)
        self.fish = (np.zeros(land.shape, np.float32) if fish is None
                     else np.where(land, fish, 0).astype(np.float32))
        self.raid_open = _by_biome(world.biome, RAID_OPEN, RAID_OPEN_COVER).astype(np.float32)
        # Forest-steppe (worldgen 1.19 open_land): temperate forest near the forest's rain line
        # is a mosaic of oak woods and open grass, as open to riders as its grass share (the
        # Alfold, where Avars, Magyars and Cumans settled; the Danubian plain under the
        # Pechenegs and Tatars), not cover all through because it fell on the forest side of
        # the line. Grassland stays wholly open: the steppe itself is no mosaic.
        open_land = getattr(world, "open_land", None)
        if open_land is not None:
            temperate = np.isin(world.biome, [BIOME_ID["Grassland"], BIOME_ID["Temperate forest"]])
            cover = RAID_OPEN_COVER
            mosaic = cover + (RAID_OPEN["Grassland"] - cover) * np.clip(open_land, 0, 1)
            self.raid_open = np.where(temperate, np.maximum(self.raid_open, mosaic), self.raid_open).astype(np.float32)
        # Mediterranean "grassland" (winter rain: Andalusia, the Maghreb, Anatolia's coasts)
        # is hill country of terraces, groves and walled towns, open to raiders like scrub,
        # not like the summer-rain steppe.
        winter = getattr(world, "winter_rain", None)
        if winter is not None:
            med = np.clip((winter - cfg.summer_dry_from) / (cfg.summer_dry_full - cfg.summer_dry_from), 0, 1)
            scrub = RAID_OPEN["Scrubland"]
            self.raid_open = np.where(self.raid_open > scrub, self.raid_open - (self.raid_open - scrub) * med,
                                      self.raid_open).astype(np.float32)
        # River water: crops on floodplains (and, with canals, irrigable land) don't need rain.
        self.flood = getattr(world, "floodplain", None)
        self.flood = np.zeros(land.shape, np.float32) if self.flood is None else self.flood.astype(np.float32)
        self.flood = np.where(land, band(self.flood, self.scale), 0).astype(np.float32)   # same width in km
        # Young volcanic soil: fresh ash renews it as silt does a floodplain (harvest and soil,
        # not water): Java and Bali, the Basin of Mexico, the Rwandan highlands, Kanto.
        volcanic = getattr(world, "volcanic_soil", None)
        self.volcanic = (np.zeros(land.shape, np.float32) if volcanic is None
                         else np.where(land, np.clip(volcanic, 0, 1), 0).astype(np.float32))
        self.irrigable = getattr(world, "irrigable", None)
        self.irrigable = self.flood if self.irrigable is None else self.irrigable.astype(np.float32)
        self.suit_dry = self.suit.copy()
        # Small streams, springs and ponds (worldgen's fresh water: 0.5-0.6 in humid lands
        # away from big rivers): what waters level paddies off the floodplains.
        fresh = getattr(world, "fresh_water", None)
        self.stream = (np.zeros(land.shape, np.float32) if fresh is None
                       else np.where(land, fresh, 0).astype(np.float32))
        self.suit_watered = _watered_suitability(world, self.is_crop, land)
        # Rice wants water through a hot growing season: where the summer is the dry season
        # (winter-rain lands: Iran, Mesopotamia, the Levant, Egypt) it stayed a minor, late
        # crop, watered by hand (Mesopotamia ~500 BCE, Egypt in the first millennium CE).
        winter = getattr(world, "winter_rain", None)
        rice_i = next((i for i, sp in enumerate(SPECIES) if sp.key == "wet_grain"), None)
        if winter is not None and rice_i is not None:
            dry = np.clip((winter - cfg.summer_dry_from) / (cfg.summer_dry_full - cfg.summer_dry_from), 0, 1)
            # ... but only where that rainy season is too cool for rice: in the tropics the
            # 'winter' rains are warm (Tamil Nadu's, Sri Lanka's and Kerala's northeast
            # monsoon, October-December, waters their main rice crop, the samba).
            coldest = getattr(world, "coldest_month_c", None)
            if coldest is not None and cfg.rice_warm_winter_span > 0:
                dry = dry * np.clip((cfg.rice_warm_winter_c - coldest) / cfg.rice_warm_winter_span, 0, 1)
            keep = (1 - cfg.summer_dry_rice * dry).astype(np.float32)
            for arr in (self.suit, self.suit_dry, self.suit_watered):
                arr[rice_i] *= keep
        watered_arable = (world.soil_fertility * np.clip(1 - world.slope_m_per_km / 60, 0, 1)
                          * np.clip(world.warm_months / 6, 0, 1) * (1 - 0.6 * world.wetland))
        self.arable_dry = world.arable.astype(np.float32)
        self.arable_watered = np.where(land, watered_arable, 0).astype(np.float32)
        # Worldgen's arable is cut x (1 - 0.6 wetland) for marsh; draining it (dikes, drains,
        # polders) undoes the cut over generations (see _drain). This is the most it gives.
        self._undrain = np.where(land, 1 / np.maximum(1 - 0.6 * world.wetland, 0.4), 1).astype(np.float32)
        self._canals = None
        self.world_native = world.species_native
        self._apply_water(cfg)
        # Taming odds barely depend on how much land a species grows wild on: it is tamed by
        # the people who live with it, not by the size of its range. Each cell's chance is
        # scaled so a whole range's chance grows only as (wild area) ** domestication_range_exponent
        # (otherwise wide-ranging pigs and cattle always beat narrow-ranged wheat and llamas).
        wild_km2 = (self.area[None] * self.suit_dry * self.world_native).reshape(self.n, -1).sum(1)
        self.range_factor = ((cfg.domestication_reference_km2 / np.maximum(wild_km2, 1.0))
                             ** (1 - cfg.domestication_range_exponent))
        # How easily farming spreads into each cell: faster along rivers and coasts (the
        # Danube, the Nile) and over good soil, slower over rough ground, and patchy
        # (local choices, chance).
        from worldgen.noise import Perlin3
        from worldgen.hydrology import cell_river_flow
        from worldgen.noise import fbm
        from .geo import touches
        flow = cell_river_flow(world)
        river = band(np.clip(np.log10(np.maximum(flow, 1) / 100) / 1.5, 0, 1), self.scale)  # 100 m3/s -> 0, ~3,000 -> 1
        coast = np.where(land, band(geo_coast(world), self.scale), 0)
        self.corridor = (river > 0.2 / max(self.scale, 1)) | (coast > 0)
        self.coastal = coast > 0
        patchy = np.exp(0.8 * fbm(Perlin3(world.cfg.seed * 7919 + state.seed * 31 + 271828), world.grid.xyz, 8, 3))
        self.spread_ease = ((1 + cfg.river_corridor * river + cfg.coast_corridor * coast)
                            * (0.15 + self.arable_eff) ** 1.5 * patchy
                            / (1 + world.slope_m_per_km / 15)).astype(np.float32)
        # Herds go where there is grazing, not farmland: herders spread fast across open
        # steppe (the Yamnaya across the Pontic-Caspian steppe, herders into Mongolia).
        self.herd_ease = ((1 + cfg.river_corridor * river + cfg.coast_corridor * coast)
                          * (0.15 + 0.85 * self.grazing) ** 1.5 * patchy
                          / (1 + world.slope_m_per_km / 15)).astype(np.float32)
        self.landmass = world.landmass_id
        # Into foragers' land, farming advances with its staple (a grain or root crop); pulses,
        # fibre and tree crops follow farmers but lead only weakly (see STAPLES).
        self._lead = np.array([1.0 if (not self.is_crop[k] or SPECIES[k].key in STAPLES) else cfg.follower_lead
                               for k in range(self.n)], np.float32)
        # Malaria: the climate for its mosquitoes (worldgen's malaria field) where the parasite
        # is present. On Earth it reached the Americas only after 1492.
        malaria = getattr(world, "malaria", None)
        malaria = np.zeros(world.ocean.shape, np.float32) if malaria is None else malaria.astype(np.float32)
        from worldgen.earth import is_earth
        if is_earth(world.cfg):
            malaria = np.where(world.grid.lon < -30, 0, malaria).astype(np.float32)
        self.health = (1 - cfg.malaria_burden * np.clip(malaria, 0, 1)).astype(np.float32)
        area = np.asarray(world.landmass_area)
        self._island_mask = (area[self.landmass] <= cfg.island_max_share) & (self.landmass > 0)
        # Rainforest, and the swamp forest of hot, very wet wetlands (most of the Amazon and
        # Congo basins on the map), which stone tools can't keep cleared either.
        swamp_forest = (world.biome == BIOME_ID["Wetland"]) & (world.temperature_c >= 20) & (world.precip_mm >= 1500)
        self._rainforest = np.isin(world.biome, [BIOME_ID["Tropical rainforest"], BIOME_ID["Temperate rainforest"]]) | swamp_forest
        # Grassland sod, which digging sticks and hoes can't break: grass farmers kept to the
        # river bottoms (the Plains villages of the Missouri; the Pampas and the highveld left
        # to hunters and herders) until the plough.
        self._grassland = world.biome == BIOME_ID["Grassland"]
        self._bottoms = np.clip(self.irrigable / 0.5, 0, 1).astype(np.float32)
        # Temperate and boreal forest, farmed as far as it is cleared (see _clear_forest).
        # Temperate rainforest has its own rule (rainforest_clearing); floodplains are open
        # as far as they flood.
        self._forest = np.isin(world.biome, [BIOME_ID["Temperate forest"], BIOME_ID["Boreal forest"]])
        self._forest_open = np.maximum(cfg.forest_open, np.clip(self.flood / 0.4, 0, 1)).astype(np.float32)
        wr = getattr(world, "winter_rain", None)
        if wr is not None and cfg.forest_open_dry > cfg.forest_open:
            dry = np.clip((wr - cfg.forest_dry_from) / max(cfg.forest_dry_full - cfg.forest_dry_from, 1e-6), 0, 1)
            self._forest_open = np.maximum(self._forest_open, cfg.forest_open_dry * dry).astype(np.float32)
        self.km_per_px = world.grid.km_per_px
        self.dpp = world.grid.dpp
        self.cos_lat = np.maximum(np.cos(np.radians(world.grid.lat[:, 0])), 0.05)
        # How fast short-day tropical grains can be bred for each latitude (see step).
        far = np.abs(world.grid.lat) - cfg.short_day_latitude
        self._day_length_fit = np.clip(1 - far / cfg.short_day_span, cfg.short_day_floor, 1).astype(np.float32)
        self.slope = world.slope_m_per_km.astype(np.float32)
        # Canals transform dry land; where rain already waters the fields they add little.
        # How much a flood's water is worth, by aridity (rain / what could evaporate): all of
        # it in deserts and dry steppe (the Nile, Mesopotamia, the Indus), none where rain
        # meets the need (the Danube, the Amazon). See _ceiling_cell.
        evap = getattr(world.cfg, "evaporation_per_degree_mm", 55.0) * np.maximum(world.temperature_c, 1.0)
        aridity = world.precip_mm / evap
        self.flood_dry = np.clip((cfg.flood_water_none_aridity - aridity)
                                 / (cfg.flood_water_none_aridity - cfg.flood_water_full_aridity), 0, 1
                                 ).astype(np.float32)
        # ... and only a flood that comes at the right time: the Nile rises in late summer,
        # after the harvest, and drains away in time to sow (basins with no canals at all);
        # the Tigris and Euphrates rise in spring with the crops in the field, so their
        # flood is kept out and fields are watered by canal (worldgen's flood_summer). An
        # early flood still lays down silt.
        timing = getattr(world, "flood_summer", None)
        if timing is not None and cfg.flood_time_full > cfg.flood_time_none:
            self.flood_dry = (self.flood_dry * np.clip((timing - cfg.flood_time_none)
                                                       / (cfg.flood_time_full - cfg.flood_time_none), 0, 1)
                              ).astype(np.float32)
        # Basin flooding works where the flood drains in time to sow a cool-season crop in the
        # wet silt (the Nile, the Indus's rabi); where winters freeze, crops stand in the field
        # through a summer flood and it drowns them (the Danube, the Dnieper, the Yellow River).
        if cfg.flood_winter_full_c > cfg.flood_winter_none_c:
            cm = getattr(world, "coldest_month_c", None)
            if cm is not None:
                self.flood_dry = (self.flood_dry * np.clip((cm - cfg.flood_winter_none_c)
                                                           / (cfg.flood_winter_full_c - cfg.flood_winter_none_c), 0, 1)
                                  ).astype(np.float32)
        # Canals are worth digging where it's dry for the warmth (rain well short of what could
        # evaporate): North China, the Deccan and the Ganges, not cool Russia at 700 mm a year.
        # Villages dig canals only where rain farming fails; where it works but falls short,
        # only a kingdom's corvee digs and keeps them (North China's Zhengguo canal, Moorish Spain).
        self.dryness_village = np.clip((cfg.village_canal_none_aridity - aridity)
                                       / max(cfg.village_canal_none_aridity - cfg.village_canal_full_aridity, 1e-6),
                                       0, 1).astype(np.float32)
        self.dryness = np.clip((cfg.canal_water_none_aridity - aridity)
                               / (cfg.canal_water_none_aridity - cfg.canal_water_full_aridity), 0, 1
                               ).astype(np.float32)
        # How closely the harvest follows a swing in rain: fully where water limits the crop,
        # rain_response_humid of it where rain is ample (there warmth, sun and soil set it).
        limited = np.clip((cfg.rain_response_none_aridity - aridity)
                          / max(cfg.rain_response_none_aridity - cfg.rain_response_full_aridity, 1e-6), 0, 1)
        self.rain_response = (cfg.rain_response_humid + (1 - cfg.rain_response_humid) * limited).astype(np.float32)
        # A flood renews the soil every year, so floodplain fields are cropped every year from
        # the start (no fallow): as productive as fully intensified rain-fed fields. As a share
        # of the irrigated ceiling, the least intensity a farmed floodplain has.
        self.flood_floor = (np.clip(self.flood / 0.4, 0, 1) * self.flood_dry
                            * (cfg.floodplain_floor - 1) / (cfg.irrigated_ceiling - 1)).astype(np.float32)
        # Lakeshores: chinampas and other raised fields work there whatever the rain.
        self.lakeside = np.where(land, band(touches(world.lake), self.scale), 0).astype(np.float32)
        # Heavy soils (0..1): the wet clays of cool, rainy lowlands (northern Europe's
        # forests), which the scratch plough barely turns and the heavy mouldboard plough
        # opened up from ~600 CE.
        self.heavy = (np.clip((world.precip_mm - 450) / 200, 0, 1) * np.clip((16 - world.temperature_c) / 4, 0, 1)
                      * np.clip(world.temperature_c / 3, 0, 1)).astype(np.float32)
        self.wet_grain = next((i for i, sp in enumerate(SPECIES) if sp.key == "wet_grain"), None)
        state.add_layer("tamed", np.uint32, record="changes")   # bit i set = uses SPECIES[i]
        state.add_layer("intensity", np.float32, record="snapshot")
        state.add_layer("soil", np.float32, fill=1.0, record="snapshot")    # soil health (1 = unworn)
        state.add_layer("drained", np.float32, record="snapshot")
        state.add_layer("cleared", np.float32, fill=1.0, record="snapshot")  # share of forest farmland cleared
        if cfg.forest_clearing:
            state.cells["cleared"][self._forest] = self._forest_open[self._forest]
        state.add_layer("paddies", np.float32, fill=cfg.paddy_open if cfg.paddy_works else 1.0,
                        record="snapshot")   # share of level rice land built into paddies (see _build_paddies)
        state.add_layer("upkeep", np.float32, fill=1.0, record="snapshot")   # share of the canals kept clear (see _upkeep)   # share of the cell's marsh made fields
        # How fast farmed soil wears: poor soils fastest, and hot, wet climates leach them
        # (the Amazon, the Congo, Brazil's shield: slash-and-burn needs 10-20 years of fallow).
        poor = np.clip((0.75 - world.soil_fertility) / 0.5, 0, 1)
        hot_wet = (np.clip((world.temperature_c - 16) / 8, 0, 1) * np.clip((world.precip_mm - 800) / 800, 0, 1))
        self._wear = (poor * (0.3 + 0.7 * hot_wet)).astype(np.float32)
        self._hot_wet = hot_wet.astype(np.float32)
        # Rain in the driest month, as a share of what a dry-season crop needs (see _ceiling_cell).
        driest = getattr(world, "driest_month_mm", None)
        self.dry_rain = (np.ones(land.shape, np.float32) if driest is None or cfg.second_crop_rain_mm <= 0 else
                         np.where(land, np.clip(driest / cfg.second_crop_rain_mm, 0, 1), 0).astype(np.float32))
        # Tanks (see _ceiling_cell): worth building where a wet season brings enough rain to
        # catch and a real dry season follows; up to `tank_share` of level paddy land watered.
        if driest is None or cfg.tank_share <= 0:
            self.tank = np.zeros(land.shape, np.float32)
        else:
            catch = np.clip((world.precip_mm - cfg.tank_rain_mm) / cfg.tank_rain_mm, 0, 1)
            season = np.clip((cfg.tank_dry_mm - driest) / (0.67 * cfg.tank_dry_mm), 0, 1)
            self.tank = np.where(land, cfg.tank_share * catch * season, 0).astype(np.float32)
        self._dung_bits = sum(1 << k for k, sp in enumerate(SPECIES) if sp.key in ("cattle", "sheep_goat", "pig"))
        state.cells["maturity"] = np.zeros((self.n,) + world.ocean.shape, np.float32)
        state.record_modes["maturity"] = "none"
        # Per cell, one bit per species: the variety grown there was bred in the tropics.
        state.cells["tropical_bred"] = np.zeros(world.ocean.shape, np.uint32)
        state.record_modes["tropical_bred"] = "none"
        state.tables["farming"] = self
        state.tables["domestications"] = []
        self._first_reach = set()
        self._stats(state)

    def _apply_water(self, cfg, canal_cells=None):
        """Crop suitability and farmland with river water: floodplains always, irrigable
        land where people dig canals (`canal_cells`: the canals technology, per cell) or as
        far as `canal_irrigation` (0..1, everywhere) says."""
        canals = float(getattr(cfg, "canal_irrigation", 0.0))
        key = (canals, None if canal_cells is None else round(float(canal_cells.sum())))
        if key == self._canals:
            return
        self._canals = key
        dug = canals if canal_cells is None else np.maximum(canals, canal_cells.astype(np.float32))
        # A real floodplain (0.4+) waters its fields fully; canals as far as they reach.
        flood = np.clip(self.flood / 0.4, 0, 1)
        water = np.maximum(flood, dug * self.irrigable)
        watered = self.suit_watered * water[None]
        # Herds graze flood-watered valleys too (cattle, sheep and goats along the Nile and
        # the Euphrates, where it hardly rains), though not canal-watered fields.
        pasture = self.suit_watered * flood[None]
        self._pasture = pasture
        self.suit = np.where(self.is_crop[:, None, None], np.maximum(self.suit_dry, watered),
                             np.maximum(self.suit_dry, pasture))
        self.can_tame = self.world_native & (self.suit > 0)    # where each species could be tamed
        arable = np.maximum(self.arable_dry, self.arable_watered * water)
        self.arable_eff = arable.astype(np.float32)
        self.arable = (0.25 + 0.75 * arable).astype(np.float32)

    def _green(self, state):
        """Herds' range follows the rains: where the early-Holocene monsoon greens a desert,
        cattle, sheep and goats can graze (the green Sahara's herders, ~7000-4000 BCE); as it
        fails they lose it again and follow the rains south (to the Sahel, East Africa, the Nile)."""
        climate = state.climate
        extra = getattr(climate, "extra_rain_mm", None) if climate is not None else None
        if extra is None:
            return
        world = state.world
        if getattr(self, "_green_gain", None) is None:
            import copy
            from worldgen import BIOME_ID as B
            from worldgen.climate_history import MONSOON_PEAK_MM, MONSOON_LAT, MONSOON_WIDTH
            from worldgen.nature import species_suitability
            lat = np.asarray(world.grid.lat, np.float32)
            band = np.where(world.ocean, 0.0, MONSOON_PEAK_MM * np.exp(-((lat - MONSOON_LAT) / MONSOON_WIDTH) ** 2))
            g = copy.copy(world)
            g.precip_mm = (world.precip_mm + band).astype(np.float32)
            biome = world.biome.copy()
            dry = biome == B["Desert"]
            hot = world.temperature_c > 20
            biome[dry & (g.precip_mm >= 150)] = B["Scrubland"]
            biome[dry & (g.precip_mm >= 300)] = np.where(hot, B["Savanna"], B["Grassland"])[dry & (g.precip_mm >= 300)]
            g.biome = biome
            green = species_suitability(g)
            today = species_suitability(world)
            land = ~world.ocean & ~world.lake
            gain = np.clip(green - today, 0, None)
            gain[self.is_crop] = 0
            for i, sp in enumerate(SPECIES):
                if sp.key in TSETSE_SENSITIVE:
                    gain[i][world.tsetse > state.config.tsetse_block] = 0
            gain[:, ~land] = 0
            self._green_gain = gain.astype(np.float32)
            self._dry_base = self.suit_dry.copy()
            self._green_m = 0.0
            self._animals = np.flatnonzero(~self.is_crop)
        m = float(np.max(extra)) / 400.0
        if abs(m - self._green_m) < 0.02:
            return
        self._green_m = m
        a = self._animals
        self.suit_dry[a] = self._dry_base[a] + m * self._green_gain[a]
        suit = self.suit.copy()
        pasture = getattr(self, "_pasture", None)
        suit[a] = self.suit_dry[a] if pasture is None else np.maximum(self.suit_dry[a], pasture[a])
        self.suit = suit

    def has(self, state, i):
        return (state.cells["tamed"] & np.uint32(1 << i)) != 0

    # ------------------------------------------------------------- capacity
    def capacity(self, state, forage, land):
        """People each cell can feed (whole cell), and how they live (subsistence)."""
        cfg = state.config
        climate = state.climate
        tamed = state.cells["tamed"]
        maturity = state.cells["maturity"]
        crop_best = np.zeros(land.shape, np.float32)
        crop_sum = np.zeros(land.shape, np.float32)
        herd = np.zeros(land.shape, np.float32)
        n_sp = self.n
        _food_kernel(tamed.ravel(), self.suit.reshape(n_sp, -1), maturity.reshape(n_sp, -1), self.food,
                     self.is_crop, self.farmyard, crop_best.ravel(), crop_sum.ravel(), herd.ravel())
        # Mixed farmers keep a share of what herders would feed; once they milk their flocks
        # (grazed on fallow, stubble and upland pasture) a larger one: agro-pastoral villages
        # held the dry plateaus (Anatolia, Iran) until nomads came.
        mixed = np.full(land.shape, cfg.mixed_herds, np.float32)
        if "tech" in state.cells and cfg.dairy_mixed_herds > cfg.mixed_herds:
            mixed = np.where(self.knows(state, "dairying"), cfg.dairy_mixed_herds, mixed).astype(np.float32)
        # Secondary products: milked herds and flocks feed more, woolly sheep are worth more.
        if "tech" in state.cells and (cfg.dairy_boost > 0 or cfg.wool_boost > 0):
            herd *= (1 + cfg.dairy_boost * self.knows(state, "dairying")
                     + cfg.wool_boost * self.knows(state, "wool")).astype(np.float32)
        # The rest, cell by cell (compiled): a varied package of crops helps; the weather;
        # floodplains renew their soil every year (silt: up to 1 + flood_yield times the
        # harvest); intensity up to each cell's ceiling; herding on open land. Each cell lives
        # by whichever of foraging, herding and farming feeds the most people.
        if climate is not None:
            precip = climate.precip_factor
            extra = getattr(climate, "extra_rain_mm", None)
            if extra is not None:   # the early-Holocene monsoon's added rain, as a share of today's
                precip = precip + extra / np.maximum(state.world.precip_mm, 50.0)
            precip = np.ascontiguousarray(1 + (precip - 1) * self.rain_response, np.float32)
            # Floods fail with the rain upstream (abrupt droughts: the low Niles of ~2200 BCE).
            ff = getattr(climate, "flood_factor", None)
            self._flood_now = self.flood if ff is None else (self.flood * ff).astype(np.float32)
            cold = np.ascontiguousarray(climate.temperature_offset_c, np.float32)
        else:
            precip = np.ones(land.shape, np.float32)
            cold = np.zeros(land.shape, np.float32)
        intensity = state.cells.get("intensity")
        cap = np.zeros(land.shape, np.float32)
        mode = np.zeros(land.shape, np.uint8)
        _capacity_kernel(np.ascontiguousarray(land).ravel(), crop_best.ravel(), crop_sum.ravel(), herd.ravel(),
                         np.ascontiguousarray(forage, np.float32).ravel(), precip.ravel(), cold.ravel(),
                         *self._ceiling_inputs(state),
                         np.zeros(1, np.float32) if intensity is None
                         else np.ascontiguousarray(intensity * self._fields(state), np.float32).ravel(),
                         intensity is not None, self._wasted(state, self._raided(state, self._cleared_arable(state))).ravel(),
                         np.maximum(getattr(self, "_flood_now", self.flood),
                                    cfg.volcanic_yield * self.volcanic).astype(np.float32).ravel(),
                         self.grazing.ravel(), self.fish.ravel(),
                         self.area.ravel(), cfg.farmer_density, cfg.herder_density, cfg.flood_yield,
                         np.ascontiguousarray(mixed, np.float32).ravel(), cfg.fish_density, cfg.fish_intensive,
                         cap.ravel(), mode.ravel())
        # Malaria thins people where the parasite and its mosquitoes live (hot, wet low ground).
        cap *= self.health
        return cap, mode

    def storable_share(self, state):
        """How much of each cell's crop food keeps and can be counted and taxed (0..1): the
        best storable crop's yield over the best crop's, squared. Grain ripens at once and keeps for
        years; roots, tubers and tree crops are dug or picked as needed and rot (cells with
        no crops count as 1). Worked out once a year (crops change only in farming's step)."""
        cached = getattr(self, "_storable", None)
        if cached is not None and cached[0] == state.year:
            return cached[1]
        tamed = state.cells["tamed"]
        mat = state.cells["maturity"]
        best = np.zeros(tamed.shape, np.float32)
        best_store = np.zeros(tamed.shape, np.float32)
        for i in np.flatnonzero(self._present(tamed) & self.is_crop & (self.food > 0)):
            v = np.where((tamed & np.uint32(1 << i)) != 0, self.suit[i] * mat[i] * self.food[i], 0)
            np.maximum(best, v, out=best)
            if SPECIES[i].key in STORABLE:
                np.maximum(best_store, v, out=best_store)
        # Squared: people mostly eat the staple that yields best, so a storable crop well
        # behind the root crops (beans beside manioc) counts for little.
        share = np.where(best > 0, (best_store / np.maximum(best, 1e-9)) ** 2, 1.0).astype(np.float32)
        self._storable = (state.year, share)
        return share

    def _known_methods(self, state, intensity):
        """The most intensive farming within intensity_reach_km of each cell (across narrow
        seas too), recomputed every 50 years."""
        cfg = state.config
        if cfg.intensity_borrow <= 0:
            return np.zeros(intensity.shape, np.float32)
        if getattr(self, "_known_year", None) is None or state.year - self._known_year >= 50:
            from scipy.ndimage import maximum_filter
            self._known_year = state.year
            r = max(1, int(round(cfg.intensity_reach_km / state.world.grid.km_per_px)))
            self._known = maximum_filter(intensity, size=2 * r + 1, mode=("nearest", "wrap")).astype(np.float32)
        return self._known

    def _raided(self, state, arable):
        """Farmland share left worth sowing where mounted herders raid: open land within
        raid_km of herders who ride is raided in proportion to how much of the land around
        is theirs (the Pontic and Kazakh steppe stayed pasture until the 1700s, held by
        Scythians, Huns, Cumans and Tatars; farming stopped at the forest edge). A kingdom or
        empire shields its farmers in part (the Great Wall, Kievan forts)."""
        cfg = state.config
        tech = state.cells.get("tech")
        if cfg.raid_burden <= 0 or tech is None or "horse" not in KEYS:
            return arable
        from ..tech import INDEX
        riding = (tech & np.uint64(1 << INDEX["riding"])) != 0
        mounted = (state.cells["subsistence"] == HERDING) & riding & self.has(state, KEYS.index("horse"))
        if not mounted.any():
            self._raid = None
            self._raid_key = None          # worked out afresh when riders come back
            return arable
        key = (state.year // 50, int(np.count_nonzero(mounted)))
        if getattr(self, "_raid_key", None) != key:
            self._raid_key = key
            from scipy.ndimage import uniform_filter
            r = max(1, int(round(cfg.raid_km / state.world.grid.km_per_px)))
            share = uniform_filter(mounted.astype(np.float32), size=2 * r + 1, mode=("nearest", "wrap"))
            near = np.clip(share / cfg.raid_share_full, 0, 1).astype(np.float32)
            pressure = self._steppe_reach(state, near) * self.raid_open
            # Floodplain farmland in dry country is packed with walled villages and towns
            # (Mesopotamia, the Nile), where it is all the farmland there is; on the steppe's
            # rivers (the Dnieper, Don and Volga) the nomads held the floodplains too.
            pressure = pressure * (1 - 0.7 * np.clip(self.flood / 0.4, 0, 1) * self.flood_dry)
            own = state.cells.get("state")
            if own is not None:
                records = state.tables.get("states") or [None]
                big = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in records], bool)
                # Forts and walls hold broken country better than open steppe, where horse
                # archers ride round them (Kievan Rus never held the steppe; the Horde did).
                shield = cfg.raid_state_shield * (1 - 0.8 * self.raid_open)
                pressure = np.where(big[own], pressure * (1 - shield), pressure)
            self._raid = (1 - cfg.raid_burden * pressure).astype(np.float32)
        return (arable * self._raid).astype(np.float32)

    def _wasted(self, state, arable):
        """Farmland left after invasions: the `waste` layer (states' deep invasions) lies fallow."""
        waste = state.cells.get("waste")
        if waste is None:
            return arable
        return (arable * (1 - waste)).astype(np.float32)

    def _steppe_reach(self, state, near, reach_km=None):
        """Raid pressure carried on from where the herders ride, along open land: horsemen
        crossed the steppe for thousands of km (Huns, Avars, Magyars, Cumans and Mongols rode
        from the Kazakh and Mongolian steppe to the Pontic and the Pannonian plain), so the
        pressure fades with distance by e every steppe_reach_km x openness^2 (open grassland
        1500 km, scrub and desert ~240 km, forest ~90 km); the sea stops it."""
        cfg = state.config
        km = cfg.steppe_reach_km if reach_km is None else reach_km
        if km <= 0:
            return near
        g = state.world.grid
        lat = np.asarray(g.lat, np.float32)
        if lat.ndim == 1:
            lat = lat[:, None]
        reach = km * self.raid_open ** 2 * ~state.world.ocean
        ew = np.exp(-g.km_per_px * np.maximum(np.cos(np.radians(lat)), 0.05) / np.maximum(reach, 1e-3))
        ns = np.exp(-g.km_per_px / np.maximum(reach, 1e-3))
        ew = np.where(reach > 0, ew, 0).astype(np.float32)
        ns = np.where(reach > 0, ns, 0).astype(np.float32)
        return _carry_pressure(np.ascontiguousarray(near, np.float32), ew, ns, int(3 * km / g.km_per_px) + 1)

    def _raid_now(self, shape):
        """Share of the farmland's yield raids leave (1 = none), as last worked out."""
        r = getattr(self, "_raid", None)
        return np.ones(shape, np.float32) if r is None else np.ascontiguousarray(r.reshape(shape), np.float32)

    def _fields(self, state):
        """Share of each cell's farmland that can be worked as fields: 1, or in forest the share
        cleared. Shifting cultivation farms the whole forest at the first farmers' density
        (slash, burn, crop a few years, leave it decades to regrow: forest fallow); shorter
        fallow, the plough, manure and the methods after it need land cleared for good, so
        intensity counts only on the cleared share."""
        cleared = state.cells.get("cleared")
        if not state.config.forest_clearing or cleared is None:
            return np.float32(1.0)
        return cleared

    def _clear_forest(self, state):
        """Farmers fell the forest for fields: the cleared share grows by forest_clear_rate x
        farmers per km2 (x forest_clear_iron with iron axes) of what is still wooded, so dense
        land clears in centuries and thin land in millennia. Where nobody farms, clearings
        grow back toward forest_open (half-life forest_regrow_years: Europe's fields went
        back to wood after the Black Death)."""
        cfg, dt = state.config, self.every
        if not cfg.forest_clearing:
            return
        c = state.cells["cleared"]
        pop = state.cells["population"]
        farmed = self._forest & (state.cells["subsistence"] == FARMING) & (pop > 0)
        dens = pop / self.area
        rate = cfg.forest_clear_rate * dens
        work = np.full(c.shape, cfg.forest_work_hoe, np.float32)
        if "tech" in state.cells:
            if cfg.forest_clear_iron != 1:
                rate = np.where(self.knows(state, "iron"), rate * cfg.forest_clear_iron, rate)
            work = np.where(self.knows(state, "plough"), cfg.forest_work_plough, work)
            work = np.where(self.knows(state, "heavy_plough"), cfg.forest_work_heavy, work)
        # Cleared only as far as the people need: what they work, beyond the open glades.
        need = np.minimum(self._forest_open + dens * work, 1.0)
        grown = np.minimum(1 - (1 - c) * np.exp(-rate * dt), np.maximum(c, need))
        back = self._forest_open + (c - self._forest_open) * 0.5 ** (dt / cfg.forest_regrow_years)
        idle = np.maximum(back, np.minimum(c, need))          # fields beyond the need go back to scrub
        c[:] = np.where(farmed, np.where(c > need, idle, grown), np.where(self._forest, np.minimum(c, back), c))

    def _cleared_arable(self, state):
        """Farmland share people can keep in crops: in rainforest, felling and keeping back
        the forest with stone tools holds it to (1 - rainforest_clearing) of the land, until
        they know iron (steel axes fell trees many times faster; Amazonia, with no metal
        tools, stayed thinly farmed away from its rivers; iron came with farmers into the
        Congo forest). On grassland, hoes can't break the sod: (1 - sod_breaking) of it away
        from the river bottoms, until they know the plough. Marsh counts as far as it is
        drained (_marsh_factor). Rechecked when the iron-, plough- or rice-using area or the drained land changes."""
        cfg = state.config
        forest = self._rainforest.any() and cfg.rainforest_clearing > 0
        grass = self._grassland.any() and cfg.sod_breaking > 0
        has_tech = "tech" in state.cells
        iron = self.knows(state, "iron") if has_tech else np.zeros(state.shape, bool)
        plough = self.knows(state, "plough") if has_tech else np.zeros(state.shape, bool)
        rice = (self.has(state, self.wet_grain) if self.wet_grain is not None
                else np.zeros(state.shape, bool))
        key = (int(np.count_nonzero(iron & self._rainforest)), int(np.count_nonzero(plough & self._grassland)),
               int(np.count_nonzero(rice)), id(self.arable), getattr(self, "_drain_version", 0))
        if getattr(self, "_cleared_key", None) != key:
            self._cleared_key = key
            base = (0.25 + 0.75 * np.minimum(self.arable_eff * self._marsh_factor(state), 1)).astype(np.float32)
            share = np.ones(state.shape, np.float32)
            if forest:
                share = np.where(self._rainforest & ~iron, 1 - cfg.rainforest_clearing, share)
            if grass:
                sod = cfg.sod_breaking * (1 - self._bottoms)
                share = np.where(self._grassland & ~plough, share * (1 - sod), share)
            self._cleared = (base * share).astype(np.float32)
        return self._cleared

    def knows(self, state, key):
        """Cells whose people know a technology (False everywhere without the technology system)."""
        tech = state.cells.get("tech")
        if tech is None:
            return np.zeros(state.shape, bool)
        from ..tech import bit
        return (tech & np.uint64(bit(key))) != 0

    def ceiling(self, state, only=None):
        """The most each cell's farmland can be intensified (x what it feeds unintensified):
        rain-fed fields up to `hoe_ceiling` with hoe and fallow, a rung more with each method
        farmers know (the plough, manuring, iron tools, the heavy plough, field rotation);
        floodplains, and dry irrigable land where canals are dug, up to `irrigated_ceiling`;
        more for rice-like paddies; less on poor or steep land (terraces halve that).
        (Worked out cell by cell in `_ceiling_cell`, shared with `capacity`.) With `only` (a
        mask), just for those cells; the rest are left 0."""
        out = np.zeros(state.shape, np.float32)
        at = np.arange(out.size) if only is None else np.flatnonzero(only)
        if len(at):
            _ceiling_kernel(*self._ceiling_inputs(state), at, out.ravel())
        return out

    def _ceiling_inputs(self, state):
        from ..tech import INDEX
        cfg = state.config
        tech = state.cells.get("tech")
        tech = np.zeros(1, np.uint64) if tech is None else tech.ravel()
        wet = self.wet_grain if self.wet_grain is not None else -1
        suit_wet = (np.ascontiguousarray(self.suit[wet] * self._paddies(state), np.float32).ravel() if wet >= 0
                    else np.zeros(1, np.float32))
        bits = np.array([INDEX[k] for k in ("canals", "terraces", "plough", "manuring", "iron", "heavy_plough",
                                            "rotation", "water_lift", "double_crop", "raised_fields",
                                            "intercropping")], np.int64)
        consts = np.array([cfg.steep_slope, cfg.hoe_ceiling, cfg.plough_rung, cfg.manuring_rung,
                           cfg.irrigated_ceiling, cfg.paddy_ceiling, cfg.ceiling_quality_ref,
                           cfg.ceiling_quality_power, cfg.ceiling_quality_min, cfg.ceiling_quality_max,
                           cfg.iron_rung, cfg.heavy_plough_rung, cfg.heavy_plough_light, cfg.rotation_rung,
                           cfg.water_lift, cfg.double_crop, cfg.irrigated_early, cfg.terrace_slope,
                           cfg.raised_fields, cfg.intercropping], np.float64)
        upkeep = state.cells.get("upkeep")      # dry land's canals water only as far as they're kept clear
        irrigable = self.irrigable if upkeep is None else self.irrigable * (1 - self.dryness * (1 - upkeep))
        return (tech, len(tech) > 1, bits, state.cells["tamed"].ravel(), wet, suit_wet,
                np.ascontiguousarray(irrigable, np.float32).ravel(),
                self.dryness.ravel(), self._canal_dry(state).ravel(),
                getattr(self, "_flood_now", self.flood).ravel(), self.flood_dry.ravel(),
                self.slope.ravel(),
                self.stream.ravel(), self.heavy.ravel(), self._quality_arable(state).ravel(),
                self._works(state).ravel(), self.lakeside.ravel(), self.dry_rain.ravel(), self.tank.ravel(), consts)

    def _upkeep(self, state):
        """Canals silt up unless they're cleared every year, and the big ones were cleared by
        corvee under a ruler: where no state rules, villages keep only their own ditches
        (canal_upkeep_stateless); raids and a change of masters breach and empty them (the
        Sawad's canals failed with the Abbasids' breakup, ~900-1300 CE, before the Mongols).
        Upkeep (0..1) falls toward what is due with half-life canal_silt_years and climbs back
        with canal_repair_years; it scales the water canals bring to dry land."""
        cfg, dt = state.config, self.every
        own = state.cells.get("state")
        if own is None:
            return
        up = state.cells["upkeep"]
        due = np.where(own > 0, 1.0, cfg.canal_upkeep_stateless) * self._raid_now(own.shape)
        last = getattr(self, "_last_own", None)
        if last is not None and cfg.canal_war_loss > 0:
            taken = (own != last) & (own > 0) & (last > 0)
            up[taken] *= 1 - cfg.canal_war_loss
        self._last_own = own.copy()
        silt = 0.5 ** (dt / cfg.canal_silt_years)
        repair = 0.5 ** (dt / cfg.canal_repair_years)
        up[:] = np.where(up > due, due + (up - due) * silt, due - (due - up) * repair)

    def _canal_dry(self, state):
        """How much canals water each cell: the village measure, or the wider one where a
        kingdom or empire's corvee works the land."""
        dv = getattr(self, "dryness_village", None)
        if dv is None:
            return self.dryness
        return np.maximum(dv, self.dryness * self._works(state)).astype(np.float32)

    def _works(self, state):
        """1 where a kingdom or empire rules (corvee labour for watered land's works), else 0;
        worked out once a year."""
        cached = getattr(self, "_works_cache", None)
        if cached is not None and cached[0] == state.year:
            return cached[1]
        own = state.cells.get("state")
        polity = state.tables.get("polity")
        out = np.zeros(state.shape, np.float32)
        if own is not None and polity is not None and len(polity.records):
            big = np.array([r is not None and r["kind"] in ("kingdom", "empire") for r in polity.records], bool)
            out = big[np.minimum(own, len(big) - 1)].astype(np.float32)
            out[own <= 0] = 0
        self._works_cache = (state.year, out)
        return out

    def _quality_arable(self, state):
        """Arable share for the ceiling's land quality: rice farmers' marshes count undrained;
        worn or salted soil counts for less (x sqrt(soil): the ceiling falls with soil health).
        The share of the cell too steep to plough is how much land there is, not how good the
        fields are (hill country's valleys and terraces: the Levant, Greece, Tuscany), so it
        is taken back out (worldgen's arable x (1 - slope / quality_slope_km)); thin soil on
        slopes still counts, through worldgen's fertility and the steep-slope factor."""
        base = self.arable_eff / np.clip(1 - self.slope / state.config.quality_slope_km, 0.2, 1)
        if self.wet_grain is None:
            out = base
        else:
            out = np.minimum(base * self._marsh_factor(state), 1)
        soil = state.cells.get("soil")
        if soil is not None:
            # Soil health is the dry fields'; a cell's paddies keep theirs (see _wear_soil).
            share = self._paddy_share(state)
            out = out * (share + (1 - share) * np.sqrt(soil))
        return out.astype(np.float32)

    def _marsh_factor(self, state):
        """How much of worldgen's marsh cut farmers have undone (x arable_eff, 1 to _undrain):
        the drained share, and for rice farmers at least `drain_rice` (rice grows in shallow
        marsh, on levees and in deep-water fields without any draining)."""
        drained = state.cells.get("drained")
        d = np.zeros(state.shape, np.float32) if drained is None else drained
        if self.wet_grain is not None and state.config.drain_rice > 0:
            d = np.where(self.has(state, self.wet_grain), np.maximum(d, state.config.drain_rice), d)
        return (1 + (self._undrain - 1) * d).astype(np.float32)

    def _drain(self, state):
        """Marsh is made fields a little at a time. Crowded villages drain its edges (ditches,
        field margins, levees: up to `drain_village` of it, over `drain_years`); the rest takes
        dikes and polders built to feed a market: towns short of grain, or cities buying it,
        within reach (settlements' grain_pull), over `drain_market_years`. So the great river
        marshes were drained over centuries where cities wanted their grain (the lower
        Yangtze's polders under the Song, the Red River's dikes from the 1100s, east Bengal under
        the Mughals, Holland from ~1000 CE) and stayed marsh where no market reached them until
        modern times (the Mekong and Irrawaddy deltas until after 1850, the Hungarian plain and
        the Pripet marshes into the 1800s-1900s). Both go faster under a kingdom or empire
        (corvee for dikes: `drain_works`). Dikes left untended fail: drained land slips back
        over `drain_decay_years` where people are well below what it feeds, and down to the
        village share where no market wants it."""
        cfg, dt = state.config, self.every
        drained = state.cells["drained"]
        cap = state.cells.get("capacity")
        if cap is None or cfg.drain_years <= 0:
            return
        marsh = self._undrain > 1.001
        if not marsh.any():
            return
        at = np.flatnonzero(marsh)           # (worked out only where there is marsh)
        whole, drained = drained, drained.ravel()[at]
        pop, cap = state.cells["population"].ravel()[at], cap.ravel()[at]
        farmed = (state.cells["subsistence"].ravel()[at] == FARMING) & (pop > 0)
        pressure = np.where(cap > 0, pop / np.maximum(cap, 1e-6), 0)
        filling = np.clip((pressure - cfg.intensify_pressure) / 0.1 + 0.5, 0, 1)
        works = 1 + cfg.drain_works * self._works(state).ravel()[at]
        village = cfg.drain_village
        sheds = state.tables.get("foodsheds")
        pull = (np.zeros(len(at), np.float32) if sheds is None or cfg.drain_market_years <= 0
                else sheds.grain_pull.ravel()[at])
        # Villages: toward the village share, as crowded as they are.
        v_gain = np.where(farmed & (drained < village),
                          1 - np.exp(-dt * filling * works / cfg.drain_years), 0)
        new = drained + v_gain * np.maximum(village - drained, 0)
        # Markets: beyond it, as hungry as the towns the farms feed are.
        if cfg.drain_market_years > 0:
            m_gain = np.where(farmed, 1 - np.exp(-dt * pull * works / cfg.drain_market_years), 0)
            new = new + m_gain * (1 - new)
        # Neglect: emptied land slips back; marsh beyond the village share no market wants
        # silts and floods back too.
        slack = np.where(farmed, np.clip((0.5 - pressure) / 0.5, 0, 1), 1.0)
        unwanted = np.where(farmed & (pull < 0.02), 1.0, 0.0)
        above = np.maximum(new - village, 0)
        new = new - above * (1 - 0.5 ** (dt / cfg.drain_decay_years * unwanted))
        new = new * 0.5 ** (dt / cfg.drain_decay_years * slack)
        new = new.astype(np.float32)
        if np.abs(new - drained).max() > 1e-4:
            self._drain_version = getattr(self, "_drain_version", 0) + 1
        whole.ravel()[at] = new

    def _paddy_share(self, state):
        """Share of each cell's farmland in paddies (0..1): where farmers grow the rice-like
        grain and dig canals, the level land (terraced hillsides with terraces), as far as rice
        grows well there (as in _ceiling_cell). The rest is dry fields: hill rice, upland
        swiddens and gardens (the Laos and Shan hills, the Khorat's sandy uplands)."""
        out = np.zeros(state.shape, np.float32)
        if self.wet_grain is None:
            return out
        rice = self.has(state, self.wet_grain)
        if "tech" in state.cells:
            rice = rice & self.knows(state, "canals")
            terraces = self.knows(state, "terraces")
        else:
            terraces = np.ones(state.shape, bool)
        at = np.flatnonzero(rice)            # (worked out only where the rice is)
        built = self._paddies(state)
        level = np.clip(1 - self.slope.ravel()[at] / np.where(terraces.ravel()[at], 20.0, 10.0), 0, 1)
        out.ravel()[at] = (level * np.clip(self.suit[self.wet_grain].ravel()[at], 0, 1)
                           * (built if np.ndim(built) == 0 else built.ravel()[at])).astype(np.float32)
        return out

    def _paddies(self, state):
        """Share of each cell's level rice land built into paddies: 1, or the paddies layer."""
        built = state.cells.get("paddies")
        if not state.config.paddy_works or built is None:
            return np.float32(1.0)
        return built

    def _build_paddies(self, state):
        """Rice farmers build paddies: the built share grows by paddy_build_rate x farmers per
        km2 (x paddy_build_iron with iron tools) of what is not yet built, where they grow the
        rice-like grain and dig canals. Paddies left unfarmed silt up and go back toward
        paddy_open (half-life paddy_decay_years)."""
        cfg, dt = state.config, self.every
        if not cfg.paddy_works or self.wet_grain is None:
            return
        b = state.cells["paddies"]
        pop = state.cells["population"]
        rice = self.has(state, self.wet_grain) & (state.cells["subsistence"] == FARMING) & (pop > 0)
        if "tech" in state.cells:
            rice = rice & self.knows(state, "canals")
        rate = cfg.paddy_build_rate * pop / self.area
        if "tech" in state.cells and cfg.paddy_build_iron != 1:
            rate = np.where(self.knows(state, "iron"), rate * cfg.paddy_build_iron, rate)
        grown = 1 - (1 - b) * np.exp(-rate * dt)
        back = cfg.paddy_open + (b - cfg.paddy_open) * 0.5 ** (dt / cfg.paddy_decay_years)
        b[:] = np.where(rice, grown, np.minimum(b, np.maximum(back, cfg.paddy_open)))

    def _wear_soil(self, state):
        """Hard-worked farmland wears out, poor and leached soils fastest; irrigated dry land
        salts up (southern Mesopotamia from ~2400 BCE). A flood's silt, manure and rotation,
        and paddies keep soil whole; land farmed lightly or left alone recovers (fallow,
        regrowing forest; salt only over centuries)."""
        cfg, dt = state.config, self.every
        soil = state.cells["soil"]
        intensity = state.cells["intensity"]
        mode = state.cells["subsistence"]
        farmed = mode == FARMING
        # How hard the land is worked, in absolute terms (x what new farmland feeds, against
        # `soil_work_ref`), not as a share of what the farmers' methods allow: hoe and long
        # fallow at their limit barely wear the soil.
        worked = (self.ceiling(state, farmed) - 1) * intensity / cfg.soil_work_ref
        work = np.where(farmed, np.clip((worked - cfg.soil_work_from) / (1 - cfg.soil_work_from), 0, 1), 0)
        keep = np.clip(getattr(self, "_flood_now", self.flood) / 0.4, 0, 1)            # silt each year
        keep = np.maximum(keep, self.volcanic)                                          # or fresh ash
        # Mixed farmers dung their fields: farmers who keep cattle, sheep and goats or pigs
        # manured from the start (Neolithic Europe ~5500 BCE, isotopes in charred grain).
        # In hot, wet country dung rots and rain washes it through within a season, so it
        # keeps little (tropical dry fields need long fallow whatever the herds).
        tamed = state.cells["tamed"]
        livestock = (tamed & np.uint32(self._dung_bits)) != 0
        manure = cfg.manure_keeps_soil * (1 - cfg.manure_hot_wet * self._hot_wet)
        keep = np.maximum(keep, manure * livestock)
        if "tech" in state.cells:
            keep = np.maximum(keep, manure * self.knows(state, "manuring"))
            canals = self.knows(state, "canals")
        else:
            canals = np.zeros(state.shape, bool)
        # Soil health is the dry fields': a flooded paddy keeps its own (silt and algae in the
        # water; see _quality_arable), but the hill rice and swiddens beside it wear.
        paddy = self._paddy_share(state)
        wear = cfg.soil_exhaustion * self._wear * work * (1 - keep)
        # Salt: canal water on dry land (not a river's own flood, nor a flooded paddy, which
        # flush it).
        salt = cfg.soil_salting * self.irrigable * self._canal_dry(state) * canals * work * (1 - paddy)
        # A flood that comes after the harvest (summer-rain rivers: the Nile, the Indus in
        # part) soaks the fields and drains away, flushing the salt; a spring flood (the
        # Tigris and Euphrates) comes with the crops in the field and is kept out, so canals
        # water the fields and salt builds up (worldgen's flood_summer).
        late = getattr(state.world, "flood_summer", None)
        if late is not None:
            flooded = np.clip(getattr(self, "_flood_now", self.flood) / 0.4, 0, 1)
            flush = np.clip((late - cfg.salt_flush_from) / (cfg.salt_flush_full - cfg.salt_flush_from), 0, 1)
            salt = salt * (1 - flooded * flush)
        # Farmers live with salt: alternate-year fallow lets the water table drop, and barley
        # stands salt wheat can't (southern Mesopotamia's yields fell by half to two-thirds
        # from ~2400 BCE, then held). Salting stops at salt_floor.
        salt = salt * np.clip((soil - cfg.salt_floor) / 0.1, 0, 1)
        rest = cfg.soil_recovery * np.where(farmed, 1 - work, 1.0)
        rest = np.where(salt > 0, rest * 0.2, rest)                    # salt leaves slowly
        soil += (dt * (rest * (1 - soil) - (wear + salt) * soil)).astype(np.float32)
        np.clip(soil, cfg.soil_floor, 1.0, out=soil)

    def _intensify(self, state):
        """Crowded farmland is worked harder; emptied or abandoned land lets it go."""
        from .geo import shift
        cfg, dt = state.config, self.every
        intensity = state.cells["intensity"]
        cap = state.cells.get("capacity")
        mode = state.cells.get("subsistence")
        if cap is None or mode is None:
            return
        pop = state.cells["population"]
        own = state.cells.get("state")
        self._keep_worked_level(state, intensity)
        # Farmers intensify once their land is filling up, and the more of them there are per
        # km2 the faster (Boserup: density drives it, and intensive land holds more people,
        # so dense places run ahead while thin shifting-farming land stays as it is); faster
        # next to more intensive land and inside a state; slow to start, then faster as
        # methods, works and markets build on each other. Emptied land (people well below
        # what it feeds) or land no longer farmed decays. (Compiled, cell by cell.)
        _intensify_kernel(intensity, pop, cap, mode, self.area,
                          own if own is not None else np.zeros(pop.shape, np.uint16), own is not None,
                          FARMING, dt, cfg.intensify_pressure, cfg.intensify_density, cfg.intensity_neighbour,
                          cfg.state_intensify, cfg.intensify_years, cfg.intensity_start, cfg.intensity_decay_years,
                          cfg.intensify_floor, self._known_methods(state, intensity), cfg.intensity_borrow,
                          self._raid_now(pop.shape), cfg.raid_burden)
        farmed = (mode == FARMING) & (pop > 0)
        np.maximum(intensity, np.where(farmed, self.flood_floor, 0), out=intensity)
        # Farmers settling herders' land bring the methods worked within reach (the share new
        # farmers start from), so the land is judged by what they would feed there: farming
        # takes it once that beats the herds. Intensity otherwise builds only on farmed land,
        # and land first left to herders kept the first farmers' methods for ever. Where riders
        # raid, settlers don't come (the Wild Fields stayed pasture until the 1700s).
        if cfg.frontier_methods and cfg.intensity_borrow > 0:
            herders = (mode == HERDING) & (pop > 0)
            settle = cfg.intensity_borrow * self._known_methods(state, intensity)
            if cfg.raid_burden > 0:
                settle = settle * (1 - np.clip((1 - self._raid_now(pop.shape)) / cfg.raid_burden, 0, 1))
            np.maximum(intensity, np.where(herders, settle, 0), out=intensity)

    def _keep_worked_level(self, state, intensity):
        """Intensity is a share of the ceiling, so a method that raises the ceiling would
        raise what the land feeds at once. Keep how hard the land is worked instead: where
        farmers' methods or crops changed since the last step, rescale intensity to the new
        ceiling (they climb toward it over generations). Soil and flood changes are left to
        move what the land feeds."""
        tech = state.cells.get("tech")
        tamed = state.cells["tamed"]
        last = getattr(self, "_last_methods", None)
        self._last_methods = (None if tech is None else tech.copy(), tamed.copy())
        if last is None or tech is None or last[0] is None:
            return
        changed = (tech != last[0]) | (tamed != last[1])
        if not changed.any():
            return
        new = self.ceiling(state, changed)
        state.cells["tech"], state.cells["tamed"] = last
        try:
            old = self.ceiling(state, changed)
        finally:
            state.cells["tech"], state.cells["tamed"] = tech, tamed
        up = changed & (new > old) & (new > 1)
        intensity[up] *= ((old[up] - 1) / (new[up] - 1)).astype(intensity.dtype)

    def _present(self, tamed):
        bits = np.bitwise_or.reduce(tamed.ravel()) if tamed.size else 0
        return np.array([(int(bits) >> i) & 1 for i in range(self.n)], bool)

    # ----------------------------------------------------------------- step
    def step(self, state):
        cfg, world = state.config, state.world
        dt = self.every
        rng = state.rng.get("farming")
        tamed = state.cells["tamed"]
        maturity = state.cells["maturity"]
        pop = state.cells["population"]
        people = pop > 0
        farms_anything = tamed != 0
        crop_bits = np.uint32(sum(1 << k for k in range(self.n) if self.is_crop[k]))
        animal_bits = np.uint32(sum(1 << k for k in range(self.n) if not self.is_crop[k]))
        # Who can keep a wild animal long enough to tame it (see KEEPERS).
        keepers = {"farmers": (tamed & crop_bits) != 0, "herders": (tamed & animal_bits) != 0}

        if cfg.green_sahara_herds:
            self._green(state)
        self._intensify(state)
        self._clear_forest(state)
        self._build_paddies(state)
        self._upkeep(state)
        self._drain(state)
        self._wear_soil(state)

        # Crops improve over the centuries after taming.
        # Slow taming is slow breeding too: maize took ~5,000 years from the first wild
        # teosinte to a staple, wheat and barley ~2,500.
        gains = (1 - np.exp(-dt / (cfg.crop_maturity_years * self.difficulty))).astype(np.float32)
        # Short-day tropical grains (maize, sorghum and millet) flower by the short days of the
        # tropics: grown poleward of them they must be bred again for long summer days, slowly
        # (maize reached the Southwest ~2100 BCE but became the eastern woodlands' staple only
        # ~900 CE, as Northern Flint). Temperate crops moved toward the tropics need no such
        # breeding (wheat as a winter crop in India). Other seed crops do too where the variety
        # grown was bred in the tropics (beans from Mexico, rice from Bengal).
        slow = self._short_day | self._seed_crop
        _mature_kernel(tamed.ravel(), maturity.reshape(self.n, -1), np.where(slow, 0, gains).astype(np.float32))
        tropical = state.cells["tropical_bred"]
        for i in np.flatnonzero(slow):
            bit = np.uint32(1 << int(i))
            held = (tamed & bit) != 0
            if not held.any():
                continue
            fit = self._day_length_fit[held]
            if not self._short_day[i]:
                fit = np.where((tropical[held] & bit) != 0, fit, 1.0)
            m = maturity[i]
            m[held] += (1 - m[held]) * gains[i] * fit

        tamed_flat = tamed.ravel()
        # Domestication.
        holocene = np.clip((state.year - cfg.holocene_start_year) / 500, 0, 1)
        if state.climate is not None and state.climate.global_temperature_c < -1.5:
            holocene *= 0.1
        if holocene > 0:
            crowding = np.clip(pop / np.maximum(state.cells["forager_capacity"], 1e-6), 0, 1.5)
            lived = np.flatnonzero(people)
            harvest = state.tables.get("wild_harvest")
            if self._tame_cells_of is not self.can_tame:
                self._tame_cells = [np.flatnonzero(self.can_tame[k]) for k in range(self.n)]
                self._tame_cells_of = self.can_tame
            fade = np.log(2) * dt / cfg.tending_decay_years
            for i, sp in enumerate(SPECIES):
                # People must harvest and tend a species wild for a while before any of it
                # becomes a crop or a herd: years of tending build up
                # where people live off it (crowded foragers who eat it wild, or farmers who
                # already sow and manage), and fade where no one does any more. It is tamed
                # only where they reach its tending_years (worldgen; wild rice was
                # harvested at Shangshan from ~9000 BCE, sown ~7000; wild sorghum at Nabta
                # Playa from ~7000 BCE, sown ~3500). Know-how fades only where people
                # stop harvesting it (engagement below that of crowded foragers).
                need = cfg.tending_scale * sp.tending_years
                if need > 0:
                    where = self._tame_cells[i]
                    if len(where):
                        use = np.clip(crowding.ravel()[where], 0, 1)
                        if self.is_crop[i]:     # farmers sow and weed: they tend wild plants fully
                            # foragers by how much they live off this plant where they are
                            wild = self.suit[i].ravel()[where] * sp.wild_use
                            use = use * (cfg.tending_floor + (1 - cfg.tending_floor) * wild)
                            use = np.where(farms_anything.ravel()[where], 1.0, use)
                        else:                   # herders manage wild herds; hunters follow them
                            use = np.where(keepers["herders"].ravel()[where], 1.0, use)
                        tend = self._tended[i]
                        tend[where] = (tend[where] * np.exp(-fade * np.clip(1 - use / cfg.tending_floor, 0, 1))
                                       + dt * holocene * self.suit[i].ravel()[where] * use).astype(np.float32)
                # Only cells where it can happen.
                cells = lived[self.can_tame[i].ravel()[lived]]
                cells = cells[(tamed_flat[cells] & np.uint32(1 << i)) == 0]
                tended_enough = 1.0
                if need > 0 and len(cells):
                    tended_enough = np.clip(4 * self._tended[i, cells] / need - 3, 0, 1)
                    cells, tended_enough = cells[tended_enough > 0], tended_enough[tended_enough > 0]
                if not len(cells):
                    continue
                # Needs real crowding (pressure to find more food), and a species worth
                # the effort: food plants and animals before fibre.
                hazard = (cfg.domestication_rate * self.range_factor[i] * self.scale ** 2 * holocene
                          * self.suit[i].ravel()[cells]
                          * crowding.ravel()[cells] ** 3 / sp.difficulty * (0.15 + sp.food)
                          * np.where(farms_anything.ravel()[cells], cfg.farmer_domestication_bonus, 1.0)
                          * tended_enough)
                # Settled foragers who already live by harvesting wild staples tame them
                # (the Natufians and wild wheat), the more so the easier the wild plant turns
                # into a crop (/ difficulty^2): wild sorghum was harvested for ~3,000 years at
                # Nabta Playa before tamed forms appear.
                if harvest is not None and cfg.wild_harvest_taming > 0 and self.is_crop[i]:
                    hazard = hazard * (1 + cfg.wild_harvest_taming / sp.difficulty ** 2 * harvest.ravel()[cells])
                keeper = KEEPERS.get(sp.key)
                if keeper is not None:
                    hazard = hazard * np.where(keepers[keeper].ravel()[cells], 1.0, cfg.animal_keeper_share)
                # One origin per species per step at most: whether any cell tames it (the
                # chance that at least one does), and if so which (in proportion to each
                # cell's chance). Two random numbers instead of one per cell.
                total = float(hazard.sum()) * dt
                if rng.random() < 1 - np.exp(-total):
                    chance = 1 - np.exp(-hazard * dt)
                    cell = int(cells[min(int(np.searchsorted(np.cumsum(chance), rng.random() * chance.sum())),
                                         len(cells) - 1)])
                    self._domesticate(state, i, cell)

        # Canals water dry irrigable land where they are known (rechecked every 50 years).
        if state.year - getattr(self, "_water_year", -10 ** 9) >= 50:
            self._water_year = state.year
            self._apply_water(cfg, self.knows(state, "canals") * state.cells["upkeep"] if "tech" in state.cells else None)
        # Spread to neighbours (in several rounds on fine maps: see geo.rounds_for).
        from .geo import shift
        forage = state.cells["forager_capacity"] / np.maximum(self.area, 1e-6)
        rounds = rounds_for(self.scale)
        pace = 1 / (self.scale * rounds)
        # Every species' frontier and pioneer cells, in one pass over the map (a species'
        # spread this step changes only its own cells, so these hold until its turn).
        if getattr(self, "_nbr", None) is None:
            self._nbr = neighbour_index(tamed.shape)
        if getattr(self, "_suit_ok_of", None) is not self.suit:
            self._suit_ok = np.ascontiguousarray((self.suit > 0.3).reshape(self.n, -1))
            self._suit_ok_of = self.suit
        f_start, f_cell, f_near, e_start, e_cell = _all_fronts(
            tamed.ravel(), np.ascontiguousarray(people).ravel(), self._suit_ok, self.corridor.ravel(), self._nbr,
            self.n)
        self._tamed_ref, self._maturity_ref = tamed, state.cells["maturity"]
        self._tropical_ref = state.cells["tropical_bred"]
        for i in np.flatnonzero(self._present(tamed)):
            here = (tamed & np.uint32(1 << i)) != 0          # where it was before this step
            first = (f_cell[f_start[i]:f_start[i + 1]], f_near[f_start[i]:f_start[i + 1]])
            for r in range(rounds):
                self._spread(state, i, pace, forage, people, farms_anything, rng, first if r == 0 else None)
            self._pioneers(state, i, here, people, forage, farms_anything, rng, e_cell[e_start[i]:e_start[i + 1]])
            self._sea_pioneers(state, i, people, forage, farms_anything, rng, e_cell[e_start[i]:e_start[i + 1]])
        # Crops pass between farming peoples by contact and trade (checked every century).
        if cfg.crop_exchange_rate > 0 and state.year - getattr(self, "_exchange_year", -10 ** 9) >= cfg.crop_exchange_every:
            self._exchange_year = state.year
            self._exchange(state, rng)
        self._stats(state)

    def _exchange(self, state, rng):
        """Farmers take up a crop or animal that does well on their land when farmers within
        `crop_exchange_km` keep it: seeds and stock pass between farming peoples by contact
        and trade far faster than farming itself spreads (wheat and barley reached Egypt's
        farmers across Sinai by ~5500 BCE, wheat reached China by ~2500 BCE, sorghum crossed
        to India). Unlike the frontier, this needs no chain of good land in between.

        Islands where hardly anyone farms yet are settled the same way by coastal farmers
        within reach, by boat: farming crosses straits with people in boats, as
        colonists, whether or not the foragers there would take it up (Yayoi farmers from
        Korea to Japan, Austronesians through Indonesia, Neolithic farmers to Britain),
        which the frontier, on land, never can."""
        cfg = state.config
        tamed = state.cells["tamed"]
        people = state.cells["population"] > 0
        # Peoples who live by farming or herding (a fibre plot among foragers is no farm).
        farms = (state.cells["subsistence"] >= HERDING) & people
        if not farms.any():
            return
        radius = cfg.crop_exchange_km / self.km_per_px          # in rows (km north-south)
        if radius < 1:
            return
        maturity = state.cells["maturity"]
        # Land masses where hardly anyone farms or herds yet (under a quarter of the cells
        # with people), and who can sail there.
        lm = self.landmass.ravel()
        n_lm = int(lm.max()) + 1
        share = (np.bincount(lm, weights=farms.ravel(), minlength=n_lm)
                 / np.maximum(np.bincount(lm, weights=people.ravel(), minlength=n_lm), 1))
        # Islands only (up to about New Guinea or Borneo): on a continent the frontier
        # carries farming, and a thinly farmed continent is not open to boat colonists.
        island = self._island_mask
        unfarmed = people & ~farms & (share[self.landmass] < 0.25) & (self.landmass > 0) & island
        sailors = self.coastal              # paddled boats cross a strait; sails aren't needed
        # Foragers who trade with farmers or herders within crop_exchange_km of travel (deserts on
        # known routes, rivers by boat; mountains and jungle cost more, sea blocks) take up
        # their crops and stock where these would feed them better than foraging: the Nile's
        # foragers took wheat, barley, sheep and goats from the Levant across Sinai (the
        # Fayum, ~5200 BCE); the Baltic's held out for a thousand years beside farmers.
        foragers = (state.cells["subsistence"] == FORAGING) & people
        f_share = cfg.forager_contact_share if foragers.any() else 0.0
        if f_share > 0:
            if getattr(self, "_contact_cost", None) is None:
                from .contact import contact_travel
                self._contact_cost = contact_travel(state.world, cfg)
            from .contact import cost_reach
            forage = state.cells["forager_capacity"] / np.maximum(self.area, 1e-6)
        for i in np.flatnonzero(self._present(tamed)):
            bit = np.uint32(1 << i)
            here = (tamed & bit) != 0
            good = self.suit[i] >= 0.5
            cand = farms & ~here & good
            if cand.any():
                near = self._within(here, cand, radius)
                # By sea, coast to coast, contact reaches twice as far (the Yellow Sea, the
                # Mediterranean, the Indian Ocean).
                far = cand & ~near & self.coastal
                if far.any() and (here & self.coastal).any():
                    near |= self._within(here & self.coastal, far, 2 * radius) & self.coastal
                cand &= near
            isle = unfarmed & good
            if isle.any() and (here & sailors).any():
                isle &= self._within(here & sailors, isle, radius)
            else:
                isle = np.zeros_like(cand)
            fcand = np.zeros_like(cand)
            if f_share > 0:
                fcand = foragers & ~here & good & ~cand & ~isle
                keep = here & farms
                if fcand.any() and keep.any() and cfg.forager_contact_gap:
                    # Only across a gap: where a chain of land it grows on links them to its
                    # keepers, farmers carry it there themselves (the frontier).
                    from scipy.ndimage import label
                    lab, _ = label(self.suit[i] > 0.3)
                    linked = np.zeros(int(lab.max()) + 1, bool)
                    linked[np.unique(lab[keep])] = True
                    linked[0] = False
                    fcand &= ~linked[lab]
                if fcand.any() and keep.any():
                    fcand &= cost_reach(keep, self._contact_cost, radius)
                else:
                    fcand[:] = False
            idx = np.flatnonzero(cand | isle | fcand)
            if not len(idx):
                continue
            rate = cfg.crop_exchange_rate * cfg.crop_exchange_every * self.suit[i].ravel()[idx]
            fi = fcand.ravel()[idx]
            if fi.any():
                # Foragers take it up as readily as it would feed them better than foraging,
                # with no floor: rich fishers and gatherers hold out.
                _, iy, ix = distance_to(here)
                t = idx[fi]
                src = iy.ravel()[t] * tamed.shape[1] + ix.ravel()[t]
                mat = 0.9 * maturity[i].ravel()[src]
                if self.is_crop[i]:
                    mat = mat * self._latitude_fit(cfg, src // tamed.shape[1], t // tamed.shape[1])
                ratio = self._potential_at(cfg, i, t, mat) / np.maximum(forage.ravel()[t], 1e-6)
                lure = np.clip((ratio - 1) / (cfg.farming_advantage - 1), 0, 1) * self._lead[i]
                rate[fi] = rate[fi] * f_share * lure
            chance = 1 - np.exp(-rate)
            take = idx[rng.random(len(idx)) < chance]
            if len(take):
                tamed.ravel()[take] |= bit
                # The variety of the nearest farmers who keep it: far north or south of where
                # it was grown it must be bred again (maize took millennia to suit the
                # Mississippi valley). (Before 0.34 this took the median of all who kept it,
                # worldwide: Mexico got the Old World's pulses.)
                _, iy, ix = distance_to(here)
                src = iy.ravel()[take] * tamed.shape[1] + ix.ravel()[take]
                mat = 0.9 * maturity[i].ravel()[src]
                if self.is_crop[i]:
                    mat = mat * self._latitude_fit(cfg, src // tamed.shape[1], take // tamed.shape[1])
                maturity[i].ravel()[take] = mat
                self._pass_tropical(state, i, take, (state.cells["tropical_bred"].ravel()[src] & bit) != 0)
                self._first_landmass_events(state, i, take)

    def _latitude_fit(self, cfg, from_rows, to_rows):
        """Share of a crop's breeding kept when moved from rows `from_rows` to `to_rows`:
        poleward it must be bred again for longer days and shorter seasons (maize took
        millennia to suit the Mississippi), losing `latitude_adaptation` per hour the
        longest day grows: little within the tropics, where days barely change (Bantu
        farmers took sorghum from the Great Lakes to Natal in ~1,000 years), much toward the
        poles (~0.08 a degree at 40, ~0.13 at 50). Toward the equator day length matters
        less (wheat and barley went to India as winter crops), but heat, pests and new
        varieties still cost `equatorward_adaptation` of that."""
        h = self.arable.shape[0]
        lat_from = np.abs(90.0 - (np.asarray(from_rows, np.float64) + 0.5) * 180.0 / h)
        lat_to = np.abs(90.0 - (np.asarray(to_rows, np.float64) + 0.5) * 180.0 / h)
        d = longest_day_hours(lat_to) - longest_day_hours(lat_from)
        cost = np.where(d > 0, d, -d * cfg.equatorward_adaptation)
        return np.clip(1 - cfg.latitude_adaptation * cost, 0, 1)

    def _within(self, src, where, radius):
        """Cells of `where` within `radius` rows' distance (in km, so wider in columns toward
        the poles) of any cell of `src`; worked out in bands of 16 rows of latitude (each
        with its own ellipse), wrapping east-west. Each cell of `where` looks along every row
        within reach, using running sums of `src` along the rows, so the work grows with
        the candidate cells, not with the area of the ellipse."""
        h, w = src.shape
        reach = int(np.ceil(radius))
        bands = (h + 15) // 16
        # Half-widths of the ellipse in each band, row by row (the same shape as before).
        half = np.full((bands, 2 * reach + 1), -1, np.int64)
        for b in range(bands):
            r0, r1 = b * 16, min(b * 16 + 16, h)
            if not where[r0:r1].any():
                continue
            cos = float(max(self.cos_lat[(r0 + r1) // 2], 0.2))
            wide = min(int(np.ceil(radius / cos)), w // 2)
            xx = np.arange(0, wide + 1)
            for k, dy in enumerate(range(-reach, reach + 1)):
                ok = (dy / radius) ** 2 + (xx * cos / radius) ** 2 <= 1
                half[b, k] = int(xx[ok].max()) if ok.any() else -1
        sums = np.zeros((h, w + 1), np.int32)
        np.cumsum(src, axis=1, out=sums[:, 1:])
        near = np.zeros(src.shape, np.bool_)
        _within_kernel(sums, where, half, reach, near)
        return near

    def _spread(self, state, i, pace, forage, people, farms_anything, rng, front=None):
        """One round of species i spreading to neighbouring cells (worked out only on the
        cells it could reach; the random draw still covers the whole map)."""
        cfg, dt = state.config, self.every
        tamed = state.cells["tamed"]
        maturity = state.cells["maturity"]
        here = (tamed & np.uint32(1 << i)) != 0
        if getattr(self, "_nbr", None) is None:
            self._nbr = neighbour_index(here.shape)
        if front is not None:
            t, near_t = front
        else:
            t, near_t = _frontier(tamed.ravel(), i, np.ascontiguousarray(people).ravel(), self.suit[i].ravel(),
                                  self._nbr)
        if len(t):
            # The variety the neighbours grow (newcomers get it slightly less adapted).
            if getattr(self, "_nbr", None) is None:
                self._nbr = neighbour_index(here.shape)
            mat, held = maturity[i].ravel(), here.ravel()
            best = np.zeros(len(t), maturity.dtype)
            trop = (state.cells["tropical_bred"].ravel() & np.uint32(1 << i)) != 0
            from_tropics = np.zeros(len(t), np.bool_)
            w = here.shape[1]
            for k in range(4):
                nb = self._nbr[k][t]
                # A crop moved north or south must be bred again for the new seasons and day
                # lengths (it spread east-west far more easily: Diamond's continental axes).
                fit = 1.0
                if self.is_crop[i]:
                    fit = self._latitude_fit(cfg, nb // w, t // w)
                offer = np.where(held[nb], mat[nb] * fit, 0)
                from_tropics = np.where(offer > best, trop[nb], from_tropics)
                best = np.maximum(best, offer)
            welcome = self._welcome_at(cfg, i, t, best, forage, farms_anything)
            chance = 1 - np.exp(-cfg.spread_rate * pace * dt * (near_t / 4) * (0.5 + self.suit[i].ravel()[t])
                                * (self.spread_ease if self.is_crop[i] else self.herd_ease).ravel()[t] * welcome)
            take = t[draws_at(rng, here.size, t) < chance]
            if len(take):
                tamed.ravel()[take] |= np.uint32(1 << i)
                mat[take] = best[rng_index(t, take)] * 0.97
                self._pass_tropical(state, i, take, from_tropics[rng_index(t, take)])
                self._first_landmass_events(state, i, take)

    def _potential_at(self, cfg, i, t, maturity):
        """`_potential` for the flat cells `t` only."""
        value = self.suit[i].ravel()[t] * maturity * self.food[i]
        if self.is_crop[i]:
            pot = cfg.farmer_density * value * self.arable.ravel()[t] * (1 + cfg.flood_yield * self.flood.ravel()[t])
            return np.where(pot > 0, pot + cfg.fish_density * self.fish.ravel()[t], pot)   # farmers fish too
        return cfg.herder_density * np.minimum(value, 2.0) * self.grazing.ravel()[t]

    def _welcome_at(self, cfg, i, t, maturity, forage, farms_anything):
        """`_welcome` for the flat cells `t` only."""
        ratio = self._potential_at(cfg, i, t, maturity) / np.maximum(forage.ravel()[t], 1e-6)
        doubt = np.clip((ratio - 1) / (cfg.farming_advantage - 1), cfg.frontier_floor, 1) * self._lead[i]
        return np.where(farms_anything.ravel()[t], 1.0, doubt).astype(np.float32)

    def _potential(self, cfg, i, maturity):
        """People per km2 species i could feed where grown at this maturity (alone)."""
        value = self.suit[i] * maturity * self.food[i]
        if self.is_crop[i]:
            pot = cfg.farmer_density * value * self.arable * (1 + cfg.flood_yield * self.flood)
            return np.where(pot > 0, pot + cfg.fish_density * self.fish, pot)   # farmers fish too
        return cfg.herder_density * np.minimum(value, 2.0) * self.grazing

    def _welcome(self, cfg, i, maturity, forage, farms_anything):
        """How readily people take up species i (0..1): farmers and herders add new species
        gladly; foragers switch only once it would clearly feed more people than foraging
        (rich foragers on coasts, lakes and rivers hold out longest)."""
        ratio = self._potential(cfg, i, maturity) / np.maximum(forage, 1e-6)
        doubt = np.clip((ratio - 1) / (cfg.farming_advantage - 1), cfg.frontier_floor, 1) * self._lead[i]
        return np.where(farms_anything, 1.0, doubt).astype(np.float32)

    def _pioneers(self, state, i, here, people, forage, farms_anything, rng, sources=None):
        """Pioneers settle good river or coast land 50-300 km beyond the front, then the
        gaps fill in (the Linear Pottery farmers along central Europe's rivers, Bantu
        farmers along African rivers)."""
        cfg = state.config
        h, w = here.shape
        if getattr(self, "_nbr", None) is None:
            self._nbr = neighbour_index(here.shape)
        if sources is None:
            sources = _edge_cells(np.ascontiguousarray(here).ravel(), self.corridor.ravel(), self._nbr)
        if not len(sources):
            return
        jumps = min(int(rng.poisson(cfg.pioneer_rate * self.scale * self.every * len(sources))), 20)
        if jumps == 0:
            return
        for src in rng.choice(sources, size=jumps):
            r, c = divmod(int(src), w)
            km = rng.uniform(*cfg.pioneer_km)
            angle = rng.uniform(0, 2 * np.pi)
            tr = int(round(r + km * np.sin(angle) / self.km_per_px))
            tc = int(round(c + km * np.cos(angle) / (self.km_per_px * self.cos_lat[r]))) % w
            if not 0 <= tr < h or here[tr, tc] or not people[tr, tc] or not self.corridor[tr, tc]:
                continue
            if self.landmass[tr, tc] != self.landmass[r, c]:
                continue
            self._settle(cfg, i, r, c, tr, tc, forage, farms_anything, rng)

    def _settle(self, cfg, i, r, c, tr, tc, forage, farms_anything, rng, floor=None):
        """Pioneers from cell (r, c) try to settle cell (tr, tc) with species i: good land
        where it grows, taken up as readily as farming would feed more than foraging."""
        if self.suit[i][tr, tc] < 0.5:
            return
        tamed = self._tamed_ref
        maturity = self._maturity_ref[i]
        mat = maturity[r, c] * 0.95
        if self.is_crop[i]:
            mat *= float(self._latitude_fit(cfg, r, tr))
        if farms_anything[tr, tc]:
            welcome = 1.0
        else:
            ratio = float(self._potential(cfg, i, mat)[tr, tc]) / max(float(forage[tr, tc]), 1e-6)
            if floor is None:
                floor = cfg.frontier_floor
            elif ratio < 1:                  # by sea: never where crops feed fewer than foraging
                floor = 0.0
            welcome = float(np.clip((ratio - 1) / (cfg.farming_advantage - 1), floor, 1)) * self._lead[i]
        if rng.random() < welcome * min(1.0, self.arable[tr, tc] / 0.6):   # good land only
            tamed[tr, tc] |= np.uint32(1 << i)
            maturity[tr, tc] = mat
            trop = self._tropical_ref
            trop[tr, tc] = (trop[tr, tc] & ~np.uint32(1 << i)) | (trop[r, c] & np.uint32(1 << i))

    def _sea_pioneers(self, state, i, people, forage, farms_anything, rng, sources):
        """Pioneers set out by boat from the coast of the front and settle open coast
        50-300 km away, on any land mass: farming moved along coasts far faster than over
        land (the Cardial farmers from Italy to Portugal in ~300 years, ~5800-5500 BCE;
        Neolithic farmers across the Aegean; Austronesians through the islands). They
        make for coast with people where the species grows and isn't kept yet: land to
        take, not farmed villages."""
        cfg = state.config
        if cfg.sea_pioneer_rate <= 0 or not len(sources):
            return
        sources = sources[self.coastal.ravel()[sources]]
        if not len(sources):
            return
        jumps = min(int(rng.poisson(cfg.sea_pioneer_rate * self.scale * self.every * len(sources))), 20)
        if jumps == 0:
            return
        if getattr(self, "_coast_tree", None) is None:
            from scipy.spatial import cKDTree
            xyz = np.stack(state.world.grid.xyz, axis=-1).reshape(-1, 3)
            self._coast_cells = np.flatnonzero(self.coastal.ravel())
            self._coast_tree = cKDTree(xyz[self._coast_cells])
            self._xyz = xyz
        lo, hi = (2 * np.sin(np.asarray(cfg.sea_pioneer_km, float) / (2 * 6371.0)))   # chord on the unit sphere
        h, w = people.shape
        cc = self._coast_cells
        open_coast = ((((self._tamed_ref.ravel()[cc] >> np.uint32(i)) & 1) == 0) & people.ravel()[cc]
                      & (self.suit[i].ravel()[cc] >= 0.5))
        if not open_coast.any():
            return
        for src in rng.choice(sources, size=jumps):
            near = np.asarray(self._coast_tree.query_ball_point(self._xyz[src], hi), np.int64)
            near = near[open_coast[near]] if len(near) else near
            if not len(near):
                continue
            cells = cc[near]
            cells = cells[np.linalg.norm(self._xyz[cells] - self._xyz[src], axis=1) >= lo]
            if not len(cells):
                continue
            t = int(cells[rng.integers(len(cells))])
            tr, tc = divmod(t, w)
            r, c = divmod(int(src), w)
            if (self._tamed_ref[tr, tc] >> np.uint32(i)) & 1:      # settled earlier this step
                continue
            # A boatload can't wear down foragers who eat better than its crops would feed them.
            self._settle(cfg, i, r, c, tr, tc, forage, farms_anything, rng, floor=cfg.sea_pioneer_floor)

    def _pass_tropical(self, state, i, cells, tropical):
        """Mark (or clear) species i's variety in flat `cells` as bred in the tropics."""
        bit = np.uint32(1 << i)
        flat = state.cells["tropical_bred"].ravel()
        flat[cells] = np.where(tropical, flat[cells] | bit, flat[cells] & ~bit)

    def _domesticate(self, state, i, cell):
        world = state.world
        tamed = state.cells["tamed"]
        r, c = divmod(cell, world.ocean.shape[1])
        farming_now = tamed != 0
        independent = True
        if farming_now.any():
            dist_km = distance_to(farming_now)[0][r, c] * world.grid.km_per_px
            independent = dist_km > INDEPENDENT_KM
        tamed[r, c] |= np.uint32(1 << i)
        state.cells["maturity"][i][r, c] = 0.05
        lat, lon = float(world.grid.lat[r, c]), float(world.grid.lon[r, c])
        self._pass_tropical(state, i, np.array([cell]),
                            self._seed_crop[i] and abs(lat) < state.config.tropical_bred_latitude)
        sp = SPECIES[i]
        record = {"year": state.year, "species": sp.key, "row": r, "col": c, "lat": lat, "lon": lon,
                  "independent": independent}
        state.tables["domestications"].append(record)
        where = f"{abs(lat):.0f}{'N' if lat >= 0 else 'S'} {abs(lon):.0f}{'E' if lon >= 0 else 'W'}"
        verb = "First farming in the world" if not state.stats.get("domestications") else (
            "A new, independent beginning of farming" if independent else "Farmers tame another species")
        culture = state.cells.get("culture")
        cultures = state.tables.get("cultures")
        who = f"people near {where}"
        if culture is not None and cultures and 0 < culture[r, c] < len(cultures) and cultures[culture[r, c]]:
            who = f"the {cultures[culture[r, c]]['name']} (near {where})"
        state.event("domestication", f"{verb}: {who} tame the {sp.label}.",
                    species=sp.key, lat=lat, lon=lon, independent=independent)

    def _first_landmass_events(self, state, i, take):
        pass  # landmass-level spread events come with named regions in phase 2

    def _stats(self, state):
        tamed = state.cells["tamed"]
        records = state.tables["domestications"]
        land = ~state.world.ocean & ~state.world.lake
        crop_bits = sum(1 << i for i in range(self.n) if self.is_crop[i])
        stats = {
            "domestications": len(records),
            "farming_origins": sum(1 for r in records if r["independent"]),
            "species_tamed": len({r["species"] for r in records}),
            "farmed_land_share": float(((tamed & np.uint32(crop_bits)) != 0)[land].mean()),
            "herded_or_farmed_land_share": float((tamed != 0)[land].mean()),
            "settled_farmland_share": 0.0, "intensive_farmland_share": 0.0, "farm_density_low": 0.0,
            "farm_density_high": 0.0, "farm_density_top": 0.0,
        }
        mode = state.cells.get("subsistence")
        pop = state.cells.get("population")
        if mode is not None and pop is not None:
            farm = (mode == FARMING) & (pop > 0)
            if farm.sum() >= 10:
                dens = (pop / np.maximum(self.area, 1e-6))[farm]
                low, high, top = np.percentile(dens, [10, 90, 99])
                stats.update({
                    "settled_farmland_share": float((state.cells["intensity"][farm] >= 0.15).mean()),
                    "intensive_farmland_share": float((state.cells["intensity"][farm] >= 0.5).mean()),
                    "farm_density_low": float(low), "farm_density_high": float(high),
                    "farm_density_top": float(top),
                })
        state.stats.update(stats)


def _seasonal_suitability(world, is_crop, land):
    """Rain-fed crops judged by their growing season instead of the whole year's mean
    temperature: warm-season crops by the warm half, cool-season crops by the cool half
    (a crop fits if the year or its season suits it); rain, the growing season and the
    rest as they are. Animals and wild ranges are unchanged."""
    from worldgen.nature import species_suitability
    out = np.zeros((len(is_crop),) + land.shape, np.float32)
    warmest = getattr(world, "warmest_month_c", None)
    coldest = getattr(world, "coldest_month_c", None)
    if warmest is None or coldest is None:
        return out
    fields = ("ocean", "lake", "biome", "elevation_m", "wetland", "precip_mm", "growing_months", "fresh_water",
              "coldest_month_c")      # frost-tender species fade out with cold winters (worldgen 1.6.16)
    # Warm-season crops (comfortable from 14 C up: rice, maize, sorghum, tropical roots) gain
    # from summer heat; cool-season crops (comfortable up to 20 C: wheat, rye) from winter
    # sowing in warm climates. Not the other way round: Siberia's summer doesn't make wheat
    # fit a land whose winters kill it.
    warm_crop = np.array([s.kind == "crop" and s.temp[0] >= 14 for s in SPECIES])
    cool_crop = np.array([s.kind == "crop" and s.temp[1] <= 20 for s in SPECIES])
    # Tropical roots (comfortable from 20 C: yams, taro, manioc) are perennials that frost
    # kills: a hot summer is no use to them where winters freeze.
    tender = np.array([s.kind == "crop" and s.temp[0] >= 20 for s in SPECIES])
    frost_free = coldest >= 10
    for temp, which in (((world.temperature_c + warmest) / 2, warm_crop), ((world.temperature_c + coldest) / 2, cool_crop)):
        proxy = SimpleNamespace(**{k: getattr(world, k) for k in fields})
        proxy.temperature_c = temp
        season = species_suitability(proxy)
        season[tender] = np.where(frost_free, season[tender], 0)
        out[which] = np.maximum(out[which], season[which])
    out[~is_crop] = 0
    out[:, ~land] = 0
    return out


def _watered_suitability(world, is_crop, land):
    """Where each crop could grow (or herd graze) if water were no limit (river-fed fields): rainfall and
    the wet season stop mattering; warmth, height and the rest still do. Watered fields
    can also be sown in the cool half of the year (winter wheat and barley on the Nile,
    Euphrates and Indus floods), so a crop counts as fitting if either half suits it."""
    from worldgen.nature import species_suitability
    out = np.zeros((len(is_crop),) + land.shape, np.float32)
    fields = ("ocean", "lake", "biome", "elevation_m", "wetland")
    from worldgen.generator import BIOME_ID
    desert, scrub = BIOME_ID["Desert"], BIOME_ID["Scrubland"]
    coldest = getattr(world, "coldest_month_c", None)
    seasons = [world.temperature_c]
    if coldest is not None:
        seasons.append((world.temperature_c + coldest) / 2)    # mean of the cool half-year
    for temp in seasons:
        for rain in (800.0, 1500.0):            # inside the rain range of every crop
            proxy = SimpleNamespace(**{k: getattr(world, k) for k in fields})
            proxy.temperature_c = temp
            # River water adds to the rain; it can't take rain away (a rainforest floodplain
            # stays too wet for dry-country grains like sorghum).
            proxy.precip_mm = np.maximum(world.precip_mm, rain).astype(np.float32)
            proxy.growing_months = world.warm_months
            proxy.fresh_water = np.ones(land.shape, np.float32)      # wet-field crops too
            out = np.maximum(out, species_suitability(proxy))
            # A watered desert valley is green pasture (cattle on the Nile and the Euphrates):
            # for herds, a desert floodplain is scrub.
            proxy.biome = np.where(world.biome == desert, scrub, world.biome)
            out[~is_crop] = np.maximum(out[~is_crop], species_suitability(proxy)[~is_crop])
    out[:, ~land] = 0
    return out
