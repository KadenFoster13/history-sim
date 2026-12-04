"""Map pictures of a run: where people live and how, at chosen years."""
import os

import numpy as np

from ..core.calendar import label
from ..record.reader import RunReader

# forage (gold), herd (orange), farm (crimson: stands out on green land)
MODE_COLOURS = {1: (0.95, 0.80, 0.35), 2: (0.85, 0.45, 0.15), 3: (0.78, 0.12, 0.40)}
MAP_KINDS = ("people", "density", "cultures", "families", "states", "governments", "technology", "trade", "faiths",
             "traits", "arrival")
WAR_RED = np.array([0.85, 0.08, 0.08])
BACKGROUNDS = ("terrain", "biomes", "white")    # what maps are drawn over
TOWN_MIN = 2000
WHITE_LAND, WHITE_SEA = (0.97, 0.97, 0.96), (0.80, 0.87, 0.93)

_BASE = {}


def base_map(world, background="terrain"):
    """The picture maps are drawn on (a fresh copy each time):
    terrain  muted relief (elevation colours)
    biomes   muted biome colours (forest, grassland, desert...)
    white    plain white land and pale blue sea
    """
    key = (id(world), background)
    if key not in _BASE:
        from worldgen.render import render
        if len(_BASE) > 6:
            _BASE.clear()
        if background == "biomes":
            img = render(world, "Biomes") * 0.55 + 0.42
        elif background == "white":
            water = (world.ocean | world.lake)[..., None]
            img = np.where(water, np.array(WHITE_SEA), np.array(WHITE_LAND))
        else:
            img = render(world, "Elevation") * 0.45 + 0.5
        _BASE[key] = np.clip(img, 0, 1).astype(np.float32)
    return _BASE[key].copy()


def people_map(world, layers, tables=None, background="terrain", year=None):
    """How people live: forager (gold), herder (orange), farmer (crimson); stronger = denser."""
    img = base_map(world, background)
    pop = layers["population"]
    mode = layers.get("subsistence", np.where(pop > 0, 1, 0))
    area = (world.grid.km_per_px ** 2) * np.maximum(np.cos(np.radians(world.grid.lat)), 0.01)
    density = pop / area
    strength = np.clip((np.log10(np.maximum(density, 1e-4)) + 2.5) / 3.0, 0.25, 1)[..., None]  # 0.003..3+/km2
    for value, colour in MODE_COLOURS.items():
        here = (mode == value) & (pop > 0)
        img[here] = img[here] * (1 - strength[here]) + np.array(colour) * strength[here]
    return np.clip(img, 0, 1)


def density_map(world, layers, tables=None, background="terrain", year=None):
    """People per km2 on a log scale."""
    from matplotlib import colormaps
    img = base_map(world, background)
    pop = layers["population"]
    area = (world.grid.km_per_px ** 2) * np.maximum(np.cos(np.radians(world.grid.lat)), 0.01)
    d = np.log10(np.maximum(pop / area, 1e-4))
    here = pop > 0
    img[here] = colormaps["inferno"](np.clip((d[here] + 3) / 5, 0, 1))[:, :3]
    return img


def culture_map(world, layers, tables=None, background="terrain", year=None):
    """Each culture in its own colour (related cultures in similar colours)."""
    img = base_map(world, background)
    cult = layers.get("culture")
    if cult is None or not tables or not tables.get("cultures"):
        return img
    colours = culture_colours(tables)
    here = cult > 0
    img[here] = colours[cult[here]] * 0.85 + img[here] * 0.15
    return img


def family_map(world, layers, tables=None, background="terrain", year=None):
    """Language families: every culture coloured by the family its language belongs to."""
    img = base_map(world, background)
    cult = layers.get("culture")
    if cult is None or not tables or not tables.get("cultures"):
        return img
    colours = culture_colours(tables, by_family=True)
    here = cult > 0
    img[here] = colours[cult[here]] * 0.85 + img[here] * 0.15
    return img


TRAIT_COLOURS = {"martial": (0.80, 0.15, 0.12), "mercantile": (0.92, 0.70, 0.10), "seafaring": (0.10, 0.45, 0.85),
                 "centralised": (0.50, 0.20, 0.65), "pious": (0.95, 0.95, 0.95), "open": (0.20, 0.70, 0.35)}
LAND_COLOUR = (0.55, 0.40, 0.25)        # seafaring well below ordinary: a people of the land


def trait_map(world, layers, tables=None, background="terrain", year=None):
    """Each people coloured by its strongest trait (strong where it stands out, faint where
    nothing does); low seafaring (a people of the land) in brown. Traits as saved with the
    run (their latest values)."""
    img = base_map(world, background)
    cult = layers.get("culture")
    if cult is None or not tables or not tables.get("cultures"):
        return img
    cultures = tables["cultures"]
    colours = np.zeros((len(cultures), 3))
    strength = np.zeros(len(cultures))
    for c in cultures:
        if not c or not c.get("traits"):
            continue
        t = c["traits"]
        best = max(t, key=lambda k: t[k] - 0.5)
        dev = t[best] - 0.5
        if 0.5 - t.get("seafaring", 0.5) > dev:
            colours[c["id"]], dev = LAND_COLOUR, 0.5 - t["seafaring"]
        else:
            colours[c["id"]] = TRAIT_COLOURS[best]
        strength[c["id"]] = np.clip(dev / 0.3, 0, 1)
    here = cult > 0
    w = (0.15 + 0.7 * strength[cult[here]])[:, None]
    img[here] = colours[cult[here]] * w + img[here] * (1 - w)
    return img


def faith_map(world, layers, tables=None, background="terrain", year=None):
    """Faiths: universal faiths in strong colours, temple cults paler, folk faiths left as
    a faint wash of their culture's colour."""
    img = base_map(world, background)
    faith = layers.get("faith")
    cult = layers.get("culture")
    if cult is not None and tables and tables.get("cultures"):
        folk = (cult > 0) & ((faith == 0) if faith is not None else True)
        img[folk] = culture_colours(tables)[cult[folk]] * 0.2 + img[folk] * 0.8
    if faith is None or not tables or not tables.get("faiths"):
        return img
    faiths = tables["faiths"]
    colours = np.full((len(faiths), 3), 0.6)
    universal = np.zeros(len(faiths), bool)
    for f in faiths:
        if f is not None:
            colours[f["id"]] = f["colour"]
            universal[f["id"]] = f["kind"] == "universal"
    here = (faith > 0) & (faith < len(faiths))
    strong = here & universal[np.where(here, faith, 0)]
    pale = here & ~strong
    img[strong] = colours[faith[strong]] * 0.85 + img[strong] * 0.15
    img[pale] = colours[faith[pale]] * 0.5 + img[pale] * 0.5
    return img


def kind_at(rec, year):
    """What a state was (chiefdom, city-state, kingdom, empire) in `year`."""
    kinds = rec.get("kinds")
    if not kinds or year is None:
        return rec["kind"]
    kind = kinds[0][1]
    for y, k in kinds:
        if y <= year:
            kind = k
    return kind


def state_kinds(tables, year):
    """An array by state id: 0 chiefdom, 1 city-state or kingdom, 2 empire."""
    states = tables["states"]
    out = np.zeros(len(states), np.int8)
    for st in states:
        if st is not None:
            out[st["id"]] = {"empire": 2, "kingdom": 1, "city-state": 1}.get(kind_at(st, year), 0)
    return out


def state_map(world, layers, tables=None, background="terrain", year=None):
    """States in their colours with darker borders; stateless land left plain; fronts of the
    wars being fought in `year` in red. Chiefdoms are pale and hatched with thin borders,
    kingdoms solid, empires solid with bold borders."""
    img = base_map(world, background)
    own = layers.get("state")
    if own is None or not tables or not tables.get("states"):
        return img
    colours = state_colours(tables)
    # Vassals in their overlord's colour, a little lighter (the realm).
    tops = realm_overlords(tables, year)
    vassal = (own > 0) & (tops[own] > 0)
    colours_cell = colours[np.where(vassal, tops[own], own)]
    kind = state_kinds(tables, year)[own]
    here = own > 0
    chief = here & (kind == 0) & ~vassal
    solid = here & ((kind > 0) | vassal)
    img[solid] = colours_cell[solid] * 0.8 + img[solid] * 0.2
    img[vassal] = colours_cell[vassal] * 0.55 + img[vassal] * 0.45
    img[chief] = colours[own[chief]] * 0.45 + img[chief] * 0.55
    rows, cols = np.indices(own.shape)
    img[chief & ((rows + cols) % 3 == 0)] *= 0.8          # hatching
    from worldgen.generator import shift
    border = np.zeros(own.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        border |= (shift(own, dy, dx) != own) & here
    img[border & chief] *= 0.75
    img[border & solid] *= 0.55
    empire = here & (kind == 2)
    bold = np.zeros(own.shape, bool)                       # empires: a second ring of border
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        bold |= shift(border & empire, dy, dx) & empire
    img[bold & ~border] *= 0.6
    img[border & empire] *= 0.6
    for a, b in active_war_pairs(tables, year):
        front = np.zeros(own.shape, bool)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = shift(own, dy, dx)
            front |= ((own == a) & (nb == b)) | ((own == b) & (nb == a))
        img[front] = WAR_RED
    return img


# Government map: each state by who rules it.
GOVERNMENT_COLOURS = {"chieftainship": (0.70, 0.68, 0.62), "monarchy": (0.80, 0.22, 0.18),
                      "limited monarchy": (0.93, 0.55, 0.20), "republic": (0.20, 0.45, 0.85),
                      "merchant republic": (0.10, 0.70, 0.70), "theocracy": (0.55, 0.25, 0.70),
                      "confederation": (0.50, 0.65, 0.20)}


def government_at(rec, year):
    """A state's government in `year` (None before it had one)."""
    out = None
    for y, g in rec.get("governments") or []:
        if year is None or y <= year:
            out = g
    return out


def government_map(world, layers, tables=None, background="terrain", year=None):
    """States coloured by their government (monarchies red, limited monarchies orange,
    republics blue, merchant republics teal, theocracies purple, confederations green,
    chiefdoms grey), with their borders."""
    img = base_map(world, background)
    own = layers.get("state")
    if own is None or not tables or not tables.get("states"):
        return img
    states = tables["states"]
    colours = np.full((len(states), 3), 0.6)
    for st in states:
        if st is not None:
            g = government_at(st, year) or ("chieftainship" if kind_at(st, year) == "chiefdom" else "monarchy")
            colours[st["id"]] = GOVERNMENT_COLOURS.get(g, (0.6, 0.6, 0.6))
    here = own > 0
    img[here] = colours[own[here]] * 0.8 + img[here] * 0.2
    from worldgen.generator import shift
    border = np.zeros(own.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        border |= (shift(own, dy, dx) != own) & here
    img[border] *= 0.55
    return img


# Technology map: the metal age of each place (stone, copper, bronze, iron); people who
# know no technology at all are left plain, places that write are hatched.
AGE_COLOURS = {0: (0.88, 0.82, 0.62), 1: (0.80, 0.45, 0.22), 2: (0.88, 0.66, 0.16), 3: (0.36, 0.44, 0.60)}
AGE_LABELS = {0: "Stone (pottery, canals...)", 1: "Copper", 2: "Bronze", 3: "Iron"}


def technology_map(world, layers, tables=None, background="terrain", year=None):
    """The metal age each place is in; hatched where people write."""
    from ..tech import age_of, bit
    img = base_map(world, background)
    known = layers.get("tech")
    if known is None:
        return img
    age = age_of(known)
    here = known != 0
    for value, colour in AGE_COLOURS.items():
        sel = here & (age == value)
        img[sel] = img[sel] * 0.15 + np.array(colour) * 0.85
    writes = (known & np.uint64(bit("writing"))) != 0
    rows, cols = np.indices(known.shape)
    img[writes & ((rows + cols) % 2 == 0)] *= 0.6
    return img


def trade_map(world, layers, tables=None, background="terrain", year=None):
    """Trade routes by how much passes along them (log scale, dim to bright), over the
    states' lands lightly tinted."""
    from matplotlib import colormaps
    img = base_map(world, background)
    own = layers.get("state")
    if own is not None:
        img[own > 0] = img[own > 0] * 0.85 + 0.15 * np.array([0.95, 0.9, 0.8])
    trade = layers.get("trade")
    if trade is None:
        return img
    here = trade > 0.5
    v = np.clip(np.log10(np.maximum(trade[here], 0.5)) / 3.5, 0, 1)      # 0.5 .. ~3,000
    img[here] = colormaps["plasma"](0.15 + 0.85 * v)[:, :3]
    return img


def realm_overlords(tables, year=None):
    """By state id: its overlord in `year` (0 = none), from each state's `overlords` history."""
    states = tables["states"]
    out = np.zeros(len(states), np.int64)
    for st in states:
        if st is None or not st.get("overlords"):
            continue
        top = 0
        for y, o in st["overlords"]:
            if year is None or y <= year:
                top = o
        out[st["id"]] = top if top < len(states) else 0
    return out


def state_colours(tables):
    """An (n, 3) colour lookup by state id."""
    states = tables["states"]
    out = np.full((len(states), 3), 0.6)
    for st in states:
        if st is not None:
            out[st["id"]] = st["colour"]
    return out


def active_war_pairs(tables, year):
    """(attacker, defender) pairs at war in `year`."""
    if year is None:
        return []
    pairs = []
    for war in tables.get("wars") or []:
        if war["started"] <= year and (war["ended"] is None or war["ended"] > year):
            pairs += [(a, d) for a in war["attackers"] for d in war["defenders"]]
    return pairs


def culture_colours(tables, by_family=False):
    """An (n, 3) colour lookup by culture id (id 0 and unknown = grey)."""
    import colorsys
    cultures = tables["cultures"]
    out = np.full((len(cultures), 3), 0.6)
    family_colour = {}
    for c in cultures:
        if c is None:
            continue
        if by_family:
            if c["family"] not in family_colour:
                h, _, _ = colorsys.rgb_to_hsv(*c["colour"])
                family_colour[c["family"]] = colorsys.hsv_to_rgb(h, 0.75, 0.85)
            out[c["id"]] = family_colour[c["family"]]
        else:
            out[c["id"]] = c["colour"]
    return out


def draw_towns(ax, layers, tables, labels=6, colour="black"):
    """Towns as dots sized by population; the largest few named."""
    size = layers.get("settlement")
    if size is None:
        return
    rows, cols = np.nonzero(size >= TOWN_MIN)
    if not len(rows):
        return
    s = size[rows, cols]
    ax.scatter(cols, rows, s=4 + 10 * np.log10(s / TOWN_MIN + 1) ** 2, c="white", edgecolors=colour,
               linewidths=0.6, zorder=3)
    ids = layers.get("settlement_id")
    places = (tables or {}).get("settlements") or []
    if ids is None or not places:
        return
    h, w = size.shape
    placed = []
    for k in np.argsort(-s)[:labels * 4]:
        r, c = rows[k], cols[k]
        if any(abs(r - pr) < h * 0.05 and abs(c - pc) < w * 0.09 for pr, pc in placed):
            continue          # too close to a label already placed
        sid = int(ids[r, c])
        if 0 < sid < len(places) and places[sid]:
            placed.append((r, c))
            ax.annotate(f"{places[sid]['name']} ({_short_number(s[k])})", (c, r),
                        xytext=(4, 3), textcoords="offset points", fontsize=7, color=colour, zorder=4,
                        bbox={"boxstyle": "round,pad=0.12", "fc": (1, 1, 1, 0.6), "ec": "none"})
            if len(placed) >= labels:
                break


def _short_number(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else f"{n:.0f}"


def arrival_map(world, layers, tables=None, background="terrain", year=None):
    """When people first arrived (before year 0), from early (dark) to late (light); grey = nobody yet."""
    from matplotlib import colormaps
    img = base_map(world, background)
    arrival = layers["arrival_year"]
    reached = np.isfinite(arrival)
    if reached.any():
        lo, hi = np.nanmin(arrival[reached]), min(np.nanmax(arrival[reached]), 0)
        t = np.clip((arrival[reached] - lo) / max(hi - lo, 1), 0, 1)
        img[reached] = colormaps["viridis"](t)[:, :3]
    land = ~world.ocean & ~world.lake
    img[land & ~reached] = (0.6, 0.6, 0.6)
    return img


def plot_maps(run_dir, years=None, kind="people", out=None, world=None, dark=None, background=None):
    """A grid of maps of `kind` (see MAP_KINDS) at several years (dark: see style.palette)."""
    from matplotlib.figure import Figure
    from ..world import load_world
    from .style import palette, preferred_background, style_figure
    colours = palette(dark)
    background = background or preferred_background()

    run = RunReader(run_dir)
    world = world or load_world(run.meta["world_seed"], run.meta["world_width"])
    if years is None:
        span = run.last_year - run.first_year
        years = [run.first_year + round(span * f / 5 / 100) * 100 for f in range(6)]
    draw = {"people": people_map, "density": density_map, "cultures": culture_map,
            "families": family_map, "states": state_map, "governments": government_map, "technology": technology_map,
            "trade": trade_map, "faiths": faith_map, "traits": trait_map, "arrival": arrival_map}[kind]
    tables = run.tables()
    cols = 2
    rows = (len(years) + 1) // cols
    fig = Figure(figsize=(8 * cols, 4.2 * rows))
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax, year in zip(axes.ravel(), years):
        layers = run.layers_at(year)
        ax.imshow(draw(world, layers, tables, background=background, year=year), interpolation="nearest")
        if kind != "arrival":
            draw_towns(ax, layers, tables)
        pop = layers.get("population")
        total = f", {pop.sum() / 1e6:,.1f} million people" if pop is not None else ""
        own = layers.get("state")
        if own is not None and kind == "states":
            total += f", {len(np.unique(own[own > 0]))} states"
        cult = layers.get("culture")
        if cult is not None and kind in ("cultures", "families"):
            alive = np.unique(cult[cult > 0])
            if kind == "cultures":
                total += f", {len(alive)} cultures"
            else:
                fams = {tables["cultures"][c]["family"] for c in alive} if tables.get("cultures") else set()
                total += f", {len(fams)} language families"
        ax.set_title(f"{label(run.snapshot_year(year))}{total}", fontsize=10)
        ax.set_axis_off()
    for ax in axes.ravel()[len(years):]:
        ax.set_visible(False)
    legend = {"people": "gold = foragers, orange = herders, crimson = farmers (stronger = more people)",
              "density": "people per km2 (log scale, dark to bright)",
              "cultures": "cultures (related ones in similar colours); dots = towns",
              "families": "language families; dots = towns",
              "states": "states: pale hatched = chiefdoms, solid = kingdoms, bold edges = empires; "
                        "red = war fronts; dots = towns",
              "trade": "trade routes by volume (dark purple = little, yellow = busiest); dots = towns",
              "technology": "metal age: sand = stone, orange = copper, gold = bronze, blue-grey = iron; "
                            "hatched = writing",
              "arrival": "when people arrived: dark = earliest, light = latest, grey = not yet reached"}[kind]
    fig.suptitle(f"World {run.meta['world_seed']}, history seed {run.meta['sim_seed']}: {legend}", fontsize=11)
    style_figure(fig, axes.ravel(), colours)
    fig.tight_layout()
    out = out or os.path.join(run_dir, f"maps_{kind}.png")
    fig.savefig(out, dpi=80, facecolor=fig.get_facecolor())
    return out
