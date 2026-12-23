# history-sim

A historical simulator built on worlds from the separate
[`worldgen`](https://github.com/KadenFoster13/world_generator) project.

## How the two projects fit together

- **worldgen**: everything physical (terrain, climate, biomes, lakes, rivers).
- **history-sim**: everything human (people, settlements, borders, crossings, ports, history).

The simulator is written against **worldgen 1.22.0**: the world data it reads is listed
in worldgen's DATA.md, and `main.py` checks the data version when it starts.

## Setup

Needs Python 3.10 or newer (written and tested on 3.11, 64-bit) and git.

```
git clone https://github.com/KadenFoster13/history-sim.git
cd history-sim
python -m venv venv
venv\Scripts\activate            (Windows)   or   source venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
```

This installs worldgen 1.22.0 straight from GitHub. If Windows PowerShell refuses to run
`activate`, skip it and write `venv\Scripts\python` in place of `python` (and
`venv\Scripts\python -m pip` in place of `pip`).

Then watch Earth's history live:

```
python -m histsim watch --world 0 --seed 1
```

The first start takes a few minutes: it makes the world and compiles the simulator's code.
Both are kept, so later starts are much quicker.

### Working on both projects at once

If you also have the generator's folder next to this one (`../world-generator`), install
it as a link instead, so changes to the generator apply here immediately:

```
pip install -r requirements-dev.txt
```

## Run

```
python -m histsim run --world 31 --seed 1          simulate a history and save it to runs/
python -m histsim graphs runs/world31_seed1        draw its graphs (graphs.png in the run folder)
python -m histsim maps runs/world31_seed1          maps of where and how people live over time
python -m histsim info runs/world31_seed1          summarise it and show the first events
python -m histsim watch --world 31 --seed 1        watch a history live in the viewer
python -m histsim replay runs/world31_seed1        replay a saved run in the viewer
python -m histsim bench --world 31                 time a run to 1 CE, system by system
python -m histsim score RUN [RUN ...] --hyde DIR   score Earth runs against 1300 CE estimates and HYDE
```

`--world 0` is Earth (worldgen 1.6+): real elevation, wild species in their real homelands
and ores in real ore regions, with the generator's modelled climate. It is for playing on
Earth and for checking the simulator against Earth's geography; the simulation still
models forces and does not replay Earth's events.

(`python main.py ...` does the same.) `--world` picks the world (`--world 0` is Earth: real terrain,
climate, wild species homelands and ore regions; see worldgen's README), `--seed` the history:
the same pair always gives the same history. Years count from year 0 (10,000 BCE), so
year 10,000 is 1 CE and `--until 12000` (the default) runs to 2000 CE.

`--width` sets the world map's size (800 px by default, cells ~50 km across). History
is simulated on the map's cells, and the rules are scaled to cell size so other widths
give comparable histories (not yet exactly: coarser maps still come out with somewhat
more states and bigger towns; see PLAN.md, "Map size"). A different width is always a
different history, and 1600 px takes about seven to nine times as long. To see detail without
changing the run, use the viewer's Enhance.

`bench` times a run without saving it (add `--save` to include saving): years per
second for each millennium, the time each system takes, and a fingerprint of the
history, so a change made only for speed can be checked to give the same history. Every
saved run's graphs also show its run time per century, system by system.

`--peopling sparse|some|most|all` sets how much of the world people have reached by
10,000 BCE: `sparse` (short sea hops only, many empty lands), `some` (the default: rare
ancient voyages reach large lands within 1,500 km), `most` (voyages up to 2,500 km) or
`all` (every sizeable landmass). The levels are defined in `histsim/config.py`.

`score` checks Earth runs (`--world 0`; give several seeds, their mean is scored) against
Earth's population at 1300 CE (before the Black Death, which the simulator doesn't have).
Each of 13 regions has a target: the median of the standard estimates (McEvedy & Jones,
Biraben, Durand, Clark, Maddison, HYDE and others, listed with their adjustments in
`histsim/analysis/earth_targets.py`), with their spread as the range. Where people lived
inside each region is compared with HYDE 3.3's population map rescaled to those targets
(`--map out.png` draws where the sim is too dense or too thin). HYDE's files are not
included: download the baseline `1300AD_pop.zip` (and any other years) from
https://doi.org/10.24416/UU01-94FNH0 (folder `hyde33_c7_base_mrt2023/zip`; CC-BY,
Klein Goldewijk, Utrecht University) into a folder and pass it as `--hyde`. The site
blocks scripted downloads, so use a browser. `--year` picks another HYDE year for the map
(the regional targets stay those of 1300).

`maps --kind` draws `people` (how they live), `density`, `cultures`, `families`
(language families), `states` (war fronts in red), `technology` (metal ages and writing), `trade` (routes by
volume) or `arrival` (when people first got there); towns show as dots.
`graphs` and `maps` take `--dark` or `--light` (default: the viewers' remembered setting);
`maps --background terrain|biomes|white` picks what the maps are drawn over (default:
the history viewer's last choice). Farmers are crimson, herders orange, foragers gold.

### The viewer

`watch` simulates while you watch (add `--save runs/<name>` to keep the run for replay
and graphs); `replay` plays back a saved run with a year slider. Both show the map in
several modes (people, density, cultures, language families, states, technology, trade, background
only, arrival), towns
and cities with their names, the largest peoples and towns, and recent events.

| Control | Does |
|---|---|
| Play / Pause, `Space` | Run history forward |
| Slower / Faster, `-` / `+` | Years per frame (1 to 500) |
| Step, `Right` | One jump forward |
| Year slider (replay) | Jump to any year |
| Map buttons | People, density, cultures, language families, states (pale hatched = chiefdoms, solid = kingdoms, bold edges = empires; war fronts in red), technology (stone, copper, bronze or iron age; hatched where people write), trade (routes by volume), background only, arrival |
| Background buttons | Draw the maps over terrain, biomes or plain white (remembered) |
| Scroll, drag, `R` | Zoom around the cursor, move (sideways turns the map; it wraps), reset |
| `C` | Cut the map where it crosses the least land (done automatically at the start) |
| Enhance, `E` | Redraw the area in view 2-8x finer with the world generator's detailed coasts and rivers (zoom in first; takes a few seconds). Clear or `Esc` goes back |
| Dark / Light, `D` | Dark mode (the same remembered setting as the world viewer) |
| `S` | Save the view as a PNG in `renders/` |
| Hover | People, way of life, culture and language family, the technologies known there, the state (and what kind), trade passing, town and how many smaller towns |

To browse worlds visually, use the generator's viewer: `python -m worldgen`.

## How it works

See [PLAN.md](PLAN.md) for the design and the phases, and [REFERENCES.md](REFERENCES.md) for
the scholarship the rules and checks draw on. In short:

| Folder | Contents |
|---|---|
| `histsim/core` | The world state, the yearly loop, random streams, the calendar |
| `histsim/config.py` | Every tunable setting for the simulator, with comments |
| `histsim/systems` | One module per force of history: environment, population (and the peopling of the world before year 0), farming, cultures, settlements, states, technology, trade, disease (epidemics and immunity) |
| `histsim/tech.py` | The web of technologies: prerequisites, needs, rarity, Earth's dates |
| `histsim/names` | Generated languages: sound systems, sound changes between related languages, names |
| `histsim/agents` | Decisions: the shared decision step and the built-in AI (war, alliances) |
| `histsim/viewer` | The live and replay viewer |
| `histsim/record` | Saving runs (snapshots + changes, events, statistics) and reading them back |
| `histsim/analysis` | Graphs (with Earth's real population for comparison) and maps |
| `tests` | `python -m unittest discover tests` |

A saved run (`runs/<name>/`) holds `meta.json`, full snapshots every 100 years in
`keyframes/`, year-by-year changes in `changes/`, the chronicle in `events.jsonl` and
yearly statistics in `stats.csv` (which opens in a spreadsheet), and every culture,
language, town, state, war and invention that ever existed (with founding and ending years) in
`tables.json`.
