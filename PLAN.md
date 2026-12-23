# History simulator: design plan

A simulation of a world's history from the first farmers to the near future, on worlds
made by [`worldgen`](https://github.com/KadenFoster13/world_generator). This document is
the plan: what it simulates, how it's built, how we check it's realistic, and the order
we build it in. It will change as we go; decisions are recorded in the log at the end.

---

## 1. Goals and principles

- **Realistic mechanisms, emergent history.** The world is not Earth, so the simulator
  can't replay Earth's events. Instead it uses the forces that shaped real history
  (geography, farming, disease, trade, states, religion, technology...) and lets history
  emerge. "Accurate" means the *patterns* match real history: how populations grow, how
  long empires last, how fast ideas spread, when cities and industry appear.
- **Real physics, invented culture.** Technologies are real (bronze needs copper and
  tin, industry needs coal), but discovered in flexible orders; religions, ideologies,
  languages, styles and names are generated for each world.
- **Watch it live, keep the results.** Runs can be watched as they happen and are saved
  so the whole history can be replayed, explored and graphed afterwards.
- **Same seed, same history.** Every run is reproducible from its world seed and
  simulation seed.
- **Observer first, playable later.** Every society decides through one shared decision
  step; a human player is later just another way of making those decisions.
- **Built in phases.** Every phase ends with something that runs and can be watched.

## 2. Decisions so far

| Question | Decision |
|---|---|
| How it's experienced | Watch live, save the run, replay and graph afterwards; player control later |
| Unit of simulation | Map cells of the 800 px world (~50 km); about 70,000 land cells |
| Movement | 4 directions between cells; rivers on cell edges (borders, crossings) |
| Level of detail | Societies in every cell, plus key figures (rulers, dynasties, prophets, generals, explorers) |
| Technology and culture | Blend: real technologies with flexible, resource-driven paths; culture-specific forms and names; invented religions, ideologies and governments; speculative future tech |
| Languages | Every culture has a generated language that drifts and splits; it names places, people and states |
| Start | Year 0 = 10,000 BCE; hunter-gatherers placed by a peopling pre-pass |
| Run time | Hours are acceptable while building; as a game it must be fast, so speed is planned work (section 4, "Performance and optimization") |
| End | No fixed end; past the present day into the near future |

## 3. Calendar

The simulation counts years from its start: **year 0 is 10,000 BCE**. As there is no
year 0 between BCE and CE, year 9,999 is 1 BCE, year 10,000 is 1 CE and 2025 CE is year
12,024. Each culture may also keep
its own era names in the chronicle (for example "year 312 of the Kessan kings").

When comparing against real history (astronomical years, 0 = 1 BCE), `real_year = sim_year - 9,999`.

## 4. Architecture

```
history-sim/
  histsim/
    core/        world state (arrays per cell, tables of entities), the yearly loop, RNG
    systems/     one module per force: demography, farming, culture, states, war, ...
    agents/      decision-making: the shared decision step and its AI (later: player)
    record/      saving runs: keyframes, yearly changes, events, statistics
    names/       generated languages and names
    viewer/      live view and replay (built on the worldgen viewer)
    analysis/    graphs, reports, calibration checks
  tests/
  PLAN.md
```

### State
- **Per cell** (numpy arrays, one value per land cell): population, subsistence (foraging,
  herding, farming), crops and animals in use, settlement size, culture, language,
  religion, owning state, local technology level, wealth, unrest, disease load...
- **Entities** (tables): cultures, languages, religions, states, settlements and cities,
  key figures, trade routes, technologies, wars, treaties.
- **Edges** (from worldgen 1.0): rivers with flow, fords, navigability and rapids, so
  rivers can be borders, barriers and highways.

### The yearly loop
Each simulated year runs the systems in a fixed order (environment, demography,
economy, culture, politics, conflict, events). Expensive systems can run less often
(every 5 or 10 years) when nothing needs yearly detail, especially in the early,
slow-moving millennia.

### Decisions
States (and later other actors) choose actions through one interface:
`decide(actor, situation) -> actions`. The built-in AI implements it; a human player
will later implement the same interface through the viewer.

### Determinism
One seeded random stream per system, so adding a feature to one system doesn't change
the random rolls of the others, and runs replay exactly.

### Performance and optimization (plan added 2026-11-24)
About 70,000 land cells x 12,000+ years. Systems work on whole arrays at once (numpy);
loops that can't be vectorised use numba, as the generator's river routing does. For
this to become a game it has to be as fast as it can reasonably be, so speed is planned
work with targets, not something left to the end.

**Where it stands (histsim 0.5.1, world 31, 800 px, seed 1, profiled 2026-11-24).** 475 s
to 1 CE on one core: ~21 years a second on average, ~45 s per millennium early on and
~63 s per millennium by 1 CE. 1600 px takes ~7-9x as long (4x the cells, plus extra
rounds). Where the time goes:

| Part | Share | Why |
|---|---|---|
| Farming | ~40% | domestication draws a full-map random array per species every step; spread runs per species per round on the whole grid; per-step `np.roll` copies |
| Environment (climate) | ~22% | worldgen's climate history rebuilds full-map fields every year, though it changes slowly |
| States | ~14% | `_summary` (7%) recomputes every state's totals each step; fights; decisions |
| Population, culture | ~8% each | migration; `_strongest_neighbour` |
| Settlements, recorder | ~6% | town boxes; saving changes and keyframes |

Every array is the full 800x400 grid, but only 22% of it is land, and many layers are
float64.

**Targets.** First for the simulation (800 px, one ordinary computer, measured by the
benchmark below), then for the game:

| Measure | Now | Target |
|---|---|---|
| Speed, 10,000 BCE to 1 CE | ~21 years/s (8 min) | 100+ years/s (under 2 min) |
| Speed with later phases (tech, trade, religions, modern world) | - | never below ~20 years/s at 800 px |
| 1600 px vs 800 px | ~7-9x | ~4x (in line with the cells) |
| New world to first simulated year | seconds (cached) | under ~10 s, worldgen included |
| Memory | not measured | under ~2 GB |
| Saved run to 1 CE | 40 MB | about the same or less as phases add layers |
| Viewer while simulating (game) | pauses while a year runs | smooth panning and zooming (~60 fps) whatever the simulation is doing |

**How.**
- **Measure first:** a benchmark command (`python -m histsim bench`: fixed world, seed and
  eras, one core) and per-system timings recorded in each run's stats, so every phase
  reports its cost and graphs show where time goes. Each phase gets a time budget; going
  over it is noted and fixed in the next optimization pass.
- **Same history, faster:** a pure speed change must give exactly the same run (same
  stats and events on a fixed seed), as with the 800 px checks so far; where it can't
  (float order, float32), the change is checked to stay within seed spread and logged.
- **Land-only cells:** keep per-cell layers as 1-D arrays of land cells with precomputed
  neighbour indices (and river edges), instead of the full grid with `np.roll` shifts:
  up to ~4x less work on every cell operation.
- **Smaller types:** float32 for layers, small integers for ids and modes.
- **Do less:** climate every few years or interpolated between keyframes (fixed once the
  Holocene settles); domestication and spread only on frontier cells and species that
  can move; state summaries updated by what changed (conquests, growth) rather than
  rebuilt; systems that go quiet run less often (the loop already allows it).
- **numba kernels** for per-cell loops and fused array maths (spread, migration, fronts,
  summaries), multi-core where it helps (`prange`), and the recorder writing in a
  background thread.
- **Game side:** the simulation runs in its own process or thread, the viewer draws from
  the latest finished year (and replays saved years), so the map never waits on a year;
  redraws only what changed; the game interface (phase 9) renders on the GPU. The
  simulation can run ahead of what the player is watching, and a game can start at a
  later era from a history simulated in the background.
- **If Python hits a ceiling** (likely only with the modern world, phase 8): move the
  hottest kernels, or the core loop, to a compiled language (e.g. Rust with Python
  bindings). Decided at the pass before phase 9, from the benchmark.

**When.**
- **Before phase 4 (O0, small):** the benchmark and per-system timings, plus the two easy
  wins (climate cadence, domestication only where it can happen), so phase 4's cost is
  measured from a clean baseline. **Done 2026-11-24 (histsim 0.5.2):** `python -m histsim
  bench` (years/s by millennium, time by system, a history fingerprint), `seconds_<system>`
  in every run's stats and a run-time graph; the climate's maps are rebuilt every
  `step_years` (when the systems that read them run) with global numbers kept yearly;
  domestication works only on cells where a species could be tamed. Same history as
  0.5.1 (world 31 seed 1 to 1 CE: every stat and event identical, apart from float32
  last-bit noise that 0.5.1 shows against itself). 800 px to 1 CE: ~475 s -> 297 s
  with saving (~34 years/s; 57 years/s early, 22 by 1 CE). Time now: farming 38%
  (spread), states 21%, population 13%, cultures 12%, environment 7%, settlements 6%,
  saving 3%: the next gains are O1's.
- **Every phase:** stays within its time budget; the benchmark is in its results.
- **After phase 4 (O1, main pass):** land-only cells and neighbour indices, float32,
  numba kernels for the hot systems, incremental state summaries; aim for the 100
  years/s target.
  **Part 1 done 2026-11-24 (histsim 0.7.3, worldgen 1.5.2):** only changes that give
  exactly the same history (world 31 seed 1 to 1 CE: same fingerprint, 4c4d4b5bf7db3cd1):
  the spread of crops and animals, crop maturing, domestication and food per cell worked
  out only on the cells involved (the random draws still cover the map); neighbour counts
  and the cultures' strongest-neighbour search compiled (numba); state summaries over
  states' own cells, with capitals and kinds kept in lookups rebuilt only when they
  change; drought fields cached in worldgen's climate history. 800 px to 1 CE: 320 s ->
  221 s (31 -> 45 years/s; 49 -> ~70 years/s early, 23 -> 34 by 1 CE). Time now: farming
  27%, population 20%, states 17%, settlements 14%, cultures 10%, technology 7%,
  environment 5%. A compiled `shift` was slower than numpy's and was dropped.
  Found on the way: a world freshly generated gave a slightly different history from the
  same world loaded from the cache (the cache keeps some fields at lower precision);
  worldgen 1.5.2's `load_or_generate` now returns the saved copy, so it no longer matters.
  **Part 2, first round done 2026-11-24 (histsim 0.7.4):**
  - exact: random numbers drawn only where they are used (the stream is skipped over the
    rest with the generator's `advance`, keeping its half-used 32-bit draw; same numbers);
  - compiled (numba), the same rules cell by cell: farming capacity and the
    intensification ceiling (one shared cell function), population growth and famine,
    migration, intensification, and the settlements' neighbourhood sums and maxima.
  These change floating-point details only: on worlds 31 and 22 (800 px, seeds 1-3, to
  1 CE) every event is the same as in 0.7.2 and no statistic differs by more than 0.12%.
  800 px to 1 CE: 221 s -> 176 s (45 -> 57 years/s; from 320 s at the start of O1).
  Time now: farming 22%, states 20%, population 15%, settlements 15%, cultures 12%,
  technology 9%, environment 7%.
  **Second round done 2026-11-24 (histsim 0.7.5):** compiled the states' per-state
  totals, cell worth and local strength (one pass over the map), farming's food per cell,
  crop maturing, frontier and pioneer cells (no per-species map scans), the settlements'
  feeding limits and ladder of towns, the cultures' strength and assimilation chance, and
  the technology needs check; capitals find their state's cells with one sort; worldgen's
  climate sums its regional patterns in one weighted pass. Again every event is the same as
  in 0.7.2 on worlds 31 and 22, seeds 1-3 at 800 px. 800 px to 1 CE: 176 s -> 135 s
  (74 years/s; ~100 years/s early on, ~51 by 1 CE). Time now: farming 23%, states 18%,
  settlements 18%, population 15%, cultures 11%, technology 9%, environment 4%.
  **Third round 2026-11-24 (histsim 0.7.6):** per-cell kernels run on all cores (numba
  `prange`; OpenMP threads set to sleep when idle, or they slow the numpy work between
  kernels); migration rewritten so each cell adds up its own four flows (parallel, and
  still the same numbers); every species' frontier and pioneer cells found in one pass;
  random-number skipping draws through short gaps. All of that kept the history
  identical. One change on purpose does not: domestication now decides with two random
  numbers per species (does any cell tame it this step, from the combined chance; which,
  in proportion to each cell's chance) instead of one per candidate cell. The odds are
  the same; checked on worlds 31 and 22, seeds 1-3 (800 px, 1 CE), everything stays
  within the seed spread of 0.7.2 (population ~215M against ~204M, people in states
  ~57% against ~54%, cities of 100,000+ 26 against 25, writing and bronze within a
  few centuries). Speed: the same history as 0.7.5 ran in 124 s (81 years/s); with the
  new domestication the six-run batch takes ~5% less time than before, and single runs
  vary with their history (world 31 seed 1: 134 s with 513 states at 1 CE; world 22
  seed 1: 153 s). The states system now takes the most time where there are many states
  (python loops over states in admin, decisions, capitals): the next target.
  **Fourth round 2026-11-24 (histsim 0.7.7):** compiled the states' absorption of land,
  war fronts and neighbour counts (`_surrounded`), the settlements' step (farming age,
  hinterland shares, sites and scores; the hinterland's land area computed once), forager
  capacity (the coastline recomputed only when the sea moves), and the technology spread's
  neighbour check over inhabited cells only; random-number skipping without per-block
  searches. Every event is again the same as 0.7.6 on all six runs. 800 px to 1 CE: world
  31 seed 1 134 s -> 102 s (98 years/s), world 22 seed 1 153 s -> 112 s (90 years/s); the
  six-run batch ~28% faster. Since O1 began: 320 s -> ~100-112 s, about 3x. Time now spread
  across all systems (states ~20%, farming ~20%, settlements ~16%, cultures ~13%,
  technology ~11%, population ~7%); the 100 years/s target is reached on one world and
  close on the other. What remains is many smaller pieces; O2 (after phase 6) re-profiles.
  **Fifth round 2026-11-29 (histsim 0.10.4), after phase 6:** calibration had made runs
  ~5x slower (world 31 seed 1 to 1 CE: 494 s, 20 years/s; farming 67% of it). Nearly all
  of it was the crop exchange's search for farmers within reach of a crop (0.9.0), a
  binary dilation with an ellipse up to ~160 cells wide: now each candidate cell looks
  along the rows within reach using running sums (compiled), the same cells exactly and
  ~2,000x faster. Also the storable share of crops worked out once a year, and each great
  drought's land once. Same history (fingerprints identical on world 31 seed 1 to 1 CE
  and Earth seed 1 to 4000 BCE). World 31 seed 1 to 1 CE: 494 s -> 182 s (55 years/s);
  Earth to 4000 BCE 356 s -> 107 s. Time now: states 28%, farming 19%, population 15%,
  settlements 13%, technology 13%, cultures 8%; no single function above ~5%.
  **The rest of O1 part 2 moves into O2 (decided 2026-11-29).** Re-profiling Earth after
  1 CE found no cost above ~7% (technology's near-knowers filter, random-number skipping in
  farming's spread, states' distances and tidying, loops over every state ever founded),
  worth perhaps 10-15% together. The bigger step, land-only arrays and more of growth and
  migration compiled (float details change, checked against seed spread), is done in O2
  together with whatever phase 5 adds, so the code is reworked once. Earth now reaches
  1 CE in ~173 s (~58 years/s).
- **After phase 5 (O2):** re-profile with religions, disease and nomads; fix what grew;
  and the rest of O1 part 2 (land-only arrays, compiled growth and migration, the small
  costs listed under its fifth round).
- **Before phase 9 (O3, game pass):** simulation and viewer separated, rendering, start
  time, memory and save size, the compiled-core decision; then the 20 years/s floor is
  checked across the whole run to the present day.

## 5. Starting the world (year 0)

### The peopling pre-pass (before year 0)
A quick setup, not a year-by-year simulation of the Old Stone Age:

1. **Origin:** humans start in one warm, open, well-watered region on a large landmass.
2. **Ice-age world:** sea level is lowered by about 60-120 m during the pass, opening
   land bridges across shallow seas; ice sheets block the far north and south.
3. **Spread:** a travel-time calculation from the origin across land (easy in
   grassland and open woodland, slow in jungle, desert, mountains and tundra) and
   island-hopping across open water up to 300 km (long hops much later than short ones).
4. **Ancient voyages:** a large landmass still empty but within 1,500 km of settled land
   (`ancient_voyage_km`) gets founders on its nearest coast, later the longer the
   crossing; new lands can launch further voyages. Arrival dates are a schedule: lands
   reached after year 0 get their first bands when that year comes round.
5. **Result at year 0:** hunter-gatherer bands everywhere that was reachable, at
   densities set by plant growth. Truly remote lands, small islands and ice-covered land
   start empty, waiting for later seafarers (in a survey of 40 worlds, about 7 in 10
   still have at least one empty large landmass at year 0). For different tastes,
   `--peopling sparse|some|most|all` (PEOPLING_LEVELS in config.py) gives emptier or
   fuller worlds; later this becomes a choice in the viewer's new-run screen.
6. **Depth of settlement:** how long ago each region was reached sets its starting
   cultural and language diversity (older regions are more diverse).

### Cultures and languages (phase 2)
- **At year 0:** a few dozen language families (about one per 4 million km2 of settled
  land) and several hundred cultures inside them (about 4 per million km2), smaller and
  more numerous where people have lived longest and forage most. Borders follow travel
  effort (rough, wooded or mountain country) plus noise, not straight lines.
- **Languages:** each family has a proto-language (its own sounds, syllable shapes,
  word lengths and spelling); each culture speaks a daughter language. When a culture
  splits, the new language inherits the old one's words through 2-4 regular sound
  changes (p to f, final vowels lost, k before i to ch...) and replaces about 12% of its
  words, so related peoples have recognisably related names and unrelated ones don't.
- **Change:** farming arriving among foragers usually brings the farmers' culture (75%),
  so families spread with farming; denser, farming or herding, town-dwelling neighbours
  slowly absorb weaker ones; a culture spread wider than ~400 km from its centre (800
  for herders) splits along natural barriers; a piece cut off for long becomes its own
  people; cultures with nobody left end.

- **Earth (world 0), planned (noted 2026-11-28):** start Earth's peoples with real
  language families and cultures in their real homelands, as far as they can be placed
  at 10,000 BCE and as they spread with farming (Afroasiatic, Indo-European, Sino-Tibetan,
  Austronesian, Niger-Congo, Uralic, Dravidian, Altaic-type, Na-Dene, Uto-Aztecan and the
  rest), with languages built to sound like them (real-like sound inventories, and real
  words where names are given), so that states, towns and peoples of those cultures get
  fitting, historically recognisable names. Which languages later spread or die out is
  left to the simulation; only the start needs to be fairly accurate. Generated worlds
  keep generated languages.

### Settlements (phase 2)
Towns grow where farming is old (from ~2,000 years after it arrives, fully by ~5,000),
the hinterland within ~160 km is dense, and the site is good (rivers, great rivers,
coasts, river mouths, lakes). The best site in each neighbourhood draws a share of its
hinterland's people and grows or shrinks gradually; established towns keep an edge.
Places of 2,000+ are named towns (in the local language, from features like river, ford,
hill or sea); 10,000+ are cities. Bigger capitals and urban shares come with states
(phase 3).

### States, war and breakup (phase 3)
- **Formation:** where farming is ~4,000 years old, a town may become a chiefdom's seat;
  herders with horses may form confederations. Chiefdoms of 150,000+ people with a city
  of 10,000 (or twice the people) become kingdoms; an empire needs a share of the world's
  people that shrinks as the world fills (3.5 million when it holds 100 million, rising
  with its square root; 80% of that if mostly of other peoples); a single city with its
  fields is a city-state.
- **Grip:** a state's strength at a cell is the square root of its people (herders with
  horses count extra) times its cohesion, fading with travel distance from the capital
  (open plains count as their real distance, rough country more). Its reach grows with
  its size. Strong states take in stateless villages, farmers far more easily than
  foragers or herders, and villages they half surround far more readily than ones at the
  tip of a thin finger, so borders fill in instead of reaching out in strings.
- **Decisions:** every state decides through one step (`histsim/agents`): attack a
  neighbour when clearly stronger along the border (more readily if it is busy elsewhere;
  equals fight now and then), seek allies against a giant. A player will later use the
  same step.
- **War:** front cells change hands by local strength against defence (hills, great
  rivers, walls, the capital); conquest kills 5% of a cell's people. Wars last ~18 years,
  then peace and a truce of 15-50 years; losing the capital means annexation for a small
  state, a new capital for a large one. Allies join defensive wars.
- **Cohesion** (Turchin's asabiya) grows on frontiers with peoples of other language
  families and fades in quiet cores, faster for very big states (overextension, from ~10
  million people). Distant regions of other cultures rebel when cohesion is low; when it
  runs out (below 0.12) a big state collapses at once into 2-8 successor states around
  its great towns, so empires rise fast and fall within centuries.
- **Submission:** a neighbour six times weaker may bow to a great power without war.
- **Effects:** capitals draw a share of their state's people (fed and peopled from across
  it); states speed up farming intensification; the rulers' culture slowly assimilates
  subjects.
- **Not yet:** vassals and tribute, marriages and named rulers (phase 5), armies moving
  over the map, sea power (phase 7). Technology (phase 4) should lengthen states' reach
  (writing, roads, horses, bureaucracy) so that a few empires can hold a fifth of the world.
- **Later: how wars are fought.** Today every cell along a front may change hands each
  step, so a war pushes the whole border outward at once and conquests grow as rounded
  blobs (or diamonds along the map grid; fronts now favour cells already half surrounded,
  which helps but doesn't change the idea). Real wars aim somewhere: at a rich province,
  a river valley, a city, a pass, a holy place, the enemy capital, along roads and rivers,
  and they end in treaties that hand over named regions, not a ring of land. When
  technology (roads, armies, siege), religion (holy war, sacred cities), trade (routes and
  ports worth taking) and named rulers arrive, war should become: pick war goals (regions,
  cities), move along routes toward them, take what is reached, and settle by treaty.
  Borders would then follow rivers, mountains and old provincial lines.
- **Later: empires as regional powers** (idea, 2026-11-23). An empire is defined today
  by how many people it rules against the whole world. Historically an empire was the
  dominant power of its own region, whatever the rest of the world held: the Inca ruled
  perhaps 10 million and the Aztecs 5-6 million, far fewer than Han China, yet each
  dominated its world; Akkad or Assyria likewise relative to their neighbours. A better
  rule: a lower absolute floor (around 1 million people) plus dominance where it stands,
  measured one of these ways (to be tried against each other):
  - its share of the people within ~1,500-2,000 km of its capital (or on its landmass);
  - its power against its strongest neighbour, or against the sum of its neighbours;
  - how many peoples (cultures, language families) and former states it rules.
  Gains: empires on small or isolated continents (an Andes or Mesoamerica) get counted,
  and a crowded region full of similar states doesn't make all of them empires. Unlike
  today's label, this could also feed back: dominance could slow cohesion loss
  (prestige, tribute) or draw neighbours to submit, which bears on empire lifespans and
  on the largest state's share (2-15% of the world here, against Rome's or Han's
  20-25%). Worth doing with the phase 3 re-check or phase 4's technology of rule; it
  needs a regional measure (people within a radius, already similar to the town
  ceiling's) and the empire-count and lifespan checks redone at 400 and 800 px.

### Rivers and the spread of farming (phase 3 follow-up)
Most early states arose on rivers (Mesopotamia, Egypt, the Indus, the Yellow River), and
farming spread unevenly, not as a smooth ring. The simulation now follows that:

- **River water** (worldgen 1.4 `floodplain`, `irrigable`): on floodplains crops grow on
  the receding flood whatever the rain, so desert rivers can be farmed (the Nile), and
  the yearly silt makes harvests up to twice as large. Canals water the wider irrigable
  land once known: `canal_irrigation` (0..1) is the hook for phase 4's technology.
- **Circumscription** (Carneiro): good farmland hemmed in by desert, mountains or sea
  within ~200 km forms chiefdoms up to 5x as often and up to 40% sooner; the losers of
  wars there have nowhere to flee.
- **Uneven spread:** farming moves fastest along great rivers (up to 7x) and coasts (4x)
  and over good soil (as the first farmers followed central Europe's loess valleys);
  pioneers settle good river or coast land 50-300 km ahead of the front, then the gaps
  fill in (Linear Pottery, Bantu farmers).
- **Forager frontiers:** foragers take up a crop readily only once it would feed 2.5x as
  many people as foraging; where they live well (rich coasts, lakes, rivers) farming
  creeps at a few percent of its pace until crops improve (northern Europe's ~1,000-year
  pause).
- **Later:** stored, taxable grain (cereals) favouring states over tuber farming;
  seafaring pioneers (the Mediterranean's coast-hopping farmers) with phase 7.

### Farming intensification (built 2026-11-23, histsim 0.5.0)
**Problem.** Farmland away from rivers is too even. World 31 at 1 CE (800 px, seed 1):
0.4-2.2 people/km2 (10th-99th percentile), a 4.5x spread with a hard ceiling near
`farmer_density` (2/km2); river farmland is no denser (median 1.0 against 1.1) and the
world holds 72-76 million people (target 100-500 million, Earth 200-300 million). On
Earth around 1 CE farmland ran from 2-5/km2 on frontiers (Germania) through 10-40
(Gaul, Italy) to 50-100 (Han China's core) and 100-300 on cultivated Nile land: tens of
times more in old cores than on frontiers.

**Causes on Earth, which the simulation should follow:**
1. Intensification (Boserup): crowded farmers work land harder over centuries: shorter
   fallow, ploughs, manure, terraces, irrigation, double cropping. The main cause.
2. The crop: wet rice paddies feed several times what rain-fed grain does.
3. States: order, storage, roads, markets and organised irrigation; old core provinces
   were far denser than borderlands.
4. Setbacks: war, famine and collapse abandon fields and let terraces and canals decay.
5. Frontier lag: new farmland takes generations to fill.

**Design.**
- A new cell layer `intensity` (0..1, recorded on change): how far farming there has been
  intensified. Farming capacity is multiplied by `1 + (ceiling - 1) x intensity`.
- **Growth from crowding:** intensity rises only while farmers press on their land
  (population over ~80% of capacity), over roughly 2,000-3,000 years to near full; faster
  next to more intensive land (methods spread) and inside a state (public works), and
  faster the longer that state has held the cell.
- **Ceiling by land:** about 6x on rain-fed farmland, up to ~15x on floodplains and
  irrigable land (irrigation agriculture), and higher where the best crop is the
  rice-like wet grain (paddies, x1.5); poor soil and steep land lower it (terraces later).
- **Decay:** intensity falls when people drop well below capacity (abandoned fields,
  broken canals: about half in a few centuries), when a cell is conquered (a little), or
  stops being farmed; so collapses lower capacity and dark ages last.
- **States:** the flat `state_food_bonus` (+25%) becomes part of this: states speed
  intensification rather than add food directly. A state that has held irrigable land
  for long waters it (a local version of `canal_irrigation`, which stays phase 4's
  technology hook for the wider spread of canals).
- Settlements, states and war need no change: bigger, denser populations make bigger
  towns, richer cores and stronger states by themselves. Check that the largest city
  and largest state move toward their targets (200,000-2 million; ~20-25% of the world)
  without overshooting.
- Per-cell and per-year, so it scales with map size like the rest (the neighbour spread
  uses the same rounds as other spreading). A graph of intensive farmland share and the
  spread of farm densities; the hover shows intensity; maybe a map mode later.

**Calibration targets (world 31 and 22, 800 px, three seeds; 400 px for iterating):**

| Measure, 1 CE | Now | Aim |
|---|---|---|
| World population | 72-76M | 150-300M (accept 100-500M) |
| Farm density, 90th / 10th percentile | 4.5x | 20x or more |
| Oldest cores (top 1% of farm cells) | ~2/km2 | 30-150/km2 |
| Frontier farmland (bottom 10%) | 0.4/km2 | 1-5/km2 |
| Largest city | 52-61k | 200,000+ (accept 100,000+ for now) |
| Urban share | 2.5-2.9% | 2-15% |
| Population 5000 BCE / 3000 BCE | in range | stay in range (intensification takes time) |

Plus the existing checks: first cities and kingdoms, wars and state counts, and 400 vs
800 px. Then re-check the phase 3 tuning (empire size and lifespan), which bigger
populations will move.

**Steps:** (1) intensity layer, ceiling and capacity multiplier, with unit tests (grows
only under pressure, never above the ceiling, decays when emptied); (2) spread to
neighbours and the state speed-up, folding in `state_food_bonus`; (3) decay on conquest
and depopulation; (4) stats, graph and hover; (5) calibrate on 400 px runs, confirm on
800 px for worlds 31 and 22; (6) 400 vs 800 px check; (7) docs, decision log, version
(histsim 0.5.0, since every history changes).

**Built.** As designed, with these changes from tuning:
- **Shifting and settled farming.** Farming begins as shifting (slash-and-burn) fields
  with long fallows, at a low base density (`farmer_density` 1.2/km2, was 2.0);
  intensity is how far a place has moved to settled, intensive farming (the viewer
  calls farmers below intensity 0.15 "shifting", above it "settled").
- **Density drives it (Boserup).** Intensification runs once the land is filling up
  (60% of what it feeds), at a pace that grows with farmers per km2 (full pace at 2/km2,
  up to 3x). Driving it by crowding alone stalled: each gain lowered crowding, so cores
  never pulled away. By density, dense places run ahead and thin land stays shifting.
- **Ceilings:** 6x on rain-fed fields, 30x on floodplains and on *dry* irrigable land a
  state holds (canals; 40% of farmland counts as irrigable, mostly in wet places where
  canals add little), x1.5 for paddies; states double the pace; conquest costs 10%.
- Tried and dropped: a market rule (faster near big towns): little gain.

Results at 1 CE, 800 px, seeds 1-3 of worlds 31 and 22:

| Measure, 1 CE | Before | Now | Aim |
|---|---|---|---|
| World population | 72-76M (w31) | 111-262M (w31), 225-328M (w22) | 150-300M |
| Population, 5000 BCE | 14-17M | 11-27M | 5-20M (accept 2-40M) |
| Densest 1% of farmland | ~3/km2 | 38-63/km2 | 30-150/km2 |
| Off-river: median / densest 1% | 1.1 / 2.2 per km2 | 0.7 / 4-12 per km2 | thin, with real cores |
| Off-river: densest tenth / thinnest tenth | 4.5x | 5-12x | ~10x (Italy against Germania) |
| Largest town | 52-61k | 0.43-0.84 million | 0.2-2 million |
| Urban share | 2.5-2.9% | 7.3-9.4% | 2-15% |
| Empires ever by 1 CE | 14-21 | 24-76 | (Earth roughly 20-30) |
| People in states | 51-73% | 82-93% | |

The map now shows dense cores along rivers and across whole old regions, with thin
shifting farmland between them, instead of an even field. Still open: (1) more people in
states (82-93%; the empire count is fixed in histsim 0.5.1, see the decision log); (2) the absolute densities are lower than Earth's (most farmland here is
thin), while the spread between cores and frontiers is about right; (3) 400 px runs
come out higher where the seeds already differ by 5000 BCE (where farming starts).

### Technology, economy and trade (phase 4 plan, 2026-11-23)
**Why now.** What is still off after phase 3 and intensification mostly comes from what
states and farmers can't yet do: the largest state holds 2-15% of the world (Rome or Han
20-25% each), time spent as an empire varies from 175 to 1,225 years by seed (Earth 2-4
centuries), 82-93% of people live in states by 1 CE, canals wait on the
`canal_irrigation` hook, and nothing spreads goods or ideas between distant places.
Phase 4 adds technology, then trade, and re-checks the phase 3 tuning on top of them.

**Technology: what it is.**
- A fixed web of real technologies (`histsim/tech.py`), each with prerequisites, needs
  (resources nearby or by trade, a tamed species, a minimum population, towns or
  specialists), a difficulty, and effects. Phase 4 covers about 25, roughly to the end
  of the ancient world; later phases add more to the same web.
- **Known per cell** as a bit mask (as tamed species are), so knowledge has a geography:
  it spreads, fades and survives in places, not by state or culture. States and
  cultures use what their cells know (a state uses what its core knows).
- **Discovery:** a small chance per step where the needs are met, rising with people,
  towns and contact (more minds and more exchange: Kremer, Henrich). Hard technologies
  need big, connected populations, so they are usually found once or twice and then
  spread; easy ones (pottery, the plough) arise in several places.
- **Spread** to neighbouring cells (faster along rivers, coasts and trade routes, and
  inside a state), only where it can be used (no bronze without copper and tin coming
  in, no chariots without horses).
- **Loss:** knowledge that needs specialists fades where towns and people fall below
  what keeps it alive (Tasmania; writing lost in Greece's dark age), so collapses set
  places back.
- **Names and chronicle:** each discovery gets a name in the discoverers' language and
  an event ("the Kessani learn to smelt bronze"); first discoveries and independent
  inventions are recorded.

**Technologies in phase 4** (Earth's first dates as a guide; prerequisites in brackets):

| Group | Technology | Earth | Main effect here |
|---|---|---|---|
| Farming | pottery | 14,000-9000 BCE | storage: famine milder |
| | plough [farming, cattle] | ~4000 BCE | rain-fed intensification ceiling up |
| | terraces [settled farming] | ~3000 BCE | steep land can be intensified |
| | canals [towns, irrigable land] | ~6000-4000 BCE | `canal_irrigation` per cell: dry irrigable land watered |
| | manuring and rotation [plough] | ~1000 BCE | rain-fed ceiling up again |
| Metals | copper working [copper] | ~5000 BCE | small war and tool bonus |
| | bronze [copper working; copper and tin] | ~3300 BCE | war bonus; drives the tin trade |
| | iron working [bronze or furnaces; iron] | ~1200 BCE spread | cheap metal for all: war bonus, plough and clearing |
| Transport | wheel and cart [cattle or horse] | ~3500 BCE | travel cost on open land down |
| | riding [horse] | ~3500-2000 BCE | herder and state reach up; raids |
| | chariot [wheel, horse, bronze] | ~2000 BCE | war bonus on open land |
| | boats and sailing [rivers or coast] | ~3500 BCE | river and coastal travel and trade; sea crossings (deep sea: phase 7) |
| | roads [state, wheel] | ~2000 BCE+ | travel inside a state cheaper: reach up |
| Rule | writing [towns, a state] | ~3200 BCE, 3-4 times | records: cohesion lasts, reach up |
| | counting and calendar [writing or towns] | ~3000 BCE | needed for bureaucracy |
| | bureaucracy [writing, counting, kingdom] | ~2500 BCE | overextension from a larger size: big states hold together |
| | law codes [writing] | ~1800 BCE | rebellions rarer |
| | money (coinage) [metals, trade] | ~600 BCE | trade volume up; taxes |
| Building and war | monuments [towns, surplus] | ~3000 BCE | prestige: cohesion |
| | city walls [towns] | ~7000 BCE+ | town defence up |
| | siegecraft [walls, bureaucracy] | ~900 BCE | town and capital defence down for attackers |
| | professional armies [bureaucracy, iron] | ~700 BCE | war bonus, wars longer |

**Technology of rule: how states change.** The aim is the plan's old note: a few empires
can hold a fifth of the world, and empires last 2-4 centuries, not 1,000+ years.
- Reach grows with writing, roads, riding and bureaucracy; overextension starts at a
  larger size with bureaucracy (today a fixed 10 million).
- Cohesion: law codes and monuments slow its loss; collapses stay possible (the empire
  lifespan target), so these lengthen the life of large states without making them
  permanent.
- War: metals, chariots, iron and professional armies add strength; walls and siegecraft
  move the balance between attacker and defender.
- Then the phase 3 re-check: empire lifespans, the largest state's share, people in
  states, and the empires-as-regional-powers idea (states section, "Later").

**Step 2 also reshapes how states grow (planned 2026-11-24).** Measured at 0.6.0 (worlds 31
seed 2 and 22 seed 1, 800 px, every century 5000 BCE-1 CE):
- *No pauses:* states take in 300-800 stateless cells every century, steadily; the big
  states grow in 60-90% of centuries and hold steady in only 0-30%. Earth's grew in bursts
  (Akkad, Qin, Rome's rise, the Inca, the Mongols: most conquest within 1-3 generations of
  a take-off, often a new dynasty), then held for long plateaus (Egypt, Han, Rome after
  Augustus).
- *No limits:* thinly peopled land is the easiest to absorb (resistance grows with
  density), so at 1 CE states hold 23% of tundra, 26% of boreal forest and 16% of alpine
  land. Early states stopped where taxable grain farming ended: desert, steppe,
  mountains, deep forest and swamp were not worth taking (Scott).
- *Nothing falls back:* no land ever returns to statelessness, and ~25-30% of all state
  land changes owner each century, so big states swing wildly (263 -> 871 -> 1,558 -> 202
  -> 514 cells). On Earth collapse often left land without states for centuries (Britain
  after Rome, the Maya lowlands, the Late Bronze Age collapse), and borders between
  settled kingdoms mostly moved a little at a time.
- *Chiefdoms too big:* states under 150,000 people have a median 12-19 cells (30,000-50,000
  km2) and up to 190 cells; Earth's chiefdoms were a few thousand km2, a day or two's walk
  across, and cycled: rose and broke up within a few generations (Anderson). On the map
  chiefdoms, kingdoms and empires all look the same.

Changes, built and calibrated with the technology of rule:
- **Expansion drive:** each state has a drive to expand, high while it is young and
  cohesive (a new dynasty, a rising people: Ibn Khaldun's asabiyyah) and fading with age;
  conquest and fast growth add a pause to digest new land (overextension felt sooner).
  Absorption and decisions to attack scale with it, so growth comes in pulses with
  plateaus between. Later (phase 5) rulers and dynasties drive it.
- **Absorb for what land is worth:** the chance of taking in stateless land rises with
  its farmers and surplus (people per km2 in farming, intensity) instead of falling with
  resistance; foragers' and herders' land, desert, tundra, forest and mountain stay
  outside states unless densely farmed, so states stop at natural frontiers.
- **Collapse can free land:** when a state breaks up or shrinks, poor outlying land
  (sparse, foraging or herding, far from towns) may fall back to statelessness instead of
  passing to a successor; chiefdoms often dissolve back into villages.
- **Chiefdoms as their own tier:** reach ~100 km, little conquest (raids rather than
  annexation), cohesion that fades fast, so they rise and break up within a few
  generations; becoming a kingdom needs a city and, to hold far, the technology of rule
  (writing, bureaucracy, roads: the reach and overextension effects above).
- **Calmer borders:** wars between established kingdoms end sooner with smaller gains;
  longer truces; attacking a state of similar strength is rarer (balance of power).
- **Viewer:** chiefdoms paler and hatched with thin borders, kingdoms solid, empires with
  bold borders; the kind in the hover and the legend; the same in the `states` maps.

Targets for this part (800 px, worlds 31 and 22; averages across seeds near Earth's, single
runs may stray):

| Measure | Now (0.6.0) | Aim |
|---|---|---|
| Big states: centuries steady (+/-5%) | 0-30% | about half or more |
| State land changing owner per century | ~25-30% | ~5-15% |
| Land falling back to statelessness | never | some, after collapses |
| Chiefdom size, median | 30,000-50,000 km2 | a few thousand km2 (1-3 cells at 800 px) |
| State share of tundra, boreal forest, alpine at 1 CE | 16-26% | under ~5% |
| People in states at 1 CE | 82-93% | 50-85% |

**Step 2 as built (histsim 0.6.1, 2026-11-24).** A state uses what its capital's people know:
- *Technology of rule:* reach x (1 + 0.2 writing + 0.5 roads + 0.2 riding + 0.5 bureaucracy);
  overextension starts x5 later with bureaucracy (x1.5 with writing); written law (-25%)
  and monuments (-15%) slow cohesion loss, and law calms provinces (restlessness -0.3).
- *War:* army strength + 10% copper, 25% bronze or 40% iron (the best counts), + 20%
  chariots, + 30% professional armies; walls add half to town and capital defence,
  siegecraft takes 60% of it away.
- *Growth in bursts:* each state has a drive to expand (0.5-1 when founded or when a new
  ruling house arises, about every 150 years; fading over ~150 years); gains being
  digested (~50 years) hold it back. Stateless land is taken in only while the drive is
  above 0.3 (fully from 0.55), at twice the old rate; the drive also scales the readiness
  to go to war.
- *Land by its worth:* the chance of taking in stateless land scales with taxable people
  per km2 (farmers fully, herders 0.3, foragers 0.05; full worth at 0.25/km2).
- *Chiefdoms:* found on their seat alone (at 800 px), also among stateless farmers at 1.5+
  per km2 without a town; reach 0.4x; war readiness 0.3x; dissolve back into villages when
  cohesion falls below 0.1.
- *Land falls back:* poor land (worth < 0.3) beyond a weak state's reach goes back to
  governing itself (typical wait 300 years at no cohesion), and is let go when a state
  collapses.
- *Calmer borders:* front cells change hands at 0.08 a year (was 0.12), truces 30-100 years
  (was 15-50), rivals of equal strength rarely attack (0.03, was 0.06).
- *Viewer and maps:* chiefdoms pale and hatched with thin borders, kingdoms solid, empires
  with bold borders; each state's kinds over time are kept (`kinds`), so replays show what
  a state was in that year; the hover names the state and its kind.

Worlds 31 and 22, 800 px, seeds 1-3, to 1 CE (0.6.0 -> 0.6.1):

| Measure | 0.6.0 | 0.6.1 | Aim |
|---|---|---|---|
| Big states: centuries steady (median per run) | 10-20% | 25-48% (avg ~33%) | about half or more |
| State land changing owner per century | 25-30% | 4-14% | 5-15% |
| Land falling back to statelessness per century | 0 | 2-9% of state land | some |
| Chiefdom size, median | 39,000-47,000 km2 | 2,200-4,900 km2 | a few thousand km2 |
| Tundra, boreal forest and alpine land in states | 3-22% | 0-4% | under ~5% |
| People in states, 1 CE | 82-93% | 29-74% (avg ~57%) | 50-85% |
| Farm cells in states, 1 CE | 50-88% | 9-41% | |
| Largest state, 1 CE (peak since 5000 BCE) | 2-7% (8-15%) | 3-11% (3-24%) | 8-30% |
| Empires ever; median years as one | 15-22; 175-1,225 | 1-17; 150-725 | 1-6 centuries |
| World population, 1 CE | 111-328M | 92-303M | 100-500M |

Better on almost everything; still short: states hold steady a third of the time, not half;
the largest state at 1 CE averages ~5% (peaks reach 15-24%, then break up); states hold
the dense cores but less farmland than before, so on the map they look small beside the
town dots; world 31 seed 1 develops late (first kingdom 2325 BCE). Run time about the
same. For step 5 (with trade) and the empires-as-regional-powers idea.

**Towns and cities (planned 2026-11-24, for steps 3-5).** Measured at 0.6.1 (worlds 31 and 22,
800 px, seeds 1-6; Earth's ancient city sizes are rough estimates, after Chandler and
Modelski):

| | 3000 BCE | 2000 BCE | 1000 BCE | 1 CE | Earth, roughly |
|---|---|---|---|---|---|
| Towns of 2,000+ | 26 | 54 | 91 | 136 | thousands by 1 CE (the Roman Empire alone had hundreds) |
| Cities of 10,000+ | 14 | 32 | 59 | 94 | |
| Cities of 100,000+ | 4 | 12 | 27 | 46 (17-70) | none before ~1000 BCE; perhaps 15-25 at 1 CE |
| Largest city | 285k | 462k | 587k | 715k (374k-1.1M) | Uruk ~40-80k (3000 BCE); Rome ~0.5-1M (1 CE) |
| Share in towns | 2% | 4% | 6% | 8% | 5-10% before industry |

The urban share and the largest city at 1 CE fit; cities grow too big too early, there are
too many very big ones and far too few small towns (Earth's places follow rank-size, about
ten times as many above each tenfold-smaller size; the sim has 46 / 94 / 136 places of
100k+ / 10k+ / 2k+ where rank-size from 46 would give ~46 / ~460 / ~2,000+). Why: capitals
draw a fixed share of their whole state's people from the start (`capital_share`), however
little the state can move food; each ~160 km neighbourhood gets one central place that
takes most of its townspeople; and the map keeps one place per ~50 km cell.

Map size changes little: at 400 / 800 / 1600 px (world 31, seeds 1-3, 1 CE) there are 0.81 /
0.91 / 0.89 towns of 2,000+ and 0.28 / 0.28 / 0.29 cities of 100,000+ per million people, because
the rules space places in km, not cells. A finer map draws more named small towns but does
not fix the counts, so the fixes below are in km and people too.

Changes:
- **Capitals fed by the means to feed them:** what a capital (and any city) can draw is
  capped by how far food and tribute can be moved: rivers and coasts, then canals, roads,
  writing and bureaucracy (step 2's knowledge), later trade (step 4) and sailing. Early
  capitals stay at tens of thousands; great capitals come with empires that can feed them.
- **A ladder of places (rank-size):** each region's townspeople are split among a main
  city, a few smaller cities and many market towns (rank-size), not mostly into one
  place. Each cell keeps its largest place as a named town (as now) plus a count of smaller
  towns (a number per cell, for stats and the hover), so small towns don't need a cell each.
- **Towns where goods move (step 4):** trade routes grow towns at crossroads, river ports,
  fords and coasts, the source of many of Earth's middling cities.
- **Farming technology (step 3):** the plough, canals and manuring feed denser hinterlands,
  so towns grow where farming intensifies.

Targets (averages across worlds and seeds): largest city ~30-100k at 3000 BCE, 0.2-1M at
1 CE; cities of 100,000+ none or a few before 1000 BCE, ~10-30 at 1 CE; towns of 2,000+ at
least ~10 per million people at 1 CE; urban share 5-10% (unchanged); about the same at any
map size.

**Step 3 as built (histsim 0.6.2, 2026-11-24).**
- *Farming technology, per cell:* canals water dry irrigable land where they are known
  (crops grow there and it can be intensified up to the irrigated ceiling; replaces "dry
  irrigable land a state holds"; `canal_irrigation` stays only as a test override); the
  plough and manuring each raise the rain-fed ceiling by 30% of its gain (5.5x with the
  hoe, ~7.3x with both); terraces halve the penalty of steep land.
- *Places are fed:* no place grows beyond `feed_limit`: 20,000 people, x2 on a river, lake
  or coast, x1.2 canals, x1.25 sailing, x1.3 writing, x1.8 each for roads, officials and
  coinage (what its cell knows). Capitals draw from their state only up to it.
- *Ladder of towns:* the townspeople of each area not in its main place (half) live in
  smaller towns, rank-size (Pareto 1) from 2,000 to half the feed limit, counted per cell in
  `small_towns`; stats `towns` and `cities` include them, plus `named_towns` and
  `cities_100k`; the hover shows them; urban share counts them (`urban_share_max` 0.15 -> 0.13).

Worlds 31 and 22, 800 px, seeds 1-3, mean (range) over runs:

| | 3000 BCE | 2000 BCE | 1000 BCE | 1 CE | Aim |
|---|---|---|---|---|---|
| Largest city (0.6.1) | 285k | 462k | 587k | 715k | |
| Largest city (0.6.2) | 56k (22-78k) | 106k | 148k | 196k (60-253k) | 30-100k; 0.2-1M at 1 CE |
| Cities of 100,000+ (0.6.1) | 4 | 12 | 27 | 46 | |
| Cities of 100,000+ (0.6.2) | 0 | 2 | 6 | 12 (0-26) | none or a few; 10-30 at 1 CE |
| Towns of 2,000+ (0.6.1 -> 0.6.2) | 26 -> 237 | 54 -> 562 | 91 -> 1,055 | 136 -> 1,752 | 10+ per million people at 1 CE |
| Share in towns | 3% | 5% | 7% | 8% | 5-10% |

At 1 CE there are 8.7 towns of 2,000+ per million people (aim 10+) and the largest city is at
the low end (Rome ~0.5-1M was fed by sea trade: step 4). States: people in states 32-73%,
largest state 5-8% at 1 CE, much as in 0.6.1; world population 90-290M (mean ~200M). Run
time the same.

**Economy and trade.**
- **Surplus and wealth:** each cell produces food beyond its people's needs (from
  intensity) plus goods from local resources (copper, tin, gold, silver, salt, timber,
  fish); a `wealth` layer gathers in towns and on routes.
- **Trade routes:** every few decades, links between towns and cities by least-cost
  paths over land, navigable rivers and (with sailing) coasts, chosen by a gravity
  rule (bigger, richer, closer places trade more) and by what each lacks (tin for
  bronze-makers, salt, metals). Routes are entities (path, volume, goods) with a
  per-cell trade-volume layer.
- **What trade does:** carries technology along routes (much faster than overland
  diffusion), lets bronze be made far from tin, feeds and enriches towns on routes
  (bigger cities at crossroads and ports), and gives states income (money, roads). It
  is also the road that religions (phase 5) and epidemics (phase 6) will travel.

**Step 4 as built (histsim 0.7.0, 2026-11-24).** `systems/trade.py`, every 50 years once towns
exist:
- *Routes:* every named town (2,000+) gets the land it reaches most cheaply (one multi-source
  shortest-path search over land and coastal waters, up to 600 km x travel cost); towns
  whose lands meet are linked along the cheapest crossing. Travel cost per km: the land's
  (biome, slope) x0.8 with the wheel, x0.6 on roads inside a state; 0.3 on big rivers and
  0.2 along coasts where people sail; 3 along coasts without sailing; no open-sea crossings
  (phase 7).
- *Flows:* every pair of towns within 3,000 (km x cost) along the links trades by gravity
  (size x size / cost^2), carried along the cheapest chain of links (numba), so busy
  routes and crossroads emerge; the `trade` layer is the volume through each cell.
- *Goods:* copper, tin and gold or silver reach towns within 1,500 of a town that has them,
  and those towns' lands: the technology needs `copper_near`, `tin_near`, `precious_near`
  are met by trade as well as by ore nearby (bronze far from tin).
- *Knowledge:* each link offers what one end knows to the other; the technology system
  adds that to neighbours' knowledge, more readily the busier the link.
- *Towns:* busy places (half "busy" at a volume of 200) are better town sites (x1.5) and
  can be fed more (x1.5): crossroads, river ports and coasts grow.
- *Viewer:* a Trade map mode (routes by volume; `maps --kind trade`), trade in the hover,
  graphs of links, volume and the longest distance goods travel.

Worlds 31 and 22, 800 px, seeds 1-3, to 1 CE, before (0.6.2) and after:

| | 0.6.2 | 0.7.0 | Aim |
|---|---|---|---|
| Longest distance goods travel, 1 CE | - | 3,200-4,700 km | 2,000+ km |
| Trade links, 1 CE | - | 84-297 | |
| People knowing bronze, 1 CE | 0-25% (none on some world-22 runs) | 21-71% | widespread where tin can be had |
| Bronze first found | 4,640-1,060 BCE (0.6.0) | 4,140-2,090 BCE (mean ~3,240) | ~3,300 BCE |
| Largest city, 3000 BCE / 1 CE | 56k / 196k | 130k / 332k | 30-100k / 0.2-1M |
| Cities of 100,000+, 1 CE | 12 | 33 | 10-30 |
| Share in towns, 1 CE | 8% | 9% | 5-10% |
| People in states / largest state, 1 CE | ~54% / ~6% | ~60% / ~8% (peaks to 18%) | 50-85% / 8-30% |
| Big states holding steady | ~28% | ~32% | about half |
| World population, 1 CE | ~200M | ~210M | 100-500M |

Trade lifts what it should: bronze spreads with tin, routes reach thousands of km, the
largest state and largest city at 1 CE move up into range. Early cities are too big again
(~130k at 3000 BCE): not from trade's own feeding but because trade spreads roads and
bureaucracy to the first great states sooner, and the technology of rule still comes too
soon after writing (the discovery rule, step 5). Iron is now rarer to find (rarity 500)
and coinage much rarer (250) since trade carries gold and silver. Runs take ~15% longer
at 800 px (O1).

**Step 5 as built (histsim 0.7.1, 2026-11-24): calibration.**
- *Discovery takes time:* each technology has a `lag` (tech.py `LAG`), the least time its
  methods take to mature once a place could find it; more people find it sooner, but never
  faster than that (chance per year h / (1 + h x lag)). Writing 400 years, bureaucracy 600,
  law 800, coinage and siegecraft 1,000, iron 1,500 and so on. So the technologies of rule
  follow writing over centuries, as on Earth, instead of within decades, and capitals no
  longer get the means to feed great cities too early.
- *Iron is first smelted by smiths:* finding it needs people who already work copper (the
  `smiths` need), so iron comes after copper and mostly after bronze.
- *Big states hold longer:* overextension from 20 million people (was 10), collapse below
  cohesion 0.10 (was 0.12).
- Rarities of the later technologies brought back down now that the lag spaces them out.

Worlds 31 and 22, 800 px, seeds 1-3, to 1 CE (averages across runs; single runs stray):

| Measure | Phase 4 start (0.6.0) | 0.7.1 | Earth / aim |
|---|---|---|---|
| Writing, first (median) | ~3,600 BCE | ~3,000 BCE | ~3,200 BCE |
| Bronze, first (mean) | ~3,030 BCE | ~2,970 BCE | ~3,300 BCE |
| Iron, first (mean) | ~1,780 BCE (often before bronze) | ~1,920 BCE (after bronze on average) | ~1,200 BCE |
| Bureaucracy / law / coinage (mean) | within ~300 years of writing | ~2,000 / ~2,570 / ~1,260 BCE | ~2,500 / ~1,800 / ~600 BCE |
| People knowing bronze, 1 CE | ~14% | ~20-70% (with trade, 0.7.0) | |
| Longest distance goods travel, 1 CE | - | 3,050-4,600 km | 2,000+ km |
| Largest city, 3000 BCE / 1 CE | 285k / 715k | 63k / 263k | 30-100k / 0.2-1M |
| Cities of 100,000+, 1 CE | 46 | 25 | 10-30 |
| Towns of 2,000+, 1 CE | 136 | 1,575 (~7.7 per million) | 10+ per million |
| Share in towns, 1 CE | 8% | 8% | 5-10% |
| People in states, 1 CE | 82-93% | 25-80% (mean ~54%) | 50-85% |
| State land changing owner per century | 25-30% | 4-15% | 5-15% |
| Big states holding steady | 10-20% | 22-37% (mean ~34%) | about half |
| Largest state, 1 CE (peak since 5000 BCE) | 2-7% (8-15%) | 2-10% (2-23%), mean ~5.5% | 8-30% |
| Median years as an empire | 175-1,225 | 425-1,075 | 100-600 (Earth 2-4 centuries) |
| World population, 1 CE | 111-328M | 90-298M (mean ~204M) | 100-500M |

Phase 4 leaves short: the largest state at 1 CE (big states reach 10-23% at their peak but
break up again; trade and the technology of rule have not been enough, so phases 5-6:
rulers, dynasties and faiths binding peoples, nomad conquests), how often states hold
steady (a third, not half: phase 5's dynasties), and empires lasting a little long. Riding
and chariots almost never appear: horses are seldom tamed (a farming question for later).

**400 vs 800 px.** The 400 px runs (worlds 31 and 22, seeds 1-3) come out about half as
populous at 1 CE (~112M against ~204M) and everything happens later: writing ~1,250 BCE
(median) against ~3,000, the largest city at 1 CE ~224k against ~263k. The gap was already
there at 0.6.0 (~127M against ~205M), so it comes from phase 3-4 rules (intensification,
towns or states on coarse cells), not from this step. 400 px is the quick-iteration size,
not the size runs are judged on; finding where the gap comes from is left as a follow-up.

*Looked into (histsim 0.7.2):* most of it was world 22's peopling. Its stepping-stone
islands vanish on the 400 px map, so only ~35% of its land was reached by 10,000 BCE (94% at
800 px) and runs started with ~1.8M people instead of ~5.7M. On coarser maps the peopling
pre-pass now runs on the reference-width (800 px) map of the same world and carries the
earliest arrival in each coarse cell over (`peopling_on_reference_map`; ~1 s; 800 px runs
unchanged). World 22 at 400 px now starts as at 800 px. What remains (1 CE, seeds 1-3): ~145M
against ~204M at 800 px (was ~112M); world 22 -23% with the same share of land farmed, world
31 -39% (noisy: one seed moved from 200M to 80M from the small change of path alone). The
rest grows from farming starting and spreading more slowly on coarse cells (~40% fewer
farmers by 4000 BCE): a cell-by-cell front moves at a different speed on bigger cells.
Left for later; judge runs at 800 px.

**Viewer and graphs.** A Technology map mode (the age each cell is in: stone, copper,
bronze, iron, with writing and other marks), a trade overlay (routes by volume), hover
lines for known technologies and trade; graphs of each technology's share of people,
first discoveries, trade volume and wealth. Chronicle entries for discoveries.

**Calibration targets (worlds 31 and 22, 800 px; 400 px to iterate):**

| Measure | Earth | Accept about |
|---|---|---|
| First writing | ~3200 BCE (3-4 independent inventions) | 5000-1000 BCE, 1-4 inventions |
| Bronze age begins | ~3300 BCE | 4500-1500 BCE |
| Iron working spreads | ~1200 BCE | 2500 BCE-500 CE |
| Wheel, riding, chariot | 3500 / 3000 / 2000 BCE | in that order, within ±1500 years |
| Coinage | ~600 BCE | 1500 BCE-500 CE |
| Largest state's share, 1 CE | ~20-25% | 8-30% |
| Time spent as an empire | 2-4 centuries | 1-6 centuries, and steadier across seeds |
| People in states, 1 CE | perhaps 60-75% | 50-85% |
| Longest trade routes, 1 CE | ~6,000 km (Silk Road) | 2,000+ km on big landmasses |
| Places without metals or writing by 1 CE | the Americas, Australia, much of Africa | some lands left behind |

Plus the existing checks (population, cities, farming, wars) and 400 vs 800 px.

**Steps** (each ends with something to run and watch):
1. Technology core: the web, per-cell knowledge, discovery, spread and loss, names and
   chronicle, stats and a Technology map mode; no effects yet. Check discovery dates.
   **Built 2026-11-24 (histsim 0.6.0)**, see "Step 1 as built" below.
2. Technology of rule and war: effects on reach, overextension, cohesion and war; how
   states grow (expansion drive, absorbing land by its worth, land falling back after
   collapse, chiefdoms as their own tier, calmer borders) and the viewer showing state
   kinds; the phase 3 re-check (lifespans, largest state, people in states, regional
   empires).
   **Built 2026-11-24 (histsim 0.6.1)**, see "Step 2 as built" above.
3. Farming technology: plough, terraces, canals (per cell, replacing the global
   `canal_irrigation`), manuring; re-check population and densities. Towns and cities:
   capitals fed only by the means to feed them, and a rank-size ladder of places with small
   towns counted per cell (see "Towns and cities").
   **Built 2026-11-24 (histsim 0.6.2)**, see "Step 3 as built" above.
4. Economy and trade: surplus, wealth, trade routes and goods, trade spreading
   technology, towns on routes (crossroads, river ports, fords, coasts) and trade feeding
   cities; trade overlay.
   **Built 2026-11-24 (histsim 0.7.0)**, see "Step 4 as built" above.
5. Calibration on worlds 31 and 22 at 800 px, 400 vs 800 px, docs and decision log.
   Versions: histsim 0.6 (technology), 0.7 (trade).
   **Built 2026-11-24 (histsim 0.7.1)**, see "Step 5 as built" above. Phase 4 is done.

**Step 1 as built (histsim 0.6.0).** `histsim/tech.py` holds 22 technologies, each with
prerequisites, `needs` (to use it, so to take it up from neighbours), `finds` (needed as
well to find it first: iron is found near towns, then smelted by villagers wherever there
is ore), `keeps` (what keeps it alive), a rarity and a `crowd` exponent. The `tech` layer
(64-bit mask per cell) is updated every 10 years by `systems/technology.py`:
- needs per cell: farming, settled farming, cattle or horses kept, a town within 150 km,
  a state or kingdom, coast or big river, hills, and ore within reach (copper 500 km,
  tin 2,000 km and gold or silver 1,000 km until trade carries them; iron 300 km);
- discovery: per technology, a hazard of (people / 1M) x (1 + 3 near towns) x (people
  within 300 km / 1M) ^ crowd / (rarity x 1,000 years), summed over the cells that could
  find it; a find within 1,500 km of anyone who knows it doesn't count (it would spread);
- spread ~2 km/year to neighbours that can use it (x3 along coasts and big rivers, x2
  inside states); loss with a 150-year half-life where its keepers are gone, at once
  where nobody is left;
- each invention named in the inventors' language, in the chronicle and the `inventions`
  table; stats `know_<tech>` (share of people), graphs by group, a Technology map mode
  (stone, copper, bronze, iron; hatched = writing) and the hover lists what is known.
No effects: every other system's history is exactly as in 0.5.2 (checked on world 31
seed 1 to 1 CE: all stats and events the same). Cost ~5% of run time.

Worlds 31 and 22 at 800 px, seeds 1-3, first finds (and how many independent inventions):

| Technology | Earth | World 31 | World 22 | Accept |
|---|---|---|---|---|
| Writing | 3200 BCE, 3-4 | 4040-1620 BCE, 4-5 | 4260-3590 BCE, 3-7 | 5000-1000 BCE, 1-4 |
| Bronze | 3300 BCE | 4640-1060 BCE | 4600-2850 BCE | 4500-1500 BCE |
| Iron | 1200 BCE (spreads) | 2080-660 BCE | 2970-1270 BCE | 2500 BCE-500 CE |
| Coinage | 600 BCE | 2930 BCE or never | 3090-420 BCE | 1500 BCE-500 CE |
| Plough, wheel | 4000, 3500 BCE | never (seeds 2-3) | 4300-2360 BCE | |
| Riding, chariot | 3500, 2000 BCE | 1260 BCE once, never | never | in that order |

By 1 CE 18-61% of people live where writing is known, 12-31% where iron is, and lands
without metals or writing remain on every run (target met). Still off, for step 5:
- later technologies of rule (bureaucracy, law, siegecraft, coinage) follow writing within
  a few centuries where Earth took 1-2 millennia: once a region qualifies its hazard is
  large, so rarity has to change tenfold to matter; a slower, steadier discovery rule may
  be better than more tuning;
- writing is invented 5-7 times on world 22 (Earth 3-4);
- horses are tamed so rarely that riding and chariots almost never appear, and world 31
  has few cattle (no plough or wheel on two seeds, like the Americas): a farming question.

**Risks.** Run time (per-cell knowledge and route-finding; budget about 25% more);
everything interacts (technology raises populations and state sizes, which feed
discovery), so each step is calibrated before the next; a fixed web can make every
world's history look alike, so needs, chance and loss should leave room for different
orders and for some lands to go without.

### Phase 6: disease, shocks, nomads and collapse (plan, 2026-11-28)
What is already there: drought years and volcanic winters from worldgen's climate
history (they cut harvests through the weather), famine (people beyond what the land
feeds die off), malaria as a standing burden, mounted herders' raids, and states that
lose cohesion, overextend, rebel and break up. What phase 6 adds, in steps, each checked
with `histsim score` on six Earth seeds at 1300 CE and on worlds 31 and 22 (numbers
should still work out in general; when a plague comes, and how hard, varies by seed, so
neither 1300 nor 1400 is expected to match exactly):
1. **Epidemics** (systems/disease.py). Crowd diseases arise where many people live
   packed together (townspeople), at a rate per million townspeople; each outbreak gets a
   deadliness drawn from a heavy-tailed spread (most kill a few per cent where they pass,
   a rare one a third or more: the Antonine plague, Justinian's, the Black Death). It
   spreads within the decade it breaks out: to neighbouring cells as far as people are
   packed densely enough to pass it on, and along trade routes (by land and sea). Where it
   passes it kills its share of those without immunity; survivors are immune for a few
   generations (immunity halves every `immunity_half_life` years), so the next outbreak
   kills fewer, and long-isolated peoples have none (the first-contact epidemics of phase
   7). Events name each sickness in the language of the people where it began; stats keep
   deaths per year. Its die-offs leave land below what it feeds, so intensity relaxes there
   for a time, the brake on "every field eventually fully worked" that calibration lacked.
2. **Climate shocks and disasters**: famine and flight from great droughts and volcanic
   winters as events with deaths, migration out of stricken land.
3. **Nomads**: herder confederations on the steppe and in the desert that form states,
   invade farmland (conquest, not just raids) and take over, and great migrations.
4. **Collapse cycles**: population pressure on the land (people near what it feeds for a
   long time) wearing down cohesion, so crowded states fall into civil war and break up
   (secular cycles), and dark ages after.

### Phase 5: religions, rulers and the chronicle (plan, 2026-12-01)
Phase 6 is built and Earth stands at 1.60x (12-seed baseline); the open calibration
gaps (section 12, latest rows) stay open and are looked at again in step 5. Steps, each
checked with `histsim score` on six Earth seeds at 1300 CE and on worlds 31 and 22:
1. **Religions** (built, histsim 0.11.0; systems/religion.py): folk faiths of each culture at year 0; organised religions founded
   in towns and states (a founder, a name, a few tenets), spreading along trade routes,
   through conquest and through rulers' conversion, splitting into sects, and shaping
   cohesion (a ruler of another faith than the people loses some) and war.
2. **Key figures and dynasties** (built, histsim 0.13.0; systems/rulers.py): named rulers with reign lengths, heirs and
   successions (succession crises feeding civil war), dynasties founded and ended, and
   a few great rulers, generals and prophets whose skill shifts cohesion, conquest and
   discovery for their lifetime.
3. **Culture traits** (built, histsim 0.14.0; see 'Later: culture traits' below).
4. **The chronicle** (built, histsim 0.16.0; analysis/chronicle.py): a written history built from events (rises and falls, reigns,
   wars, plagues, foundings, discoveries), in each people's own names.
5. **Check and calibrate** (underway: states 0.17.0-0.19.0; marriages and personal unions 0.20.0; governments and the empire rework 0.21.0): the whole of phase 5 against Earth (states' sizes and
   lifetimes, where faiths start and how far they spread) and generated worlds.

### Later: culture traits (noted 2026-12-01)
Now a culture is a name, a language and a language family: it decides who people are
and how they merge and split, but not how they behave. Behaviour comes only from
circumstances (herders raid, dense farmers build states, technology). Real peoples
also carried habits that outlasted their circumstances and shaped what they did:
Rome's and Assyria's militarism, Phoenician and Swahili trade, Polynesian voyaging,
Egyptian and Chinese traditions of administration, horse culture kept by peoples who
left the steppe.
- **Traits as a few values (0..1)**, not labels: martial (war chance, army strength,
  raids), mercantile (trade volume, trading towns), seafaring (sea travel and, in
  phase 7, colonisation), centralised (state cohesion, how far rule reaches,
  administration), pious (faith's hold, conversion, resisting other faiths; ties to
  step 1), open (taking up neighbours' technology and faiths).
- **They emerge, not set**: each drifts toward what its people's life rewards
  (herding and frontier wars make martial, coasts and trade routes mercantile and
  seafaring, long-lived states centralised), slowly and with chance; daughter cultures
  inherit their parent's with a little drift; assimilated peoples pass on a share. A
  trait outlasts the conditions that made it, which is the point: Rome stays martial
  after its frontier wars are won.
- **Small effects first** (a few tens of per cent at the extremes), since traits feed
  back on themselves (martial peoples win wars, grow, stay martial); checked that
  runs still differ by seed rather than one trait winning every world.
- **Where:** systems/culture.py holds them; states, war and trade read them; the
  viewer gets a map mode and the chronicle can call a people warlike.
- **When:** phase 5 step 3, after religions (piety needs a faith) and rulers, before
  the chronicle; it can move later if phase 5 runs long.

### Later: trade goods (noted 2026-12-01)
Trade now has one reason to happen: towns trade by a gravity rule (bigger and nearer
trade more), and its only goods are copper, tin and gold or silver, which matter for
bronze. That can't explain why ships sailed from Arabia to the Moluccas, and so why
faiths reached thinly peopled lands along sea lanes (Islam to Indonesia, East Africa and
the Sahel; Buddhism and Hinduism to Southeast Asia). Real long-distance trade followed
valuable goods only some places produced.
- **Supply, demand, distance**: each good comes from the land (worldgen, below); rich
  towns and states want it; how far it is worth carrying depends on value per weight
  (spices and silk cross oceans, grain only a sea or a river). Flows by good: supply x
  demand x value / cost^k, with k smaller for dear goods, added to the gravity flows.
- **Monsoon sailing**: worldgen's winds make seasonal sea crossings cheap (the Indian
  Ocean, the South China Sea), with sailing and later better ships.
- **Goods**: spices and aromatics (pepper, cloves, nutmeg, cinnamon, frankincense; hot,
  wet lands and islands); salt and gold (salt pans and desert deposits; the
  trans-Saharan trade, with camels); silk (a tamed silkworm on mulberry); furs and amber
  (northern forests; the Volga and Baltic routes); horses (steppe to farming states);
  ivory and incense (Africa, Arabia); made goods (cotton cloth, glass, fine pottery:
  skilled towns); grain in bulk (Egypt feeding Rome: cities beyond what their land feeds).
- **Effects**: ports and entrepots on busy routes grow (Malacca, Aden, Kilwa); states
  earn from trade; the routes carry more knowledge, disease and faith, the religion
  system's chance per route rising with the value carried (so a merchant faith reaches a
  thinly peopled spice island).
- **When**: after the population-timing calibration (growth that fills the land too
  early, 2026-12-01), and before phase 5's check-and-calibrate step, since it changes how
  faiths travel. Its worldgen part (sources of goods) comes first, in the worldgen round
  below or just before it.
- **Risks**: town growth and so populations change and need checking again; trade
  carrying more of everything (technology, disease, faith) needs re-tuning.

### Food supply and cities (plan, 2026-12-05)
**Why.** Food is never counted as an amount: crops, herds and fish set each cell's
capacity, and people grow toward it. Cities have no supply at all:
- A place's size is its reason to grow (a share of the farmers around it, plus a capital's
  draw on its state), capped by `feed_limit`: 20,000 x 2 on water x six technology
  multipliers x up to 1.5 for trade. That chain tops out at 682,344, so every great
  city ends up at the same size (seeds 7 and 10 at 1300: five cities at 665-680k, then a
  drop to 470k; 70-79 cities of 100,000+ against ~25-40 on Earth).
- Townspeople are added on top of their cell's capacity, so they eat nothing anyone grew,
  and a famine in the countryside doesn't touch the city.
- The `grain` trade good only adds trade volume; no grain reaches anyone. So Egypt can't
  feed Rome, the Grand Canal can't feed Kaifeng, and a city never shrinks because it lost
  its supply.

**Design.** Farmers grow more than they eat; towns live on that surplus, as much of it as
can reach them. A city is as big as its reason to be big *and* the food that reaches it
allow.

1. **Surplus.** Each farming cell's surplus = `surplus_share` x its rural farmers (herders
   0.3 of that, foragers none). `surplus_share` is 0.06 for shifting hoe farming and rises
   with intensity to 0.18 (plough, irrigation, flood farming; as tuned), so dense, intensive land
   feeds more townspeople per farmer. Rural capacity is unchanged: the surplus is what is
   grown beyond it.
2. **Freight costs.** Grain moves on its own cost graph, since bulk food is far more
   sensitive to the route than trade goods are. Per km, with plains on foot = 1: carts
   (wheel) 0.7, roads 0.5, a big river or canal by boat 0.15, a coast by sail 0.03,
   paddling along a coast 0.5, open sea by seagoing ship 0.03. Those are the rough sea :
   river : land ratios of Diocletian's price edict (~1 : 5 : 30-50). Delivered share =
   exp(-cost / `grain_reach`), with `grain_reach` 100 (as tuned; 150 planned):
   - 50 km overland: 61% arrives
   - 100 km overland: 37%
   - Egypt to Rome by sea (~2,000 km): ~55%
   - Yangtze to Kaifeng by the Grand Canal (~1,000 km): ~22%
3. **Local markets (foodsheds).** Every `trade_every` years, a multi-source Dijkstra on
   the freight graph from all towns gives each farming cell its cheapest town. Each step,
   that town receives the cell's surplus x the delivered share (cheap: a bincount over
   the cached assignment). The main place gets `central_place_share` of its foodshed's
   food and its ladder of smaller towns the rest, as now.
4. **Tribute to capitals.** A capital takes `tribute` (0.1-0.4) of the food its state's
   towns gather, more with cohesion and with writing, officials and coinage. It's
   forwarded along the town graph (provincial granaries to the capital) with the same
   decay. Tribute taken leaves the provincial towns, so they are smaller under a strong
   centre (Rome's annona, the Sui-Tang tax grain, Baghdad's Sawad).
5. **Bought grain.** A city of `grain_city` (40,000)+ whose reason exceeds its food buys
   other towns' leftovers along the town graph by gravity (shortfall x leftover x
   delivered share), more with coinage and busy trade. That replaces the `grain` trade
   good, and its flows count as trade volume (Athens on Black Sea grain, Flanders on the
   Baltic's).
6. **City size** = min(reason, food). The reason is today's target (the central place
   share and the capital's draw), no longer clamped by `feed_limit`. The clamp to
   0.9 x the nearby people stays, since townspeople are part of their cell's people. Cities grow toward it over `settlement_years` (150) but shrink faster
   when food falls short (`starve_years` ~25: hunger and flight), so a city cut off from
   its grain or tribute empties within a generation (Rome after Egypt was lost, Baghdad
   after the Sawad's canals failed). Large losses are told as events.
7. **Accounting.** A cell's capacity is its rural capacity plus the townspeople its food
   supply feeds, not plus whatever the town's size is. Capitals still draw migrants from
   across their state (people are conserved).
8. **Removed:** `feed_limit` and the `feed_*` settings. Technology works through the
   freight costs (wheel, roads, canals, sailing, seagoing ships) and through collection
   (writing, officials, coinage raise tribute and grain buying).

**Performance.** One extra multi-source Dijkstra on the cell graph every 50 years (as
trade already runs), a town-graph distance matrix on freight costs, and bincounts each
step. Expect a few percent of run time.

**Targets** (Earth seeds 7-12, plus generated worlds for the same averages):
- Largest city: 30-100k at 3000 BCE; 0.5-1M at 1 CE; ~0.4-0.5M at 1000 CE; 0.5-1M at
  1300 (Hangzhou).
- Cities of 100,000+: ~10-30 at 1 CE and ~25-40 at 1300 (now 70-79).
- No flat top: the 5th largest city is roughly half the largest.
- Urban share stays 5-10% and the world's total about the same (surplus share ~ urban
  share).
- The great cities sit on cheap water routes into rich farmland (the Nile, Mesopotamia,
  the Grand Canal, the Mediterranean), and capitals shrink when their state or their
  supply goes.

**Build order** (one version each, checked against seeds 7-12 before the next):
1. Surplus, freight costs and foodsheds; city = min(reason, local food); `feed_limit` and
   free town capacity removed.
2. Tribute to capitals.
3. Bought grain over the town graph; the `grain` trade good replaced.
4. Faster shrinking when supply falls, and supply-loss events.

**Risks.** Settlement sizes feed trade gravity, states, technology spread, disease and
religion, so all of those shift and the 1300 score needs rechecking. Freight and travel
become two cost graphs that must stay consistent when technologies change. The surplus
share and `grain_reach` are new knobs to fit against the city targets, not against
regional populations.

### Later: peace terms, confederations, free towns and trade leagues (noted 2026-12-10)

Order agreed 2026-12-10, after Egypt's unity is fixed. Today a war ends only in land (border
districts within `cede_km`, mines, claimed land), vassalage (tribute and levies) or
annexation, and a region is either one state or rival ones; these add what lies between.

1. **Richer peace terms.** A treasury per state, and indemnities paid over decades (Carthage
   after both Punic wars), so a war between peers can shift power without conquest; tribute
   without vassalage (the Persian kings and the Greek cities, China's tributaries); trade and
   port rights (ties to trade goods and merchants); limits on fleets and armies for a term
   (needs fleets in the military model); forced alliances and hostages (ties to marriages);
   and named provinces demanded anywhere, not only near the border (Spain's silver mines).
2. **Confederations.** Many small states of one faith and culture inside a fallen realm whose
   claims are still remembered (systems/claims.py), none able to rule the rest by force, with
   an outside threat or a shared church: a head (the strongest member, or elected among the
   top few) holds the old title; members keep their land and rulers; wars inside are rarer and
   smaller (a land peace) and disputes partly judged; members owe some help against outsiders.
   It drifts toward a state (Prussia in Germany, Athens and the Delian League) or a hollow
   title (the Empire after 1648). Covers the Holy Roman Empire, the Delian and Peloponnesian
   leagues, the Swiss and Iroquois confederacies and the Zhou kings. Not the same as the
   existing confederation government (one state ruled as a league, 0.21.0). The unity
   measure (unity.py) would score a confederation as divided: report it both ways.
3. **Free towns and trade leagues.** Towns as political actors: self-governing towns inside
   weak realms where trade is rich (the Rhine, the Baltic, northern Italy, Flanders); leagues
   of such towns along a sea or route sharing trade privileges and acting together against
   pirates and princes (boycotts, a fleet, sometimes a war, like the Hanseatic League against
   Denmark); declining when strong kingdoms take back their trade. Opens merchant republics
   (Venice, Genoa) and city politics for the game.

**Before building:** think through other international organizations and multi-state
bodies first (for example religious bodies over many states such as the papacy or a
caliphate's spiritual authority, military orders, tributary systems, defensive pacts and
federations, councils of states), so the three above share one design for membership,
obligations and how such bodies form, grow and break up.

**Coalitions (noted 2026-12-11).** Built on reputation (0.48.0: each state's standing, lowered
by breaking truces and refusing what it owes, recovering over about 50 years). Several
neighbours form one defensive pact against a state that is both strong and in bad standing
(the leagues against Athens, Louis XIV and Napoleon): members join each other's defence
against it, and the pact dissolves when the threat passes or the members fall out. Shares the
membership and obligations machinery above, so it comes after confederations. With it:
unprovoked conquest (an aggressive war with no claim, taking much land) lowers reputation a
little (built with reputation but off until coalitions); a state in low standing finds its
vassals breaking free more readily and small neighbours less willing to submit to it.

### Later: folk movements into weakened states (noted 2026-12-21)

Agreed 2026-12-21: do this after the empire work (the empire's tax, built institutions and
know-how kept by a working state). Today the only mass migration is herders in a great
drought, who take farmland at once as a new state, and everyday drift moves numbers but not
peoples. The peoples who settled the Western Roman Empire were mostly farmers (Goths, Franks,
Burgundians, Saxons, Lombards), came over generations, lived inside the empire first as
federates (the Visigoths in Thrace in 382, the Franks in Toxandria in the 350s, the
Burgundians around Geneva in 443), and became kingdoms only when it failed; the Anglo-Saxons
settled Britain over ~150 years as many small groups, the language changing valley by valley
before any kingdom.

1. **Who moves.** Any people, farmers or herders, in a band along a state's border, given a
   push (crowding over their land, a surging power within ~1000 km behind them, a great
   drought) and a pull (the neighbour's cohesion below ~0.3, its land below ~0.7 of what it
   feeds after plague or war, or war on that frontier). 10-30% of that people move up to
   ~600 km.
2. **Federates.** A state still able to (cohesion above ~0.2) settles them on its emptiest
   frontier land as a subject people with their own culture: they add to its armies but strain
   its cohesion as a foreign share. Recorded as a group (people, state, year).
3. **Conquest kingdoms.** A collapsing state or a stateless frontier is taken as a new state at
   once (today's great migrations).
4. **Settlers.** Thin or stateless land is settled without a state, the incomers' language
   spreading cell by cell.
5. **Breakaways.** When a host state collapses its federates' lands become successor kingdoms
   first, ruled by them; federates also revolt like vassals, more as the host's cohesion falls.
6. The drought-driven herder migrations become one case of this.

Check: western Eurasia saw ~1-3 large movements per century 0-1300 (Goths, Vandals, Franks,
Saxons, Lombards, Slavs, Avars, Bulgars, Magyars, Turks; the Vikings by sea).

### Later: Earth's lessons for generated worlds (noted 2026-12-01)
Calibrating Earth added things every world now has: the early-Holocene monsoon (green
Sahara), the 8.2 ka and 4.2 ka events, frost-tender crops, slower-taming tropical
grain, flood timing (`flood_summer`), soil exhaustion and salt, wild harvests and
dairying. Generated worlds also already get climate leaching (tropical oxisols, cold
podzols), volcanic soils on arcs and hotspots, and picked homelands with set reaches.
Other pieces are Earth's real data (worldgen earth_data.py), where generated worlds
have no stand-in. Each could be made from what the generator already models (plates,
winds, ice-age ice sheets, climate):
- **Old shields** (Canadian, Fennoscandian, Brazilian, African): continental cores far
  from any collision for a long time get old, leached, poor soil; where ice sheets
  scoured them, thin soil and many lakes (earth_data SOILS shields, LAKES).
- **Loess and black earths**: dust blown downwind of ice-age ice sheets and deserts
  makes deep rich soil (the Loess Plateau, Ukraine, the Midwest); grassland soils
  (chernozems) rich too.
- **Flood basalts**: rich black soils on some old lava plateaus (the Deccan).
- **Fire-kept grasslands**: humid continental interiors with a dry season or drought
  years stay grassland where the climate alone grows forest (the prairie, the Pampas;
  GRASSLANDS).
- **Rift valleys and their lakes** where plates pull apart (East Africa).
- **Wild homelands from climate**: wild grains' homelands picked where winter-rain,
  dry-summer climates favour big-seeded annuals (the Fertile Crescent, other
  Mediterranean climates), and ranges cut by deserts and mountains the way Earth's
  are (HOMELANDS, REACH_KM), so taming hearths come from the land, not chance.
- **Sources of trade goods** (for 'Later: trade goods' above): spice and aromatic
  plants in hot, wet lands and islands, the silkworm and mulberry, salt (salt pans,
  dry lake beds, desert deposits), fur animals in the northern forests, amber on
  shores near old forests, ivory animals; on Earth from real ranges and deposits
  (earth_data), elsewhere from climate and geology. Built with the trade goods or just
  before them.
- **Check generated worlds' patterns, not their totals** (noted 2026-12-02): since
  histsim 0.12.6 generated worlds reach ~393M at 1 CE (139-756M by seed; Earth ~253M),
  up from ~230M when crops bred more slowly after taming. Their population totals may
  differ from Earth's by a lot and that is fine; what should hold is the pattern (farming
  hearths and their timing, where kingdoms rise, densest lands, how growth follows the
  ladder of methods). The jump may also point to something in how worlds are generated
  (crops easier or more widespread than Earth's, more good farmland): check alongside
  this round.
- **Europe's farmland on Earth** (noted 2026-12-03): Earth's data rate northern and
  eastern Europe as prime farmland (Poland, the Danube basin and Low Germany: arable
  0.57-0.67, cereal suitability 0.88-1.0, as good as the North China plain; Poland ~40%
  grassland), so Neolithic farmers there reach 2-3 people/km2 by 3000 BCE (HYDE 0.2-0.5:
  Britain 18x, Poland 11x) and the east stays 3-5x at 1 CE and 1000 CE, while at 1300
  everything sits at the same ceiling (east 1.5-1.8x, Italy and southern Germany 0.5x,
  France 0.8x; real medieval France and Italy ~28/km2 against ~20 in the sim). Look at
  the cool wet north's crop suitability and arable share, its grassland, coastal fish
  (every farmed coast cell adds fish: Scandinavia runs 114x at 3000 BCE), and what lets
  the medieval west reach its densities. Forest clearing in histsim was tried and
  set aside (see the decision log, 2026-12-03). HYDE's prehistoric north is thin and
  itself a model, so part of the early gap is not real.
Not portable: Earth's real ores and gorges are its own; real elevation and climate
are what generated terrain and climate already model. Generated worlds should, over
many seeds, look like Earth on average (outliers per world are fine), so each change
is checked on worlds 31 and 22 and a handful of seeds (farming hearths, kingdoms,
population). A worldgen round of its own, after phase 5 or alongside O2.

### Wild plants and animals (worldgen 1.1)
Each world gets domesticable species with climate ranges and native homelands, blocked
by oceans and mountains, so not every continent gets every species:

- **Crops:** big-seeded wild grasses (wheat/barley-like), wetland grains (rice-like),
  a hard-to-domesticate grain (maize-like, slow to improve), tubers and roots, legumes,
  fibre and oil crops, tree crops.
- **Animals:** herd animals for meat, milk and traction (cattle-like), riding and war
  animals (horse-like), pack animals for deserts and mountains (camel- and llama-like),
  small livestock, dogs.

Farming then *emerges* where good wild species, climate and population pressure meet,
and spreads along similar latitudes more easily than across them.

## 6. What it simulates

Each system lists its main mechanisms and what it produces. Phases (section 10) say
when each arrives.

1. **Population.** Births and deaths by subsistence, food, disease, war and wealth;
   growth limited by how much food the land can provide (a Malthusian ceiling) until
   industrial farming and medicine lift it. Migration toward opportunity and away from
   famine, war and persecution.
2. **Subsistence and farming.** Foraging, herding, shifting and settled farming,
   irrigation along rivers, later improved agriculture. Domestication emerges from wild
   species; crops and animals spread along trade and migration routes. Soil fertility,
   growing season, fresh water and floodplains (from worldgen) set yields.
3. **Settlements and cities.** Villages, towns and cities from food surplus, trade,
   rivers, harbours and political centres; urbanisation and city sizes; capitals.
4. **Cultures and languages.** Cultures carry customs, values and a language. Languages
   drift with time and distance and split when communities separate; cultures merge,
   assimilate and split. Generated names for everything.
5. **Technology.** Real technologies on a flexible web of prerequisites (metallurgy,
   writing, sailing, mathematics, gunpowder, printing, steam, electricity...), discovered
   with probabilities driven by population, cities, trade contact, resources and
   institutions; spread by contact and lost after collapses. Culture-specific forms and
   names. Speculative technologies beyond the present day.
6. **Economy and trade.** Production by resource and land use; trade along rivers,
   coasts, caravan and sea routes; luxury and bulk goods; money, markets, merchants.
   Trade carries goods, ideas, technology, religion and disease.
7. **States and government.** Chiefdoms, city-states, kingdoms, empires, confederations,
   republics, nation states; generated forms of government and law. Territory on cells,
   borders following rivers and ridges; administration costs that grow with distance and
   diversity; tax, armies, legitimacy.
8. **Diplomacy and war.** Alliances, vassals, marriages, treaties, tribute; wars over
   land, resources, succession, religion and trade. Armies move over the cell grid with
   terrain, supply and river-crossing costs; battles, sieges, conquest, occupation.
   Military technology (chariots, cavalry, iron, gunpowder, ships) changes the balance.
9. **Rise and fall.** Cycles of growth, elite overcrowding, unrest and collapse (as in
   historical "secular cycles"); civil wars, secession, dynastic crises, dark ages.
10. **Religion and ideology.** Generated faiths built from deities, values, rituals and
    ideas of authority; founders and prophets; conversion along trade and conquest;
    schisms, reform movements, state religions, persecution, tolerance; later secular
    ideologies (nationalism, liberalism, socialism-like movements) also generated.
11. **Key figures.** Rulers and dynasties with traits and succession, founders of
    religions, generals, explorers, inventors; they nudge events where single people
    mattered historically.
12. **Disease.** Endemic disease by climate (malaria zones), crowd diseases that arise
    with dense farming and livestock, epidemics along trade routes, devastating "first
    contact" epidemics between long-separated populations; later medicine.
13. **Climate and disasters.** Droughts, cold spells and good centuries varying over
    time; floods, famines, volcanic winters, earthquakes.
14. **Nomads and migration.** Herders of the steppe and desert; raids, conquests and
    great migrations; mass movements from famine, war or opportunity.
15. **Exploration, navigation and colonisation.** Ships and navigation set how far
    people can sail (winds and currents from worldgen); settlement of empty islands;
    long-distance trade; colonial empires shaped by distance, disease and technology
    gaps; independence movements.
16. **Industrialisation and the modern era.** Coal, iron and institutions enable
    industry; railways, steamships, telegraph; population boom and urbanisation;
    world-spanning wars and alliances; decolonisation; globalisation.
17. **Into the future.** No fixed end: speculative technologies, resource limits,
    climate pressure, new ideologies.

## 7. Generator additions (worldgen 1.1)

Physical facts belong in worldgen (see the two-project rule), so before or during the
early phases worldgen gains:

- **Wild crops and animals:** species with climate ranges and native homelands (section 5).
- **Minerals:** separate deposits of copper, tin, iron, gold, silver, coal, oil,
  saltpeter and stone, replacing the single "ore" score.
- **Disease environment:** malaria-type zones from warmth, wetness and wetlands.
- **Winds and currents for sailing:** usable sailing directions per sea cell.
- **Ice-age sea level:** land that was exposed at lower sea levels (for the peopling pass).
- **Changing climate:** slow and sudden climate variation over the centuries.

These raise worldgen's data version, and the simulator's check is updated with them.

## 8. Saving, replay and graphs

- **Saved run:** keyframes (the full state every ~25 years), yearly changes in between,
  the event log, and yearly statistics. Expected size: around 100s of MB per full run.
- **Replay:** scrub to any year; every map mode works as in the live view.
- **Dark mode:** the live viewer and replay share the worldgen viewer's dark/light switch
  (same colours, same remembered choice); graphs and saved maps follow it too (or take
  `--dark` / `--light`).
- **Chronicle:** a readable history from the event log: foundings, wars, conquests,
  discoveries, schisms, plagues, explorations, collapses, with generated names.
- **Graphs after a run** (also used for testing):
  - world population, and by continent and largest states
  - number of states, cultures, languages and religions over time
  - followers of each religion (stacked), share of the largest religions
  - urban share, number of cities, largest city
  - technology frontier and spread of key technologies
  - wars per century, battle deaths, largest empire size, empire lifespans
  - trade volume, famine and epidemic deaths
- **Comparison view:** several runs or seeds side by side.
- **Map seam:** the viewer opens with the map cut where it crosses the least land (like
  world maps cut between Alaska and Siberia); drag sideways to turn it, `C` to re-cut.

### Later: a new-run screen (noted 2026-11-22)
Open the simulator and set up a history before starting, instead of command-line flags:
- **Choose a world:** browse world seeds with a very low-resolution preview of each
  (fast, so many can be looked through), type a seed, or pick at random; only the chosen
  world is generated at full detail.
- **History seed:** type one or randomise it (same world + same history seed = same
  history; a new history seed plays out a different history on the same map).
- **Other settings:** how much of the world is peopled at the start (`--peopling`),
  start and end years, whether to save the run, and later anything else worth exposing
  from config.py.

### Later: a more game-like interface (noted 2026-11-22)
The current viewer is a working tool built from plain matplotlib widgets. When the
player phase (phase 9) comes, the whole interface should be redesigned to feel like a
game: proper menus and screens, styled panels, smoother map interaction, tooltips and
event pop-ups. Until then, function over looks.

## 9. Checking it against real history

Each phase adds targets; results outside the ranges mean something needs tuning.
Ranges are wide on purpose: a different world should not hit Earth's exact numbers.

| Measure (real year) | Earth, roughly | Accept about |
|---|---|---|
| World population, 10,000 BCE (year 0) | 4 million | 1-10 million |
| World population, 5000 BCE | 5-20 million | 2-40 million |
| World population, 1 CE | 200-300 million | 100-500 million |
| World population, 1500 CE | 450 million | 200-800 million |
| World population, 1800 CE | 1 billion | 0.4-2 billion |
| World population, 2000 CE | 6 billion | 2-12 billion |
| First farming | ~9500 BCE | 9000 BCE ± 3000 years |
| Independent farming origins | 7-11 regions | 3-15 |
| First cities (10,000+ people) | ~3500 BCE | 5000-2000 BCE |
| First writing | ~3200 BCE | 5000-1000 BCE |
| Iron working spreads | ~1200 BCE | 2500 BCE-500 CE |
| Largest city, 1 CE | ~1 million | 200,000-2 million |
| Urban share before industry | 5-10% | 2-15% |
| Typical empire lifespan | 2-4 centuries | 1-6 centuries |
| Industrialisation begins | ~1760 CE | allow wide variation (or not at all) |
| Urban share, 2000 CE | ~50% | 25-75% |

Plus sanity checks: no growth faster than possible, conservation of people (births,
deaths and migration add up), no empire controlling everything forever, history
differs across seeds.

## 10. Phases

Each phase ends with something to run, watch and graph.

| Phase | Builds | You can watch |
|---|---|---|
| 0 | worldgen 1.1 (species, minerals, disease zones, winds, ice-age coasts); simulator skeleton: state, yearly loop, RNG, save/replay format, stats recorder, basic graphs | An empty world ticking, with graphs |
| 1 | Peopling pre-pass; foraging populations; emergence and spread of farming and herding; villages | Humans spreading out, farming appearing in a few hearths and spreading |
| 2 | Cultures and generated languages; towns and cities; the live viewer with map modes | Cultures splitting, named places, the first cities |
| 3 | States: chiefdoms to empires, territory, borders, administration; diplomacy and war | Borders forming, wars and conquests, empires rising and falling |
| O0 (built) | Benchmark and per-system timings; easy speed wins (climate cadence, domestication) | Run time and its breakdown in each run's graphs |
| 4 (built) | Technology web and its spread (including canals); technology of rule and war; states growing in bursts; farming technology; fed cities and a ladder of towns; economy, resources and trade routes | Bronze and iron ages emerging, trade networks |
| O1 (part 1 built) | Optimization pass: land-only cells, float32, numba kernels, incremental summaries (section 4). Part 1 (speed changes that keep histories identical) is built; part 2 (land-only arrays, compiled growth and migration, checked against seed spread) is moved after phase 6 | The same histories, ~5x faster |
| 6 (built) | Disease, epidemics, climate shocks, disasters; nomads and migrations; collapse cycles (moved before phase 5 on 2026-11-28: its die-offs and collapses are the brake calibration lacked; plan in section 5, 'Phase 6') | Plagues, droughts, steppe invasions, dark ages |
| O1 part 2 (partly built) | Fifth round (0.10.4) undid calibration's slowdown; the rest (land-only arrays, compiled growth and migration, checked against seed spread) is handled with O2 | Faster runs, same kind of histories |
| 5 | Religions and ideologies; key figures and dynasties; culture traits; the chronicle (plan in section 5, 'Phase 5') | Faiths founded and spreading, named rulers, warlike and trading peoples, a written history |
| O2 | Optimization pass: re-profile and fix what phases 6 and 5 added, plus the rest of O1 part 2 (land-only arrays, compiled growth and migration) | Faster runs |
| Finer map | The 25 km map (1600 px; Earth's stored elevation is already 1600x800): narrow floodplains such as the Nile's, small islands, sharper passes and ranges, coasts and deltas. Only after the optimization passes, once the sim works well on the 50 km grid; ~4x the cells, so calibration is rechecked (rules are in km, `cell_scale`) | Histories on a finer Earth |
| Worldgen round | Earth's lessons for generated worlds: old shields, loess and black earths, flood basalts, fire-kept grasslands, rift lakes, wild homelands from climate, sources of trade goods (section 5, 'Later: Earth's lessons for generated worlds'); after phase 5 or alongside O2 (the trade-goods sources earlier, with the trade goods) | Generated worlds with Earth-like soils, grasslands, farming hearths and trade goods |
| Trade goods | Spices, salt and gold, silk, furs, horses, made goods, bulk grain; flows by value per weight; monsoon sailing; ports grow; routes carry faiths by value (section 5, 'Later: trade goods'); after the population-timing calibration, before phase 5's check | Spice routes, the Silk Road, trans-Saharan caravans, merchant faiths |
| 7 | Navigation, exploration, island settlement, colonisation | Explorers crossing oceans, colonial empires |
| 8 | Industrialisation, modern states and ideologies, world wars, globalisation, the near future | The modern world taking shape |
| O3 | Game pass: simulation and viewer separated, rendering, start time, memory, compiled-core decision | A smooth map while history runs |
| 9 | Player control of one society | Playing a society through history |

## 11. Risks and open questions

- **Scope:** "everything that affected history" can't all be modelled; each system
  starts simple and grows. The calibration table decides what needs more detail.
- **Emergent weirdness:** interacting systems will produce odd histories at first;
  expect tuning rounds after each phase.
- **Speed:** whole-array code and numba from the start; profile each phase.
- **Run size on disk:** keyframe spacing and compression are tunable.
- **Readability:** generated names, the chronicle and good map modes matter as much as
  the models; they are built in from phase 2.
- **Open:** how future eras (past ~2100 CE) behave; how much player control changes the
  AI; whether to show the globe view in replays.
- **Map size (mostly done):** the rules are scaled to cell size (`geo.cell_scale`): extra
  rounds for fronts; river and coast bands the same width in km (widened on finer maps,
  part of a cell on coarser ones); frontier bands for cohesion likewise; counts in cells
  scaled; new states founded on ~150 km of land; breakaways bigger than a one-cell
  statelet; towns capped by the people within ~2,500 km2. Worldgen 1.5 picks wild
  species' homelands on a fixed grid, so ranges match at any width. Border strength is
  measured as on the 800-px map (cell centres lie half a cell inside a border, so on
  other maps distances to the capital are shifted by the difference), and a coarse war
  front crosses open country and then the defended core of a cell, with a capital falling
  when the front reaches its town. 800 px gives exactly the same runs as before.
  World 31 at 1 CE, all with the 800 px wildlife (worldgen 1.5), before intensification (histsim 0.4.2):

  | Width | Seeds | People | Farmed | States | In states | Biggest town | Empires ever | Wars/century |
  |---|---|---|---|---|---|---|---|---|
  | 400 px | 1-3, 6 | 66-91M | 34-40% | 250-390 | 67-85% | 74-96k | 12-37 | 31-83 |
  | 800 px | 1-3 | 72-76M | 37-39% | 250-285 | 51-73% | 52-61k | 14-21 | 33-47 |
  | 1600 px (before the last two fixes; worldgen 1.4 wildlife) | 1-3 | 59-85M | 35-45% | 175-273 | 52-66% | 43-66k | 13-19 | 31-51 |

  The 400 px state count was ~70% above 800 px before these fixes, and is now ~20%
  above it on seeds 1-3 (seed 6 has states unusually early), about the spread between
  seeds. States per million people in them are the same at both widths (5-7); what is
  left is that 400 px puts a little more of the world in states after ~1000 BCE, and its
  biggest towns are ~30% larger. 1600 px has not been rerun since (slow); expect a
  little more state turnover there now. The peopling homeland is drawn on a fixed grid of
  ~400 km blocks and sea crossings are measured to the shore's edge, so on world 31 all
  eight seeds tried start the same way at 400 and 800 px (seeds 4 and 5 used to be
  peopled late at 400 px). On world 22 a Pacific island chain is still crossable at
  800 px but not at 400 px (its islands are smaller on the coarser map), so people spread
  more slowly there at 400 px.

  **1600 px check with intensification (histsim 0.5.1, 2026-11-23).** World 31, seeds 1-3, to 1 CE:

  | Width | People | Farmed | States | In states | Largest state | Biggest town | Urban | Empires ever | As empire (median) | Wars/century | First kingdom |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | 800 px | 111-262M | 29-38% | 239-387 | 89-93% | 2.7-6.5% | 431-840k | 7.3-9.4% | 15-19 | 175-1,225 y | 48-88 | 5000-3075 BCE |
  | 1600 px | 177-287M | 41-46% | 362-442 | 89-93% | 1.8-4.7% | 481-1,032k | 7.9-9.9% | 15-24 | 275-425 y | 64-106 | 4075-3550 BCE |

  1600 px sits at the top of the 800 px range or a little above it: about a quarter more
  people, more land farmed (+7 points), ~20% more states and wars; urban share, people in
  states, empire counts and the densest farmland (43-53 vs 38-63 per km2) match. Farming
  reaching more land is the main difference (and the rest follows from it); worth a look
  if 1600 px becomes a common width, not needed for phase 4.

## 12. Decision log

| Date | Decision |
|---|---|
| 2026-12-22 | Safe speed-ups (histsim 0.59.2): the same histories, about 22% faster (Earth to 1300 CE 721 s -> 584 s alone). Farming ceilings only for farmed or changed cells; paddies, marsh and ore worked out only where they are; raid pressure and the knowledge boxes compiled; contact reach stops once settled; living states, state names and house names kept instead of rescanned. Checked on Earth seeds 7 and 8 and world 31: fingerprints, events, tables and all layers at 24 dates identical. Next big gain: skipping the sea everywhere (land-only arrays, O2). |
| 2026-12-22 | Repeatable runs, overseas settlements, install (histsim 0.59.1). States founded since the last summary (by migrations) were past the end of the arrays `_absorb` gives its compiled kernel, which read stray memory: the same seeds could give different histories. The arrays now cover every state, and a new state takes in no villages until it is counted. Four seeds of 0.59.0 came out identical with and without the fix, so calibration stands. `_sea_settle` credited such a state's overseas settlements to another state; it now settles none until counted. `requirements.txt` installs worldgen 1.22.0 (it still had 1.13.3, so a fresh install ran on an older Earth). |
| 2026-12-07 | Crops moved poleward pay per hour of day length (histsim 0.35.0). Southern Africa was farmed late: by 1300 Zambia and Malawi 14% farmed (reached in 6 of 12 seeds), Zimbabwe 0, the Limpopo and Natal 0 (Earth's Bantu farmers ~200-450 CE). Traced in seed 7: Tanzania 75% farmed, Zambia 3%; sorghum, pulses and tree crops arrived feeding 0.5-0.85x foraging, because `latitude_adaptation` charged 0.08 of a crop's breeding per degree poleward even within the tropics, where days barely change (longest day 12.0 h at the equator, 12.9 at 15, 14.8 at 40, 16.2 at 50). Now 0.75 per hour the longest day grows (`longest_day_hours`): ~0.05 a degree in the tropics, 0.08 at 40, 0.13 at 50, 0.18 at 55. Twelve seeds: Zambia/Malawi 94% farmed at 1300 (9/12 seeds), Zimbabwe 55%, Angola 94%; the Limpopo 5% and Natal 1% (sorghum's short-day breeding past 23 S and the highveld's sod still hold them; Iron Age farmers kept to the Limpopo valley and the Natal coast). 1300: 1.61x, 6/13, 390M (was 1.57x, 6/13, 374M): Sub-Saharan Africa 0.87 -> 1.09x, Russia 2.52 -> 3.00x. Russia traced: seed noise (6 seeds up, 6 down, mean +3.1M, se ~3M), from the steppe's farm-or-herd race; its real excess is farming on the Pontic steppe (96% of its people) and a central forest 2-3x too dense |
| 2026-12-07 | Riding found by herders; steppe raids carry far over open land; raided farmland doesn't intensify (histsim 0.36.0). Russia was 3.0-3.6x at 1300, bimodal by seed: the Pontic steppe stayed pasture only if mounted herders came before the plough. Riding was found by horse-keeping farmers (Silesia, Poland), cut off from the steppe; now `riding` needs herders (`finds=("herders",)`), as at Botai and the Pontic-Caspian steppe. Then traced seed 18: the Kazakh steppe herder-held in every seed, but more than `raid_km` (300) from the Pontic farmers, who were never raided (raid factor 1.00) and intensified to 14-20/km2, past what an 85% raid could overturn. Harvest risk considered and dropped: the Pontic steppe has ~470 mm, above Earth's ~400 mm farm-herd line, and was farmed whenever held (Greek colonies, Chernyakhov, Russia after 1700). Now raid pressure carries on along open land (`steppe_reach_km` 1500: fades by e over that on grassland, x openness^2 elsewhere, stopped by sea), and raided farmland gains less intensity and slips back (half-life `intensity_decay_years`) in proportion to raid pressure. Twelve seeds, 1300: 1.57x, 5/13, 376M (was 1.64x, 6/13, 400M with riding alone): Russia 3.57 -> 1.63x; Pontic steppe 5.3 -> 1.3M (HYDE 1.0), Ukraine forest-steppe 7.7 -> 3.5 (1.45), Volga/Don 4.2 -> 1.7 (0.47), Romania 4.3 -> 2.0 (1.8), Hungary 5.0 -> 3.5 (3.35), Poland 5.6 -> 4.1 (4.7), Balkans 9.2 -> 6.4 (5.35). Europe (W+C) 0.92 -> 0.81x: the east's excess had hidden France (13.6 vs 18.4M), Italy (6.1 vs 12.8) and Germany (8.4 vs 12.0). Middle East 0.72 -> 0.62x (Anatolia 8.4 -> 7.3, Caucasus 1.1 -> 0.8). Russia's remaining excess is the northern forest (Baltic/Belarus 5.1 vs 1.2M, north Russia 3.4 vs 2.1) |
| 2026-12-07 | Land quality leaves out the steep share; riding rarity 2 (histsim 0.37.0). The Middle East was 0.62x at 1300: Levant coast 0.29x, Caspian shore 0.28x, Caucasus 0.43x, central Anatolia 0.61x (Iraq 1.55x, the Nile 1.06x). Traced in seed 8: base yields and methods as Europe's, raids slight, but the intensification ceiling 8.5x on the Levant coast, 9.7x in central Anatolia, 6.1x on the Caspian shore, against ~24x in France and Germany: the ceiling's land quality is (arable / 0.6)^2, and worldgen's arable already counts slope twice (fertility x (1 - slope/80), x (1 - slope/60)), so with squaring and the steep-slope factor hill country paid for slope ~4 times. Arable share is how much of a cell is farmed, not how good its fields are: now `_quality_arable` divides the arable share by (1 - slope / `quality_slope_km` 60) (0.2 floor). Tried on paper and dropped: quality from soil fertility x rain (Middle East +11%, but South America +16%, SE Asia +15%, North Africa -22%). Twelve seeds: 1.52x, 8/13, 405M; Middle East 0.77x, Europe 0.92x, Japan+Korea 0.98x, Mesoamerica 0.39x. Russia rose to 2.55x: riding was found late or never in 4 seeds (seed 7 never; 13 in 1050 CE, with horse-keeping herders since -4000), since 0.36.0 left only the steppe's 1-2M herders to find it at rarity 4. Rarity 1: found -5910 to -3360 in every seed (median ~-4850; Earth ~-3500), 1.50x, 5/13, Russia 1.63x, but early riders cost the Caucasus, Iran, Central Asia and Iberia (Middle East 0.69x, Europe 0.85x). Rarity 2 (kept): -5730 to -3360 (median ~-4250), 1.49x, 6/13, 390M; Russia 1.69x (Pontic 1.33M vs HYDE 0.98), Europe 0.89x, Middle East 0.70x (Levant/Syria 1.2 vs 2.8M, Iran 1.75 vs 3.3, Caucasus 1.0 vs 1.8, Central Asia oases 1.25 vs 2.3: thin Levant hill country, no qanats on the Iran plateau). First riders mostly in Anatolia, the Caucasus or western Iran, not the steppe: horses are tamed ~-5000 (Earth ~-3500) |
| 2026-12-07 | Qanats tried and dropped; worldgen 1.13.0 (winter rain, the Levant's soils and oases); capitals reseated when they empty (histsim 0.38.0). Middle East 0.70x at 1300 after 0.37.0. Traced: Iran plateau 0.54x (86% herders; its towns lived on qanats); the Levant thin because its dry-farming belt (Damascus, the Hauran, Aleppo, the Jazira, 200-450 mm) had worldgen fertility 0.08-0.30 (scrub and desert soils) x rain/700, arable 0.03-0.12, all herded at ~1/km2 where HYDE has 8-65, and the Orontes and Barada were missing (well under the 75 m3/s worldgen maps). Qanats (a tech found by farmers on dry land with wetter ground 200 m higher within 110 km; up to 30% of a cell watered) did nothing at first (found late, in Mexico, India, Sudan; herders could not hold them), then, reworked, spread everywhere but left the Iran plateau unchanged: one mode per cell, and a 30%-watered oasis cannot outfeed herding across a 2,500 km2 cell; dropped (claude-patches/histsim-qanats-dropped.patch). Worldgen 1.13.0: Earth soils for the dry-farming belt (0.70-0.80) and `OASES` irrigable (Damascus, the Orontes and the Ghab, the Jordan valley, Aleppo): alone +0.06M in the Levant, because arable is fertility x rain/700; then rain in the cool half of the year counts up to 1 + `winter_rain_worth` 0.6 (fully at 80% winter rain: ~250 mm farms a Mediterranean dry belt, ~400 mm a summer-rain one): Aleppo arable 0.29 -> 0.46, Damascus 0.23 -> 0.36, the Jazira 0.18 -> 0.29. Twelve seeds (sim 0.37.0): 1.55x, 8/13, 430M (was 1.49x, 6/13, 390M): Middle East 1.00x, Europe 0.97x, Levant/Syria 2.02M (HYDE 2.76), Morocco 2.19 (1.98), Algeria/Tunisia 2.63 (2.28); over: Anatolia 12.2 (8.8), Iraq 4.2 (1.9), the Zagros 3.4 (2.0), Iberia 10.3 (8.7), the Balkans 8.5 (5.35); North Africa+Egypt 1.52x. Seed noise: a change confined to 154 Levant cells moved South America 1.38 -> 1.67x and the eastern woodlands +2M, so regional means swing ~20% across 12 seeds; Russia 2.14x and North America 2.65x here are such noise. The new worlds exposed a bug: a state whose capital cell emptied (own[pop <= 0] = 0) kept pointing at it and a new chiefdom took it; now it moves its seat to its greatest place left (`_reseat`) |
| 2026-12-07 | A local tending clock replaces the taming wait; crops bred in the tropics (histsim 0.34.0, worldgen 1.12.0). `taming_lag` (3000 x (difficulty - 1) years after anyone first could) was a world-wide calendar wait. Now each cell builds up years of tending per species where people use it: farmers fully for crops, herders for animals, foragers by crowding x (`tending_floor` 0.2 + 0.8 x suitability x the species' `wild_use`); know-how fades (`tending_decay_years` 1000) only where engagement falls below the floor. A species is tamed only where this reaches its `tending_years` (worldgen; odds from three quarters of it). First tied to difficulty: the Americas collapsed (maize tamed ~1900 BCE, Mesoamerica 0.09x, Andes 0.13x; 2.03x overall), as difficulty mixes the wild phase with slow breeding after taming. Worldgen 1.12 gives each species `tending_years` (Earth's gap from the early Holocene to cultivation or herding, less ~500 years' chance, x the foragers' engagement: none for wheat, barley and pulses; 500 maize, millet, sheep and goats; 1000 tropical roots, cattle, pigs; 1200 rice and potatoes; 3500 sorghum; 4000 fruit trees) and `wild_use` (how much foragers live off the wild form: wheat 1.0, tropical roots 0.7, rice, sorghum, potatoes 0.6, maize 0.2); before, foragers' tending used the cell's best wild grain, so roots and tubers counted for nothing (the Andes and the Amazon tamed ~3,000 years late). Sorghum's difficulty 2.0 -> 1.1 and millet's 1.6 -> 1.2: their wild phase is now tending years, and difficulty also sets breeding after taming (Africa's farming had stalled: Congo unfarmed at 0 CE). North America filled with Mexican pulses (8.9M in the eastern woodlands at 1300): only maize and sorghum were short-day. Now any seed crop tamed within 27 degrees of the equator (`tropical_bred_latitude`; the Mexican plateau and Bengal) is a tropical variety (`tropical_bred` per cell, passed on as it spreads) and breeds as slowly away from the tropics. That exposed an old bug: crops taken up through contact got the median maturity and breeding latitude of all keepers worldwide (Mexico got the Old World's pulses); now the nearest keepers' variety. First tamings, median of 12 seeds (Earth): wheat -9358 (~-9500), maize -7395 (~-7000), roots -7250 Amazon (~-8000), potatoes -6990 (~-7000), rice -5095 (~-7000), sorghum -3705 (~-3000, but first in south India). At 1300: 1.57x, 6/13, 374M (was 1.55x, 7/13, 395M): Sub-Saharan Africa 0.87x, Mesoamerica 0.33x, the Andes 1.52x, North America 2.00x (was 3.75x before the tropical varieties), India 0.72x. Still open: rice tamed late, sorghum tamed first in India, North America 2x, southern Africa farmed late (14% at 1300), SE Asia 2.75x |
| 2026-12-08 | Iran's river oases (worldgen 1.13.1: Isfahan, the Marvdasht plain, Sistan in `OASES` and SOILS); canals passed on by farmers and herders alike (histsim 0.39.0). Canals needed farming to spread or be kept, so herder-held oases never got them and the Zagros cut the plateau off from Mesopotamia; now `needs=("tillers_or_herders",)`, still found only by farmers by dry irrigable land. Isfahan then knew canals in every seed but still herded: a herder cell weighs farming at its own intensity (0), so watered fields (1.21/km2) lost to herding (1.24) though worked they'd feed ~7.5. Tried and dropped (claude-patches/histsim-oasis-headstart-qanats-dropped.patch): a head start for canal- and qanat-watered dry land (intensity floor like floodplains, `watered_floor` 11), qanats again, and oasis cells herding their unwatered rest (`oasis_full` 0.05). Iran plateau 0.79 -> 0.82 -> 0.91M (HYDE 1.41) while Iraq 4.11 -> 5.05M (1.88), the Zagros 3.36 -> 4.37 (2.02), the world 424 -> 454M (band 392-432), 1.51x -> 1.58x: qanats water ~4% of a plateau cell, and the gains land where canals already overshoot. At 1000 CE (before the Mongols and Anatolia's conquest) kZ fits: Middle East 26.0M vs HYDE 27.3, Iraq 1.24x, W Anatolia 0.85x; HYDE then halves Iraq and W Anatolia by 1300, which the sim does not model. Twelve seeds (0.39.0 + 1.13.1): 1.51x, 8/13, 424M; Middle East 1.01x, Europe 0.96x |
| 2026-12-08 | Iraq and Anatolia traced; worldgen 1.13.2 (winter rain needs mild winters; histsim 0.39.1 pins it). Against raw HYDE (the 1000 CE figures above were rescaled to 1300 targets: raw W Anatolia is flat at 2.85M 1000-1300, Iraq falls 2.69 -> 1.59): before worldgen 1.13.0 (kS) central and eastern Anatolia fit and Iraq fit at 1000 (2.74 vs 2.69); 1.13.0's winter-rain worth added ~2.9M to Anatolia and ~0.9M to Iraq. Winter grain grows through mild wet winters but lies dormant under snow on cold plateaus, so the worth now fades from full at a coldest month of 3 C (`winter_rain_mild_c`) to none at -3 C (`winter_rain_cold_c`): Konya and Ankara keep about half, Kayseri a quarter, Tabriz none; the Levant, Mesopotamia's lowlands and the Maghreb all of it. Twelve seeds: 1.49x, 8/13, 407M; C Anatolia 2.17M (HYDE 2.35), E 2.45 (2.49), W 4.46 (2.91), Iraq 3.67 (1.88), Zagros 2.90 (2.02); Middle East 0.91x, N Africa+Egypt 1.39x. Open: Iraq (and the Nile, 1.6x from 1000 BCE) keep every canal watered whatever happens to the state (the Sawad's canals failed ~900-1300 CE); W Anatolia's sim capacity equals Italy's (ceiling 17.9 vs 18.8, arable 0.73 both) where HYDE has Italy 3x denser (cities and trade vs Turkmen herders). North Africa: the Maghreb fits from ~0 CE (Morocco ~1.5x before), Sahara ~2x, Cyrenaica and Tripolitania barely farm; Egypt's first kingdom ~1000 BCE in a narrow Nile box (Earth 3100; check), Maghreb towns 1,000-2,000 years early |
| 2026-12-08 | Canal upkeep (histsim 0.40.0); states traced; decisive conquest and battle cohesion tried and dropped. `upkeep` layer (0..1) scales the water canals bring to dry land and the ceiling's dry irrigable share: under any state due 1, stateless `canal_upkeep_stateless` 0.5, x raids' share left; a cell taken by another state loses `canal_war_loss` 0.3; falls toward due with half-life `canal_silt_years` 50, climbs with `canal_repair_years` 100. Twelve seeds: 1.49x, 7/13, 410M; Iraq 3.67 -> 3.50M (HYDE 1.88), Khorasan 0.37 -> 0.27 (0.27), N Iran 0.59 -> 0.49 (1.04). Iraq barely moves because its canal land is as stably ruled as North China's (in a kingdom/empire 90% vs 98%, changing hands 16% vs 17% per century). States (regrule.py, statelife.py, warsize.py, regdyn.py): realms last 600-1300 y per region (Earth ~150-300); kingdoms that ended lived a median 390 y and 23% of those alive at 1300 are 1000+ y old; wars nibble borders (median 10 y; defenders of 100+ cells lose 1-3%, none a third); capitals of big states fall only to rivals 5-60x their size (already taken whole); collapses ~1 per state per 2,500-3,000 y after 0 CE, secessions far rarer; cohesion floors from writing+bureaucracy reach collapse_cohesion 0.10. But ruling houses turn over at Earth-like rates (Iraq 17 houses 0-1300, median 212 y; Egypt 145 y; N China 260 y): realms outlive dynasties. The real gap is unification: the largest state holds only ~half of Egypt's or Iraq's people (Earth: nearly all), divided 52-61% of the time (Earth ~5-15%). Tried and dropped (claude-patches/histsim-decisive-conquest-battle-cohesion-dropped.patch): overthrow (capital taken by a state 0.3+ more cohesive with 30%+ of the loser's people: heartland within 400 km to the winner, cohesion 0 so the rest collapses) never fired (0 notable in 12 seeds); with cohesion^1.5 in battle and half weariness while gaining ground, capitals fell to rivals a median 7.4x (was 17x) but only 1 notable overthrow, 1.48x, lifespans unchanged. Open: why the Nile and Mesopotamia never unify |
| 2026-12-09 | Battles, tactics, natural lands and mining (histsim 0.41.0, worldgen 1.13.3). Unity measured (unity.py: share of time one state holds 80%+ of a region's people): nearly every region too divided after 0 CE. Nile rulers almost never fought: war desire is scaled by border length (min(1, border/4)) and the valley's borders are 1-2 cells; equal rivals stalemated. **Peer rivalry**: neighbours of one language family within 1.5x of each other's strength contend for supremacy (`peer_rivalry` 0.5 x temper, border length aside). **Battles** (histsim/battle.py, the one battle model, to be shared with the game's field armies): numbers, quality, commander, morale (cohesion^0.5), horse on open ground, unmatched tactics, the defender's ground, fortune (sd 0.4); the loser loses 15-50% of the field army, the winner ~8% x e^-margin. In each war the main armies meet every ~3 y (`battle_years`) on a front cell; the winner pushes that war's fronts by `battle_momentum` 0.7 (fading over 5 y), armies lost are made good over 12 y, routs bring peace nearer; where the fronts hardly moved the battles set the terms (net margin 1.0 wins, 2.5 crushes: vassal or annexed). **Tactics** (battle.TACTICS): close-order spearmen, chariot warfare, horse archery, heavy cavalry, drilled infantry, combined arms, each needing technologies (horse archery 30% mounted herders, combined arms two others); found in battle (1 in `rarity` battles), +0.4 log strength against an enemy neither using nor adapted to it; the beaten side learns it (copies, or learns to meet it) at 25% a battle, the victor 8%, neighbours in peace over ~400 y; breakaways keep their parent's. Sim first (median, 12 seeds): spearmen -2719 (Earth -2450), chariots -1191 (-1700), horse archery -829 (-850), heavy cavalry -396 (-650), drilled infantry -479 (-350), combined arms -416 (-340); spearmen and drilled infantry are found 20-28 times a seed, so they are seldom a one-state edge (raise rarity). Battles cut Nile stalemates (73 of 118 wars -> 41 of 162) but annexing one of 3-4 valley states unites nothing, and winners 2-5x stronger stopped (peer rivalry ends at 1.5x; conquest desire still x border/4; submission only at 6x). Tried and dropped (claude-patches/histsim-border-gain-river-war-dropped.patch): a border counting in full with 300k people behind it, and fronts on great rivers falling 2x faster: no change either time. **Natural lands** (systems/lands.py): good cells joined across their lowest passes; a pass rising more than `land_relief_m` 500 above the lower side (300 more along a river through desert) parts them; lands over 600k km2 cut at their highest inner pass; under 15k km2 or closed in on under 30% of their edge are none (open country: the North European plain, the steppe). Earth: Iberia, Britain, Ireland, the Po, Anatolia, Mesopotamia, Egypt and Nubia, the Ganges, the North China plain, Sichuan, Korea, the Chao Phraya, Japan in pieces. A ruler holding 40%+ of a land's people wants the rest (`land_claim` 0.5 x share x temper, border length aside); a neighbour living inside it submits at 3x (else 6x). Natural borders: an edge is a barrier by hills, a great river between the two cells (not along both: a border across the Nile is no river line), or a 400 m rise; war desire x (1 - 0.6 x barrier share of the border), +0.2 x temper for a weaker neighbour whose other edges are closed in. **Mining** (systems/mining.py): copper, tin, iron ore, gold, silver and salt must be found; farmers find copper and gold (rate richness x people / find years), smiths' prospectors range 500 km from where copper is worked (5x faster, into herders' land), tin, silver and iron ore are found at 0.05x without them, salt by anyone. Technologies need found ore within reach and trade carries only found ore. Found deposits worked by those who know the craft yield `mines` (gold and silver 2x with coinage), run down over 1,000 y, and make a state up to 15% stronger (`mine_power`); war desire +0.3 x temper for a neighbour's mine within 150 km of the border (2x if it works a metal we use but lack), and peace terms take those mines first. Famous deposits (median first found): Cornish tin -2814 (Earth ~-2200), Nubian gold -3404 (-3500), Sinai copper -3824 (-4500), Laurion -4169 (~-3000), Erzgebirge tin -4054 (~-2000), Cyprus -5489 (~-2500), Afghan tin -1324 (~-3000). Metals: copper -5464 (Earth -5000), bronze -3039 (-3300), chariot -1954 (-2000), iron -1574 (-1200), coinage -179 (-600). worldgen 1.13.3 adds silver at Rio Tinto and in the Taurus (Bolkardag). Also fixed: farming's raid cache could keep 'no raids' when riders came back in the same 50 y with the same count (crashed a run). Twelve seeds at 1300: 1.53x, 7/13, 416M. United 0-1300 (Earth): Egypt 0.22 (0.95), Mesopotamia 0.21-0.46 by run (0.85), Levant 0.44 (0.8), Greece 0.36 (0.8), Iberia 0.33 (0.55), France 0.24 (0.5), England 0.38 (0.45), N China 0.18 (0.55), Yangtze 0.12 (0.6), Ganges 0.20 (0.25), Japan 0.06 (0.6), C Mexico 0.06 (0.15); regional unity on 12 seeds varies ~0.1-0.2 between runs. Open: united spells on the Nile last ~200 y (break-ups); Japan, the Yangtze and the Iran plateau stay divided; Afghan tin is found late |
| 2026-12-09 | Claims and restoration (histsim 0.42.0). systems/claims.py: a cell held 50 y (`claim_hold_years`) by a realm of 150k+ people remembers it, with its size; a later realm replaces that memory only if as big (`claim_replace` 1.0) or after 400 y (`claim_forget_years`), so rump kingdoms do not efface a broken realm. A realm's claim passes to itself, to any state seated in its remembered land (its successors) and to whoever holds its last capital; strength = share of its people the claimant holds (from `claim_from` 0.1) x fading since lost (e-fold 150 y oral, 600 y with writing) x halved for ~100 y after a war lost to the holder. War desire + `claim_war` 0.4 x strength x temper (the larger of this and the natural-land claim); fronts push `claim_front` 0.3 x strength harder; a neighbour living mostly in claimed land submits at 3x; peace terms take claimed land first. An heir seated in a fallen realm holding 80% of its people restores it (+0.15 cohesion; `restorations` table, ~34 per seed). Traced on the Nile (nileclaims.py): the first version forgot claims after 50 y (the rival's own hold replaced them) and every won Nile war ceded 0 cells: a war won in the field (net from battles) gave no land, and a loser whose border districts were half its land or more ceded nothing (true since the peace terms were written: every small state). Now battle-won wars cede like a clear win, and a small loser cedes its districts nearest the winner, up to just under half its land. Twelve seeds at 1300: 1.52x, 7/13, 411M; wars 0-1300 -11% (small states fall sooner); ~30% of wars over a claim. United 0-1300 (Earth), before claims -> now: Egypt 0.22 -> 0.34 (0.95), Mesopotamia 0.21 -> 0.40 (0.85), Levant 0.44 -> 0.70 (0.8), Anatolia 0.13 -> 0.32 (0.6), Greece 0.36 -> 0.64 (0.8), France 0.24 -> 0.35 (0.5), England 0.38 -> 0.59 (0.45), Iran 0.08 -> 0.28 (0.6), C Mexico 0.06 -> 0.18 (0.15); N China 0.19, Yangtze 0.11, Japan 0.08 unmoved (0.55-0.6). Egypt reunites 0.83x per seed after 0 CE, divided spells median 438 y (spells.py). Open: N China, the Yangtze and Japan; Greece too united before 0 CE (0.47 vs 0.10); England slightly over |
| 2026-12-11 | A river spine and granaries hold Egypt; won battles cede land (histsim 0.45.0). Egypt traced (seeds 8, 11, 12): collapses, not wars, broke it (collapse losses 1.0-1.3 of the region against 0.05-0.2 for wars). Its frontier is empty desert, so it gained almost no cohesion (frontier share 0.01-0.07; North China 0.1-0.25) and sat at its institutional floor (~0.27), one famine (up to -0.24 a century), crowding, faith unrest or lost war from the 0.10 collapse line; seed 8's Egypt, bordering other peoples, held near 0.5 and stayed whole. Now (1) a realm whose people live on or beside a great boat river (share from `river_spine_from` 0.6 to 1; the Nile's leading state 1.0, the Ganges 0.71, the Yangtze 0.54) gets up to `floor_river` 0.12 more floor, beyond floor_max; (2) below its floor such a realm recovers `floor_recovery_river` 0.02 of the gap a year (the drift was ~0.004, too slow to outrun famine: with the floor alone cohesion stayed at 0.10-0.20 under a 0.40 floor); the same for all states (`floor_recovery`) over-united Europe (France 0.71, England 0.75), so it stays 0; (3) granaries: famine's cohesion loss x (1 - `granary_writing` 0.25 - `granary_bureaucracy` 0.25). Fix: a war whose battles were won (score >= battle_terms) cedes land when the front also moved its way a little, not only when it did not move at all (won wars had ceded 0/74 districts). Also: travel cost moved to systems/contact.py (shared by technology and farming); foragers within crop_exchange_km of travel may take up farmers' crops and herds (`forager_contact_share`, off: at 0.1-0.5 it fixed the Nile's late farming, latest seed -2499 -> -4099, but made 1300 worse, 1.55x -> 1.64-1.79x, Sub-Saharan Africa 48M -> 77-94M, and left Egypt's unity unchanged). Twelve seeds at 1300: 1.54x, 7/13, 421M; largest realm 18.4% (Earth 20-25%). United (Earth), before -> now: Egypt -2000..0 0.25 -> 0.33 (0.75), 0..1300 0.37 -> 0.56 (0.95), united spells 375 -> 925 y, divided 612 -> 475 y; Mesopotamia 0.60 -> 0.91 (0.85); Italy 0.52 -> 0.36 (0.35); Ganges 0.52 -> 0.38 (0.25); England 0.68 (0.45). Farming arrival across 47 regions: errors follow rainfall (rho -0.45), not distance from a hearth: dry lands late (Iran plateau +5600 y, Levant +1800, Iberia +1750), wet forager lands and the Americas early (Korea, Japan, Finland, E Baltic ~-3700; C Mexico -3650). Open: a divided Egypt still reunites slowly (restoration drive); England over-united; farming too slow in dry lands and too fast beside rich foragers |
| 2026-12-17 | Relay trade and prestige stones (histsim 0.55.0, worldgen 1.20.0). Traced: the Bronze Age began in the Balkans and Central Europe (Erzgebirge tin found ~4500 BCE by Central European smiths, counted near anywhere within tin_reach_km 2000), while Mesopotamia had bronze for 17% of its people at 2500 BCE and Iran 1%; Afghan tin was found in ~1 seed, ~2000 BCE, because ~90% of the people around it are herders and only farmers work copper; no town or route crossed the Iranian plateau before 2000 BCE. Cutting tin_reach_km to 500 alone left Mesopotamia 1% and Egypt 0% at 2000 BCE. Built: worldgen `stones` (lapis, turquoise, carnelian, jade, obsidian; 30 Earth sources; generated worlds: rugged upland and volcanic soil); stones a dear trade good (8, falloff 0.8); relay trade (trade._relay, every trade step): each stone or amber patch with people sends goods hand to hand to every town within relay_stone_km 5000 (km x travel cost; country under relay_density 0.3/km2 costs relay_empty 8x), the paths are corridors (`relay` layer); found copper and tin go relay_metal_km 1000 hand to hand, at relay_corridor 0.25 of the cost along corridors, and count as near (technology needs); people on corridors prospect as copper smiths do; tin_reach_km 2000 -> 500. Bugs found on the way: towns drew only on their nearest stone patch (obsidian hid lapis), and tracing stopped at cells another patch's road had marked. Twelve seeds: Afghan tin found in 8/12 (~4550-3680 BCE); first bronze -3250 (Earth -3300), first in Mesopotamia, Elam, Anatolia or the Caucasus in 5 seeds (before: always the Balkans or China); bronze shares at 2500 BCE Mesopotamia 50%, Iran 14%, Anatolia 74%, Balkans 80%, C Europe 65%, Britain 22%, Egypt 0% (11% at 1500). 1300: 408M, 6/13, 1.49x. Then Melos and Lipari obsidian were found missing (islets are sea at 800 px; their discs touched no land): now on the Argolid and the facing Sicilian shore. Rerun on the adopted code: 414M, 7/13, 1.48x; first bronze -3210, in the Near East or Caucasus in 7/12 seeds; Afghan tin found in 9/12; bronze at 3000 BCE Mesopotamia 29%, Aegean 38%, Anatolia 32%, C Europe 37%; iron -1250. Open: Europe's bronze ~500-700 years early (Erzgebirge found ~4500 BCE); Egypt's ~500 years late (Sinai carries no tin); herders don't work metals |
| 2026-12-17 | Herders work metals (histsim 0.56.0, worldgen 1.21.0). Egypt was ~1500-2500 years behind the Levant in copper (not by 2000 BCE in 5/12 seeds) though Sinai copper was found ~4300 BCE: only farmers could use, keep or pass on copper, so the herders of Sinai and Baluchistan broke the chain, and Egypt, within 1500 km of copper smiths, could not invent it itself. Worldgen 1.21.0 adds deposits that mattered before 1300 (tin: Zeravshan, Brittany, Thai-Burmese belt, Nanling; copper: Sinai, Eastern Desert, Khetri, Anarak, Kerman, Tuscany, Great Orme, Ross Island, Slovak ore mountains, Zhezkazgan, Zhongtiao Shan, Michoacan, Falun; gold: Zimbabwe plateau, Kolar, Colchis, Colombia, Sumatra, Mutsu; silver: Panjshir, Shash-Ilaq, Harz, Sardinia, Taxco); alone it changed little (Egypt 0% copper at 3000 BCE). Copper and bronze now need tillers or herders (Maikop, Sintashta, the Iranian highlands mined and smelted). Also tried: know-how carried along the relay roads (10 km/yr, as from one neighbour): Central Europe 66% bronze at 3000 BCE and first bronze -3480, so dropped. Twelve seeds, herders alone: Egypt reaches 10% copper workers 5000-3400 BCE, the Indus 4600-2700; bronze at 3000 BCE Mesopotamia 38%, Iran 21%, Indus 9%, C Europe 26%, Britain 13%; Egypt 23% at 1500, 54% at 1000; first bronze -3310 (Earth -3300), iron -1460. 1300: 421M, 7/13, 1.51x. Open: C Europe and Britain 70-83% bronze by 2500 BCE (Europe's overfill) |
| 2026-12-18 | Europe's first millennium, the sea as a highway, capitals (histsim 0.57.0). (1) Clear for need: farmers clear forest only as far as their own fields need (km2 per person: hoe 0.015, plough 0.035, heavy plough 0.05) and idle clearings regrow, so Europe stays wooded until people fill it (France 32% cleared at -1000, 76% at 1000); summer-dry woodland (winter rain 0.4-0.7 of the year's) starts up to 60% open, as Mediterranean maquis and evergreen oak burnt and grazed since the Neolithic (without it Italy and Greece fell 35-45%). (2) Soil-bound field methods: the heavy plough needs heavy soil and rotation summer rain; the heavy plough spreads only farm to farm (200-400 years across Europe, never to Anatolia or China). (3) Plague waves as in the AR trial. (4) The sea as a highway: rule by sea from a state's port along the sea lanes (x0.8 of a plain, voyages up to 3000 km; a straight line across land made every coast near and empires immortal); sea fronts within 400 km of sailing as weak borders, wars and landings across them (defender x3), stateless coasts settled from the sea; overseas provinces with no land route fight at half strength; states that touch only by sea never swallow each other whole (submission, annexation in a peace and absorbing a vassal become vassalage) - those three routes, not sea battles, had united Europe (largest state 72% of W+C Europe at 1300); fleets: strength carried by sea = strength x 2 x the share of people on sailing coasts weighted by 2 x seafaring trait (at most 1) x (0.5 + 0.5 treasury fullness). (5) Capitals move to the best site, not the biggest town: weighed at times of change (x4 after a new house, x2 when the seat is under 30% of its pull, x2 when the main threat is over 1000 km away; 5% per check otherwise, 100 years apart), scored on food by water and trade, centrality, nearness to the main threat, defence and the rulers' own people, moving only on a clear margin, costing 10% cohesion. (6) Tribute to the capital x sqrt(cohesion). Tried and dropped: border insecurity cutting fields (no pax to lose among Europe's 30-240 states). Twelve seeds: W+C Europe -1000 21.2M, 0 41.4, 1000 57.2, 1300 59.5 (HYDE 11.2/29.6/31.6/72.3; 69.7 in the score's box); largest state 48% of W+C Europe at 1300 (no sea rule 48%); largest Mediterranean coast share per seed: BCE median ~29%, 0-999 ~43%, 1000-1300 ~28%; Britain-France joined 5/12 at 1300 by 17-59M realms; top city ~560k at 1000 CE. 1300: 396M, 7/13, 1.51x. Open: continental Europe too united (48% vs ~25%), Europe at 1000 too full, Egypt's delta often stateless, India short, Mediterranean towns small |
| 2026-12-19 | Statecraft, kin submission, writing by need, speech under rule, river peoples, crossing gaps (histsim 0.58.0). Northern Europe had writing in 33% at -1500 and bureaucracy in 64% at -500, and W+C Europe's largest realm held 48% at 1300 (Earth ~25%), mostly through whole states submitting (22 a seed, 1000 BCE-1300 CE) against 18 conquests. (1) Statecraft: bureaucracy, provinces, census, post and examinations need a kingdom with towns, and with writing and law they pass only from state to state by neighbours (`tech_state_to_state`), not by distant contact (N Europe writing 3% at -1500, 23% at -500). (2) Kin submission (`submit_kin`): a state submits whole, or a vassal is absorbed, only to rulers of its own language family or a house married into its own; others become vassals. (3) Counting and writing are found where towns, rank and the need of a state are (`tech_admin_keys`, `tech_admin_people`), not by contact^crowd, and mature by local practice (`tech_local_keys`; LAG counting 1500, writing 300): first counting median ~-3350 (Mesopotamia 6/12), writing ~-3050 (Mesopotamia 7/12). (4) Speech under rule (`speech_*`, `court_*`): a cohesive state (cohesion 0.1 -> 0.5) pulls kindred subject speech to its court's (half-life 250 y, x writing, x roads/river/town contact) and other families' over ~600 y (x the rulers' settlers and letters, x a shared faith); sister speeches merge under one state (400 y); rulers under a fifth of their realm take up its main speech over ~150 y (x0.25 when they are the better lettered); a culture's split reach widens with life on great rivers (`culture_river_reach`) and cohesive rule (`culture_rule_reach`), so speech drifts apart when rule fails (Vulgar Latin -> Romance). (5) River peoples: along great rivers peoples' travel costs `culture_river_travel` 0.3, so starting families and cultures follow valleys (the Nile: two families from the start in 4/12 seeds -> ~0; a second comes only with conquest or migration). (6) Crossing gaps: foragers take up crops and herds by contact (`forager_contact_share` 0.3) only where no chain of land the crop grows on links them to its keepers (`forager_contact_gap`); elsewhere the frontier carries farming (in 0.45, contact everywhere fixed the Nile but put Sub-Saharan Africa at 77-94M). Nile farming 20%: -5750..never -> -6000..-3500 (Earth ~-5200); Sahel median -200 -> -850 (Earth -2000). Twelve seeds at 1300: 393M, 5/13, 1.52x (0.57.0: 396M, 7/13, 1.51x); Sub-Saharan Africa 46M (band 31-43), W+C Europe 64M. W+C Europe's largest realm 35-36% at 1000-1300 (3/12 over half). Median largest share at 1000: Mesopotamia 98%, Ganges 96%, N China 73%, Egypt 56-60%, Italy 55%, Mediterranean 25%. Open: Egypt's kingdoms still late in ~3/12 seeds with farming on time (states, not farming); Sub-Saharan Africa high; W+C Europe low at 1300; India short; the Levant's farming ~1500 y late (dry lands) |
| 2026-12-19 | Sub-Saharan Africa traced; narrow valleys, swamps and a green Sahara for herds (histsim 0.59.0, worldgen 1.22.0). Africa's 46M at 1300 (target 37) sat almost all on the Sudanese Nile (12.7M, HYDE 3.0): worldgen gave Nubia, the Gezira and the Sudd floodplain like Egypt's (0.4-0.55 a cell), its 25 km relief blind to valley width and to floods that stand too long to sow. An audit of 38 rivers found floodplains overfilled almost everywhere (50-95% of a river region's people on floodplain cells, HYDE 10-50%): narrow valleys (Nubia 26x HYDE, Blue Nile 13x, Senegal 22x), swamps (Sudd 44x, Pantanal 26x, Apure llanos 48x, Lake Chad's floodplains 31x), Southeast Asia's deltas (Irrawaddy 6.9M vs 1.9, Mekong 6.3 vs 2.0, swamp until the 1850s-1900s; not fixed), while rain-fed plains run thin (the Ganges plain 28.7M vs 60.9, the North China Plain 1.3 vs 9.3, Nigeria 2.8 vs 9.8). (1) Worldgen 1.22: Earth's narrow valleys keep a strip of floodplain (`earth_data.VALLEYS`: the Nubian Nile 0.05-0.15, on the map's own course across the Bayuda; the Blue Nile 0.08; the Senegal 0.15) and great swamps become wetland with little floodplain (`earth_data.SWAMPS`). With these alone Africa fell to 16M: the false Nubian floodplain farmers had been the only road for the Near Eastern package south (Ethiopia 2.1 -> 0.2 species a cell at -2000), as herds never crossed the green Sahara: the early-Holocene monsoon raised capacity but not species suitability (cattle 0.00 in the central Sahara at its peak). (2) `green_sahara_herds`: animals' suitability moves between today's and that under the full monsoon (desert with 150 mm+ as scrub, 300 mm+ as grassland or savanna) by the monsoon's strength, so herders cross ~5000-3500 BCE and follow the drying rains south. (3) Worldgen 1.22: sheep and goats comfortable to a 29 C year, cattle to 28 C (25 and 26: halved in the Sahel, where herds stalled 1,500-2,500 years). Herds (sheep/goats, 20% of peopled cells, median): Nile -4875, central Sahara -3875 (Earth ~-6000; the Levant's farming is late), Ethiopia -3875, western Sahel -2125 (~-2500), Turkana -2750 (~-3000); before: never past the Nile without Nubia's floodplain. Egypt's first kingdom median ~-2750 (11/12 by -2200). Twelve seeds at 1300: 396M, 7/13, 1.50x (0.58.0: 393M, 5/13, 1.52x); Sub-Saharan Africa 45.0M (Sudan 5.5, Ethiopia 5.5, the Zambezi lands 4.7 vs HYDE 1.7, the Guinea coast 2.6 vs 9.3). Open: camels kept from ~-4600 (Earth ~-1000, the Sahara ~0 CE); the Zambezi lands 2.8x; the Guinea coast and Congo thin; Southeast Asia's deltas; rain-fed plains thin against floodplains |
| 2026-12-16 | Inventions by practice and need (histsim 0.54.0). The fixed waits (tech.LAG) become years of experience for the metals and the field methods (plough, manuring, heavy plough, rotation; config tech_local_keys): a place gains a year a year while ~300,000 people within tech_contact_km practise the groundwork (fewer: (people / tech_practice_people)^0.5), places in touch share the best of it, and it halves in tech_practice_fade 300 years where nobody can practise it (collapse, people gone). The field methods mature in each place, no longer on one world clock. Need: the heavy plough on heavy, wet soil, manuring and rotation where farmers keep livestock (tech_need_floor 0.2 elsewhere); iron x3 (tech_iron_tin_need 2) among bronze users with no found tin within tech_own_tin_km 300 km (tin_reach_km 2000 counted almost everyone as having tin). LAG manuring 6000 -> 5000, bronze 1000 -> 600. Twelve seeds, first find (median): bronze -3270 (Earth -3300), iron -1320 (-1200), manuring -1155 (-1000), heavy plough 430 (600; first in Denmark, Hungary, the Baltic rather than India or China), rotation 885 (800, 10/12); no iron in the Americas (1-2 seeds before). 1300: 407M, 7/13, 1.50x (0.53.0: 406M, 6/13, 1.51x); Europe box unchanged (1 CE 54.6M, 1000 CE 78.5M). First try (manuring 6000, bronze 1000, own tin = tin_reach_km) put manuring at -150 and never found rotation. Open: tin by trade (tin's own reach to ~300-500 km, trade carrying it farther, so a broken trade ends bronze and drives iron); Americas bronze early (11/12 seeds, some BCE); writing late (-2595) on the world clock |
| 2026-12-16 | Metals on time (histsim 0.53.0). Europe traced: the W+C Europe box is 2.0-2.2x HYDE from 2000 BCE to 1000 CE (1 CE 51.9M vs 33.0, 1000 CE 75.9 vs 35.8) and flat after, while HYDE is flat 1-1000 CE and doubles by 1300; the forest zone (Polesia, Lithuania, Belarus, S Sweden) is 4-10x HYDE at 1000 CE, 70-90% cleared and worked at intensity 0.9-0.95. Epidemics (one up to 33M dead in Europe) heal within ~200 years. Methods came off Earth's dates: bronze ~2700 BCE (Earth 3300), iron ~650 BCE (1200), so the heavy plough ~1000 CE (600, 10/12 seeds) and rotation ~1100 (800, 6/12), while manuring came ~2400 BCE (~1000). Now LAG iron 3500 -> 3000, bronze 1500 -> 1000, manuring 5000 -> 6000: bronze ~3110 BCE, iron ~1120 BCE, heavy plough ~690 CE (12/12), rotation ~890 CE (10/12), manuring ~1425 BCE. Twelve seeds at 1300: 406M, 6/13, 1.51x (0.52.0: 402M, 6/13, 1.50x); Europe 81.6M; Europe box 1 CE 56.2M, 1000 CE 79.2M, 1300 82.5M: earlier medieval methods fill the land sooner, the shape is unchanged. Tried and dropped: heavy, wet land (`heavy`) half wooded until the heavy plough (`heavy_wood` 0.5): Europe lower at every date (1000 CE 60.3M, 1300 64.5M, out of band), world 384M, 4/13, no medieval boom (the plough reaches N Europe in only 7-8 of 12 seeds by 1300 under the old timing). Open: what holds Europe below capacity 1-1000 CE (recurrent plague waves, the late-antique crisis); the forest zone's land |
| 2026-12-15 | Forest-steppe raids and steppe powers (histsim 0.51.0, 0.52.0; worldgen 1.19.0). (1) 0.51.0: worldgen's `open_land` (the forest-steppe's grass share, all grass at `open_land_full` 0.85 x the rain forest needs) makes temperate forest as open to riders as its grass (`raid_open` = cover 0.25 up to grassland's, never lowering the steppe's own). (2) Europe traced at 1300: the east is 2-5x HYDE (Hungary 25.8/km2 vs 12.5, Kyiv tile 15.6 vs 2.9) while the west is 0.55-0.9x. Not intensity or methods: intensity is 0.9-0.97 everywhere by 500 CE and the plough, iron, heavy plough and rotation reach every tile together; land quality is close to the west's. Tried and dropped: a density threshold for intensifying (land abundance; 4-10/km2 cut the world to 179-330M with no gradient, the east was never sparse); market-limited intensity (freight access to towns doesn't separate west from east); a winter re-breeding cost for autumn-sown grains plus rye bred only where it leads, and forest grazing only as far as cleared (farming reaches Moscow ~4500 BCE instead of ~5050, Estonia ~4200 vs ~5100, but Paris and the Rhineland 400-500 years late, and 1300 unchanged: land fills within ~1,500 years of farming whenever it comes). (3) Steppe probe: zero surges in any seed. Nomad status came only from founding; herder chiefdoms were capped at `hold_chief` 100k but needed 300k for a city-less kingdom; farming empires held the steppe for good. 0.52.0: a state whose people are `nomad_share` 0.5 mounted herders is nomadic (settles when `settle_share` farmers); a nomad chiefdom holds up to `hold_nomad` 1M and is a kingdom at `kingdom_people` with no city; herders on open land (`steppe_open` 0.6) under a farming state, where herding covers `steppe_herd_land` 0.5 of the settled land within `steppe_hold_km` 300, break away as a nomad state (~once per `steppe_breakaway_years` 100); a surging nomad power's riders strike along open land (`invasion_reach_km` 1500 x openness^2), killing `invasion_toll` 0.006 a year of farmers where full and leaving up to `invasion_waste` 0.7 of the farmland waste (a `waste` layer, half-life `invasion_recovery_years` 100). Twelve seeds: surges 0 -> 2-11 per seed (Pontic-Caspian, Kazakh, Mongolia/N China), breakaways 10-36; peak waste Pontic 0.2-0.34, lower Danube ~0.13, Hungary ~0.04, Kyiv 0. 1300: 402M, 6/13, 1.50x (0.51.0: 400M, 6/13, 1.49x); Russia/Ukraine 11.3M (6.2). Densities barely move: the Carpathians stop the riders' reach to Hungary, and the 'Kyiv' tile is mostly Polesia forest. Open: the forest zone (Polesia, Rus) cleared and worked like the Paris basin; invasions through mountain gaps; surges rarer than Earth's (~1 per 600-1000 y per steppe vs ~200) |
| 2026-12-14 | India's rivers (worldgen 1.15.0). Ganges traced: farming reaches it ~3400-3100 BCE (Earth ~3000-2500), HYDE's pre-farming India is modelled; by 1300 the Ganges is within ~15% of HYDE (blended). India's shortfall (68M vs 91M) is the humid east and south (Bengal, Orissa, Tamil Nadu, Karnataka, Kerala, Sri Lanka: 8M vs 23M), all at capacity with low ceilings: poor soil (Orissa, Kerala, Sri Lanka fertility ~0.4), cell-mean slope hiding valley floors (Kerala, Sri Lanka), little rice land. Rivers on the 800 px Earth map: the Western Ghats crest cells holding the Kaveri, Krishna, Godavari and Tungabhadra heads drained west to the sea next door (Kaveri delta 97 m3/s vs ~650); the Godavari spilled west at Bhadrachalam into the Krishna (Godavari delta 28 m3/s vs ~3,500); the Krishna turned south at Kurnool into the Penner. Now: GORGES 'Godavari, Papikonda' and 'Krishna, Srisailam'; new earth_data.RIVER_HEADS paths send the four heads inland (receiver overridden, drain order recomputed: hydrology.drain_order). Deltas: Godavari 2,957, Krishna 582, Kaveri 412 m3/s. Tried and dropped: delta lowlands (under 15 m, beside a big river's lower course) flooding with it: Bengal's flooded low land 40 -> 77%, but the Nile delta became early farmland (Egypt 1.3M at 5000 BCE vs HYDE 0.1), inventions came early (writing -3200, iron -820) and Africa swelled (44 -> 67M at 1300), Bengal barely gained; real delta lowlands were marsh to be drained first. Twelve seeds with the kept fixes: India 63.9M (Andhra 6.0, Tamil Nadu 1.8, Karnataka 1.5; +0.1-0.2 each), world 388M, 1.52x, 6/13; run-to-run noise from a changed map ~10% per region. Global pattern at 1300 (4.5-degree tiles): 268/285 peopled tiles at >= 80% of capacity, so errors are the capacity map's; sim/HYDE falls with HYDE's density (Spearman -0.66: thin lands overfull, dense cores under), rises with floodplain (+0.41) and canal water (+0.43), falls with slope (-0.48). Over: Indus 3.7-4.5x, Sudanese Nile 5-7x, inner Yangtze 2-3x, mainland SE Asia; under: central Mexico, N China plain (0.3-0.45x), Yoruba/Benin, south India. SE Asia: ceilings already lower than the Ganges' (9-26 vs 35), but fill ~1 and intensity 0.9-1.0 everywhere, hills included (Shan, Laos, Khorat 3-4x HYDE), Burma dry zone 6.6x; nothing holds a land below its capacity for long (Reid: ~5.5/km2 in 1600, from captive-taking war, hill disease, extensive farming on plentiful land). Open: that mechanism; delta marsh; south India soils |
| 2026-12-13 | Paddies built by their farmers (histsim 0.50.0). Yangtze traced: early paddy rice got irrigated-land yields from the start (ceiling 19-21 at 2000 BCE via irrigated_early 0.5 x 25.5 x paddy 1.5, twice France's), intensity ~0.85, fill ~0.99, so the Lower and Middle Yangtze fed 14-19/km2 vs HYDE 3-5. Clearing every forest type (temperate and tropical rainforest too) barely moved the Yangtze and halved Java and W Africa by 1300; rejected. Now (`paddy_works`): a `paddies` layer, the share of level rice land built into bunded paddies, starts at `paddy_open` 0.15 (wet margins) and grows by `paddy_build_rate` 5e-5 x farmers per km2 of what is unbuilt (x `paddy_build_iron` 3 with iron), where rice farmers know canals; unfarmed paddies go back toward paddy_open (half-life `paddy_decay_years` 150). Paddy water, the paddy bonus and paddies' soil keeping count only on the built share. Twelve seeds vs 0.49.0: Yangtze/S China 3000 BCE 5.5 -> 2.5M (HYDE 3.4), 2000 BCE 11.1 -> 6.5 (5.6), 1000 BCE 23.4 -> 15.5 (5.7); Japan 1000 BCE 1.27 -> 0.94 (0.19); costs: N China 2000 BCE 2.8 -> 2.1 (4.6), Ganges 1.5 -> 1.15 (10.0), Indus 2.1 -> 1.8 (2.75). First kingdom Mesopotamia on 9/12 seeds (was Yangtze 8/12); kingdoms by 2000 BCE median 29 -> 15. 1300: 1.51x, 6/13, 409M (Andes 1.69 -> 1.82x, out of band: noise); SE Asia still 2.9x (paddies fully built by then). Unity rms -2000..0 0.202, 0..1300 0.232 (Iran, Japan unite less); largest realm at 1300 16%. Open: Yangtze 2.7x at 1000 BCE (rain-fed rice intensity); Yunnan/Guizhou karst counted gentle (worldgen relief); SE Asia at 1300 |
| 2026-12-13 | Forest cleared by its farmers (histsim 0.49.0). Humid lands traced: before 2000 BCE people sat at 0.87-1.0 of capacity everywhere, and capacity was the excess (France 7/km2 at 3000 BCE, 11 at 2000 BCE vs HYDE 0.7 and 1.7; only 2.4x more by 1300 vs HYDE's 17x): intensity reached 0.6-0.9 within ~2,000 years of farming (time scale 1500 y x up to 3x density push x 2 neighbours x 2 states), and temperate forest counted as fields at once. The 2026-12-03 clearing trials failed because clearing came by time or with intensity (not with people), river bottoms counted as open, and only cool forest (<12 C) was covered. Now (`forest_clearing`): in temperate and boreal forest a `cleared` layer starts at `forest_open` 0.15 (floodplains as far as they flood) and grows by `forest_clear_rate` 5e-5 x farmers per km2 of what is still wooded (x `forest_clear_iron` 3 with iron), regrowing toward forest_open with half-life `forest_regrow_years` 150 where unfarmed; intensity counts only on the cleared share (forest fallow farms the whole forest at the base density). Cutting farmland itself instead collapsed the hearths (N China 1.2M vs HYDE 4.6 at 2000 BCE, Mesoamerica a third). Twelve seeds vs 0.48.0: 2000 BCE France 5.5 -> 2.6M (HYDE 1.1), Italy 3.2 -> 1.6 (1.2), C Europe 5.5 -> 3.6 (1.2), Britain 2.0 -> 0.9 (0.08), Greece/Balkans 2.7 -> 1.7 (1.5), Yangtze 17.3 -> 11.1 (5.6), N China 6.1 -> 2.8 (4.6); kingdoms by 2000 BCE median 55 -> 29 (Greece 6 -> 2 of 12 seeds, France 6 -> 3, Italy 4 -> 1), Egypt's first ~2200 -> ~2700 BCE. 1300: 1.49x, 7/13, 405M; Europe 71.4M (France 16.5, Germany 10.4, Italy 8.1), Scandinavia 5.7 -> 4.6, Baltic 5.0 -> 4.3, N Russia 4.0 -> 3.2. Unity rms -2000..0 0.199, 0..1300 0.219 (noise ~0.1-0.2 per region). Open: Yangtze still ~2x early (rainforest and paddy land not covered); Mesoamerica thinner (7.0M at 1300, 0.36x); N China 2x by 1000 BCE |
| 2026-12-13 | Chiefdom tiers, winter-flood and canal water, frontier farming methods, rain response, fallen empires (histsim 0.48.0, worldgen 1.14.0). (1) Chiefdoms in tiers: a chief rules within `chief_reach_km` 50, a paramount within `chief_paramount_km` 160; seats remembered `seat_memory_years` 300; unlettered reach grows at `reach_growth_unlettered` 0.5. Kingdoms by three tiers of centres among ranked people built but off (`kingdom_tiers`). (2) Water: flood-recession farming in dry land needs a mild winter (`flood_winter_none_c` 2 -> `flood_winter_full_c` 8 C); village canals scale with aridity (`village_canal_full_aridity` 0.25, `village_canal_none_aridity` 0.75). (3) Europe traced: at 1300 herding shares had doubled in Poland (28 -> 56%), Hungary, the Balkans, Romania and Germany and stayed frozen from 2000 BCE, because farming methods (intensity) only built on farmed land, so herders' land was judged at the first farmers' methods for ever. Now (`frontier_methods`) herders' land is judged at what settlers from within `intensity_reach_km` would bring (`intensity_borrow` x the best methods there), held back where raids fall (raid share / `raid_burden`): the Wild Fields stay pasture. Without the raid gate herders vanished from the steppe (Russia/Ukraine 19.6M vs HYDE 6.2). (4) The core traced: France filled only 0.74-0.86 of its capacity, crashing every few centuries in rain swings of 0.6-1.4x (sd of 30-year means 0.15-0.18 in France, Germany and Italy; Earth's England stays within ~5%). worldgen: each cell's rain swing is set by dryness, sd of log rain `RAIN_SWING_HUMID` 0.05 to `RAIN_SWING_ARID` 0.18 at wetness `RAIN_SWING_ARID_AT` 0.3 (Paris 0.88-1.09x, Baghdad and the Sahel ~0.7-1.35x). histsim: harvests follow `rain_response_humid` 0.33 of a rain swing where rain is ample, all of it from aridity `rain_response_none_aridity` 1.2 to `rain_response_full_aridity` 0.5. (5) An empire whose realm (own people and vassals) falls below `empire_min_people` x `empire_keep` drops to a kingdom (or chiefdom) at once, not at the next 25-year review. Twelve seeds at 1300: Europe 64.5 -> 75.8M (in band), France 14.3 -> 17.4 (HYDE 18.4), Germany 8.1 -> 10.8 (12.0), Italy 7.2 -> 8.7 (12.8), Poland 2.6 -> 3.4 (4.7); overshoots Balkans 7.9 (5.4), Hungary 4.3 (3.4), Scandinavia 5.7 (2.1), Baltic 5.0 (1.2); 7/13 in band, 1.53x, 427M. Unity rms -2000..0 0.216, 0..1300 0.192; largest realm 19.4%. Open: humid lands fill early (Yangtze 17.3M at 2000 BCE vs 5.6; France 5.5 vs 1.1); European kingdoms before 2000 BCE in half the seeds; Egypt's first kingdom ~2200 BCE (was ~3500); dry hearths late, Mehrgarh never farms; Italy lacks Po irrigation; northern forests overfilled |
| 2026-12-11 | Richer peace terms, a treasury, breakable truces and reputation (histsim 0.47.0). (1) Treasury: states save `treasury_save` 0.1 of revenue (taxable people x coinage/bureaucracy x tolls x mines), up to `treasury_cap_years` 3, spend `treasury_war_cost` 0.3 a year at war; a full treasury lifts strength and army refill, an empty one adds war weariness and costs cohesion. (2) Wars carry an aim (conquest, rivalry, claim, border, mines, money) and end in terms: indemnities (paid over `indemnity_years`, power moves payer -> receiver), tribute from distant or more populous losers and to nomads, overseas provinces for mine/claim aims; refusing to pay (power ratio > 1.5) ends the truce, leaves a debt that is a cause for war and costs reputation. Forced alliances and trade rights built but off (forced alliances blocked unification: Egypt divided spells 775 y). (3) Truces can be broken: under a truce war desire x `truce_restraint` 0.2, x `truce_new_ruler` 2 after a new ruler, x the change in power ratio since the truce (>= 1, uncapped), x faith (1.5 differ, 0.5 shared), x low reputation of the other side; capped at 1; never while paying the other. Breaking costs cohesion 0.05 and reputation 0.3 and the defender fights with +0.1 morale. Reputation decays with a 50-year half-life and makes alliances harder (both sides) and coalitions easier to form against the state. Truce lengths that follow the peace (`truce_terms`) built but off: short draw truces gave quick rematches and worse unity. Twelve seeds, unbreakable (TP2) -> breakable (B1): truces broken 0 -> 44.8/seed (14% of wars); wars 3218 -> 3776; rematches within 30 y 0 -> 21%, median gap 125 -> 80 y; unity rms 0..1300 0.206 -> 0.156 (0.171 at 0.46.0), -2000..0 0.241 -> 0.240; Anatolia 0.24 -> 0.54 (0.60), Japan 0.09 -> 0.24 (0.60), Italy 0.51 -> 0.37 (0.35), France 0.60 -> 0.49 (0.50); Egypt 0..1300 0.68 -> 0.60 (0.95, se ~0.10); largest realm at 1300 19.3% -> 14.9%; 1300 HYDE 1.54x, 6/13, 430M. Indemnities 59/seed (most paid), tribute rare (1.2/seed). Open: tribute rare; England over-united; Japan under-united; the early Nile rarely unites |
| 2026-12-11 | A once-united land claims to be whole again (histsim 0.46.0). A divided Egypt traced (seeds 11, 13, 16, 17): restore claims were > 0 in only 0-18% of decisions between Nile states, because each rival kingdom's land remembered only itself; war desire median 0.04-0.12, about 1-2% chance per decision; wars ceded little. Now (1) a natural land held >= `unity_share` 0.8 by one state for `unity_hold_years` 50 is remembered as united (the year it was); (2) a state seated in a united land and holding >= `unity_claim_from` 0.2 of it claims the rest, strength = its share x exp(-age / `unity_fade_years` 300, or `unity_fade_written_years` 1500 with writing) x memory, fed into the restore claim; (3) a war under that claim that is not decisive but takes >= `unity_vassal_share` 0.1 makes the loser a vassal when its capital is in the land, a decisive one cedes all of the loser's land there, and such vassals integrate `unity_integrate` 2x faster. Claims alone (1-2) did less (Egypt 0..1300 0.67, divided spells 325 y). Twelve seeds at 1300: 1.55x, 7/13, 425M (unchanged); largest realm 17.1%; wars 0..1300 about the same (1800 vs 1862 over 6 seeds). United (Earth), before -> now: Egypt -2000..0 0.33 -> 0.42 (0.75), 0..1300 0.56 -> 0.78 (0.95), divided spells 475 -> 150 y; England 0.68 -> 0.59 (0.45); Iran 0.69 -> 0.77 (0.60); France 0.47 -> 0.63 (0.50); Anatolia 0.56 -> 0.39 (0.60); Levant 0.87 -> 0.62 (0.80); rms error over 16 regions about the same (0.174 -> 0.171). Open: the early Nile rarely unites in the first place; England over-united; farming too slow in dry lands and too fast beside rich foragers |
| 2026-12-10 | Knowledge crosses short gaps; metalworking matures in each place (histsim 0.44.0). Egypt traced: writing reached the Nile late (half its people by a median 1250 BCE; Earth ~3200) because spread needed a chain of cells able to use it, and the townless Sinai broke it, while Egypt sat inside the 1500 km no-reinvention radius of Mesopotamia. Now (1) a cell also learns from anyone within `tech_contact_km` (300) of travel over land (biome and slope costs as for armies, deserts at `tech_desert_travel` 1.5, great rivers by boat), at `tech_far_weight` 0.25 of a neighbour's pull; a flat 300 km version spread iron through the Americas' jungles (100% of their people by 1300); (2) for ideas (`tech_cutoff_groups` = rule: counting, writing, bureaucracy...), a people within tech_independent_km of a knower but not linked to one by a chain of able places with gaps under tech_contact_km may invent it itself (Egypt's writing beside Sumer's); (3) metalworking (`tech_local_lag_groups` = metals) matures in each place: tech.LAG counts from when a place first could find it, its clock shared with able places within tech_contact_km (was one world clock from the first place anywhere, so isolated Mexico went copper -> bronze -> iron with no apprenticeship and spread iron over Panama to the Andes). A per-place clock for every technology delayed Near East writing ~700 years, so ideas keep the world clock. Twelve seeds at 1300: 1.57x, 6/13, 428M. Nile writing median 2400 BCE (was 1250), counting 3000 BCE. Americas: iron invented in 1/12 seeds (was 8/12), 8% of people at 1300 (one seed); copper and bronze still ~1/3 and too early (Mexico copper before 2000 BCE, Earth West Mexico ~600 CE). First dates (Earth): bronze -3339 (-3300), iron -1459 (-1200), coinage -494 (-600), chariot -2154 (-2000). Egypt united 0-1300 0.16 (0.95): across variants 0.16-0.47 with no link to writing's date, so late writing was not what kept Egypt divided. Open: Egypt's unity; Andes+S America ~2x HYDE; early American copper |
| 2026-12-10 | A collapsing empire keeps its heartland (histsim 0.43.0). North China and the Yangtze traced (regiontrace.py, seed 10): both were united (one empire held 86-97% of North China ~1100-900 BCE, another 71% ~1000 CE; the Yangtze 69% 700-1000 CE), but collapse took the leaders' land far more than war (shares of the region lost, summed: North China 3.2 to collapses vs 1.4 to wars, the Yangtze 2.3 vs 1.3): a collapsing empire broke into 2-8 states and kept only the smallest piece, and its heirs then rarely fought (17 and 25 wars between the regions' states in 3,300 years; 25-39% of pairs allied or vassal, 17-20% under truce; claims a median 0.13-0.18, each heir holding a small share). Now the old state keeps the land nearest its capital (by travel) up to `collapse_keep` 0.45 of its people; provinces cut off from it (overseas, beyond others' land) are not heartland; the rest splits into 1-4 successors (`collapse_cells_per_successor` 60, was 30; `collapse_max_successors` 4), seated at great towns far from the capital and each other. Twelve seeds at 1300: 1.54x, 7/13, 422M; wars 0-1300 ~-25% (fewer small states); largest realm 13.4% of the world (was 11%; Earth 20-25%). United 0-1300 (Earth), 0.42.0 -> now: N China 0.19 -> 0.36 (0.55; reunites ~1x per seed, divided spells median 288 y, was 625), Yangtze 0.11 -> 0.27 (0.6; divided 475 y, was 1275), Iran 0.28 -> 0.37 (0.6), Levant 0.70 -> 0.75 (0.8), Mesopotamia 0.40 (0.85), Egypt 0.34 -> 0.26 (0.95; within run-to-run noise ~0.1), England 0.59 -> 0.52 (0.45), Ganges 0.26 (0.25), C Mexico 0.20 (0.15), Japan 0.10 (0.6). Open: Egypt; Japan; before 0 CE Greece 0.46 (0.10), the Levant 0.35 (0.20) and England 0.21 (0.00) too united |
| 2026-12-06 | Dry hearths traced; towns follow ranking, faster farmers, rivers lose water, boats (histsim 0.33.0, worldgen 1.11.0). Egypt, the Indus and Iran started towns and kingdoms late: towns waited on a farming-age clock (`town_delay_years` 2000, then `town_ramp_years` 3000), so farmers who arrived with a mature package (Egypt ~3700 BCE, the Indus ~3600 in seed 7) had no towns for ~1,500 years though food reached their centres; and land filled slowly (`farmer_growth` 0.004: ~1,300 years from forager density to full). Built: (A) towns' complexity follows social ranking (`town_rank_from` 0.15 to `town_rank_full` 0.75; the clock and `town_circumscription_sooner` gone; ranking already carries crowding, grain that keeps, hemmed-in land, trade and settlers' ranks); (B) `farmer_growth` 0.008 (Neolithic frontiers; recovery after plague). Seeds 7-12: A alone barely moved Egypt (ranking waits on filling); A+B put Egypt's town/city/kingdom at -3750/-3450/-3000 (Earth -4000/-3500/-3100) and the Indus at -3500/-3200/-2700, but the world at 1300 rose 399 -> 492M and secondary regions' kingdoms came 1,500-2,500 years early. Traced: deaths are small (~0.3-0.6 per 1,000 a year); slow growth had held the heartlands at ~0.8 of what their land fed (China 0.80, Europe 0.82), and faster growth reaches the intensification threshold sooner in the periphery (Sub-Saharan Africa intensity 0.28 -> 0.44). So the method rungs x0.8 (`plough_rung` 2.0, `manuring_rung` 2.0, `iron_rung` 1.6, `heavy_plough_rung` 2.4, `rotation_rung` 2.4) and `irrigated_ceiling` 25.5: 435M, 8/13, 1.55x. Africa's remaining excess (~18 of 21M) was on floodplains (Sudan's Nile 7.9M vs HYDE 0.5M, Senegal and the inner Niger, Lake Chad, the Zambezi, the Logone): worldgen's savanna rivers ran 2-5x their gauges (the Nile at Aswan 3.1x, the White Nile 4.8x, the Senegal 3.4x, the Zambezi 2.8x; humid rivers ~1x). Worldgen 1.11: rivers lose what evaporates from their flooded land and lakes beyond the rain (28 gauges 1.80 -> 1.69x; the Niger and Indus ~1x, the Nile 1.6x). Tried and dropped: a deeper soil store and higher evaporation (cut the humid and monsoon rivers too: 2.0-3.6x), wider flooding on the flattest land (White Nile 3.6 -> 3.4x, the Indus to 0.5x). Twelve seeds, 1.10.2 -> 1.11: Sub-Saharan Africa 57 -> 49M, N Africa+Egypt 12.9 -> 10.3M (Egypt 8.3 -> 6.0M), the Indus 18 -> 14M, but India 80.6 -> 70.1M and the Middle East 14.0 -> 11.9M, and Egypt's kingdom -2762 -> -1737: chiefdoms of 1-2 cells while ~1M stayed stateless, as the Nile's desert cells cost states 3x a plain. Built: great rivers are highways (`river_travel` 0.5 where a river over `river_travel_flow` 1,000 m3/s runs): Egypt's kingdom -2462 (city -3350), Mesopotamia -3937, the Indus -2100. Twelve seeds at 1300: 1.55x, 7/13, 395M (India 0.77x, the Middle East 0.73x, Sub-Saharan Africa 1.28x, N Africa+Egypt 1.12x). Still open: farming reaches the Fertile Crescent 1,000-2,500 years late (`taming_lag`) and the Nile late in some seeds (~3400 BCE); the Ganges, south China, the Yangtze and Greece form kingdoms 1,000-2,500 years early; the Senegal and Zambezi basins are 2-2.7x too big on the 800-px map; India and the Middle East short |
| 2026-12-06 | India traced; warm-winter rice and tanks (histsim 0.32.1). India is 0.78x at 1300 (71M vs 91M) and short mostly in the south: Tamil Nadu 7.5/km2 vs HYDE 47.5, Kerala 3.9 vs 37.8, Karnataka 6.3 vs 21.6, Sri Lanka 1.9 vs 9.3 (short since 2000 BCE), west Bengal 0.38x, Orissa 0.46x, the Deccan and Ganges ~0.75-0.8x; Sindh 9x and Punjab 1.8x over (floodplain paddies with canals and double crops, as in the Burma dry zone). The south is at its intensity ceiling (6-12x vs Japan 25): the summer-dry rice cut read the warm northeast monsoon of Tamil Nadu, Kerala and Sri Lanka as Mediterranean winter rain (rice suitability -16 to -43%), no river there counts as irrigable and tanks were missing. Built: the rice cut only where the rainy season is cool (`rice_warm_winter_c` 20, `rice_warm_winter_span` 6, by coldest month); tanks water level paddies up to `tank_share` 0.65 where rain exceeds `tank_rain_mm` 500 and the driest month is under `tank_dry_mm` 60. Seeds 7-12: small: Tamil Nadu 7.5 -> 8.4/km2, Sri Lanka 1.9 -> 3.2, Karnataka and Kerala unchanged; India 0.78 -> 0.76x (noise); 1300 1.55x, 6/13 -> 1.53x, 7/13, 395M. Probe (seed 7): the south's ceiling is held by land quality (fertility 0.34-0.50 from worldgen's tropical leaching: quality 0.4-0.7 vs Japan 1.08), little level land (0.54-0.79) and low native rice suitability (Karnataka 0.41). Then worldgen 1.10.2: south India's red soils middling (Tamil Nadu 0.60, the Karnataka plateau 0.58, Sri Lanka's dry zone 0.55) and the Kaveri, Krishna and Godavari deltas alluvial (0.80) in Earth's soil regions: Tamil Nadu fertility 0.50 -> 0.56; seeds 7-12 Tamil Nadu 8.4 -> 11.4/km2, Sri Lanka 3.2 -> 4.5, Karnataka 6.3 -> 6.8, India 0.76 -> 0.79x; 1300 1.56x, 5/13, 400M (Andes+S America 1.50 -> 1.75x and Egypt 1.32 -> 1.37x by seed noise). Still open: the south still ~4x below HYDE (little level land, Kerala's laterite), west Bengal's missing Hooghly floodplain (297 m3/s, under worldgen's 300 threshold), the Indus floodplain overshoot |
| 2026-12-06 | Markets drain marshes (histsim 0.32.0, continued). With crowding alone, marsh drained early and everywhere (seed 7: the Hungarian plain 0.52 and the Pripet marshes 0.48 drained by 1000 BCE, the Mekong delta 0.48 by 1300 with no town near). Now crowded villages drain only a marsh's edges (`drain_village` 0.3 over `drain_years` 3000); the rest is drained for markets: settlements expose `grain_pull`, each farm's share of food reaching its town x the larger of the town's shortfall and the share of its spare grain cities bought, and farming drains toward all of the marsh at that pull over `drain_market_years` 1500 (x2 under a kingdom or empire); beyond the village share, marsh no market wants slips back over `drain_decay_years`. Seeds 7-12 against crowding-only draining at 6000 years: SE Asia mainland 2.70 -> 2.42x (lower in 5 of 6 seeds; Mekong delta 22.6 -> 19.4/km2, Irrawaddy delta 14.7 -> 11.8, Chao Phraya delta 41.6 -> 37.7); India 0.85 -> 0.78x (east Bengal and the middle Ganges a little thinner); the lower Yangtze unchanged (~56/km2, HYDE 35: its cities are short of food, so it drains); 1300 1.48x, 9/13, 394M -> 1.55x, 6/13, 386M, mostly Russia 2.84 -> 3.54x, which is the Pontic steppe's two outcomes (Russia per seed 15/33/15/20/12/9M -> 12/30/35/10/32/12M). Still open: the Yangtze and the mainland's towns grow and go hungry too early, so markets pull there by 500-1000 CE |
| 2026-12-06 | Marshes drained over time (histsim 0.32.0, worldgen 1.10.1). Digging past 0.31.1: the rice lands' excess is on river floodplain cells (mainland Southeast Asia 4-15x HYDE there, near HYDE off them; floodplains along the Indus, middle Yangtze, Niger and Volga 3-16x, while the land between rivers is mostly thin). Rice farmers counted marsh as farmland at once (worldgen's x(1 - 0.6 wetland) cut undone); a bound test without that (seeds 7-12) took mainland SE Asia 3.25 -> 1.98x and the lower Yangtze to HYDE, but Bengal to 6.5/km2 (HYDE 49) and the world to 349M. Bengal's crash was mostly worldgen: the Indo-Gangetic alluvium disc stopped short of the lower Ganges, so west Bengal's alluvium read as leached tropical soil (fertility 0.40); worldgen 1.10.1 adds the lower Ganges and Bengal delta (fertility 0.65, arable 0.62), Bengal 24 -> 35/km2. Built: a `drained` layer, the share of a cell's marsh made fields; farmers' arable counts the marsh cut undone as far as drained (rice farmers at least `drain_rice` 0.3); it rises under crowding over `drain_years` 6000, x(1 + `drain_works` 1.0) under a kingdom or empire, and slips back (`drain_decay_years` 300) where people are well below what the land feeds. Seeds 7-12 (all on worldgen 1.10.1): worldgen alone 1.49x, 7/13, 379M, SE Asia mainland 3.18x; draining at 3000 years 1.56x, 7/13, 411M (2.87x; N Africa+Egypt 1.43x, Russia 3.27x as other farmers drained too); at 6000 years 1.48x, 9/13, 394M (2.70x; Egypt 1.40x, Russia 2.84x); 6000 years for rice farmers only 1.47x, 7/13, 377M (2.68x; Egypt 1.08x). The lower Yangtze still drains fully by 1300 (~52/km2, HYDE 35). Still open: the Burma dry zone (~5x) and the Chao Phraya (~3.7x), floodplains that are not marsh; rice arriving on the mainland ~1,600-2,000 years early |
| 2026-12-05 | Rice lands traced; paddy share and dry-season second crops (histsim 0.31.1). Mainland Southeast Asia is ~3.4x HYDE at 1300 (Burma, the Chao Phraya, Cambodia, the Mekong 3-7x; 5-12x at 0 CE) and Korea, Japan and the Yangtze 5-20x before 0 CE. Probes (seeds 7-8): unintensified land feeds ~1/km2 everywhere; the gap is the intensity ceiling (40-70x on the mainland's floodplain paddies, as high as the Ganges) and people fill it (80-110%, intensity 0.8-0.98 by 0 CE). No single water source carries it (flood, canals and stream-fed paddies overlap); rain-fed alone the mainland would still feed 2-3x HYDE. Soil stayed 1.00 in every rice land, even the Laos hills: a cell whose farmers knew rice and canals counted wholly as paddy, and pigs counted as manure in the tropics. Built: only the level share where rice grows well is paddy (keeps its soil; worn soil lowers only the dry fields' ceiling); manure keeps `manure_hot_wet` 0.75 less in hot, wet country; double cropping needs dry-season water, rain in the driest month (full at `second_crop_rain_mm` 50) or canals, not a monsoon flood or bund-held rain. Seeds 7-12: Laos and Lingnan soil ~0.65; densities 1-9% lower; SE Asia mainland 3.40 -> 3.25x; 1300 1.51x, 7/13, 394M -> 1.50x, 8/13, 392M. Also found: rice reaches the mainland ~1,600-2,000 years early, Korea ~2,200, Japan ~4,400; iron's arrival swings ~1,800 years by seed (rarity 60); the Yangtze's ~2850 BCE kingdom fits Liangzhu. Still open: the mainland's bigger cause |
| 2026-12-05 | Early hearths fed (histsim 0.31.0, with the food model). Traced the late western hearths (seeds 7 and 10, probes in the settlement step): Mesopotamia's farmers sent ~131k people's food to towns by 3000 BCE, yet the town with most reason to grow (35k) had food for 900, because every small chiefdom's capital and every old town claimed nearby farms and ate nothing, and collection stayed at 0.2 though Mesopotamia ranked highest (0.66-0.77). Egypt and the Indus farmed ~2,000-3,000 years late: forage counted rich river and coastal fish (doubled with fish_density 1.0) but crop potential did not, though farmers fish the same water. Built: collection also rises with social ranking (`collect_rank` 0.5: temples and chiefs before states); only central places and capitals of states of 50,000+ take farms' food; crop potential in the welcome ratio counts the farmers' fish. Earth, seeds 7-12, median first kingdom before -> after: Mesopotamia ~1700 -> ~2825 BCE (Earth ~3100), Egypt ~750 -> ~1875 (3100), Anatolia ~500 -> ~1200 (1700), Greece ~900 -> ~1300 (2000), Italy ~600 CE -> ~300 BCE (750 BCE), Yangtze ~3000 -> ~2850 (1000); 1300 1.62x, 5/13, 356M -> 1.51x, 7/13, 394M (Indonesia 0.35 -> 0.74x, Japan+Korea 0.78 -> 0.94x; SE Asia mainland 2.8 -> 3.4x, Russia 2.3 -> 3.05x); cities of 100,000+ at 1300 40-45 in seeds 7 and 10. Tried: the town fix alone (Mesopotamia ~3250 BCE but Egypt ~475 BCE; 1300 1.57x, 364M). Still open: Egypt ~1,200 years late, Levant towns ~1150 BCE (Earth ~9000), Yangtze kingdoms ~1,850 early, no Andes cities, SE Asia and Russia too dense |
| 2026-12-05 | Cities fed by food (histsim 0.31.0; plan in section 5, 'Food supply and cities', steps 1-3). Cities were capped by `feed_limit` (20,000 x water x six technologies x trade), which topped out at 682,344: five cities sat at 665-681k by 1000 CE in every seed, 70-79 cities of 100,000+ at 1300. Now farmers' surplus (`surplus_share` 0.06, up to 0.18 intensive) goes to the town each farm reaches most cheaply on a freight graph (sea : river : land ~1 : 5 : 30-50, `grain_reach` 100); a place gathers `collect_base` 0.2 of it, rising toward all with a state, writing, officials and coinage (added while building: without it a Yangtze town reached 250k by 2000 BCE); capitals take `tribute` 0.3 x cohesion of their towns' food along the chain of towns; cities of 40,000+ short of food buy spare grain the same way (`buy_market`). Capitals are fed wherever they sit (many large states' capitals were in cells that weren't towns and stayed at 0). Earth, seeds 7-12 (fish 1.0 before -> after): largest city 500 BCE ~370k -> 173-350k (Earth ~200k), 1300 680k (five tied) -> 527-698k with a falling top (0.4-1M); cities of 100,000+ at 1300 56-80 -> 22-35 (~25-40); urban share 10.3% -> 7.1%; 1300 1.51x, 8/13 -> 1.62x, 5/13, 377 -> 366M (India 0.81x, Middle East 0.68x, Mesoamerica just out). Tried: surplus 0.10-0.25 with reach 150 (1300 top 0.74-1.13M, 53-65 cities of 100,000+). The great cities are on the Yangtze, Ganges and Indus; none in the Mediterranean or Middle East because no large state forms there (a state-formation gap). Run time unchanged (three seeds each, saved: 785-800s against 771-799s). Step 4 built too: a place with more people than food empties toward it over `starve_years` 25 (hunger and flight), and a city of 100,000+ that loses half its food is chronicled (1-2 a run). It lowers cities further (1300 top 339-528k, 18-42 of 100,000+; 1300 1.62x, 5/13, 356M) and makes early states later: median first kingdom, seeds 7-12, before the food model -> now: Mesopotamia ~3600 -> ~1700 BCE (Earth ~3100), Egypt ~750 -> ~750 (3100), Indus ~1300 -> ~1200 (2600), Italy ~600 CE (750 BCE); Mesoamerica and the Andes have no city; the Yangtze still ~3000 BCE (~1000). Not yet: replacing the `grain` trade good |
| 2026-12-05 | Seaborne pioneers sail to open coast (histsim 0.30.1). Traced Iberia (~2,000 years late after 0.30.0): few boats reached the western Mediterranean (each coastal frontier cell sent one every ~330 years, and most jumps landed on coast already farmed: worldwide only ~10% of coast was open for wheat), so farming went along coasts at land speed (~1.5 km a year; the Cardial farmers ~5). Now a boat picks only open coast (people, the species grows, not kept yet), and `sea_pioneer_rate` is 0.01. Earth seeds 7-12, 0.30.0 -> 0.30.1: Provence 4330 -> 4748 BCE (Earth 5800), Valencia 3218 -> 4084 (5600), Lisbon 3088 -> 3644 (5400), N Morocco 2808 -> 3814 (5300), Java 868 -> 1451 (1500), Cape York never; 1300 1.60x -> 1.54x, 9/13 -> 8/13. Still ~1,000-1,500 years late in the west, mostly because farming reaches Greece and Italy a few centuries late; more boats give less (3.3x the rate bought ~400 years). Japan ~3,000 years early (thin foragers) |
| 2026-12-05 | Seaborne pioneers (histsim 0.30.0). Mediterranean coasts waited 2,000-2,800 years beside farmers across short seas (Apulia, Tunisia), because pioneers stayed on their own land mass and boat colonists reached only islands. Now coastal frontier cells send pioneers by boat to good coast 50-300 km away on any land mass (`sea_pioneer_rate` 0.003, `sea_pioneer_km`), welcomed as land pioneers are, with the floor (`sea_pioneer_floor` 0.12) only where their crop or herd would feed at least as many as foraging: herders land first on the Mediterranean coasts and crops follow. Tried: the full floor (rice crossed the Torres Strait to Cape York in 5/6 seeds) and no floor (most Mediterranean gains lost). Earth, seeds 7-12, without -> with: Tunisia 796 -> 3928 BCE (Earth 5000), Apulia 3307 -> 4675 (6100), Thessaly 4404 -> 5452 (6500), Cape York never; 1300 1.58x -> 1.60x, both 9/13 (seeds 1-6 1.54x -> 1.59x; within seed noise), world ~20-35M lower (Andes). Still late: Valencia, Portugal, Morocco (~2,500 years). Japan farms ~3,000 years early because its foragers are thin (rice would feed 8-10x foraging; Jomon ~0.08/km2 against 0.3+ in eastern Japan) |
| 2026-12-05 | Straits as channels (worldgen 1.9.2 `strait_km`, histsim 0.29.0). On the ~50 km grid the Bosporus, the Sea of Marmara and the Dardanelles, Gibraltar and Bab-el-Mandeb were land, so the Black Sea, the Mediterranean and the Red Sea were closed off. Cutting them as sea (sill depths; tried, not kept) put a 50 km gap where people crossed in an hour: the farming frontier walks only on land, so farming reached Greece and central Europe 800-900 years late round the Black Sea; 1300 1.72x, 5/13. Kept instead: the cells stay land and carry a channel, like a great river: ships sail through them at coastal-sea cost, they count as coast (towns, ports, grain, knowledge by sea, farming along coasts), and they defend like a great river. Earth, seeds 1-6: 1300 1.54x, 9/13, 381M (flood timing 1.55x, 7/13); Europe's farming on time again. Egypt's farming ~240 years later on six paired seeds (within its ~600-year seed spread). Next ideas: farmers hopping short seas along coasts (Aegean, Italy, Iberia, the Maghreb), and rivers' breaks in navigation (cataracts, falls, ice) with states using rivers |
| 2026-12-05 | When rivers flood (worldgen 1.9.1, histsim 0.28.0). Floodplain cells beside a big river took their flood season from local rain; worldgen now spreads `flood_summer` from each pixel's biggest-discharge neighbour (the Nile 0.78 along its valley, southern Mesopotamia 0.27, Indus 0.48-0.62, Yellow River 0.87). Flood farming without canals needs a summer flood: `flood_dry` scales from 0 at `flood_time_none` 0.3 to full at `flood_time_full` 0.6 (a spring flood like the Tigris and Euphrates arrives before sowing and needs canals). Earth, seeds 1-6: Mesopotamia's first kingdom ~3351 BCE (Earth ~3500; was ~4350), southern Mesopotamia 2.8x HYDE at 5000 BCE (was 9.3x); 1300 1.55x, 7/13, 391M. The viewer's government, trait and faith legends were fixed (they showed terrain) |
| 2026-12-05 | A finer map is planned after optimization (user's decision): the 25 km map waits until the sim works well on the 50 km grid. Straits are cut into Earth's map instead: no grid this coarse can show the Bosporus |
| 2026-12-03 | Writing and bureaucracy sooner; empires from 1.5M (histsim 0.21.2). Writing came ~1,200 years after counting (Earth ~300) and bureaucracy ~800 after writing: writing's rarity 10 -> 4, bureaucracy's 10 -> 5 (LAG unchanged). Earth, seeds 1-6: writing -3087 (Earth -3200), bureaucracy -2055 (-2500), law -1772 (-1800), provinces -433 (-850), census -43 (-500), coinage unchanged; first found in Mesopotamia in 2 seeds, else China, India or the Danube. The first empire stayed ~1540 BCE: early states were under the 2.5M floor, so `empire_min_people` 2.5M -> 1.5M (Akkad ruled perhaps 1-1.5M): first empire -1667 (-2200 .. -1350), 61 empires a run, 21 alive at 1300; 1300 mean error 1.55x, 10/13 regions in the timeline band, 441M; largest realm 10% at 1 CE, 13% at 1300. What still holds the first empire back in most seeds is that states stay small before ~1800 BCE (the biggest 0.3-1.1M in two of three seeds looked at): the realm-size gap. Worlds 31 and 22 to 1 CE: writing -3298, bureaucracy -2637, first empire -2458, 61 empires before 1 CE (was 44) |
| 2026-12-04 | Fish feeds whoever lives on the shore (histsim 0.21.3). Farmers on any coast or lakeshore got 4 people/km2 of fish (fish = 1) on top of crops rated 1.15, foragers none, so any crop that grew at all won a coast: seed 2 farmed the White Sea at ~66N from ~5000 BCE, ~90% of its northern coastal farmers' food being fish. Now foragers' capacity counts the fish (`fish_density` 0.5/km2 at fish 1) and farmers get the same, plus up to `fish_intensive` 3.5 more as their farming intensifies (nets, weirs, fishponds, fleets), so a coast goes to farming only on what crops add over wild land (Ertebolle, Jomon, the Pacific Northwest). Tried first: 1.0/km2 for both with no intensive extra (1300 error 1.70x, 397M: dense farmed coasts lost their fish). Earth, seeds 1-6: White Sea, Denmark and Britain foraging at 4500 BCE; Europe (W+C) vs HYDE 1.92/3.05/3.98/2.49x at 5000-2000 BCE -> 1.23/2.02/2.80/1.82x; timeline error 5000 BCE 2.69 -> 2.10x, 4000 2.23 -> 1.97x, 3000 2.24 -> 1.97x, 2000 2.21 -> 2.04x, but 0 CE 2.09 -> 2.25x and 1300 1.51 -> 1.64x (8/13 fine, was 10/13); 1300 score 1.66x (was 1.55x), 9/13 in band, 422M. Indonesia fell to 0.32x at 1300 (was 0.60x): its all-coast farmers had leaned on the fish; its own farming (late arrival, low intensity) is the real gap. Russia/Ukraine's rise to 3.8x is seed noise (south Russia 8.5-27M across seeds in both runs). geo.subgraph now returns an empty graph when no edge is kept (a test world hit it) |
| 2026-12-04 | Volcanic soils (worldgen 1.9.0, histsim 0.22.0). Traced Indonesia: Java's land has a high ceiling (~19x) but farming arrives ~650 BCE and intensity only crept to 0.34 by 1300 (Vietnam 0.98): unintensified it fed under 1 person/km2, so it filled thinly and intensified at the floor pace, and nobody intensive was within 400 km to borrow from. Tried first, set aside: farmers borrowing methods from the towns their town trades with (`intensity_trade_share`; Java had no trading towns before ~1000 CE, so Java's intensity rose only 0.34 -> 0.44, Indonesia 0.32 -> 0.34x; stashed). Built: worldgen exports `volcanic_soil` (0..1), fresh ash renewing soil as silt does a floodplain: on Earth from `earth_data.VOLCANIC_SOILS` (Java and Bali, Sumatra, Luzon, Mexico and Central America, Ecuador, Ethiopia, Rwanda, Cameroon, Kyushu, Kanto, Campania, Hawaii, New Zealand; 0.4% of land), on generated worlds from the cores of volcanic belts ((volcanic - 0.7) / 0.3: 3-4% of land). Farming counts it as `volcanic_yield` 0.5 of a floodplain for the harvest and keeps its soil from wearing (not as water). Earth, seeds 1-6: Java 5.1 -> 9.3 people/km2 at 1300 (HYDE 20), Indonesia 0.32 -> 0.37x, Mesoamerica 0.21 -> 0.23x (its gap is elsewhere); 1300 score 1.58x (was 1.66x), 9/13 in band, 402M; timeline 1300 1.59x |
| 2026-12-04 | Rungs without oxen or iron (histsim 0.23.0). Traced Mesoamerica: ~1/5 of HYDE everywhere and in every era, yet maize is suited (0.96-1.0), mature (0.8) and yields 1.5x, Basin farming began ~3700 BCE and is fully intensified (0.97) and full. The limit is the ladder: Basin of Mexico tops out at 9.7x, Peru's coast 5.6x, against 37x on the North China plain and 70x on the Yangtze, since every missing rung (plough, iron, heavy plough, rotation) needs oxen or iron and watered land stops at half the irrigated ladder without iron or water-lifting. Built: a kingdom's or empire's corvee labour stands in for iron on watered land (levelling, bunding, digging: Aztec dikes, Chimu canals, Ur III); intercropping (the milpa) is the full rotation rung (`intercropping` 0.6 -> 1.0); raised fields count on lakeshores whatever the rain (chinampas). Earth, seeds 1-6: Mesoamerica 4.4 -> 5.1M (0.23 -> 0.27x; Basin of Mexico 9.2 -> 10.7/km2, HYDE 65), Indonesia 0.37 -> 0.46x, Andes 21.9 -> 23.1M, N America 4.2 -> 4.8M (out of band), N Africa+Egypt before 2000 BCE unchanged (no kingdoms yet); 1300 score 1.60x (was 1.58x), 9/13 in band, 424M. Mesoamerica stays near the band's low end: HYDE's 19M would need Old World ladders |
| 2026-12-04 | Nut forests feed foragers (histsim 0.24.0). Traced early rice: Taiwan (~4750 BCE) and the Philippines (~3750) were early only because rice reached Fujian and Guangdong by ~5500 BCE (Earth ~3000-2500): even half-tamed rice fed 3-4x south China's thin forest foragers (0.06-0.17/km2; wheat entering central Europe beat foragers 5-8x). Tried first, stashed: crops as a sideline while half-tamed (maturity^2: world 260M at 1300; only below local maturity 0.5: 346M, since crops far from home never fully mature; only until the species reaches 0.5 anywhere: 1300 fine but rice barely moved). Built: mast forests (acorns, chestnuts, hickory, hazel: broadleaf forest at ~6-26 C mean, 500+ mm) feed foragers up to x(1 + `nut_forest_bonus` 1.0), foragers only (not taming): south China, the Yangtze and Japan about double, central Europe +25%. Earth, seeds 1-6: rice Lower Yangtze -6125 -> -4875 (Kuahuqiao and Hemudu lived largely on acorns until ~4000 BCE), Fujian -5500 -> -4875, Guangdong -5500 -> -4125, Taiwan -4750 -> -4375, Philippines -3750 -> -2000, central Thailand -3875 -> -2875; timeline 3000 BCE 1.99 -> 1.91x, 2000 BCE 2.00 -> 1.92x, Europe at 3000 BCE 2.73 -> 2.17x; 1300 score 1.61x (was 1.60x), 8/13, 384M, timeline 1300 1.57 -> 1.67x. Losses traced: Andes+S America 23.1 -> 16.0M is Brazil's coast (5.9 -> 3.8M) and the Amazon (2.1 -> 1.5M), nearer Earth (region 1.05x); Indonesia 0.46 -> 0.24x because farming now reaches it on Earth's timing (Philippines 37% farming at 2000 BCE, Java 13%) and then intensifies too slowly (Java 0.29 at 1300; 0.1-1.0M across seeds) |
| 2026-12-04 | Ports of call (histsim 0.25.0). Traced Java's slow intensification: arrival on time but intensity 0.40 at 1300 (seed 1), ceiling 4.4 until ~500 BCE, 12% of people in a state, no writing or sailing by 1300; an isolation loop (too thin for towns of `trade_town_min`, so no trade links, methods, goods or states). Built: a coastal farming cell within `port_reach_km` 300 of spices, incense or gold/silver (>= `port_goods` 0.1), with `port_people` 1,000+ farmers, trades as a place of `port_size` 500 once a real trading town lies within `merchant_reach` along the routes (Java has no dear goods of its own in worldgen; the reach puts west Java beside Sumatra's pepper). Two first versions dropped: ports among foragers (trade began thousands of years before towns; farming reached the islands ~2,000 years late, world 373M, 1.71x) and ports with no town in reach (75 ports by 4000 BCE with 5 towns; Aegean ports carried knowledge to the Black Sea and farmers filled the Pontic steppe: Russia 17.2 -> 24.4M; Russia is bimodal by seed, herders keep the steppe thin or not). Earth, seeds 1-6: Java sailing at 1300 0.05 -> 0.80, iron at 1 CE 0.07 -> 0.36, writing 0.07, in a state 13%, people 0.57 -> 0.49M; 1300 score 1.62x (was 1.61x), 7/13 (Europe 64.7M just below band, likely noise), 383M, Russia 17.3M, Indonesia 1.4M. Contact brings Java methods but not people: the gap is its intensifying and state-forming, not access. Farming still reaches the islands later in two seeds (not traced) |
| 2026-12-04 | Social ranking (histsim 0.26.0). Traced Java's few states: chiefs could rise only where farming was `state_delay_years` 4000 old (2,600 on hemmed-in land), a fixed wait with no recorded reason, so late farmers stayed stateless however dense. Built: a `ranking` layer (0 equal households .. 1 hereditary chiefs) moving toward a pressure = storable share x (land filling x density/`rank_density` 3 + `rank_town_weight` 0.3 x town/5000 + `rank_trade_weight` 0.3 x trade busy) x (1 + `rank_circumscription` 0.5 x hemmed-in), rising over `rank_years` 1000, fading over `rank_fade_years` 3000, carried at `rank_carry` 0.8 to neighbours of one culture; chiefs rise where it reaches `rank_chief` 0.5 instead of the wait. Ranking first crosses 0.5 (seed 1): Britain ~2500 BCE, N China ~3000, Indus ~3000, Japan 0-500 CE, Mesoamerica ~2500 BCE (~1000 early), Mesopotamia ~7000. Then traced Java's chiefdoms staying 1-2 cells: absorbing needs local strength > `absorb_resistance` 1.6 x sqrt(density x 2500), which a one-cell state with cohesion < 1 never beats against villages as dense as itself; Java's chiefs come late among dense villages on a one-culture island (cohesion 0.02-0.4, dissolving in ~270 years). Built: ranked villages resist x (1 - `rank_absorb` 0.6 x ranking) (headmen bound as tributaries). Tried, off: a cohesion floor `floor_rank` x ranking for all states (0.25: chiefdoms never dissolved, Britain 84% in a state at 1 CE, Mesopotamia's first kingdom 4839 BCE, Russia 23.9M, world 420M, 1.65x). Earth, seeds 1-6: 1300 score 1.59x (was 1.62x), 8/13, 386M, timeline 1300 1.59x; Mesoamerica 5.0M in band, Russia 15.0M, Indonesia 1.6M; Java in a state 13 -> 15% at 1300, 0.56M; in a state at 1 CE Britain 72%, Mesoamerica 67%, Japan 79% at 1000 CE. Cost: first kingdoms early (medians Mesopotamia 4489 BCE, N China 2526, Greece 2426, C Europe 1776; Egypt 1776 still late); chiefdom -> kingdom likely needs more than size (not traced). Test `test_no_states_before_towns` became `test_no_states_before_ranking` |
| 2026-12-04 | A chief's span of control (histsim 0.27.0). Traced early kingdoms after 0.26.0: a state is a kingdom by size alone (`kingdom_people` 150k with a 10k town, or 300k), and chiefdoms held 800k (`hold_base`) before size wore them down; ranked villages joining easily got chiefdoms there in decades (most first kingdoms promoted within ~70 years of founding; some born as kingdoms by secession). Built: `hold_chief` 100k caps a chiefdom's hold (overextension) and its pull on stateless villages fades to nothing at it, so beyond it a chiefdom grows only by war (Carneiro; chiefly cycling). The cohesion cap alone did little (wear takes centuries, absorbing takes decades). Earth, seeds 1-6, median first kingdom 0.26.0 -> 0.27.0: N China 2526 -> 1976 BCE, Greece 2426 -> 1064, C Europe 1776 -> 1201, Britain 539 BCE -> 275 CE, Egypt 1776 -> 1914 (Earth 3100), Mesopotamia 4489 -> 4351 (Earth ~3500: its first kingdoms are 3-5 dense cells of 150-270k with 24-40k towns by 4800-3400 BCE, a population and town-growth problem); in a state at 1 CE Britain 72 -> 34%, Mesoamerica 67 -> 35%; 1300 score 1.59x, 9/13 (was 8/13), 402M, Russia 17.3M, Java 16% in a state |
| 2026-12-03 | Rule technologies found by town dwellers, tried and set aside (no version). The first empire (~1500 BCE; Akkad ~2300) waits on bureaucracy (~1700 BCE; Earth 2500), which waits on writing (~2600; Earth 3200), first found in Sumer in one seed of six (else the Danube, China, India). Tried: counting, writing, officials, law, money and the later arts of rule found by town dwellers (in the town and within 300 km, x`tech_rule_urban`) in place of all people. At x10 they became far rarer (writing ~1050 BCE, first empire ~180 BCE). At x40: counting in Sumer in 3 of 6 seeds and the dates back where they were (writing -2548, bureaucracy -1640, first empire -1521, 1300 mean error 1.54x), but writing was then found first on the lower Yangtze or the Pontic steppe edge, Sumer second; coinage (-152) and provinces (-30) came later. No gain in dates or places; kept as a git stash. What sets the first empire's date is how long writing and bureaucracy take to mature (rarity, LAG) |
| 2026-12-03 | Europe's early excess traced; forest clearing tried and set aside (no version). Europe runs 3-4x HYDE from 4000 to 1000 BCE, all in the cool north and east (3000 BCE: Britain 18x, Poland 11x, Scandinavia 126x, Low Germany 7x; Iberia and Italy ~1x); farming arrives on time but grows dense. Earth's data rate that land as good as the North China plain, and only rainforest had a clearing cost. Tried: (1) cool and temperate forest farmland cleared as intensity rises (`forest_clearing` 0.15 at the start, iron x1.5): intensity reaches 0.3 by 3000 BCE, so clearing came almost at once; the early north barely moved and Italy and the medieval west fell (Europe 0.61x at 1300, mean error 1.61x); (2) only cool forest (none at 12 C mean, fully at 9 C): the same, 1.61x; (3) cleared by time, 0.00016 a year of the rest with stone and bronze axes, 0.0008 with iron, regrowing 0.002 where unfarmed: 1300 mean error 1.53x (unchanged), Britain at 1000 CE 3.2x -> 2.2x, but the early north unchanged and France, Britain and Germany 0.4-0.7x at 1300. Measured on seed 1: northern farmers are at 0.7-0.8 of what their land feeds by 3500 BCE, but the forest rule cuts that land by at most half (Britain 0.56 in fields, Poland 0.93: much of it grassland), far short of the 5-15x gap. Left for the worldgen round ('Later: Earth's lessons for generated worlds', Europe's farmland); trial (3) kept as a git stash |
| 2026-12-03 | Assemblies of estates (histsim 0.21.1). Limited monarchies began mostly 1-1000 CE, some before 1 CE: law and coinage (~450 BCE in the sim) were all they needed. On Earth kings were bound by assemblies of estates - nobles, clergy, towns - granting taxes (the Cortes of Leon 1188, the English parliament, the Hungarian diets), so a new rule technology `estates` (needs law and coinage, a kingdom and towns; LAG 1400, earth 1188) now opens limited monarchy, and rulers served by examined officials need their consent less (x`gov_official_limit` 0.4; Stasavage, The Decline and Rise of Democracy). `gov_limit_rate` 0.0004 -> 0.001 (at 0.0004 only ~3 limited monarchies at 1300). Earth, seeds 1-6: estates found in 4 of 6 runs, ~600-750 CE (Earth 1188); limited monarchies first ~720 CE, none before 1 CE, ~9 begun 1-1000 and ~9 after, ~8 alive at 1300 beside 141 monarchies; 53 empires, 20 alive at 1300; largest realm 10% at 1 CE, 15% at 1300; 1300 mean error 1.53x, 9/13 regions in the timeline band, 435M |
| 2026-12-03 | Governments and what an empire is (histsim 0.21.0; systems/government.py). A state's kind now says only how big it is and whom it rules; its government says who rules it: chieftainship, monarchy, limited monarchy (ruler's values count half, cohesion loss x0.85 and floor +0.05, war desire x0.8), republic (elected magistrates, `gov_term_years` 6, no houses, marriages or unions; faction strife instead of succession wars; values x0.6, war x0.85), merchant republic (as republic, its towns trade x1.5, war x0.6), theocracy (priest-rulers, no houses; floor +0.1 x share of the state faith; its people hold their faith x0.7 and it presses x1.5), confederation (a league: defends at home +0.3, war x0.6, cohesion loss x1.2, provinces break away x1.25; nomad states start as one). New states' form leans on traits (mercantile city-states with coinage become merchant republics, open peoples with law and writing republics, pious peoples with an organised faith theocracies, herders leagues). Changes every `gov_every` 25 years: nobles bind the king (law + coinage + writing; x crisis, weak ruler, trade through its towns, vassals up to x4), a strong king throws off the council, a republic gets a master (x size, x4 with a great general, x2 as an empire), a king falls to a republic (rare; crisis, open and mercantile peoples, x3 in city-states), priests take power, a warlord takes it back, a league's war leader becomes king. Crises (lost wars, fallen capitals, overthrows, wars of succession) fade over 30 years. Titles follow kind and government (Republic of X, the X Republic, Holy Realm of X, Temple-state of X, X Confederacy, X Horde); a Governments map mode; the chronicle notes the changes and state histories list the forms. Empire rework: the old bar ("big for its time", 3.5M at 100M world people) is gone; an empire now needs 2.5M people with its vassals, officials (bureaucracy), and to rule others: another language family making up 10%+ of its people, or under 35% of its own people with two other peoples each 10%+, or three vassals and unions; it stays one down to half that size while it still rules another family, a vassal or a majority of others. First tried at 1.5M and 'under 60% of its own people': the sim's peoples are near dialects, so almost every big kingdom counted (106 empires a run, 38 alive at 1300). Earth, seeds 1-6, at 1300: about 146 monarchies, 15 limited monarchies, 6 republics, 4 merchant republics, 1 theocracy among named states; 44 states were ever limited monarchies (10 begun before 1 CE: still too early), 45 republics and 21 merchant republics (most city-states and small kingdoms), 16 theocracies; 57 empires over the whole run (first ~1600 BCE, still later than Akkad), 19 alive at 1300; 1300 mean error 1.54x, 9/13 regions in the timeline band, 439M people; largest realm 12% at 1300. Worlds 31 and 22 to 1 CE: mostly monarchies, a few republics and theocracies, 45 empires, the first ~2400 BCE. Then: the vassal factor for binding kings capped at x4 (big empires flipped between limited and absolute rule every century), `gov_secular_rate` 0.004 -> 0.001 (a theocracy fell within 25 years). Final, Earth seeds 1-6 at 1300: 136 monarchies, 11 limited monarchies, 8 republics, 3 merchant republics, 2-3 theocracies; 53 empires a run (21 alive at 1300); 1.55x, 10/13 regions in the timeline band at 1300, 444M; largest realm 8% at 1 CE, 12% at 1300. Open: limited monarchies still begin mostly 1-1000 CE (Earth: after ~1000), the first empire ~1600 BCE (Akkad ~2300), realms smaller than Earth's |
| 2026-12-03 | Marriages and personal unions (histsim 0.20.0). Allied ruling houses of city-states, kingdoms and empires marry (`marriage_rate` 0.02 a year per alliance; table `marriages`); a marriage ties the houses for `marriage_years` 60 (war desire between them x`marriage_peace` 0.6, alliances twice as likely). When a ruler dies with no heir, the throne passes `union_chance` 0.2 of the time to a house it married into: a personal union (states record `unions`), the inheriting realm leading (like a vassal in the realm, absorbed in time or breaking away), ending when that house loses its throne. First tried with chiefdoms included and 0.3: ~2,000 marriages and 200-400 unions a run. Earth, seeds 1-6: 940-2,340 marriages, 99-218 unions a run (4-16 between large states); largest realm 9% at 1 CE, 14% at 1300 (6-27%); 1300 mean error 1.55x, 421M |
| 2026-12-03 | Consolidation: vassals, peace terms, victory (histsim 0.19.0). States grew only cell by cell; a beaten kingdom was swallowed whole only if its capital fell and it had under a third of the winner's people. Now: (1) vassals: a neighbour 3-6x weaker may submit as a vassal (`vassal_chance` 0.1 per decision x diplomacy; not under a truce), keeping its ruler, people and faith, paying `tribute_share` 0.3 of its strength and fighting in its overlord's wars (an overlord defends its vassals; vassals make no wars of their own); absorbed after `vassal_integrate_years` 100 if the overlord can hold them (0.5 a century), breaking free at `vassal_revolt` 0.006 a year x (1 - overlord's cohesion)^2 x (0.5 + overextension) (0.02 at first: 52 breakaways a run against 2.5 absorptions), freed when the overlord falls; a vassal's vassals serve the overlord above. (2) Peace terms: a war won by 10% of the loser's land cedes its land within `cede_km` 150 of the winner's (not its capital), by 35% or a fallen capital the loser becomes a vassal, or is annexed if together they fit what the winner holds. (3) A won war adds `win_cohesion` 0.05 and `win_drive` 0.1 to the winner (the loser loses the cohesion). States record `overlords` ([year, overlord]); the States map draws vassals in their overlord's colour, lighter; stats `largest_realm_share`, `vassals`; events for submitting, breaking free, absorption, annexation and ceded towns. Earth, seeds 1-6: largest realm 2% at 3000 BCE, 7% at 1000 BCE, 8% at 1 CE, 11% at 1300 (13-21 vassals at a time; a run sees ~43 submissions, ~10 absorptions, ~20 breakaways, ~14 annexations, ~8 cessions); people in states 64% / 84%; first empire ~1580 BCE; 1300 mean error 1.53x, 434M. Generated worlds: largest up to 18%. Open: Earth's largest realms were 20-25% (Han, Rome, the Abbasids, the Yuan). Marriages and personal unions are planned to build on vassals and realms (houses marrying, one house inheriting two thrones) |
| 2026-12-03 | States (histsim 0.17.0-0.18.0, phase 5 step 5). The check of phase 5 found states far too small (Earth, 0.16.0: largest state 2% of the world at 1 CE, 4% at 1300; Earth's Han, Rome, Yuan ~20-25%) and too few people in states (33% at 1 CE, 56% at 1300; Earth ~70-80%, ~85-90%). (1) Cohesion fell toward 0 in a quiet heartland (it grows only on foreign frontiers), so big states sat at 0.02-0.2: now it settles at an institutional floor (writing 0.05, bureaucracy 0.10, law 0.05, roads 0.05, a shared faith up to 0.10, a centralised people up to 0.05, an able administrator up to 0.05; at most 0.4; chiefdoms none), sinking as a state outgrows what it holds (floor / overextension). Alone it changed little (largest 3% / 6%). (2) Stateless farmers: 42-57% of people at 1300 lived in no state, 90% of them farmers, because states take in stateless land only in bursts (drive above 0.3), and longer dynasties (0.13.0) left drive low. Tried a steady background pace (30% of full): people in states 81% at 1 CE, 88% at 1300, but it undid the bursts-and-plateaus rule of phase 4 and states took poor land (boreal forest 36%, desert 27% inside states) and early states came ~1,000 years early; with it an ambitious ruler renewed the drive (`reign_drive` 1.0), which was what pulled in poor land (reverted to 0.5). Kept: value-driven creep (between bursts, a state takes in a neighbouring stateless village by its worth: dense farmers (`creep_density` 10/km2), goods (furs, salt, precious metals, spices, ivory, amber, incense), trade through it, land a rival also borders; from `creep_from` 0.4; at most `creep_pace` 0.5 of full; the user's example: Sweden creeping up Norrland and into Finland for furs and fish, racing Novgorod). (3) The ladder of rule: a state holds `hold_base` 0.8M x writing 2.5, bureaucracy 3, law 1.3, roads 1.5, coinage 1.5, and four new technologies: provinces and governors (x2; Earth ~850 BCE), census and land registers (x1.5; ~500 BCE), royal roads and post (x1.3, reach +10%; ~550 BCE), examined officials (x1.5; ~130 BCE); ~100M with all (it replaces `overextension_people` 20M and `bureaucracy_hold`, `writing_hold`); empires need bureaucracy. Writing was ~1,000 years late (~2270 BCE) since the population-timing changes: rarity 40 -> 10 (~2670 BCE). Earth, seeds 1-6: first kingdom ~4060 BCE, first empire ~1550 BCE (Akkad ~2300); largest state 2% at 3000 BCE, 6% at 1000 BCE, 5% at 1 CE, 6% at 1300; people in states 9%, 39%, 62%, 81%; poor land inside states at 1 CE: tundra 0, boreal 7%, desert 8%, alpine 4%; chiefdoms live a median 220 years, half dissolving (Earth-like cycling); 1300 mean error 1.51x, 425M. Generated worlds: 41-93% in states, largest up to 14%. Open: no Earth-sized empires (states grow cell by cell; a defeated kingdom is swallowed whole only if its capital falls and it is under a third of the winner): consolidation (decisive conquest, vassals and tribute) next |
| 2026-12-03 | The chronicle (histsim 0.16.0, phase 5 step 4; analysis/chronicle.py). `histsim chronicle RUN` writes a history of a saved run in Markdown (`--from/--to` real years, `--region`, `--state NAME`, `--people NAME`, `--out FILE`). Ages named from what first happened in the run (foragers; the first farmers, kingdoms, bronze, iron, prophets, empires); chapters of a millennium before 5000 BCE, 500 years to 1000 BCE, 200 to 1 CE, then 100; each opens with the world (people, states, kingdoms and empires, universal faith, the largest state, first inventions, plague deaths) and goes region by region (each large land mass in north, south, east, west and heart, named for the people who rose highest there; small ones as isles), events in date order, like ones summed up (wars by attacker, overthrows, deserted cities, droughts), realms' events dated in their rulers' years too ('the 21st year of Kiipifu the Lawgiver'). State histories (founding, kinds, height, end, houses and rulers, wars) and people histories (origin, language family, traits, realms). Fixed templates, so a run always reads the same. The replay viewer has a Chronicle button (the chapter on the map). Fixes: migration events printed '0.0 million' for small groups; a culture event lacked a comma; epithets were too common (seven of one kingdom's twenty rulers 'the Lawgiver': `epithet_value` 0.8 -> 0.88, for new runs). Samples: examples/chronicle_earth_seed1.md (14,000 words), examples/chronicle_world31_seed1.md (8,900). tests/test_chronicle.py; 85 tests pass |
| 2026-12-02 | Merchants, seagoing ships and knowledge by sea (histsim 0.15.1). (1) Merchants fetch dear goods (value 5+: spices, silk, incense, ivory, furs, amber, precious metals) from `merchant_reach` 3,000 (km x travel cost) of a town, so source lands without towns still sell (the Moluccas through far ports). (2) Seagoing ships (new technology: sailing, water, found in towns; Earth ~1200 BCE; lag 2000): open water within `open_sea_km` 800 of land joins the route graph at `open_sea_cost` 0.6 a km (tropics 30% less), impassable to peoples without them. (3) Indonesia was 3.8M at 1300 (target 6.7, HYDE 5.3): Java 1.29M (HYDE 2.74M) while Borneo 1.07M (0.26M); Java's ceiling 22x (the Yangtze 47x) for lack of methods (no terraces, plough, manuring, water-lifting, double cropping) that never crossed the sea, since knowledge went only 300 km coast to coast. Now each coast also hears from its nearest coasts on other land masses within `tech_seagoing_km` 800 that have seagoing ships. Earth, seeds 1-6, 1300: seagoing ships first ~1270 BCE; Indonesia 4.3M (3.8M); universal faiths Indonesia 0.09 (0.00), East Africa 0.18 (0.06), the Sahel 0.10 (0.01), mainland SE Asia 0.95-0.98 (0.72-0.74), Arabia 0.22; Egypt 2.1% of world trade; mean error 1.52x, 9 of 13 in band, 404M; run time 476-563 s. Generated worlds to 1 CE: 379M. Still open: Indonesia below band, Java too thin against Borneo (people spread too evenly across the islands) |
| 2026-12-02 | Trade goods (worldgen 1.8.0, histsim 0.15.0). worldgen: goods layers `spices`, `incense`, `ivory`, `furs`, `amber` (climate and patches; Earth's real regions in earth_data.GOODS) and a silkworm species (18, kept by farmers). histsim (systems/trade.py): each cell yields goods worked by its people (`goods_density` 2/km2 for full yield); gold and silver as precious goods, salt, silk, horses (herders), crafts (towns) and grain (farmland by rivers and coasts, bought only by cities of 40,000+); each place's goods go to its trading town; towns demand by size (x1.5 in kingdoms and empires); flows = value x supply x demand / cost^falloff (spices, silk, precious, incense 8-10 and 0.8; ivory, furs, amber, horses, crafts 3-6 and 1.3; salt 2 and 1.8; grain 1 and 2.5) over `trade_goods_reach` 12,000, scaled to `goods_share` 0.5 of the gravity flows' volume; tropical seas 30% cheaper for sailors (`monsoon_saving`); states with more than their share of trade up to 15% stronger (`trade_power`). (A first run reused the name `goods_reach`, which already set how far ores travel; test_config caught it.) Earth, seeds 1-6, 1300: mean error 1.53x, 9 of 13 in band, 401M; a Silk Road forms (Iran 4.4% of world trade, Central Asia 2.6%, Anatolia 2.0%; barely there before), but not the Indian Ocean: universal faiths Indonesia 0.00, East Africa 0.06, the Sahel 0.01, Arabia 0.19. Why: the Moluccas and Banda (~60,000 people) and southern Arabia (0.3/km2) have no town within a trading town's 600-km area, so their spices and incense never enter trade; Indonesia's 3-6 towns trade ~nothing, cut off by sea gaps wider than the narrow coastal band ships may use. Run time 620-750 s (~520; +30%: all-pairs routes over the longer reach). Generated worlds to 1 CE: 390M. Open: merchants reaching sources and crossing open water |
| 2026-12-02 | Culture traits (histsim 0.14.0, phase 5 step 3; systems/culture.py). Each culture has six traits (0..1): martial, mercantile, seafaring (one sea-versus-land axis, at the user's suggestion: high makes sea links cheaper, low makes overland routes cheaper: roads, caravans, barges), centralised, pious and open. Every culture check (50 years) each moves toward a target set by how its people live relative to peoples on the whole at the time (`trait_gain` 1.0; first tried absolute targets, which pulled nearly every people to ~0.3 and so lowered war and trade everywhere): martial from herding and war, mercantile from busy trade routes, seafaring from sailing coasts, centralised from life under kingdoms and empires, pious from organised faith, open from borders and routes; `trait_years` 500 (a trait outlasts its causes) plus a little noise. Daughter cultures start from their parent's. Effects (x(1 + k x (trait - 0.5) x 2)): martial war desire 0.3 and armies 0.15; centralised cohesion loss -0.2 and reach 0.1; mercantile trade weight 0.3; seafaring 0.25 on sea and land route costs; pious holding its faith 0.4; open taking up faiths 0.3 and technology 0.3; rulers lean toward their people (ambition, administration, 0.3). A people of 1M+ turning warlike, mercantile or seafaring (0.75) makes the chronicle; a Traits map mode (strongest trait; peoples of the land brown). Earth, seeds 1-6, 1300: martial Mongolia 0.90, Kazakh steppe 0.75, Arabia 0.68; seafaring Britain 0.78, France, Japan, Italy, the Levant 0.58-0.60; mercantile Egypt 0.71, the Yangtze 0.60; centralised Greece and the Pontic lands, China's valleys, central Europe 0.64-0.71; the Americas and Indonesia least pious (0.17-0.19). Mean error 1.65x (1.53x; small regions swing: Indonesia 2.3M (3.6), North America 3.3M (4.8)), world 382M, 7 of 13 in band. Tests: 81 pass |
| 2026-12-02 | Rulers and dynasties (histsim 0.13.0, phase 5 step 2; systems/rulers.py). Every state has a ruler with an age and four values (0..1): administration (cohesion loss x(1 -/+ `ruler_admin` 0.3), big realms hold x(1 +/- 0.3), reach +/-15%, crises bite less), martial (armies x(1 +/- `ruler_martial` 0.3), war-weariness slower), diplomacy (alliances and submissions x(1 +/- `ruler_diplomacy` 0.5), peace sooner) and ambition (the state's temper, replacing a random draw per state, with the same lognormal spread). Administration, martial and diplomacy share one ability (`ruler_talent_share` 0.4); heirs take 0.4 after a parent. Reigns end by death (0.008 + 0.006 x exp((age - 30) / 11) a year), overthrow (0.012 x (1 - cohesion)^2) or a fallen capital (half the time). An heir follows 75% of the time; otherwise a war of succession (0.35 x (1.5 - cohesion): cohesion -0.2, a new house half the time) or a relative (a new house 25%). New houses (founders, usurpers, crises) bring the drive to expand that a random renewal gave before. City-states, kingdoms and empires name their rulers (regnal numbers, house names reused); a 15-year reign with a value of 0.8+ earns an epithet (the Great if the realm grew 1.5x). Great generals rise in wars (0.01 a year x martial; armies up to +40% until the war ends). Tables `rulers`, `dynasties`, `generals`; ruler events; the viewer names the largest state's ruler and house; tests/test_rulers.py (and a timing fix in test_technology's trade check). Earth, seeds 1-6: reigns 22 years (median 20; Earth ~20-25), houses 92 (median 65; many end with small states), ~300 generals, ~6 'the Great' a run. At 1300: mean error 1.50x (1.54x), 7 of 13 in band, 388M; run time 450-560 s (~470). Generated worlds to 1 CE: ~370M Then houses kept the throne more often (houses in kingdoms and empires had a median of 70 years, Earth's typical range 100-250): with no heir a relative of the same house usually follows (`relative_new_house` 0.1, was 0.25), a war of succession brings in a new house 0.3 of the time (0.5), and an overthrow or fallen capital only half the time (`coup_new_house` 0.5; else a kinsman). Houses in kingdoms and empires: mean 178 years, median 125, 58% past a century, 18% past three; reigns 22.5 years; 1300 mean error 1.53x, world 379M |
| 2026-12-02 | Faster breeding after taming (histsim 0.12.6). The taming lag (0.12.2) now holds the long cultivation before taming, so `crop_maturity_years` (time constant to full yield, x difficulty) was counting much of the same breeding again: South India's sorghum-like grain and rice were half bred at 1 CE. Tried, Earth seeds 1-6 (1300 mean error, regions in band, world at 1300; world/HYDE at 3000 and 1000 BCE; Europe at 3000 BCE; India at 1300): 2500 (0.12.5) 1.59x, 3, 335M; 0.84, 1.06; 2.8x; 67M | 1800: 1.54x, 8, 367M; 1.13, 1.45; 3.6x; 71M | 1250: 1.62x, 9, 480M; 1.63, 1.89; 5.8x; 89M (better-bred crops beat foragers sooner, so farming spreads faster: Britain ~5400 BCE). Kept 1800 (`crop_maturity_years` 1800). At 1300: Europe 67, China 76, India 71, Sub-Saharan Africa 40, the Andes 13.8, Mesoamerica 3.7, Russia 15.1, SE Asia 20.6. Generated worlds to 1 CE: 393M (230M; 139-756), now well above Earth's ~253M at 1 CE: open (averaged over worlds they should look like Earth) |
| 2026-12-02 | Re-breeding by direction (histsim 0.12.5). India stays ~0.45x HYDE at every year: the Ganges ~0.4x and South India ~0.2x (the Indus and western India at or above HYDE). A crop moved north or south lost `latitude_adaptation` 0.08 of its yield a degree either way, so wheat reached the Ganges far below full breeding; on Earth day length binds poleward moves (maize, sorghum, rice), while wheat and barley went to India as winter crops, and heat, pests and new varieties cost less. Now toward the equator costs `equatorward_adaptation` 0.25 of the poleward cost a degree. Earth, seeds 1-6, 1300: India 66.8 (61.4, no change within noise), Russia 10.8 (15.8), world 335M (325M), mean error 1.59x (1.64x). Kept as realistic, but it isn't India's limit: on the Ganges at 1 CE wheat's breeding was 0.59 (0.55) and rice's 0.76, like the Yangtze's 0.79. India's limits are malaria on the Ganges (land feeds 0.79 of what it would), and in South India crops far from full breeding (the sorghum-like grain 0.50, rice 0.51, wheat 0.14), so land feeds ~6/km2 (the Yangtze ~32) and farmers barely intensify (0.60). Breeding after taming takes `crop_maturity_years` 2500 x difficulty (a time constant: sorghum and maize 5,000 years, rice 3,750), and since 0.12.2 the taming lag already stands for the long cultivation before domestication, so the two count much of the same breeding twice: open |
| 2026-12-02 | Farming methods found where farmers are short of land (histsim 0.12.4). Discovery weighed people and their contact (pop x contact^crowd), so thin peoples hardly invented anything: in 3000 BCE the Andes had ~1,000 farm cells near what the land feeds and India ~200, yet the Andes was ~450x less likely to find manuring and Mesoamerica ~400x less likely to find intercropping. Farming methods (all of the farming group but pottery) are now found by need (Boserup): every community above `tech_pressure_from` 0.8 of what its land feeds counts alike, `tech_pressure_rate` 0.0005 a year each / rarity (x cell area); metals, rule and building stay on people and contact. Their minimum lags then had to carry the timing: plough 2500 (300), canals 2500 (300), terraces 6000 (4000), dairying 1000 (300), wool 3000 (500), raised fields 6000 (3000), intercropping 7000 (6000). Earth, seeds 1-6, first finds (Earth): plough ~4350 BCE (4000), terraces ~3050 (3000), canals ~5850 (5000), dairying ~6600 (6500), wool ~4850 (4000), raised fields ~1900 (1500), intercropping ~1400 (1500); writing now ~2150 (3200), bronze ~2900 (3300), iron ~930 (1200). At 1300: 325M (308M), mean error 1.64x (1.86x), the Andes 15.2 (13.0), Europe 62.8 (58.2), Sub-Saharan Africa 26.6 (17.4), Mesoamerica 2.9 (1.9); without the longer lags (first try) 341M and Mesoamerica 4.0, but the plough ~6000 BCE and Europe 3-4x HYDE early. Still open: India 0.45x HYDE throughout, Mesoamerica 0.05-0.23x, Europe 2-3x and Russia 5-9x 4000 BCE-1 CE, Japan and Korea 2.6-4.9x 2000 BCE-1 CE. Generated worlds to 1 CE: 230M |
| 2026-12-02 | Rungs any farmer can climb (histsim 0.12.3). The ladder's rungs were Old World methods (plough, iron, heavy plough, rotation), so where they never came farmland stalled: by 1300 Mesoamerica's ceiling was ~4.7x (Europe 19x, India 64x). Now tillage is the plough on open land or terraces on hills (`terrace_slope` 30 m/km), and cropping is rotation or intercropping (`intercropping` 0.6 of rotation's rung; not stacking). Two technologies: raised fields (wet river and lake land in rainy country drained into fields: `raised_fields` 0.6 of it watered; Earth ~1500 BCE; lag 3000) and intercropping (grain and pulses together, the milpa; needs farmers with both; ~1500 BCE; lag 6000). Earth, seeds 1-6: raised fields first found ~4250 BCE, intercropping ~2400 BCE, terraces ~3200; in the Americas found ~1400 BCE-1200 CE and known by only 14-33% of Mesoamerica's people at 1300. Little change: world 308M at 1300 (307M), Mesoamerica 0.1x HYDE, the Andes 0.5x, Sub-Saharan Africa 0.4x, India 0.5x; mean error 1.86x. The Americas start thin before farming (Mesoamerica 0.05x HYDE at 5000 BCE), and finding and spreading technology scales with people, so thin peoples stay thin: open. Kept (realistic, harmless). Generated worlds to 1 CE: 196M |
| 2026-12-02 | A taming lag, and wheat as a winter crop (histsim 0.12.2, worldgen 1.7.1). Taming was a yearly chance with a long early tail, like technologies were: the Sahel's sorghum-like grain was tamed ~9260-8205 BCE in some seeds and only ~2840 in others, filling the Sahel with farmers by 5000-4000 BCE (Earth: wild sorghum harvested from ~7000, tamed ~2500). Now nobody tames a species until `taming_lag` 3000 x (difficulty - 1) years after anyone first could (wheat, barley and pulses none; rice ~1500; millet ~1800; sorghum and maize ~3000; animals alike). That exposed India: its early farming had come from the Deccan's sorghum-like grain, tamed far too early, because wheat suited almost none of the Ganges (worldgen scores climate by the yearly mean, 8-20 C; the Ganges averages 25 C). Wheat and barley are now winter crops too where the year is too hot but the coldest month is 4-17 C (Egypt, Mesopotamia, the Indus, the Ganges): suitable on 28% of the Ganges (1%) and 25% of the Indus (12%), still not tropical South India or the Sahel. Taming lag alone (six seeds): India 0.1-0.3x HYDE, world 277M at 1300. With winter wheat: 10% of cells farmed, Earth in brackets: the Ganges ~4900 BCE (~5000; was ~3400 with the lag alone, ~6400 before it), North China ~6400 (~6500), the Yangtze ~6100 (~6000), mainland SE Asia ~4100-4400 (~2000; was ~5100), Japan ~4300 (~900), Korea ~5200 (~1500), the Sahel ~2000 BCE, half by ~600 BCE (~2500), Mesoamerica ~4300 (~3000). World against HYDE: 0.52, 0.67, 0.85, 0.76, 1.04, 0.81, 0.84, 0.67 (5000 BCE to 1300 CE): the early excess is gone, but now too few people later: India 0.4-0.5x throughout, Sub-Saharan Africa 0.45x at 1300, Mesoamerica 0.1x, the Andes 0.5x; Japan and Korea still 2-3.6x 2000 BCE-1 CE, Russia 4-7x. At 1300: 307M, mean error 1.85x, 2 of 13 in band. Generated worlds to 1 CE: 207M. Open: recalibrate how many people farmland feeds once farming arrives on time |
| 2026-12-02 | Millet as its own species, and wild stands that differ (worldgen 1.7.0, histsim 0.12.1). Millet had been the wheat-like grain's homeland in north China, so it tamed and yielded like wheat (North China tamed ~9400 BCE, 10% farmed ~8500; Earth ~8000 and ~6500). Now a small-grain species of its own (`millet`: 6-20 C, 250-900 mm, difficulty 1.6, food 0.85; Earth homeland the middle Yellow River; last in the list so earlier species keep their bits). Wild staples now count by how rich their stands are (`WILD_STAPLES`: wheat and barley 1.0, rye and oats 0.7, rice and sorghum 0.6, millet 0.5, pulses 0.4), for foragers' wild harvest and the taming boost. Earth, seeds 1-6, 10% of cells farmed: North China ~6600 BCE (~8500; Earth ~6500), the Yangtze ~6900 (~8100; ~6000), South China ~6100 (~7300), Korea ~5500 (~6900), Japan ~4700 (~6500), mainland SE Asia ~5100 (~5700); but the Sahel ~5000 BCE (~3300; Earth ~2500), central Europe ~6000 (~5300; ~5500), the Pontic steppe ~6300 (~6100), the Levant still late (~7400; ~9500). HYDE: China 0.54-1.22x to 2000 BCE (1.5-2.9x), Japan and Korea 0.7-2.6x to 2000 BCE (2.4-7.3x), mainland SE Asia 2.5-4.8x (3.4-6.6x); Sub-Saharan Africa 2.2-3.7x 4000 BCE-1 CE (1.6-2.2x), Europe 2.2-3.0x 4000-3000 BCE (1.5-2.2x); world 0.63, 0.91, 1.22, 1.08, 1.43, 1.04, 1.03, 0.80 (5000 BCE to 1300 CE). At 1300: mean error 1.64x (1.56x), 4 of 13 in band, world 364M; China 75 (88), India 73 (79), Japan and Korea 9.1 (11.4), Sub-Saharan Africa 48 (32). First kingdoms: the Ganges and Mesopotamia ~2900 BCE, the Yangtze ~2550, North China later. Poorer wild stands lower foragers' numbers outside the wheat lands, so farming outruns them sooner (Sahel, Europe). Generated worlds to 1 CE: 269M (232M) |
| 2026-12-02 | Rich foragers holding out (tried, reverted; saved as claude-patches/histsim_forager_holdout.patch). Farming reaches East and Southeast Asia and Russia 3,000-6,000 years early (Earth, 0.12.0, 10% of cells farmed: South China ~7300 BCE (real ~3000), Korea ~6900 (~1500), Japan ~6500 (~900), mainland SE Asia ~5700 (~2000), Russia ~5000 (~500); also North China ~8500 (~6500), the Yangtze ~8100 (~6000), Mesoamerica ~6900 (~3000)). Tried: foragers take up farming that would feed fewer people than foraging hardly at all (`frontier_floor` x ratio^4 instead of the floor), farming's offer counting half the worked level of farmers within 400 km (the methods they bring), and the island crop exchange making the same check. Six seeds: Japan half farmed ~2300 BCE (~5500), but the mainland unchanged (there farming already beats foraging, so the floor was never the cause), Indonesia 0.07x HYDE at 1300 (0.89x), Britain never farmed, mean error 1.93x (1.56x). The early mainland arrival starts at the hearths (North China and the Yangtze ~2,000 years early) and in how fast rice crosses South China (~1,500 km in ~2,000 years; on Earth it stalled ~3,000 years): open |
| 2026-12-02 | The ladder of farming methods, and technologies that mature (histsim 0.12.0). Checked against HYDE 3.3 at 5000, 4000, 3000, 2000 and 1000 BCE, 1 CE, 1000 and 1300 CE (`histsim score --timeline`; a region counts as fine within 2x before 1 CE, 1.5x after, since HYDE's early maps are reconstructions too). At 0.11.0 Earth matched HYDE to 5000 BCE, then ran ~2x too many people from 4000 BCE to 1 CE (3000 BCE 2.3x, 1000 BCE 2.3x, 1 CE 1.4x) and stalled after (1 CE to 1300 +20%, HYDE +70%): farmers worked their land to its ceiling (intensity 0.9+ everywhere by 1000 BCE) because hoe farming alone reached 11x and the plough and manuring added only ~60%. (1) The ladder: rain-fed land reaches `hoe_ceiling` 4x with hoe and fallow, and each method adds a rung: plough 2.5, manuring 2.5, iron tools 2, the heavy plough 3 (on wet, heavy soils; a quarter elsewhere), field rotation 3 (full set ~17x, as before). Watered land reaches `irrigated_early` 0.5 of the irrigated ceiling with canals or a flood, the rest with iron tools and water-lifting; double cropping x1.4 on watered land. A farmed floodplain is still cropped every year from the start (`floodplain_floor` 11x). (2) Four new technologies: water-lifting wheels (wheel, canals; Earth ~300 BCE), the heavy plough (plough, iron, cattle; ~600 CE), field rotation (manuring, iron; ~800 CE), double cropping (canals, water-lifting; ~1000 CE). (3) Intensity keeps how hard land is worked: when methods or crops change, it is rescaled to the new ceiling, so farmers climb toward a new rung over generations rather than at once; `intensify_years` 2500 -> 1500 (each rung fills faster). Soil wear counts absolute work (`soil_work_ref` 12x), so hoe and long fallow barely wear soil. (4) A technology's lag is now a true minimum: nobody finds it until `lag` years after anyone first could (it had been a cap on the yearly chance, so the wait was random with a long tail: some seeds smelted iron in North China ~4400 BCE, others never had iron by 1300). Lags set from Earth's gaps: iron 3500, bronze 1500, counting 2000, sailing 5000, wheel 3000, terraces 4000, manuring 5000, monuments 2000, coinage 2500. Earth, seeds 1-6: first finds bronze ~3600 BCE (3300), writing ~3100 (3200), iron ~1590 BCE (1200; was ~2800), coinage ~590 BCE (600; was ~2430), water-lifting ~310 BCE, heavy plough ~250 CE, rotation ~420 CE, double cropping ~650 CE (4 of 6 seeds). World against HYDE: 5000 BCE 0.78, 4000 1.08, 3000 1.40, 2000 1.21, 1000 BCE 1.49, 1 CE 1.10, 1000 CE 1.07, 1300 CE 0.82 (375M). At 1300: mean error 1.56x (1.60x), 5 of 13 in band (8): Europe 58 (66), India 79 (68), Middle East 12.0 (13.5), China 88, Russia 12.9 (18.1). First kingdoms: North China ~3050 BCE (~3600). First universal faiths 2400-1060 BCE. Generated worlds to 1 CE: 232M (424M; HYDE's Earth 232M), 3000 BCE 51M. Still open: rice lands and the north run 3-10x early (mainland SE Asia 3-6x to 1 CE, Japan and Korea 5-11x, Russia 4-7x: farming arrives too early there, the known island rule and steppe farming); India 0.6-0.8x of HYDE throughout; Europe 0.75x at 1300 (HYDE doubles it 1000-1300, the medieval boom); Mesoamerica 0.2-0.4x throughout |
| 2026-12-01 | Trade goods planned (section 5, 'Later: trade goods'), with their sources in the worldgen round: spices and aromatics, salt and gold, silk, furs and amber, horses, ivory and incense, made goods, bulk grain; flows by supply, demand and value per weight; monsoon sailing; ports grow; faiths carried by value. Built after the population-timing calibration and before phase 5's check. Found while tracing early iron: Earth runs are ~1.4x too crowded from 4000 BCE to 1 CE (1 CE: 334M vs HYDE 232M; Japan and Korea x10, Russia x11, mainland SE Asia x7, Sub-Saharan Africa x3.4, China x1.7, Europe x1.5, India x0.7), so technologies, kingdoms and faiths come early (iron ~2800 BCE: North China in 3 of 6 seeds ~4400 BCE, after its own copper and bronze) and growth then stalls (+20% from 1 CE to 1300 vs ~+70%) |
| 2026-12-01 | Religions (histsim 0.11.0, phase 5 step 1; systems/religion.py). Layer `faith` (0 = the cell's culture's folk faith, so it splits and merges with the culture) and table `faiths`. Temple cults: a non-chiefdom state knowing writing and monuments raises its rulers' folk faith into a cult (one per culture), which its subjects slowly take up and which hardly converts anyone else (`cult_spread` 0.15, `cult_receptive` 0.4). Universal faiths: founded in literate towns (2,000+, writing, in a state) at `faith_found_rate` 2e-4 a year per million townspeople, weighted up by hard times (1 - cohesion) and busy trade, 0.3x in towns already of a universal faith; each gets a founder, a name in its people's language, deities and two values, and a zeal (lognormal 0.4). They spread to neighbours (`faith_spread` 0.01 a year x pressure of close-packed followers against the locals' density x receptiveness: folk 1, cult 0.4, universal 0.08; x2 where the rulers hold it), along trade routes to far towns (`faith_trade` 0.004), and through rulers (`faith_ruler_conversion` 0.02 a year x share of the state's people following it, +0.3 if the capital does; 0.15x when switching from another universal faith), whose subjects then follow. Every century a universal faith ruling several states may split (`faith_schism_rate` 0.1 per extra state): one state's followers become a sect. Effects: a faith shared by rulers and people cuts cohesion loss by up to 15%; people of another universal faith wear cohesion (`faith_unrest` 0.01); war desire x1.25 between differing organised faiths, x0.85 within one universal faith; assimilation x1.5 between peoples of one organised faith. A Faiths map mode (viewer, `histsim maps --kind faiths`); tests/test_religion.py. Earth, seeds 1-6, 1300 CE: 11-39 universal faiths founded (most of them sects), first 2650-1410 BCE; 1-5 with over 20M followers, the largest 99-180M; share in universal faiths: China 1.00, SE Asia 1.00, India 0.91, Europe 0.70, Russia 0.70, Middle East 0.69, Japan and Korea 0.50, North Africa 0.44, Sub-Saharan Africa 0.32, Indonesia 0.03, the Americas 0 (real ~1 in Europe, the Middle East, North Africa, Japan; Indonesia about half). The first faiths are early because Earth's tech calendar is: iron ~2800 BCE in these runs (real ~1200), coinage ~2430 BCE (~600); faiths come ~700 years after iron, as on Earth (open: the early Bronze and Iron Ages). Mean error 1.60x (0.10.17 1.60x), 8 of 13 in band, world 401M; run time unchanged (452 s vs 459 s). Generated worlds to 1 CE: 424M (420M), 3-18 universal faiths, 15-71% of people in them |
| 2026-12-01 | Phase 5 planned (section 5, 'Phase 5'): religions, key figures and dynasties, culture traits, the chronicle, then check and calibrate. Two ideas added for later: culture traits (martial, mercantile, seafaring, centralised, pious, open; drifting from how a people lives and outlasting it; small effects first), placed as phase 5 step 3; and Earth's lessons for generated worlds (old shields, loess and black earths, flood basalts, fire-kept grasslands, rift lakes, wild homelands picked from climate), a worldgen round after phase 5 or alongside O2 |
| 2026-12-01 | Mixed farmers milk too (histsim 0.10.17). Since dairying (0.10.14) Anatolia was 44% herding cells and 2.8M at 1300 CE (HYDE 4.4M): a cell lives by herding when herds alone feed more than farming plus its flocks, mixed farmers counting `mixed_herds` 0.3 of what herders would; dairying x1.6 both, so land where farming fed 70-112% of herding turned to herds. Where farmers know dairying their flocks now count `dairy_mixed_herds` 0.6 (milked flocks on fallow, stubble and upland pasture: agro-pastoral villages held the dry plateaus until nomads came). Earth, seeds 1-6, 1300 CE: Anatolia 2% herding, 5.3M; Iran 83% (89%), 2.0M; the steppe 69% herding (83%), 13.0M (10.8M): Russia and Ukraine 14.7 (8.8, target 6.2); the Middle East 12.9 (10.6), Europe 66.7 (59.1), Sub-Saharan Africa 42.9 (35.0); mean error 1.60x (1.58x), 8 of 13 in band (5), world 420M. Generated worlds to 1 CE: 425M |
| 2026-12-01 | When rivers flood (worldgen 1.6.18, histsim 0.10.16). Since 0.10.13 the Nile salted (soil ~0.54) like southern Mesopotamia, though Egypt farmed its floodplain 5,000 years without salt: its flood comes in late summer, after the harvest, soaks the basins and drains, flushing salt; the Tigris and Euphrates flood in spring with the crops in the field, so farmers kept it out and watered by canal. Exempting all floodplains from salt also stopped Mesopotamia's. worldgen now gives each cell `flood_summer` (0..1): the share of the water passing it that fell in the calendar's summer half upstream, accumulated down the drainage (on Earth from its real months; Earth's `winter_rain` counts each place's coldest six months, which calls a monsoon's cooler rainy months winter and put the Nile at 0.36). Earth: the Nile 0.78, the Ethiopian highlands 0.84, the Tigris and Euphrates 0.27, the Indus 0.56, the Yellow River 0.87, the Ganges 0.83. history-sim: a flood flushes salt from the land it covers from `salt_flush_from` 0.4 of summer water to `salt_flush_full` 0.7. Earth, seeds 1-6, 1300 CE: the Nile 3.15M (2.52M), soil ~0.9; southern Mesopotamia still salts (~0.5); Egypt's first kingdom ~2050 BCE (~1350); mean error 1.58x (12-seed baseline 1.60x), world 397M; the Middle East 10.6 (Anatolia and Iran given to herding by dairying, open). Generated worlds to 1 CE: 407M |
| 2026-12-01 | A 12-seed baseline (histsim 0.10.15, worldgen 1.6.17). Earth, seeds 1-12, 1300 CE: mean error 1.60x, 5 of 13 in band, world 380M; Europe 61.1, Russia 9.3, China 89.3, India 69.4, SE Asia 22.5, Indonesia 5.0, Japan and Korea 11.9, North Africa 6.6, Middle East 10.4, Sub-Saharan Africa 33.5, Mesoamerica 5.4, South America 27.7, North America 7.9. Seeds 1-6 alone read 1.60x and seeds 7-12 1.61x: within one version a six-seed mean is steadier than the ~0.1 version-to-version swings suggested, so those swings were partly real effects of the changes (the soil and salt change, 0.10.13, likely cost ~0.05-0.1, mostly in the Middle East). Seed to seed a region varies a lot (standard deviation: Europe 5.6M, India 10.7M, China 6.1M, Sub-Saharan Africa 12.4M, South America 8.7M, Middle East 1.1M), so a six-seed regional mean is uncertain by about +-2.3M (Europe), +-4.4M (India), +-5.1M (Africa), +-0.4M (Middle East): regional changes smaller than about twice that are noise |
| 2026-12-01 | A setting fix (histsim 0.10.15), and farmers moving as people (tried, reverted). Two settings shared the name `migration_rate`: the nomads' great-migration chance (0.03, added in 0.10.2) and the population's share of crowding that moves (0.08); in a dataclass the later wins, so since 0.10.2 great migrations ran at 0.08 a year. The nomads' is now `great_migration_rate` 0.03, and tests/test_config.py fails on any setting defined twice. Tried (three seeds): farmers moving into foragers' land themselves (demic spread), pushed (a) by how crowded the farmers next door were (from 70% of what their land fed): Africa and eastern North America farmed thousands of years earlier, Europe no faster, mean error 1.69x (1.60x); (b) by their growth room (land's capacity / people, full at 5x, half strength), after the wave of advance: Europe ~800-1,000 years later still, North America 14.1M, 1.73x. A frontier's real speed comes from farmers' growth and moves at its edge, which the plain spread rate already stands for; both pushes mostly overrode foragers who should hold out. Saved as claude-patches/histsim_farmers_moving.patch |
| 2026-12-01 | Secondary products (histsim 0.10.14). Herds were kept only for meat from the day they were tamed. Two technologies (Sherratt's secondary products revolution), at the end of the list so older ones keep their bits: dairying (needs cattle or sheep and goats; rarity 4, lag 300; Earth ~6500 BCE, milk residues in Anatolian and Balkan pots), herds and mixed farmers' flocks feed x(1 + `dairy_boost` 0.6); wool (needs sheep; rarity 6, lag 500; Earth ~4000 BCE), flocks x(1 + `wool_boost` 0.1) more (cloth; as a trade good it waits for the trade system to carry more than metals). The plough, wheel and riding already existed. Earth, seeds 1-6: dairying first found 5930-3370 BCE (late), wool 5430-4030 BCE. At 1300 CE herders rise on the Pontic and Kazakh steppe (1.9 -> 2.9M), in the Sahel (1.0 -> 2.0M) and in Arabia and Iran (1.0 -> 1.4M); Russia and Ukraine 9.0 (12.8, target 6.2). Mean error 1.59x (1.64x, within the ~0.1 noise), 6 of 13 in band, world 382M; Europe 60.1, Middle East 10.3, Sub-Saharan Africa 31.1. A test checks milked herds feed more. Generated worlds to 1 CE: 417M |
| 2026-12-01 | Soil exhaustion and salinisation (histsim 0.10.13). Farmland never wore out. Now each cell has soil health (0..1, layer `soil`), which scales the intensification ceiling (x sqrt on the land quality). Farming above intensity `soil_work_from` 0.3 wears it (`soil_exhaustion` 0.01 a year at full work on the poorest, hottest, wettest soils: poor = (0.75 - fertility) / 0.5, hot and wet from 16-24 C and 800-1,600 mm); a flood's silt, livestock dung (farmers with cattle, sheep and goats or pigs: `manure_keeps_soil` 0.8; Neolithic farmers manured from the start), the manuring technology, and paddies keep it. Canal water on dry land salts it (`soil_salting` 0.0003 a year), not a river's own flood or a paddy, and salting stops at `salt_floor` 0.45 (alternate-year fallow, barley: southern Mesopotamia's yields fell by half from ~2400 BCE, then held). Land farmed lightly or left recovers (`soil_recovery` 0.01 a year; salted land 5x slower); floor `soil_floor` 0.2. Tried: manuring as an easier technology (rarity 1.5): it still reached the Fertile Crescent and Germany only ~4700-250 BCE (six seeds, 1.63x); the livestock rule replaced it. Earth, seeds 1-6, 1300 CE: southern Mesopotamia ~1.8M at 2500 BCE falling to ~1.4M (soil 0.52; ~2.7M without), soil elsewhere ~0.9-1.0. Mean error 1.64x (1.53x), but regions whose soil barely changed moved as much (North Africa 8.2 -> 6.1, Sub-Saharan Africa 36.1 -> 28.9): six-seed means swing ~0.1 between code versions (every change reshuffles the seeds' chance events), so differences under ~0.1 are noise. Kept because it is real; the Middle East (12.3, target 16.5) is lower partly for it |
| 2026-12-01 | Abrupt climate events (worldgen 1.6.17, histsim 0.10.12). The climate already had the end of the Younger Dryas and the green Sahara's end; worldgen now adds two dated northern-hemisphere events (`climate_history.EVENTS`, on every world, ramping over 30 years): the 8.2 ka event (6250-6100 BCE: up to 1.5 C colder toward the pole, rain x0.8 at 20-45 N) and the 4.2 ka megadrought (2200-1900 BCE: rain x0.7 at 20-45 N), and a `flood_factor` in the climate state (rivers fail with them). history-sim's floodplain farming (water and silt) follows the flood factor. Earth, three seeds: famine deaths in 6250-6100 BCE ~3-4.5k a year (0.6k), in 2200-1900 BCE ~55-120k a year (~14-42k); state collapses bunch in 2200-1900 BCE (2-5 a seed) and none in the next three centuries (4-5). North China's states were not knocked back (in states 61% -> 94% through the drought). Earth, seeds 1-6, 1300 CE: mean error 1.53x (1.55x), 7 of 13 in band, world 410M; Sub-Saharan Africa 36.1, Europe 66.2, India 73.6, China 90.1. First kingdoms: Mesopotamia ~2790 BCE (~3140), Egypt ~1400 BCE (~1900; farming reached the Nile later in two seeds, ~2400 and ~1800 BCE), North China ~3840 BCE (~3980), the Indus ~2280 BCE. Generated worlds to 1 CE: 418M |
| 2026-12-01 | Settled foragers (histsim 0.10.11). Europe and the Mediterranean were ~1,000-3,000 years late because the Fertile Crescent tamed its own wheat late (~6100-8300 BCE by seed; cultivation from ~9500) and its core filled slowly; the sim's Levant was thin foraging land (~2-3 people per 100 km2, plant growth only), where the Natufians were among the densest, most settled foragers anywhere, living on stored wild cereals. Doubling the taming rate fixed Europe but brought Africa's sorghum back to ~9000 BCE and overfilled Africa and the Americas (three seeds, 1.70x). Now: each cell's wild harvest (0..1, the best native storable wild staple: wild wheat and barley, rye and oats, wild rice, sorghum and millets, pulses; not teosinte, roots or fruit) raises forager capacity (x1 + `wild_harvest_bonus` 1.0) and the taming odds of crops there (x1 + `wild_harvest_taming` 3.0 / difficulty^2: harvesting helped most where the wild plant was easy to make a crop; wild sorghum was harvested ~3,000 years at Nabta Playa before tamed forms). Unscaled (three seeds): sorghum ~9000 BCE again, Africa 69M. Earth, seeds 1-6, 1300 CE: mean error 1.55x (1.55x), 7 of 13 in band (5), world 413M (377, now in band); Sub-Saharan Africa 36.6 (46.2, on target), Europe 66.0 (59.1), India 74.9 (65.7), Japan and Korea 12.7, China 95.1 (80.9); South America 27.6, North America 9.3, SE Asia 22.7 still high. Fertile Crescent wheat tamed 7740-9285 BCE (median ~8760); sorghum 2915-8820 BCE; origins 10-14 per run. Farming reaches Greece ~5210 BCE (5285 before; real 6500), Germany ~4435, Britain ~4085, the Ganges ~4950. First kingdoms: Mesopotamia ~3140 BCE (~2490; real ~3000), Egypt ~1900 BCE (~1380), North China ~3980 BCE (~2610; early, real ~1900-1600). Generated worlds to 1 CE: 423M |
| 2026-12-01 | Two crash fixes (histsim 0.10.10), and the western Mediterranean (tried, reverted). Earth farms the western Mediterranean ~1,500-3,000 years late (southern Italy ~3200-3900 BCE, real ~6000; Portugal ~1200-3100 BCE, real ~5400): farming creeps overland through the Balkans, Italy and France, where the real Neolithic (Impressa, Cardial) came by canoe along the coasts. Tried (three seeds): seafaring colonists who settle good coastal land 100-500 km away without the foragers' welcome (`sea_pioneer_rate` 0.0005, `sea_pioneer_km` 100-500): the Mediterranean ~1,000-1,500 years earlier, but maize sailed the Gulf of Mexico (North America 21.9M, target 3.8) and rice reached Korea and Japan ~5500 BCE (real ~1500, ~900); only where the crop pays 5x foraging: the Mediterranean gain went too; plus coastal foraging scaled by the sea's fish (worldgen's `fish`, 0.25-2x around Earth's coastal mean 0.53): the Mediterranean moved a few hundred years in two seeds, Korea and Japan earlier still, mean error 1.70x (1.69x). Reverted, saved as claude-patches/histsim_seafarers_sea_richness.patch. On the way, two crashes: a state founded since the last summary had no entry in `people` when a capital fell (`_capital_falls` and `_notable`): it now counts as small (or by its land), with a test. The west Mediterranean stays open; Greece and the Balkans are themselves ~1,000 years late |
| 2026-12-01 | Manioc and yams frost-tender (worldgen 1.6.16, histsim 0.10.9). The tropical root crop counted as suitable down to 35 S and up to 35 N, where the coldest month is 7-12 C (the Pampas, the American South), and was bred to ~0.5 there by 1 CE. It is killed by frost (manioc grows 8-24 months, yams and taro all year). worldgen gives frost-tender species a coldest-month limit (`Species.frost`): suitability fades from full at 15 C to none at 10 C, for the tropical root crop only (sorghum is an annual of the warm season; the tree crop mixes olives and bananas). history-sim's growing-season check passes `coldest_month_c` through so the same limit holds there (it had a hard cut at 10 C). Suitable manioc land at 30-35 N: 14 cells (136), at 30-35 S: 106 (148, the rest southern Brazil, where the Guarani grew it). Earth, seeds 1-6, 1300 CE: mean error 1.55x (1.61x), 5 of 13 in band, world 377M; South America 27.9 (32.0): the Pampas 2.9, the Chaco 6.6 (targets 0.8, 0.7); North America 7.0 (8.6); Sub-Saharan Africa 46.2 (three seeds had dipped to 26 by chance). Generated worlds to 1 CE: 423M (375M) |
| 2026-11-30 | Towns sooner on hemmed-in farmland (histsim 0.10.8). Egypt's first kingdom came ~1010 BCE (real ~3100) though the Nile had ~0.9M people by 3000 BCE (real ~1-1.5M at unification): it had no town at all until ~2500 BCE. Towns wait `town_delay_years` 2000 of farming in each cell (and `town_ramp_years` 3000 to full size), states 4000, cut by up to `circumscription_sooner` 0.4 on hemmed-in land (Carneiro); the town clock had no such cut. Now hemmed-in land shortens it too (`town_circumscription_sooner` 0.4): a river oasis or a valley between desert, mountains and sea packs its people together. Earth, seeds 1-6, 1300 CE: largest Nile town 7,000 at 3000 BCE and 30,000 at 2500 (was none and 1,500), Mesopotamia's 42,000 at 3500 BCE (was ~4,600); first kingdoms: Mesopotamia ~2490 BCE (~2260), Egypt ~1380 BCE (~1010), the Indus ~1650 BCE, Mesoamerica ~1050 BCE. Mean error 1.61x (1.57x), 4 of 13 in band, world 391M; South America 32.0 (26.6). Tried and dropped (three seeds): the state clock cut 0.6 on hemmed-in land (more Nile states by 2500 BCE, 17%, but no earlier kingdom), and states travelling cheaply along big rivers (`state_river_cost` 0.4 on rivers over 1,000 m3/s: Nile states stayed 60-100k; saved as claude-patches/histsim_state_river_travel.patch). Egypt stays late because its farming arrives ~4300 BCE (real ~5000), states wait on the farming clock even where big towns stand, and the Nile's states stay many and small. Generated worlds to 1 CE: 375M (357M) |
| 2026-11-30 | Foragers hold out until farming clearly pays (histsim 0.10.7). South America had 47M at 1300 CE (target 15): eastern Brazil, the Pampas and the Chaco fully farmed by ~4500-3000 BCE (real: Tupi ~1-1000 CE, the Pampas and Chaco hunters until Europeans). Not the cause: canal irrigation (canals only under a state barely moved it and cost the paddy lands people: reverted, saved as claude-patches/histsim_canals_need_state.patch), nor grassland (the Chaco is dry forest; foraging there is no richer than elsewhere, ~0.05 people per km2). The latitude rules work (maize bred to ~0.75 in Mesoamerica, ~0.1-0.2 at 30-45 degrees) but even poorly bred maize fed ~3x foraging, and foragers switched at 2.5x. `farming_advantage` 2.5 -> 5: foragers take up farming readily only once it would feed 5x what foraging does (farming in Europe and Mexico paid 8-15x, so they still switch). Tried 8 (three seeds): Europe 30M, India 47M, mean error 1.84x. Earth, seeds 1-6, 1300 CE: mean error 1.57x (1.69x), 6 of 13 in band, world 386M; South America 26.6 (46.9), North America 7.8 (13.5), Sub-Saharan Africa 49.3 (54.9), India 70.0, Europe 56.6 (out of band). Farming reaches the Balkans 5468 BCE (real 6200), Germany 4213 (5300), Britain 3833 (4000), eastern North America 1120 BCE (crops ~2000 BCE, maize ~900 CE), the Congo 1218 BCE (1000-500); the Pampas are still farmed (1523 BCE) and Iberia late (2135, real 5500). First kingdoms later: Mesopotamia ~2260 BCE (was ~3050-3450), Egypt ~1010 BCE, North China ~2560. Origins 11.0 per run. Generated worlds to 1 CE: 357M (518M); world 22 seed 3 thin (no empire by 1 CE, 32% in states). Still open: manioc grows to 45 S (frost-tender: only maize and sorghum are day-length limited), the Pampas and Chaco, Iberia, mainland SE Asia (19.6, target 6.5) |
| 2026-11-30 | Africa's grains slower to tame (worldgen 1.6.15, histsim 0.10.6). Sub-Saharan Africa had 91M at 1300 CE (target 37): southern Africa 17.8M (2.7), East Africa 12.4M (4.4), filled ~2,000 years early because sorghum and millets were tamed as early as wheat (~8000 BCE; their range is 3.5x wheat's and their foragers as crowded). In reality wild sorghum was harvested ~3,000 years (Nabta Playa, ~6000 BCE) before tamed forms appear (~3000-2500 BCE). The dry grain's taming difficulty (which divides its odds and lengthens its breeding) 1.1 -> 2.0, as maize's, rather than trimming its real wild range. Tried 3.0 and 4.5 (three seeds): Africa 20M and 19M, the Congo farmed only ~135 CE, India short. Earth, seeds 1-6, 1300 CE: mean error 1.69x (1.71x), 7 of 13 in band, world 441M; Sub-Saharan Africa 54.9 (90.9): southern Africa 8.8, East Africa 6.5, Congo 5.0, Sahel 7.2 and 8.6 (targets 3.2, 4.5), Guinea coast 4.9 (9.4: yams too weak?). Farming reaches West Africa ~2600 BCE (real ~2500-1000), the Congo ~2100 BCE (~1000-500), East Africa ~3200 BCE (~500 BCE-1 CE) and southern Africa ~240 BCE (~200-500 CE). Taming is chance-driven, so some seeds still tame the grain early somewhere. Generated worlds to 1 CE: 518M |
| 2026-11-30 | The green Sahara (histsim 0.10.6, worldgen 1.6.14). Africa's grains were tamed ~4,000 years early and Egypt farmed late, with no wet phase in the climate. worldgen's climate history now adds the early-Holocene summer monsoon (precession: northern summers nearest the sun): up to 400 mm a year more rain around 19 degrees N (Gaussian, 6.5 degrees wide), full ~8500-5000 BCE, fading out by ~2700 BCE, as `extra_rain_mm` in the climate state (added outright, not as a factor on today's desert rain). The Sahara gets ~300 mm (today ~30), Arabia ~430 (~95), the Sahel ~620 (~410). history-sim adds it to the rain foragers live on and to farming's weather. Effects: farming reaches the Nile overland ~6300-4100 BCE (real ~5500-5000; before, it waited until ~3000 BCE), Egypt's first kingdom ~2150 BCE (was ~1100 BCE; real ~3100). It did not delay Africa's grains: most early tamings are outside the band (Congo edge, Kenya, Ethiopia, India), and crowding, not richness, drives taming. Tried and dropped: farmers crossing deserts to good land cut off from where they farm (within 500 km): not needed once the Sahara was green, and it let farming jump rainforests (East Africa ~6800 BCE, the Mississippi ~5200 BCE). Earth, seeds 1-6, 1300 CE: mean error 1.71x (1.67x), 7 of 13 in band, world 473M; Sub-Saharan Africa 90.9 (71.5), Europe 62.6 (68.1, out of band), Mesopotamia's first kingdom still ~3050 BCE. Generated worlds to 1 CE: 547M (651M) |
| 2026-11-30 | Where farming began, and how fast it spread (histsim 0.10.5, worldgen 1.6.13). Checking where the first kingdoms rose on Earth (six seeds) found the steppe, China and Greece ~1,000 years early and Egypt ~3,000 late, and traced it to the farming cradles: Earth's wild ranges let wheat reach the Pontic steppe, rye and oats spread 1,500 km into Russia and Scandinavia, and sheep and goats 1,800 km into Europe, and foragers tamed animals wherever they ranged. Three changes, each from history rather than a fixed centre: (1) who tames animals (`farming.KEEPERS`): cattle, sheep and goats, pigs and fowl mostly by people who already grow a crop (they could pen captured young and feed them on crop waste; aurochs ranged from Spain to China but were tamed only in the upper Tigris and Euphrates and at Mehrgarh), horses and camels by people who already herd, llamas by anyone; others keep `animal_keeper_share` 0.02 of the odds; (2) Earth's wild ranges trimmed to the real ones (worldgen 1.6.13, `earth_data.REACH_KM`: wheat 350 km, rye and oats 200 km from Transcaucasia, sheep and goats 450 km; wild cattle and boar stay wide); (3) with the false European cradles gone, farming was seen to spread ~10x too slowly (a cell with one farming neighbour took ~500 years: ~0.1 km a year, against ~1 km a year from Anatolia to Britain), so `spread_rate` 0.012 -> 0.036; and farming now advances into foragers' land with its staple (`farming.STAPLES`: grains and root crops), pulses, fibre and tree crops leading only at `follower_lead` 0.1 (beans and squash went north with maize). Tried: 6x (Europe 1,000-2,000 years early), 2x (Europe late, Iberia 1800 BCE), a lower `frontier_floor` (barely slowed the Americas: their leading crops were fully welcome), slowing young crops (American beans and tree crops were as well bred at their frontier as wheat entering Europe). Earth, seeds 1-6, 1300 CE: mean error 1.67x (1.62x before), 8 of 13 in band (4 before: Europe 68.1, China 83.3, India 78.7, Indonesia 6.6, Japan and Korea 12.2, North Africa 9.1, Middle East 13.2, Mesoamerica 6.0), world 461M; Sub-Saharan Africa 71.5, South America 45.0, North America 13.9 and SE Asia 23.7 too high. Farming arrives in the Balkans 6120 BCE (real 6200), Central Europe 5782 (5500), Germany 5163 (5300), France 4663 (5000), Britain 4815 (4000), Ganges 4455; Iberia still late (3320, real 5500). First kingdoms: Mesopotamia 3051 BCE (median; real ~3000), Egypt 1126 BCE (was 112 CE; real 3100), Yangtze 3939 and North China 3139 (early), Pontic steppe 2089. Origins per run 10.5 (was ~18). Still to do: Africa's grains tamed too early (~6500 BCE in the Sahel, real ~3000-2500), maize in eastern North America ~3,000 years early, farmers crossing deserts (Sinai to the Nile, Iran to the Indus), Iberia. Generated worlds to 1 CE: 651M (508M before) |
| 2026-11-29 | The rest of O1 part 2 (land-only arrays, compiled growth and migration, and the small costs found re-profiling Earth after 1 CE) is handled with O2, after phase 5, so the code is reworked once; next is phase 5 |
| 2026-11-29 | Phase 6 done (histsim 0.10.3). O1 part 2, fifth round (histsim 0.10.4): calibration had slowed runs ~5x, nearly all of it farming's crop exchange (a wide binary dilation every 50 years); now compiled running sums along rows, exactly the same cells. Plus the storable crop share once a year and each great drought's land once. Same history (fingerprints identical, world 31 and Earth); world 31 seed 1 to 1 CE 494 s -> 182 s (55 years/s), Earth to 4000 BCE 356 s -> 107 s |
| 2026-11-26 | Region by region (histsim 0.9.1, worldgen 1.6.5). Tracing each region's gap to a cause: (1) the plough never reached the Near East, Egypt or India: it needed farmers who keep cattle in every cell on the way, Earth's tsetse (climate-modelled) covered Bengal and the Deccan, and desert floodplains weren't pasture for cattle. Now tsetse is African only on Earth (worldgen), herds graze desert floodplains as scrub, and cattle herders keep and pass on the plough (farmers use it); (2) China had no canals before 1 CE and Korea and Japan never: canals were found only in dry country. Wet-rice farmers now count as canal country (paddies are canal works); (3) iron was found ~250 BCE and stayed in India: it needed ore within 300 km to be used at all. Now only the first find needs rich ore and bronze smiths; once known it is smelted anywhere (bog iron, laterite), herders included; rarity 400, lag 2,800 years; (4) Russia was farmed at 12-20/km2, fully intensified, forest and steppe alike (real ~2-5, the steppe the nomads'): cold-forest soils are now leached (podzols, worldgen), and mounted herders raid open farmland within `raid_km` 300 (`raid_burden` 0.85 at full pressure, by how open the land lies: grass steppe 1, scrub and desert 0.4, savanna 0.3, forest and hills 0.25; half inside a kingdom; floodplains sheltered), so farming stops at the forest edge; (5) Japan and Korea farmed rice since ~3500 BCE but stayed at intensity ~0.05 and 1-2/km2: thin land intensified too slowly to start. Farmers now start from half the best methods within `intensity_reach_km` 400 (across narrow seas too: Yayoi paddies came ready-made); (6) malaria (worldgen) needs a warm year, not just a hot summer: mild in Japan, Korea, the Po; (7) the paddy bonus applied on hillsides: now level land only (twice as steep with terraces). Also crop exchange 400 -> 500 km (wheat across Sinai). Earth, seeds 1-3, 1400 CE, millions sim/real: total 276-386/370; Europe 44-61/50, Russia 12-18/10, China 60-65/75, India 49-55/75, mainland Southeast Asia 29-32/12, Japan and Korea 3-4/15, Middle East 12-18/18, North Africa 5-9/8, Sub-Saharan Africa 9-70/50, Mesoamerica 1-4/15, South America 22-54/12, North America 5-20/2, Indonesia 1-3/8. First iron ~1740 BCE (Earth 1200). Worlds 31 and 22 to 1 CE: 303M people, plough 4610, bronze 4327, writing 3267 BCE. Still off: Southeast Asia (fully intensified monsoon uplands), Japan and Korea, Indonesia, Mesoamerica, and Africa and South America swing widely between seeds. Then: level paddies off the floodplains are watered by streams and ponds (up to worldgen's fresh water, ~0.5-0.6 in humid land, of the way to the irrigated ceiling, on the level share of the cell); pigs and tropical roots harder to tame (difficulty 1.0 and 1.2 -> 1.5, worldgen: pigs were first 'farming' in France and Thailand ~9400-9000 BCE); iron first smelted near rich ore by copper smiths after long practice (rarity 60, lag 2,500 years). Earth, seeds 1-3, 1400 CE: total 300-435/370; China 66-76/75, Europe 46-67/50, Russia 13-15/10, Middle East 13-15/18, North Africa 6-8/8, India 41-61/75, mainland Southeast Asia 32-36/12, Japan and Korea 2-7/15, Sub-Saharan Africa 11-123/50 (sorghum first tamed 8900-3700 BCE by seed: late, and the Sahel is still barely farmed by 1400; early, and Africa fills), South America 5-48/12, North America 3-22/2, Mesoamerica 4/15. First iron ~2400 BCE (2 of 3 runs). Worlds 31 and 22 to 1 CE: 357M people. Known causes left: tropical dry forest holds the same people per km2 everywhere (Southeast Asia, South China, the Cerrado and miombo alike: real soils differ, Earth needs a soil map); Mesoamerica has no small-river irrigation or raised fields (canals need a big river); Africa's and South America's totals hinge on when their first crop is tamed. Then an Earth soil map (worldgen 1.6.6, `earth_data.SOILS`): 19 regions after the FAO-UNESCO Soil Map of the World blend fertility toward their soils' (poor: the Indochina uplands, Borneo, the Brazilian and Guiana shields, Amazon terra firme, the miombo belt, the Congo basin, the Canadian and Fennoscandian shields, the US southeastern coastal plain; rich: Deccan vertisols, the loess plateau and North China plain, Indo-Gangetic alluvium, the Ethiopian, Mexican, Guatemalan and Javanese volcanic highlands), before river silt. Earth, seeds 1-3, 1400 CE: total 361-404/370; China 68-77/75, India 65-68/75, Sub-Saharan Africa 40-70/50 (was 11-123), Europe 36-67/50, Russia 12-21/10, Middle East 12-16/18, North Africa 7-9/8, mainland Southeast Asia 29-35/12 (uplands down to ~10/km2, but all of it farmed and intensified since ~5000 BCE), Japan and Korea 2-5/15, Indonesia 1-3/8, Mesoamerica 4-7/15, South America 17-44/12, North America 5-15/2. First iron ~700 BCE in all three runs. Generated worlds unchanged (Earth only). Then rice's timing: it reached the Red River by ~7000 BCE and Thailand by ~5300 (real ~2500 and ~2300 BCE) at about the real pace, so it started too early and too far south. Worldgen: no mainland Southeast Asian wild-taro homeland (yam and taro farming is attested in New Guinea; the mainland farmed rice first), wild rice's reach 800 -> 600 km, rice difficulty 1.2 -> 1.5; histsim: `latitude_adaptation` 0.05 -> 0.08 (crops slower north and south). Earth, seeds 1-3, 1400 CE: total 332-375/370; mainland Southeast Asia 22-27/12, China 60-74/75, India 49-62/75, Europe 49-62/50, Russia 11-20/10, Middle East 14-19/18, North Africa 7-10/8, Sub-Saharan Africa 15-92/50, Japan and Korea 3-5/15, Mesoamerica 4-6/15, South America 15-46/12, North America 5-16/2. First iron ~1280 BCE, bronze ~3730, writing ~2680. Worlds 31 and 22 to 1 CE: 344M people. Tried and reverted: crops maturing slower by latitude from where they were first tamed (3% or 5% per degree, floor 0.2). North America stayed 5-18M (maize is tamed at 23-25N, within wild teosinte's real range up to ~28N, only ~8 degrees from Texas), while India fell to 28-59M and the Middle East to 9-17M (their crops came from far north). North America's excess is Texas, Louisiana and Oklahoma farmed at 5-10/km2 since ~5600 BCE: it needs a cause of its own (the Chihuahuan and Tamaulipan dry belt, or what kept maize a minor crop in the east until ~900 CE). Then North America (histsim 0.9.3, worldgen 1.6.7): maize and beans were tamed at 23-29N (teosinte's wild range reached ~28N, wild legumes Texas at 31N), so Texas farmed from ~5900 BCE. Earth's wild ranges now follow the real ancestors: Balsas teosinte reach 400 -> 250 km (to ~23N), wild legumes 600 -> 400 km (to ~28N, short of Texas). Crops also mature over `crop_maturity_years` x difficulty (was x sqrt(difficulty)): maize ~5,000 years from taming to a staple, rice ~3,750, wheat 2,500. Earth, seeds 1-3, 1400 CE: North America 4-10/2 (farmed ~1-3/km2, Texas 5-7, from ~4200 BCE; inside the scholarly range for 1492, ~2M Ubelaker to ~7M Thornton), South America 12-25/12, Sub-Saharan Africa 33-54/50, mainland Southeast Asia 21-23/12, China 62-69/75, India 43-57/75, Europe 34-65/50, Russia 9-21/10, Middle East 12-14/18, North Africa 4-8/8, Japan and Korea 2-3/15, Mesoamerica 4/15; total 251-333/370 (a little low). Iron was found in only one run (~410 BCE) Then Japan and Korea (histsim 0.9.4, worldgen 1.6.8). (1) Canals (paddy works) reached Korea in only one seed of three, never Japan: knowledge passed only through farmers with river land to water, and Shandong and Liaodong have none, while a find in Korea counted as mere spread from China (within `tech_independent_km`) that never came. Now any farmers pass canal knowledge on (it is found on river land, and waters only irrigable land and paddies). (2) Japan's plains had poor soil (0.46-0.49: the leached default of temperate rainforest); Earth's soil map now has the Japanese arc's volcanic ash and alluvium (Kyushu, the Inland Sea to the Nobi plain, Kanto: 0.75). (3) Cattle and pigs could not live in temperate rainforest (western Japan, Fujian), so Kyushu kept no cattle and the plough never crossed from Korea; now they can (worldgen, all worlds). Tried and reverted: level land for paddies to 20 m/km (40 with terraces): Japan +0.5M, mainland Southeast Asia +5M. Earth, seeds 1-3, 1400 CE: Japan and Korea 4-8/15 (Japan 1.0-4.1, ~10 real; plough and canals now ~everywhere there), China 60-73/75, India 45-54/75, mainland Southeast Asia 17-23/12, Europe 48-61/50, Russia 12-13/10, Middle East 13-17/18, North Africa 8/8, Sub-Saharan Africa 67-76/50, South America 4-42/12, North America 3-7/2, Mesoamerica 2-4/15; total 323-353/370. Japan's spread is East Asia's start: rice or pigs first tamed there 9425-7825 BCE by seed; at 1400 its farmland is fully worked at 10-20/km2 (real ~25 average). Worlds 31 and 22 to 1 CE: 357M people Then Mesoamerica (histsim 0.9.5, worldgen 1.6.9): central Mexico is fully intensified hoe farmland at 11-15/km2 (no plough or manuring, which raise the rain-fed ceiling ~70% in the Old World), and the Maya lowlands sit at 0.5-2/km2 with intensity crawling 0.01 -> 0.15 over 3,000 years (central Mexico's methods ~1,000 km away, beyond `intensity_reach_km`). Maize now feeds 1.5x a wheat-like grain (1.3 before; far more grain per field and per seed sown). Richer maize pushed semi-arid Texas and the Oklahoma woodlands past the point where farming takes off, so: Earth's humid grasslands (the tallgrass prairie, the southern plains, central Texas, the Pampas, Uruguay; `earth_data.GRASSLANDS`, which the climate alone made temperate forest) are grassland, and hoes can't break grassland sod: (1 - `sod_breaking` 0.75) of it away from river bottoms is farmable until the plough (Plains villages kept to the bottoms; the Pampas stayed hunters' land). Tried and reverted: maize 1.7x (Mesoamerica 5-8M, but North America 6-21M: the eastern woodlands filled to 6-17/km2); dry-season irrigation (canals worth digging where `rain_seasonality` is high, streams and springs watering level fields: highland Mexico found canals in one seed of three, the Basin rose only ~11 -> 15/km2, and the Sahel lifted Sub-Saharan Africa to 78-87M); a highveld grassland entry (likely cut Africa, which has no plough). Earth, seeds 1-3, 1400 CE (with the highveld entry, dropped after): Mesoamerica 2-6/15, North America 1-9/2, South America 26-37/12, Sub-Saharan Africa 30-44/50, China 45-73/75, India 39-54/75, Europe 45-61/50, Russia 12-16/10, Middle East 10-15/18, North Africa 4-6/8, mainland Southeast Asia 12-23/12, Japan and Korea 3-7/15; total 288-303/370. Seed noise now hides effects of a few million: compare on six seeds next. Mesoamerica's gap needs a cause other than maize's value Then a six-seed baseline (seeds 1-6, 1400 CE, mean (range)): total 312 (235-410)/370; Europe 58/50, Russia 15/10, China 59/75, India 45/75, mainland Southeast Asia 16/12, Indonesia 1/8, Japan and Korea 4/15, Middle East 15/18, North Africa 7/8, Sub-Saharan Africa 50 (21-123)/50, Mesoamerica 4/15, South America 30 (24-36)/12, North America 4/2. Then South America (histsim 0.9.6, worldgen 1.6.10). Its excess was the subtropical lowlands (Paraguay, southern Brazil, the Pantanal, the Sao Francisco valley: fully intensified at 6-13/km2, farmed since 6600-8300 BCE, half of it on big-river land), while the Andes were nearly empty (Cuzco's cell had soil 0.20). Worldgen: wild manioc's reach 700 km (it spread over the whole continent and was tamed in Paraguay, Venezuela and Ecuador); Earth soils for the central Andean valleys (0.65), the Titicaca basin (0.60), the caatinga (0.35) and the Chaco (0.40); and, on every world, hot wet lowland soils are leached (oxisols and ultisols: up to `TROPICAL_LEACHING` 0.6 of the way to 0.25, from 18-24 C and 900-1,500 mm; volcanic soil, river silt and Earth's soil regions renew them). Earth, seeds 1-6, 1400 CE, mean: South America 19.5/12 (was 28-30), mainland Southeast Asia 15/12, Sub-Saharan Africa 54/50, India 41/75, China 61/75, Japan and Korea 4/15, Mesoamerica 3/15, Europe 53/50; total 296/370. Generated worlds 31 and 22 to 1 CE: 308M (was 346M). The Andes stay ~1.5M: thin first farming there barely intensifies (Cuzco 0.8/km2, intensity 0.07), and mountain cells use the cell's mean temperature (Cuzco 6.5 C vs ~12 in the valley). Cross-cutting: the best land is too thin (lower Yangtze ~45/km2, Paris ~16; real ~100-250 and 30-40) and poor land fully intensifies in time, so dense cores fall short while margins fill Then the ceiling by land quality (histsim 0.9.7): the intensification ceiling scaled with arable / 0.6 up to 1 and down to 0.3, so all good land was capped alike and poor land kept a third. Now x (arable / `ceiling_quality_ref` 0.6) ** `ceiling_quality_power` 2, from `ceiling_quality_min` 0.15 to `ceiling_quality_max` 1.5 (the lower Yangtze ~1.3, arable 0.3 land 0.25). Earth, seeds 1-6, 1400 CE, mean (range): China 68 (55-76)/75 (was 60.5), India 48 (33-55)/75 (41), mainland Southeast Asia 11.5/12 (15), Europe 62.5 (51-70)/50 (53: between real 1340, ~75, and post-plague 1400; no plague in the sim), Sub-Saharan Africa 43 (9-90)/50 (54), South America 18/12, Mesoamerica 4/15, Japan and Korea 5/15, Russia 13/10, Middle East 14/18, North Africa 7.5/8, North America 6/2; total 307 (261-370)/370. Generated worlds 31 and 22 to 1 CE: 357M (was 308M) Then a cell-by-cell check against HYDE 3.3 (histsim 0.9.8: `histsim score`, analysis/hyde.py and earth_targets.py). Comparisons are now at 1300 CE, before the Black Death. Each of 13 regions gets a blended target, the median of the standard estimates (HYDE alone has India at 137M, the others 75-96M), and HYDE's map rescaled to those targets gives the pattern. Earth, seeds 1-6, 1300 CE, sim/target (range): Europe 57/75 (72-78), Russia 13/6, China 73/75, India 48/91 (75-137), mainland Southeast Asia 7/8, Indonesia 0.5/7, Japan and Korea 5/12.5, Middle East 14/19, North Africa 3.5/10.5, Sub-Saharan Africa 41/37, Mesoamerica 4/22.5, South America 18/24 (the old 12M was a low count; the Americas' targets are 1492 figures without the low counts), North America 6/4; world 303/400. 3 of 13 regions in range, mean error 2.1x, pattern overlap 0.53. What the map shows: cells on rivers of 1,000-10,000 m3/s hold 2.2x HYDE's people (arid ones 4.9x), while land away from big rivers holds 0.45x, worst where it is hot (25 C+: 0.21), dry (rain under 3/4 of evaporation: 0.2-0.34), with a short growing season (under 7 months: 0.25-0.33) and near coasts (0.34). Tried and reverted: limiting dry-country river land to a band 0.4 x sqrt(discharge) km wide (worldgen): the world fell to 233M, India to 23M, Africa to 16M, as dry regions' farming starts and grows from river land. Rain-fed hot, seasonal land has to carry its share first Then hot seasonal farmland (histsim 0.9.9). A live run to 1300 showed three kinds of shortfall: (1) South India was barely farmed: herders held the Deccan, Karnataka and Tamil Nadu until 0-1000 CE or for good (real farming ~3000 BCE), because pigs and fowl counted toward herding (Deccan at 2000 BCE: herding 1.18/km2 against farming 0.46, mixed 0.81). Pigs and fowl are farmyard animals: they now add to farmers' food like a second crop (`FARMYARD` in systems/farming.py) and not to herding; (2) northern Nigeria, the Sahel and Ethiopia are stuck at 0.5-1.3/km2 with intensity 0.03-0.08 (the slow-start trap, no intensive neighbours within `intensity_reach_km`); (3) central Mexico and Jalisco are fully intensified but capped by the hoe ceiling (9-16x; the Deccan with the plough 21x, the Ganges 49x). Also: dry-farming fringes (Syria's Jazira, Iran) are rated arable 0.01-0.03. Tried and reverted: `intensify_floor` 0.5 -> 1.0 (mean error 2.08x -> 2.28x: Russia 18M, North America 8.8M, Sub-Saharan Africa 46M, while India fell to 40M and China to 60M). `histsim score`, Earth seeds 1-6, 1300 CE, after the farmyard change (before): world 325M (297)/400; Europe 69 (57)/75 in range; China 78 (73)/75 in range; India 56 (48)/91; mainland Southeast Asia 9.8 (7.3)/8.3; Sub-Saharan Africa 33.5 (41)/37 in range; North America 6.9 (5.6)/3.8 in range; Russia 16.6 (13)/6.2; Middle East 12.9 (14)/19; North Africa 2.2 (3.5)/10.5; South America 16.6 (18)/24; Japan and Korea 5.4/12.5; Mesoamerica 4.1/22.5; Indonesia 0.4/6.7. 4 of 13 in range (3), mean error 2.18x (2.08x), pattern overlap 0.55 (0.54). Generated worlds 31 and 22 to 1 CE: 423M (was 357M). Next: the hoe ceiling for maize farmers (Mexico), the slow-start trap where no intensive neighbour is near (West Africa, Ethiopia, the Andes, Japan's start), dry-farming steppe fringes and North Africa, Russia and North America too full, Indonesia empty, and the Americas' low counts (Kroeber, Rosenblat) for the targets; then bring back the dry-country river band (saved as C:\Users\kaden\claude-patches\worldgen_river_band.patch; dry-season irrigation as histsim_dry_season_irrigation.patch there) once rain-fed land carries its share Then (histsim 0.9.10) the Americas' low counts (Kroeber 1939, Steward 1949, Rosenblat 1954, and Sapper 1924 and Dobyns 1966 at the high end) join the targets, and a region's accepted band is the middle half of its sources when it has four or more (else all of them), so one outlier no longer stretches it: Mesoamerica 19.1 (band 5.3-22.6), South America 15.2 (7.3-23.6: the sim's ~17 is in band, so it was never overfull), North America band 3.5-4.3. Mesoamerica: central and western Mexico hold 3.5 of its 4.1M, fully intensified at 5-9/km2 (blended HYDE 25-50); the lowlands, Central America and the Gulf sit at intensity 0.03-0.5. Manuring and rotation no longer need the plough (milpa with beans, chinampa muck, llama dung, West African compound fields). Earth, seeds 1-6, 1300 CE: world 334M/400, Europe 71/75, China 78/75, Sub-Saharan Africa 37.0/36.8, South America 16.9/15.2 (all in band), India 55/91, Mesoamerica 4.5/19.1, North America 7.2/3.8, Russia 18.6/6.2; 4 of 13 in band, mean error 2.07x (2.11x), pattern overlap 0.55. Generated worlds to 1 CE: 438M. But Mexico found manuring in only 1 of 6 seeds (that one reached 6.2M), and never writing, and canals in 2 of 6: discovery scales with how many people could find a technology, so a few million Mesoamericans far from anyone who knows it wait thousands of years (manuring rarity 12, lag 1000). Next: look at how isolated, smaller civilizations find technologies (real Mesoamerica had writing, canals and intensive fields with a few million people) Then fairer discovery (histsim 0.9.11): a technology's chance of turning up was summed over every cell that could find it and the cell drawn by population, so once the Old World knew something its many farmers near those who knew it took nearly all the draws, which were thrown away (within `tech_independent_km`: they would learn it by spread), and isolated peoples were rarely drawn. Cells within that distance of anyone who knows a technology now drop out of the draw (a box filter on the map; the exact check stays). First finds are unchanged. Earth, seeds 1-6, 1300 CE: Mesoamerica finds writing in 4 of 6 seeds (was 0), manuring in 3 (1), canals in 3 (2); population barely moves (4.7M, was 4.5M; 6.0M in the seed with all three): its fields stay at the rain-fed ceiling, as canals need irrigable land the highlands lack and the Maya and Gulf lowlands are leached and barely intensified. Score: 4 of 13 in band, mean error 2.08x, world 336M, Europe 68, China 80, India 57, Sub-Saharan Africa 35, South America 18, Russia 19, North America 7.3. Run time unchanged (~1,300 s for six seeds in parallel). Generated worlds to 1 CE: 452M Then the steppe (histsim 0.9.12). Russia/Ukraine held 19M (target 6.2): Ukraine's steppe was farmed at 16/km2 (blended HYDE ~3), the southern Russian steppe at 5.2 (0.6). Mounted herders held most of the land (200 of 312 peopled cells in Ukraine), but farmers held 93% of the people, packed into Dnieper, Don and Volga floodplain cells at 30-55/km2 inside settled kingdoms, sheltered from raids twice: floodplains cut pressure by up to 0.7 and kingdoms halved it. Now the floodplain shelter counts only in dry country (x flood_dry: Mesopotamia and the Nile keep it), and a kingdom's shield shrinks on open land (x (1 - 0.8 x raid_open): a fifth of it on grassland; Kievan Rus never held the steppe, the Horde did). Earth, seeds 1-6, 1300 CE: Russia/Ukraine 11.9 (Ukraine steppe 9.4/km2, southern Russian steppe 2.6, forest Russia 3.3 against 2.7), China 76, Europe 66, Middle East 14.9, Sub-Saharan Africa 37.7, South America 17.7, India 58, North America 6.9, Mesoamerica 4.7; world 326M; 4 of 13 in band, mean error 1.98x (2.08x). Generated worlds to 1 CE: 454M. Mesoamerica's lowlands are a slow-start case (Maya lowlands farmed from ~1900-1100 BCE, intensity 0.08-0.19 by 1300; Yucatan 1.1/km2 against ~24); a general fix for it waits until North America is not overfull (Plains grassland, eastern forest and Texas each 3-5x their blended HYDE density) Then North America (histsim 0.9.13): maize farmers held Texas by 3000 BCE and nearly all of the Plains, the eastern forests and Texas by 1500 BCE (real: the Southwest ~2100 BCE, the eastern staple only ~900 CE). Short-day tropical grains (`SHORT_DAY`: maize, sorghum and millet) are now bred slowly for long summer days poleward of the tropics: their maturity gains run at full speed to `short_day_latitude` 23 and fall over `short_day_span` 12 degrees to `short_day_floor` 0.15. Temperate crops moved toward the tropics are untouched (unlike the reverted crop_breeding_slowdown, which starved India's and the Middle East's wheat). Earth, seeds 1-6, 1300 CE: North America 4.3/3.8 (in band; was 6.9), Russia 10.7, China 74, India 56, Sub-Saharan Africa 36.6, South America 17.3, Europe 64 (just under its band; seed noise, its crops are untouched), Middle East 13.7, Mesoamerica 4.7; world 313M; 4 of 13 in band, mean error 1.94x (1.98x), pattern overlap 0.56. Generated worlds to 1 CE: 418M Then the slow start (histsim 0.9.14): `intensity_start` 0.1 -> 0.2, so newly farmed land with no intensive neighbour to borrow from compounds twice as fast at first, while intensive land barely changes (growth ~ 1.2 instead of 1.1). Earth, seeds 1-6, 1300 CE: India 62.6 (was 56), Japan and Korea 7.3 (5.0), China 80.6, Sub-Saharan Africa 40.1, South America 20.1 (all in band but India and Japan), North America 5.1 (just out of band; was 4.3), Indonesia 0.8, North Africa 3.2, Russia 10.7, Europe 64, Middle East 13.1, Mesoamerica 4.2 (no change: its lowlands need more than a faster start); world 337M; 3 of 13 in band, mean error 1.83x (1.94x), pattern overlap 0.56. Generated worlds to 1 CE: 466M Then Indonesia (worldgen 1.6.11, histsim 0.9.15 pins): Java was farmed with canals, manuring and iron but held 0.6-2.7/km2 (blended HYDE ~30): only central Java was volcanic on Earth's soil map, so west and east Java and Bali had leached rainforest soil (~0.4). All of Java, Bali and Lombok are now volcanic (0.85). Earth, seeds 1-6, 1300 CE: Java 4-6/km2 at intensity ~0.3, Indonesia 1.0 (was 0.8); world 339M; 3 of 13 in band, mean error 1.80x (1.83x). Java is still held back by slow intensification and malaria. (Pitfall: world caches are keyed by worldgen version; reusing 1.6.11, first used for the reverted river band, loaded that Earth until its cache files were deleted.) Then North Africa and the Middle East (histsim 0.9.16). Scoring fix: the Middle East box (from 30E) owned Egypt's Nile, so Egypt counted against the wrong target and HYDE's Egypt sat in both; North Africa now runs to 34E and is listed first (it owns Egypt and Sinai), and every region's HYDE value is now summed over the cells it owns (China's box owns the north of Vietnam and Burma): Middle East target 16.5 (14.0-19.1), North Africa and Egypt 9.2, mainland Southeast Asia 6.5. On 0.9.15's runs: mean error 1.74x (the sim unchanged). Where they fall short (sim/HYDE, millions): the Maghreb 1.0/4.8, Anatolia 1.9/4.4, the Levant 0.4/1.4, the Nile 2.3/4.4, Iran 1.9/3.2; Mesopotamia 4.3/1.5 (HYDE has Iraq's fall after 1258). A live run: Fes, Tunis, Aleppo, central Anatolia and Andalusia are held by herders at ~1/km2 (herding ~1.4/km2 against mixed farming ~1.2 at intensity 0, as mixed farmers get only 0.3 of the herds), and mounted herders' raids cut what farmland is left (central Anatolia and Andalusia 0.6 -> 0.13). Much Mediterranean farmland is 'Grassland' on Earth's biome map, where raids bite hardest. Tried and reverted: `mixed_herds` (now a setting) 0.3 -> 0.5: North Africa 6.9, Europe 73.7 (in band), 5 of 13 in band, but Russia back to 18.4 and mean error 1.88x. Next for the Mediterranean: tell its winter-rain farmland from the steppe (biome or rain season), rather than strengthen mixed farming everywhere Then (worldgen 1.6.12, histsim 0.9.17) a new worldgen field `winter_rain`: the share of the rain in the colder half of the year (Earth: from the real months; generated worlds: from the model's Mediterranean, monsoon and tropical-season terms). It tells Mediterranean farmland (0.64-0.95: Fes, Algiers, Andalusia, Aleppo, Anatolia, Galilee; also California and Iran) from the summer-rain steppe (~0.5) and monsoon lands (0.1-0.3). Mediterranean grassland is now open to raiders like scrub (raid openness 1.0 -> 0.4 as winter_rain goes 0.55 -> 0.75): hill country of terraces, groves and walled towns. Earth, seeds 1-6, 1300 CE: Anatolia 2.6 (was 1.9), Levant 0.5 (0.4), Middle East 11.9 (11.3), Europe 65.8 (in band), Russia 11.1 (unchanged), Maghreb 1.05 (unchanged: herders hold half its people, as herding out-feeds farming at intensity 0); 4 of 13 in band, mean error 1.75x (1.74x), world 343M. Tried and reverted: summer-dry grazing (pasture x 0.6 where winter_rain is high): the Maghreb fell to 0.6 and the Middle East to 8.9 (mixed farmers lose their herds' share too), mean error 1.85x (patch in C:\Users\kaden\claude-patches) Then India (histsim 0.9.18). India's gap was Bihar and Bengal (6.2M against 23) and the south (2.3 against 12); the upper Ganges, Deccan, Gujarat and central India were near target and the Indus over (16.6 against 10.4). Bengal's floodplain is mostly wetland, where worldgen cuts arable land by up to 0.6 ('marshes need draining first'), so Bangladesh counted 0.29 arable, and the ceiling's land quality ((arable/0.6)^2) gave its paddies under a quarter of the ceiling. For rice farmers the wetland cut is now undone in both their farmland and the ceiling's land quality (wet rice grows in standing water); the cleared-farmland cache now also refreshes when canals change the arable map. That made rice-wetland Egypt strong enough that in one seed rice went Indus -> Iran -> Mesopotamia (~2750 BCE) -> Egypt (~1500 BCE) -> up the Nile and across Africa (that seed's Africa 96 -> 168M). Rice now loses `summer_dry_rice` 0.8 of its suitability, rain-fed or river-watered, where the summer is dry (worldgen winter_rain, as for raids): Mesopotamia and Egypt 0.2, Bengal, the Yangtze and Japan 1.0 (rice reached Mesopotamia ~500 BCE, Egypt in the first millennium CE). Earth, seeds 1-6, 1300 CE: India 73.1 (was 62), Bengal and Bihar ~12 (6), world 388M (343), China 93, Europe 65, North Africa 7.1, Middle East 11.4, Sub-Saharan Africa 50 (seed 4 107), mainland Southeast Asia 18.1 (2.8x its target: the biggest overshoot), Russia 13.4, North America 5.2; 3 of 13 in band, mean error 1.85x (1.75x; seed noise moves it by ~0.1). Without the rice limit: world 401M, Africa 60, Middle East 14.5, mean error 1.74x Then coasts (histsim 0.9.19): Korea was on target but Japan short by about half (Kinai, Kanto, Nobi, Kyushu at 5-19/km2 against 22-38), and the HYDE map had coasts too thin worldwide, while only foragers ate from the sea. Settled farmers now add `fish_density` 4 people/km2 x worldgen's `fish` (shallow coastal seas and lakes; coastal land averages 0.53), unaffected by drought or intensity. Earth, seeds 1-6, 1300 CE: world 416M (in band; was 388), India 82 (in band; 73), Indonesia 4.0 (0.8), Japan and Korea 10.4 (7.7: Kyushu and western Honshu on target, Kanto and Nobi still about half), China 96, Europe 68.5, South America 25.3 (just over its band), mainland Southeast Asia 20.1 (3.1x), Sub-Saharan Africa 50.7, Russia 12.3, North America 5.1, Middle East 11.4, North Africa 6.9, Mesoamerica 5.3; 5 of 13 in band, mean error 1.59x (1.85x). Generated worlds to 1 CE: 535M Then phase 6 began (plan in section 5, 'Phase 6'). Step 1, epidemics (histsim 0.10.0, systems/disease.py): outbreaks break out at `epidemic_rate` 0.0015 a year per million townspeople, each with a deadliness from a Pareto tail (min 0.03, tail 1.3, max 0.6: 1 in 20 kills 0.3+ of the unimmune), and spread within their decade over `epidemic_rounds` 40: to neighbours with chance 0.6 x how densely peopled (full at 10/km2) and along trade routes (0.5 a route); survivors immune, halving every 40 years. Earth, seeds 1-6 to 1400 CE: 13-66 outbreaks killing a million or more per run; the worst kill 10-27M (China, India, Europe; Antonine- or Justinian-sized), none yet Black Death-sized (Eurasia-wide). 1300 CE score: 5 of 13 in band, mean error 1.57x (1.59x), world 392M (416), India 79, China 85, Europe 65, Sub-Saharan Africa 49, mainland Southeast Asia 18.9, South America 24; run time unchanged (~1,380 s for six seeds). Generated worlds to 1 CE: 512M Then step 2, flight from famine (histsim 0.10.1): droughts (worldgen's megadroughts, 20-300 years, 800-2,500 km, rain cut 20-50%) and volcanic winters already cut harvests, and people beyond what the land fed starved (half the excess a decade). Now `flight_share` 0.25 of that excess flees first, to peopled land with room within `flight_km` 400, each place taking people by its room (no more leave than the room within reach could take, which keeps the box sums exact), and `flight_deaths` 0.33 of those who flee die on the way or in clashes where they arrive; each great drought's famine and flight deaths and its refugees are tallied and told when it ends (from `drought_event_people` 0.5M). Historically, before ships, more died than fled (Ireland 1845-52 ~1M dead and ~1-1.5M emigrants is the high-flight case; North China 1876-79 and Bengal 1770 lost far more than left), so with these settings about 46% of the excess dies, 17% arrives elsewhere and 37% stays. Tried: half fleeing with nobody dying on the way (mean error 1.75x: refugees filled North America, to 9.8M, Russia and Africa) and half fleeing with a third dying (1.69x: Indonesia fell to 1.6, Europe 60.5). Earth, seeds 1-6, 1300 CE (0.25 and 0.33): mean error 1.62x (1.57x before flight), 4 of 13 in band, world 377M, Europe 67.4, Sub-Saharan Africa 40, Japan and Korea 11.2 (all in band), North America 3.0, Indonesia 2.8, India 66, South America 27.2, Russia 13; ~7 great droughts told per run, killing ~17M in all, 6M fleeing. Later steps: refugees as a cause of war (step 3) and famine as a cause of rebellion (step 4). Generated worlds to 1 CE: 486M Then step 3, nomads (histsim 0.10.2). Nomad states already formed (dense mounted herders, 38-64 per Earth run, peaks up to 17M) and ruled a steady 1-11M farmers. Now: (1) steppe surges: a nomad state with `surge_min_herders` 100k herders may unite the steppe about once in `surge_years_between` 500 years (not within `surge_cooldown` 300): for `surge_years` 80 its cohesion and drive are full, it is warlike (`surge_aggression` 1.5), its riders fight at `surge_military` 2x, and bordering nomad states submit; after, one ruling mostly farmers (`settle_share` 0.6) takes up their culture (a conquest dynasty); (2) great migrations: in a great drought, a herder people beyond what its land feeds (from `migration_min_people` 100k) may move (`migration_rate` 0.03 a year): `migration_share` 0.3 of it goes into farmland within `migration_km` 800 of where it lives, takes the land within 150 km (`migration_war_deaths` 0.1 of both sides die) and founds a state that surges for half the usual time; (3) refugee wars: neighbours swapping famine refugees (the population system now records each step's leavers and arrivals) want war more (`refugee_war` 1.0 x refugees / 2% of the smaller's people). First try (once in 1,500 years, 200k herders): 0-3 surges and 0-1 migrations per run. Earth, seeds 1-6, 1300 CE: mean error 1.61x (1.62x), 5 of 13 in band, world 381M; 2-5 surges per run (the biggest surged states 4-18M), 2-5 migrations of 50-100k people each (the Goths of 376 were perhaps 100-200k); farmers under nomad-origin rule now swing between ~1M and 6-12M over the centuries instead of a flat few million. Run time ~1,430 s (was ~1,380). Generated worlds to 1 CE: 496M Then step 4, collapse cycles (histsim 0.10.3). States already broke up when cohesion ran out (overextension, a quiet core). Now, after Turchin's secular cycles, crowding wears cohesion down too: each year a state loses `crowding_cohesion` 0.002 x the share of its people living above `crowding_from` 0.9 of what their land feeds (scaled to 1 at all of it) x its cohesion, and famine breaks it at a stroke: `famine_cohesion` 3.0 x the share of its people who starved or died fleeing that step (the population system now records famine deaths per cell). First try at 0.004: 432 collapses in six Earth runs (297 before) but the world fell to 352M, Europe out of band at 61.5 (mean error 1.63x); generated worlds' largest states fell below 8%. At 0.002: Earth, seeds 1-6, 1300 CE: mean error 1.62x (1.61x), 4 of 13 in band, world 385M, Europe 68.2 (in band), China 87.8, India 70.2, 494 collapses (62-99 a run). Generated worlds: steady 28-38%, churn 7-13%, largest state at its height 8-17%. Fixed: a collapsing state whose capital another state had taken crashed the run; its seat is now its greatest town left. Dark ages after a collapse come from the wars and lost trade already modelled; nothing extra yet. Run time ~1,260 s. Generated worlds to 1 CE: 508M |
| 2026-11-26 | Rebalancing farm capacity (histsim 0.9.1, worldgen 1.6.5). Compared region by region with real 1400 CE (McEvedy & Jones, Maddison): temperate and subtropical farmland was capped too low (Paris ~19/km2, North China ~9) and hot wet lowlands too generous. Changes: `rainfed_ceiling` 9 -> 11 (14 overshot Europe, Russia and South America); a malaria burden: what a cell feeds x (1 - `malaria_burden` 0.4 x worldgen's malaria field), with the parasite absent from Earth's Americas before 1492; herds graze flood-watered valleys (cattle, sheep and goats along the Nile: before, animals used rain only, so the Near Eastern herds never crossed Egypt and Africa south of the Sahara often never farmed); swamp forest (hot, very wet wetland, most of the Amazon and Congo basins on the map) counts as rainforest for stone-tool clearing; Earth: millet homeland in the Deccan (worldgen); `farmer_density` 1.0 -> 1.15. Tried and dropped: making floodplain silt a share of the cell by river width (fixed little in Amazonia, whose rivers really are huge, and starved the Nile and Mesopotamia). Earth, seeds 1-3, 1400 CE, millions sim/real: total 346-420/370; China 64-65/75, Middle East 16-18/18, North Africa 4-9/8, Sub-Saharan Africa 27-85/50, Europe 62-71/50, Russia 29-37/10, mainland Southeast Asia 29-34/12, India 42-49/75, Japan and Korea 2-3/15, Indonesia ~1/8, Mesoamerica 4-6/15, South America 28-43/12, North America 3-12/2. Worlds 31 and 22 to 1 CE: 263M people, plough 4457, bronze 3348, writing 2412 BCE Then tried, measured and reverted: canals judged by aridity instead of rain under 1,000 mm (cool Moscow at 700 mm counted as dry and was canal-irrigated to ~90/km2; but it cut North China's real irrigation, China fell 64 -> 43-48M, and Russia didn't fall), `intensify_floor` 1.0 (lifted all thin farmland: South America 30-76M) and `malaria_burden` 0.5. Global settings move every region at once; what remains needs a cause per region: Russia's canal-fed density, Japan and Korea's late, slow farming, South America farmed thinly almost everywhere, Southeast Asia's fully intensified paddies |
| 2026-11-26 | The Mississippi valley (histsim 0.9.1, worldgen 1.6.5). Earth runs farmed the valley 98% by 4000 BCE and grew it to 8-13M by 1400 (real: maize a staple there only ~900 CE, ~1-2M people). Causes: (1) the island rule of 0.9.0 never checked that a land mass is an island: early on all the Americas were 'under a quarter farmed', so coastal farmers settled maize along the Gulf and up the river as boat colonists; now only land masses up to `island_max_share` 0.002 of the globe (~1M km2: Borneo, New Guinea) count; (2) crop exchange counted any cell holding a tamed species as farmers, so a wild-fibre plot among foragers drew in maize and beans; now only people living by farming or herding; (3) Earth's wild legumes covered North America to 51N and teosinte reached Texas (worldgen: legume reach 600 km, teosinte 400 km); (4) the summer-season rule let frost-tender tropical roots grow where winters freeze: they now need a coldest month of 10 C. Maize's difficulty 3 -> 2 (worldgen): without the island leak it was often first tamed only 3700-2000 BCE. Earth, seeds 1-3, to 1400 CE: Mississippi valley 1.1-2.4M, farming from ~2000 BCE-1 CE; Mesoamerica 1.9-2.1M in two runs (0.2M where maize came late); 143-221M people at 1 CE, 239-312M at 1400 (a little low). Worlds 31 and 22 to 1 CE: 225M people, plough 4317, bronze 3128, writing 2627 BCE Then Mesoamerica: maize's comfortable rain 500-1,600 -> 500-2,500 mm (worldgen; real maize is grown in the 2,000-2,500 mm Gulf and Maya lowlands, which had been a barrier keeping maize out of Yucatan and Guatemala). Now all of Mesoamerica farms maize and the Maya lowlands hold 3-6 people/km2, but the region stays ~2.2M people (0.2M in a run where maize is first tamed only 3825 BCE; real ~10-20M): the Mexican highlands are fully intensified at the rain-fed ceiling (~8x, 5-8 people/km2). That ceiling is not Mesoamerican: fully farmed Paris is capped near 19/km2 and North China runs ~9/km2, about half the real densities, while mainland Southeast Asia, the Congo and Amazonia run too dense. Next: rebalance temperate and tropical farmland capacity |
| 2026-11-26 | The Americas (histsim 0.9.0, continued). Mesoamerica and the Andes stayed far too thin: maize took 7,500 years per step to improve (2,500 x difficulty 3), farmland intensified only once it was dense (thin but full land never started), and terraces were never found in the Americas; meanwhile maize swept north into the Mississippi valley. Changes: crops improve over `crop_maturity_years` x sqrt(difficulty); intensification has a floor (`intensify_floor` 0.5) where the land is full, however thin; terraces rarity 4 -> 2; a crop moved north or south loses `latitude_adaptation` 0.05 of its yield per degree and must improve again (frontier, pioneers and exchange, measured from where it is mostly grown: Diamond's continental axes); `farmer_density` 1.1 -> 1.0, `frontier_floor` 0.1 -> 0.12. Tried and dropped: a 12x rain-fed ceiling (fed the fertile flatlands, Mississippi and Amazonia, more than the Americas' cores) and raising maize's and potatoes' food values (spread maize-fed states into Amazonia). Earth, seeds 1-3, to 1400 CE: 214-259M people at 1 CE (real ~230M), 316-339M at 1400 (real ~370M); Mesoamerica 1.3-4.0M with kingdoms in two runs, the Andes 0.8-1.4M with an Inca-like kingdom in one; still off: the Mississippi valley 8-13M (real 1-2M), the Sahel and Egypt weak in two runs, Japan ~0.5-0.8M. Worlds 31 and 22 to 1 CE: ~285M people (160-420), plough 3910, bronze 3417, writing 2382, canals 4712 BCE |
| 2026-11-26 | Earth at 1400 CE (histsim 0.9.0, worldgen 1.6.4). An Earth seed-1 run to 1400 CE had Japan, Java, Mongolia and Mesoamerica almost empty, North China and Korea without grain, Siberia farmed and in kingdoms, a rainforest empire across the Congo, and Europe at a third of its real density. Causes and changes: (1) farming never crossed the sea: islands where under a quarter of the people farm are settled by coastal farmers within `crop_exchange_km` (by boat; colonists, so no forager welcome needed), and crops pass coast to coast at twice that reach (rice to Korea and Japan); (2) North China's millet was filed as a tropical grain: Earth's temperate grain gets a Yellow River homeland (worldgen); (3) a species' difficulty divided its taming odds by its square (maize first tamed 95 BCE): now by difficulty once, while it still slows the climb to full yield; (4) floodwater replaced rain with 800-1,500 mm, making rainforest floodplains dry enough for sorghum: river water now only adds to rain; (5) herd animals spread by grazing land, not farmland, so herding crosses the steppe; (6) crops are judged by their season: warm-season crops (comfortable from 14 C) by the warm half-year, cool-season crops (up to 20 C) by the cool half (rice in Japan, winter wheat in the Mediterranean; not wheat in Siberia); (7) `rainfed_ceiling` 5.5 -> 9 (Europe's farmland was capped at ~15/km2); (8) `farmer_density` 1.4 -> 1.1 for Earth's totals, with `frontier_floor` 0.04 -> 0.1 so farming still creeps into marginal land (at 1.1 alone it stalled in Darfur and never reached the Nile in one run). Also worldgen's cache write tolerates another process holding the file (Windows). Earth, seeds 1-3, 800 px: 213-285M people at 1 CE (real ~230M), 306-405M at 1400 (real ~370M); Egypt 5-6M, the Sahel 5-8M, France 9-10M, Germany/Poland 12-15M, North China 13M, Java farmed, Japan farmed with rice but only 0.2-0.8M, western Siberia ~1M. Worlds 31 and 22 to 1 CE: 403M people (high; Earth itself now matches), bronze 4055 BCE, writing 2562 BCE, plough 4743, canals 5125. Still off: Mesoamerica 0.2-1.6M and the Andes 1-1.6M (real ~15-25M and ~10M: maize and beans without animals start thin, and thin land never intensifies), Mongolia 0.1-0.6M, mainland Southeast Asia too dense in two runs, the Congo mostly kingdoms in two runs of three |
| 2026-11-25 | Amazon and Orinoco kingdoms (histsim 0.8.1). Earth runs still made kingdoms on the Amazon and Orinoco floodplains by 3300-2100 BCE: 150-300k people spread over 25-66 cells (~3 per km2), towns of ~10k, living on manioc-like roots and tree crops. Root and tree crops can't be stored, counted or carried to a granary, so rulers there couldn't reach far (Amazonian chiefdoms were large but never kingdoms). Changes: (1) a state's reach scales with its people's storable share of food, from `unstorable_reach` 0.25 to 1; (2) the storable share is squared (people mostly eat the staple that yields best: beans beside manioc count for little), which also applies to the town rule. 800 px, seeds 1-3, to 1 CE: no South American lowland kingdom before 2000 BCE in three Earth runs (0.4 left one at 2275 BCE); worlds 31 and 22 unchanged in effect: writing 3210 BCE, bronze 3795 BCE, churn 4.6-11%, 1,668 towns, 289M people |
| 2026-11-25 | Fertile Crescent and Egypt (histsim 0.8.0, worldgen 1.6.3). Wheat was tamed at the far edges of its wild range (Ukraine, the Caucasus), rice in mainland Southeast Asia (really tamed on the Yangtze, there only ~2500-2000 BCE), the southern Levant farmed only legumes, Mesopotamia had one town for 2M people, and wheat never reached Egypt. Changes: (1) Earth's wild wheat reaches 700 km from its homelands and wild rice 800 km, not 1,200-1,500 (worldgen data). (2) Canals are invented by farmers near dry irrigable land, not only by people with towns (Samarra, Choga Mami ~6000 BCE were villages); new need `dry_irrigable_near`. (3) Crops pass between farming peoples within `crop_exchange_km` 400 at `crop_exchange_rate` 0.0005 a year, checked every century, no chain of good land needed (wheat across Sinai to Egypt). (4) A state's kind is judged by its biggest town. (5) A town's hinterland density counts only land that feeds people (river oases). (6) Central places are picked greedily, best first, none within two hinterland radii of another: the old rule (best within one radius) left one town on a long steady slope like the Mesopotamian plain. (7) Towns live on storable surplus: the urban share scales from `unstorable_towns` 0.3 where crops are roots, tubers and tree crops to 1 where they are grains, pulses or highland tubers (Mayshar, Moav and Neeman 2022, 'Cereals, appropriability, and hierarchy'; highland New Guinea). (8) `farmer_density` 1.6 -> 1.4 and `urban_share_max` 0.12 -> 0.09 to recalibrate. Also worldgen writes its world cache atomically (parallel runs could read a half-written file). 800 px, seeds 1-3, to 1 CE, worlds 31 and 22: 281M people (world 31 runs high, 294-425M), 1,688 towns, 8% urban, 38 cities over 100k, bronze 3828 BCE, writing 2210 BCE (noisy: 2200-3000 at nearby settings), canals 4693. Earth: 169-229M people at 1 CE. First kingdoms: Fertile Crescent in one run (Assyria 2775, Sumer 2450 BCE), second-tier in another (Sumer 2500, after Ukraine 2800 and the Balkans), the Ganges in the third (3725 BCE). Wheat reaches the Nile by 2000 BCE in one run of three (in the others the delta is farmed late). Then (9) peer-polity cohesion: rival states of one culture at a border build cohesion at `peer_cohesion` 0.2 of a foreign frontier's pull (Sumer's city-states, Greek poleis, China's Warring States), not only peoples facing strangers (Turchin); before it, Mesopotamian chiefdoms of 50-150k people dissolved within ~500 years. At 0.5 states got too stable (churn 2.8-8%, empires lasting up to ~1,500 years); at 0.2, worlds 31 and 22: churn 4-9%, writing 3243 BCE, bronze 3815 BCE, 1,607 towns, 282M people. Earth: Sumerian city-states become lasting kingdoms (one central-Mesopotamian kingdom reaches 2.3M people); Susiana/Elam kingdoms by 2850 BCE in one run; the Ganges still leads in one run of three. |
| 2026-11-25 | Valley and rainforest yields (histsim 0.7.9). Earth's Amazonia reached 1.3-42M people by 1000 BCE (a few million at most even in 1500 CE) and the Nile only 0.1-0.6M (~2-3M). Four changes, all general: (1) a flood's water earns the irrigated ceiling only where water is short, by aridity (rain / 55 mm per C of evaporation: full at 0.3 or less, none at 1.0 or more, `flood_water_full_aridity` / `flood_water_none_aridity`); humid floodplains (the Amazon, the Congo, the Danube) keep their silt bonus and the rain-fed ceiling. (2) A farmed floodplain is cropped every year from the start (the flood renews the soil, no fallow), so its intensity starts at a fully intensified rain-fed field's yield instead of building up from crowding. (3) Paddy rice's water control needs the canals technology (bunds, levelled fields, channels). (4) Clearing rainforest with stone tools: until a people know iron, half their rainforest farmland can't be kept cleared (`rainforest_clearing`; steel axes fell trees many times faster; Amazonia never had metal tools and stayed thinly farmed away from its rivers; iron came with farmers into the Congo forest). `farmer_density` 1.2 -> 1.6 to recalibrate (1.5 gave 187M people, 1.7 gave 255M). Disease was considered and left out: worldgen maps malaria, but on Earth it reached the Americas only after 1492, so it belongs with a later disease-exchange feature. 800 px, seeds 1-3, to 1 CE, worlds 31 and 22: 208M people (0.7.8: 226M; estimates for Earth 170-300M), 1,524 towns (1,800), bronze 3352 BCE (3275), writing 2250 BCE (2874; noisy between runs, 2400-2800 at nearby settings). Earth, 1000 BCE: Mesopotamia 1.4-2.9M in all three runs; the Nile 1.1-2.3M in two (one never farms it well); Amazonia 4.1-9.1M; the Indus and Ganges 0.4-17.6M (one run far too many). First kingdoms in Ukraine and the Balkans, Southeast Asia, the Ganges, the Sahel and Ethiopia; the Fertile Crescent still doesn't lead |
| 2026-11-25 | Mesopotamia (worldgen 1.6.2, Earth only; the generated worlds are unchanged). Three things kept wheat out of the Fertile Crescent's dry-farming zone and Mesopotamia: growing months counted only months with 40 mm of rain, so winter-rain lands at 300-400 mm (Damascus, Aleppo, the Jazira, Catalhoyuk) had too short a season for wheat; the Euphrates didn't get through its Taurus canyons (75 m3/s past Keban) and the Tigris turned down the Khabur; and the yearly runoff rule left eastern Anatolia's snow almost no runoff. Earth now uses a monthly water balance (snow, a 100 mm soil store; FAO's growing period: rain plus stored water covering half of crop demand) for growing months and runoff, and the Euphrates and Tigris courses are cut in. Rivers mostly closer to real (Congo 44,600 vs 41,000 m3/s, Amur 9,400 vs 11,400, Ob 14,600 vs 12,500, Volga 6,800 vs 8,000), but no swamp losses (Nile 8,800 vs 2,800) or frozen ground (Lena 7,100 vs 17,000). 800 px, seeds 1-3: wheat first tamed 9335-7345 BCE; Mesopotamia, the Levant, Anatolia and the Nile all farm by 2000 BCE (Mesopotamia 0.1-0.8M people). Still off: valley yields are too low and humid-tropic yields too high (1000 BCE: Nile 0.1-0.6M people, farmed with sorghum and tubers since wheat never crosses Sinai; Amazonia 1.3-42M), so the first towns and kingdoms still rise on the Yangtze, the Ganges and in Amazonia |
| 2026-11-25 | Cradles (histsim 0.7.8, worldgen 1.6.2). Earth's first farming came in the wrong places because a species' taming odds were summed over its wild range, so wide-ranging pigs, cattle and legumes always beat narrow-ranged wheat (0.9M km2 on Earth; 4-7M on worlds 31 and 22). Now a range's odds grow only as (wild area) ** 0.25 (`domestication_range_exponent`, against `domestication_reference_km2` 6M km2), with `domestication_rate` doubled to 5e-7 to keep the overall pace. Desert river valleys had desert soil: worldgen now gives a full floodplain silt soil (0.85). Rivers feed some foragers even in desert (`river_forager_density` 0.01/km2; farming can only spread where people live, and the Nile had none), and watered fields may be sown in the cool half of the year (winter wheat on the Nile, Euphrates and Indus). Worldgen also cuts in the Congo's channel above Malebo Pool, the Niger's bend and the lower Amur, which had spilled out through Gabon, the Senegal and the Sea of Japan. 800 px, seeds 1-3, to 1 CE, worlds 31 and 22 against 0.7.7: 216 -> 226M people, 1,640 -> 1,800 towns, bronze 3273 -> 3275 BCE, 25 -> 24 farming origins. Earth: wheat first tamed 4700-2500 BCE -> 8300-4200 BCE; the Nile or Indus farmed by 2000 BCE in two of three runs; Mesopotamia and the Levant still mostly foragers then (farming spreads slowly into dry steppe, where young crops barely beat foraging). Still open: river discharge on Earth is high where the runoff rule ignores evaporation (Nile ~9,300 m3/s vs ~2,800, Amur 28,000 vs 11,400) |
| 2026-11-24 | World 0 is Earth (worldgen 1.6): ETOPO 2022 elevation, wild species from real homelands, ores in real ore regions, the generator's modelled climate. For playing on Earth and calibrating against Earth's geography; the simulator models forces, it does not replay Earth's events. First run (histsim 0.7.7, seed 1, 800 px, to 1 CE, 136 s): farming begins in many places 9400-8500 BCE (the Fertile Crescent 9330 BCE, Earth ~9500), but the lead civilisation is on the Niger and Benue (first town 5475, first kingdom 3950, bronze 3680 next to the Jos tin, writing 3100 BCE), with others in the Sahel and Nubia and in Manchuria. The Nile gets a town 4025 and a kingdom 2050 BCE (Earth ~3100); the Fertile Crescent a town 4480, bronze 3100 (Earth ~3300) and a kingdom only 800 BCE; the Yellow River a town 2820 and kingdom 650 BCE; no Indus towns, no Andean domestication, Mesoamerican towns only 575 BCE. Main causes are worldgen's modelled climate on real ground (Sahara and Sahel too wet, Ganges and Yellow River too dry, Andes too cold), not the simulator: real climate normals are the next step before calibrating on Earth |
| 2026-11-23 | Empires relative to their time (histsim 0.5.1): the bar rises with the square root of world population (3.5 million people when the world holds 100 million; ~1.9 million at 30 million, ~6 million at 300 million), mostly-foreign states count from 80% of it (was 50%), and an empire stays one down to half the bar (was a quarter); only titles and counts change, not the history. 800 px, worlds 31 and 22 to 1 CE: 24-76 -> 15-22 empires (before intensification 14-21; Earth roughly 20-30), first empire 4450-2625 BCE. Time spent as an empire varies widely by seed (median 175-1,225 years; Earth 2-4 centuries): a collapse question, left for the phase 3 re-check |
| 2026-11-23 | Farming intensification (histsim 0.5.0): farming begins as thin shifting fields and becomes settled, intensive farming where farmers grow dense (Boserup: pace grows with people per km2 once the land fills up), up to 6x on rain-fed fields and 30x on floodplains and dry irrigated land, x1.5 for paddies; faster in states, lost when land empties or is fought over; replaces the flat state food bonus. 800 px, 1 CE: world population 72-76M -> 111-328M, densest farmland ~3 -> 38-63/km2, off-river farmland thin (median 0.7/km2) with cores of 4-12/km2, largest town ~60k -> 0.43-0.84M, urban share ~2.7% -> 7-9%. Empires doubled (phase 3 re-check) |
| 2026-11-23 | Peopling the same at any map width (histsim 0.4.2): the homeland is drawn on a fixed grid of ~400 km blocks, sea crossings are measured to the shore's edge and coarse travel blocks are land only when mostly land. This moves the homeland on most seeds, so every history differs from 0.4.1, at 800 px too. Worldgen 1.5.1: Enhance keeps the world's river courses (big rivers used to vanish when the view's edge fell near them) |
| 2026-11-25 | Earth is world 0 (worldgen 1.6.0): real ETOPO terrain, real 1981-2010 climate on land, real wild species homelands and ore regions. First runs (800 px, seeds 1-3, 1 CE): 267-296M people, writing 3740-1460 BCE; but the first towns and kingdoms rise in the Sahel and West Africa, around the Aral Sea and Oxus, in the Amur valley and Amazonia, while Mesopotamia, the Nile, the Indus and the Yellow River mostly come later, and many species are tamed far from their real centres (cattle in Siberia, pigs in Russia). A calibration lead for the farming and town rules (crowded rich foragers and river sites count for more than early farming's real homelands) |
| 2026-11-24 | O1 part 2, fourth round (histsim 0.7.7): states' absorption and war fronts, settlements' step, forager capacity compiled; events identical to 0.7.6 on six runs. 800 px to 1 CE ~100-112 s (90-98 years/s), about 3x faster than before O1 |
| 2026-11-24 | O1 part 2, third round (histsim 0.7.6): kernels on all cores, parallel migration, all species' frontiers in one pass (all exact); domestication drawn with two random numbers per species instead of one per cell (same odds; six runs within the seed spread of 0.7.2). ~75-81 years/s at 800 px depending on the history; the states system is next |
| 2026-11-24 | O1 part 2, second round (histsim 0.7.5): states' totals, farming per-species work, settlements, cultures and technology needs compiled; climate patterns summed in one pass (worldgen 1.5.2); events identical to 0.7.2 on six runs. 800 px to 1 CE 176 s -> 135 s (74 years/s; 320 s before O1) |
| 2026-11-24 | O1 part 2, first round (histsim 0.7.4): random numbers drawn only where used (exact), and farming capacity, growth, migration, intensification and box sums compiled; events identical to 0.7.2 on six runs, stats within 0.12%. 800 px to 1 CE 221 s -> 176 s (57 years/s) |
| 2026-11-24 | O1 part 1 (histsim 0.7.3, worldgen 1.5.2): speed changes that keep the history exactly the same; 800 px to 1 CE 320 s -> 221 s (45 years/s). Part 2 (land-only arrays, compiled growth and migration) will change float details, so it is checked against seed spread |
| 2026-11-24 | histsim 0.7.2: on coarser maps the peopling pre-pass runs on the 800 px map of the same world (small stepping-stone islands survive), fixing world 22's slow peopling at 400 px; 400 px runs now ~145M at 1 CE against ~204M at 800 px (was ~112M); the rest is slower farming spread on coarse cells, left for later |
| 2026-11-24 | Phase 4 done (histsim 0.7.1, step 5 calibration): technologies take a least time to mature once a place could find them (later technologies of rule now follow writing over centuries), iron needs copper smiths, big states hold longer (overextension from 20M, collapse below 0.10). 800 px averages near Earth for first dates, cities and trade; largest state at 1 CE still ~5.5% and states hold steady a third of the time (phases 5-6). 400 px runs come out about half as populous and later (a gap since phase 3-4, to investigate) |
| 2026-11-24 | Phase 4 step 4 built (histsim 0.7.0): trade routes between towns over land, rivers and coasts (gravity flows along the cheapest chains of links), copper, tin and gold or silver carried up to 1,500 (km x cost), knowledge carried along routes, busy places grow and are fed more; Trade map mode. 800 px: goods travel 3,200-4,700 km by 1 CE, bronze known by 21-71% of people, largest state ~8% and largest city ~330k at 1 CE; early cities too big again (~130k at 3000 BCE) through early technology of rule (step 5); runs ~15% longer. Added REFERENCES.md |
| 2026-11-24 | Phase 4 step 3 built (histsim 0.6.2): canals, plough, manuring and terraces per cell; places capped by what can be brought to them to eat (transport and the technology of rule); a rank-size ladder of smaller towns counted per cell. 800 px: largest city 285k -> 56k at 3000 BCE, 715k -> 196k at 1 CE; cities of 100,000+ at 1 CE 46 -> 12; towns of 2,000+ 136 -> 1,752 |
| 2026-11-24 | Towns and cities to be reworked in phase 4 steps 3-4: early cities far too big (largest ~285k at 3000 BCE vs Uruk ~40-80k), too many of 100,000+, far too few small towns (top-heavy, not rank-size); urban share and the largest city at 1 CE fit. Plan: capitals capped by the means to feed them (transport and the technology of rule), a rank-size ladder of places with small towns counted per cell, towns on trade routes. Counts per million people barely change with map size |
| 2026-11-24 | Phase 4 step 2 built (histsim 0.6.1): technology of rule and war (reach, holding together, law, arms, walls, siegecraft), growth in bursts (an expansion drive renewed by new dynasties), land taken in for its worth, chiefdoms that dissolve, poor land falling back, calmer borders; viewer shows chiefdoms, kingdoms and empires. 800 px: border churn 25-30% -> 4-14% a century, chiefdoms ~3,000 km2, cold lands in states 0-4%, people in states 29-74%; largest state still ~5% at 1 CE |
| 2026-11-24 | State growth to be reshaped in phase 4 step 2: states grew steadily with no pauses or limits, never gave land back, churned ~25-30% of their land a century, and chiefdoms were kingdom-sized. Plan: an expansion drive (pulses and plateaus), absorbing land by its worth, land falling back after collapse, chiefdoms as their own tier, calmer borders, state kinds shown in the viewer. Calibration judged on averages across worlds and seeds, not single runs |
| 2026-11-24 | Phase 4 step 1 built (histsim 0.6.0): 22 technologies known per cell, found where needs are met and many connected people live, spread to neighbours that can use them, lost where their keepers are gone, named in the inventors' languages; Technology map mode and graphs; no effects yet (rest of history unchanged). 800 px: writing first 4260-1620 BCE with 3-7 inventions, bronze 4640-1060 BCE, iron 2970-660 BCE; later technologies of rule come too soon after writing (step 5) |
| 2026-11-24 | O0 built (histsim 0.5.2): `bench` command with a history fingerprint, per-system run time in stats and graphs, climate maps every `step_years`, domestication only where possible. Same history as 0.5.1; 800 px to 1 CE ~475 s -> ~297 s (with saving) |
| 2026-11-24 | Optimization planned (it is to become a game): targets (800 px: 100+ years/s to 1 CE, never below ~20 years/s later; a smooth viewer while simulating), a benchmark and per-system timings, a time budget per phase, and passes O0 (before phase 4), O1 (after 4), O2 (after 6) and O3 (before 9). Profile at 0.5.1: 475 s to 1 CE, farming ~40%, climate ~22%, states ~14% |
| 2026-11-23 | Map size, states (histsim 0.4.1): border strength measured as on the 800-px map, coarse fronts cross open land then the defended core, coarse capitals fall when the front reaches the town. 400 px state count ~70% -> ~20% above 800 px (within seed spread); 800 px runs unchanged |
| 2026-11-23 | Rules scaled to map size so a different `--width` gives a comparable history: most 1 CE measures at 400 and 1600 px now fall near the 800 px range; coarser maps still have more states and wars (see Risks, "Map size"). Worldgen 1.5: wild species homelands picked on a fixed grid, so ranges are the same at any width (this changes every world's wildlife, so histories differ from 1.4) |
| 2026-11-21 | Simulate on worldgen map cells (800 px), 4-direction moves, rivers on edges |
| 2026-11-21 | Watch live, save and replay, graphs after a run; player control in a later phase |
| 2026-11-21 | Societies plus key figures |
| 2026-11-21 | Technology blend: real physics, flexible paths; invented culture, religion, ideology; generated names |
| 2026-11-21 | Year 0 ~ 10,000 BCE; peopling pre-pass places humans, wild species set by worldgen 1.1 |
| 2026-11-21 | Generated languages per culture, drifting and splitting |
| 2026-11-21 | Full runs may take hours |
| 2026-11-21 | Calendar: year 0 is exactly 10,000 BCE; year 10,000 = 1 CE; 2025 CE = year 12,024 |
| 2026-11-21 | Peopling: island-hopping up to 300 km, plus rare ancient voyages to large empty lands within 1,500 km; remote lands stay empty for later seafarers |
| 2026-11-22 | Phase 3 empire tuning: sudden collapse into successor states, submission of small neighbours, size counts more in war (x1.5), overextension from 10 million, reach grows faster with size, rulers assimilate subjects faster. Worlds 31 and 22 to 1 CE: empires last a median 325-375 years as empires (Earth 2-4 centuries), first empire ~2850-4100 BCE, the largest state holds 4-12% of the world at its peak and ~4% at 1 CE (Earth ~20-25%: still short; for phase 4's technology of rule) |
| 2026-11-22 | Rivers and farming spread (worldgen 1.4: `floodplain`, `irrigable`): crops grow on floodplains without rain and yield up to 2x; canals left to phase 4 (`canal_irrigation`); hemmed-in farmland forms states up to 5x as often and 40% sooner (Carneiro); farming spreads up to 7x faster along great rivers, 4x along coasts, toward good soil, by pioneers 50-300 km ahead, and stalls where foragers live well. Worlds 31 and 22: farmers on rivers 21-23% -> ~30%, on floodplains (5-6% of land) 8-10% -> 14-17%; newly formed states' capitals on rivers 70-86% -> 90-100%, on floodplains 30-40% -> 50-70%; first kingdom 4400 / 3450 BCE; world 22 farms more slowly (35% of land by 1 CE, was 42%); runs ~8% slower |
| 2026-11-22 | Phase 3 shapes and detail: stateless villages join a state more readily the more of their neighbours it holds, and war fronts advance where the attacker half surrounds a cell (fewer stringy borders and grid diamonds); goal-driven war noted for later. The viewer gets Enhance: the world generator's finer map of the view, with history's cells drawn on it with wandering (noise-warped) borders |
| 2026-11-22 | Phase 3 built: states from chiefdoms to empires, territory by strength and travel distance, a shared decision step (agents/) with an AI for war and alliances, fronts, peace and truces, conquest, capitals falling, cohesion and overextension, rebellions; capitals draw people, states feed more, rulers' culture assimilates. World 31 to 1 CE: first kingdom ~4000 BCE (Earth ~3100), first empire ~3750 BCE (Earth ~2300), ~40-50 wars per century, ~120 war and ~90 state events in the chronicle by 1 CE. Off target: empires last too long (median ~700 years as an empire; Earth 2-4 centuries), the largest state holds only 3-7% of the world (Earth 1 CE ~20-25%) and the largest city ~50,000 (Earth 200,000+); left for phase 4's technology of rule and a later tuning round |
| 2026-11-21 | Phase 2 built: cultures and language families from depth of settlement; generated languages with sound changes and cognates; farming spreads cultures, assimilation, splits; named towns and cities; the viewer (`watch` live, `replay` saved runs) with map modes and dark mode; dark graphs and maps; entity tables saved with runs. World 31: first town 5475 BCE, first city 3900 BCE (Earth ~3500), ~1,600 cultures in 50 families by 2000 CE. Still low until states arrive (phase 3): largest city at 1 CE ~25,000 (Earth 200,000-2 million), urban share ~2%, world population at 1 CE 88 million |
| 2026-11-21 | Peopling level is a run option (sparse / some / most / all); dark mode in the worldgen viewer now, in the history viewer and graphs when they're built (phase 2) |
| 2026-11-21 | Phase 1 built: peopling pre-pass, foragers from plant growth, domestication and spread of farming and herding, growth, migration, famine, drowned coasts; settings in histsim/config.py; maps command. Calibrated on worlds 31 and 22 to Earth's population (10,000-3000 BCE) and number of farming origins |
| 2026-11-21 | Phase 0 built: worldgen 1.1 (species, minerals, disease, seas, ice-age land, climate history; data version 2) and the simulator skeleton (histsim 0.1: loop, random streams, calendar, environment system, run recording and replay, graphs, CLI) |
