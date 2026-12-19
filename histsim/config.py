"""Every tunable setting for the history simulator lives here.

Like worldgen's config.py: change a default here and it applies everywhere. Values are
in real units where possible (people per km2, years, km). Comments say what each does.
"""
from dataclasses import dataclass, replace


@dataclass
class SimConfig:
    # ---------------------------------------------------------------- timing
    step_years: int = 5                 # population and farming update every this many years
    # The rules were tuned on 800-px worlds (cells ~50 km across). On other map sizes every
    # rule that works cell by cell is rescaled to give the same speeds in km per year and
    # the same sizes in km2 (see systems/geo.py: cell_scale).
    reference_width: int = 800          # map width (px) the rules were tuned on

    # ------------------------------------------------- peopling (before year 0)
    out_of_homeland_year: int = -60_000 # when people first leave their homeland (simulation years)
    settled_by_year: int = -1_000       # by then nearly everywhere reachable has been reached
    peopling_on_reference_map: bool = True  # on coarser maps, people the world on the reference-width
                                        # map (small islands, stepping stones for early boats, survive)
    world_cache_dir: str = "world_cache"  # where that finer map is cached
    max_sea_crossing_km: float = 300.0  # longest open-water crossing managed before year 0
    sea_crossing_difficulty_km: float = 50.0  # crossings get much slower beyond this distance from shore
    ancient_voyage_km: float = 1500.0   # rare ancient voyages settle large empty lands this close to settled land
    voyage_min_area: float = 0.003      # ... if at least this share of the globe (~1.5 million km2)
    max_voyages: int = 20               # most ancient voyages in one world
    glacial_sea_level_m: float = -80.0  # sea level during the spread (land bridges open)

    # ---------------------------------------------------------- foragers
    # Hunter-gatherer density follows plant growth (from temperature and rainfall), less in
    # dense forest where little is edible, more where fish and shellfish are plentiful.
    forager_density_per_npp: float = 0.00004   # people per km2 per g/m2/yr of plant growth
    coast_bonus: float = 1.0            # extra foragers on sea coasts (x1 + this)
    wild_harvest_bonus: float = 1.0     # extra foragers where storable wild staples grow natively (x1 + this, full stands)
    nut_forest_bonus: float = 1.0       # ... and where mast forests drop storable nuts (acorns, chestnuts, hickory,
                                        # hazel): x(1 + this) more in full nut forest (Jomon Japan, Kuahuqiao and Hemudu,
                                        # California's acorn villages, the Eastern Woodlands)
    river_bonus: float = 0.6            # extra foragers by big rivers and lakes
    river_forager_density: float = 0.01 # people per km2 by big rivers and lakes at least, even in desert
    forager_growth: float = 0.002       # yearly growth rate where there's room (falls to 0 at capacity)

    # ----------------------------------------------------------- farming
    farmer_density: float = 1.15        # people per km2 on good land with a mature early crop package, farmed
                                        # the first way: shifting (slash-and-burn) fields with long fallows
    herder_density: float = 0.6         # people per km2 living off herds on open grazing land
    mixed_herds: float = 0.3            # mixed farmers keep this share of what herders would feed (flocks on fallow and stubble; 0.5 refilled the steppe)
    dairy_boost: float = 0.6            # herds and flocks feed (1 + this) where people milk them (dairying)
    dairy_mixed_herds: float = 0.6      # ... and mixed farmers who milk keep this share of what herders would feed (mixed_herds before)
    wool_boost: float = 0.1             # ... and (1 + this) more where sheep are bred for wool (cloth)
    fish_density: float = 1.0           # people per km2 fishing feeds where worldgen's fish is 1 (coasts, lakes), whoever
                                        # lives there: foragers and farmers alike (4.0 for farmers only before 0.21.3)
    fish_intensive: float = 3.5         # ... and up to this many more for farmers as their farming intensifies (dense
                                        # villages' nets, weirs, fishponds and fleets: Song China, Japan, the North Sea)
    summer_dry_from: float = 0.55       # winter-rain (Mediterranean) land from this share of the rain in the colder half
    summer_dry_full: float = 0.75       #   of the year (worldgen winter_rain) to fully at this: open to raiders like scrub
    summer_dry_rice: float = 0.8        # rice loses this share of its suitability where summers are dry (winter rain)
    rice_warm_winter_c: float = 20.0    # ... unless the rainy 'winter' is warm: none of the loss with a coldest month this warm,
    rice_warm_winter_span: float = 6.0  #   all of it this many degrees cooler (Tamil Nadu's and Sri Lanka's monsoon is warm)
    farmer_growth: float = 0.008        # yearly growth rate where there's room (Neolithic frontiers, recovery after plague)
    crop_maturity_years: float = 1800.0 # years for a newly tamed crop to reach full yield (x difficulty; 2500 before
                                        # 0.12.6: the taming lag now holds the long cultivation before taming)
    latitude_adaptation: float = 0.75   # a crop moved poleward loses this share of its yield per hour its longest
                                        # day grows (~0.05 a degree in the tropics, 0.08 at 40, 0.13 at 50; 0.08 a degree before 0.35),
    equatorward_adaptation: float = 0.25  # ... and toward the equator this share of that (heat, pests, not day length)
    short_day_latitude: float = 23.0    # short-day tropical grains (maize, sorghum) breed at full speed to here,
    short_day_span: float = 12.0        #   slower further from the equator, down over this many degrees
    short_day_floor: float = 0.15       #   to this share of the speed
    tropical_bred_latitude: float = 27.0  # other seed crops tamed nearer the equator than this (the tropics and the
                                          # Mexican plateau, Bengal) breed as slowly away from it

    # Domestication: chance per year for each suitable, crowded forager cell, before
    # adjusting for how hard the species is to tame and how crowded the cell is.
    domestication_rate: float = 5e-7
    farmer_domestication_bonus: float = 4.0   # people who already farm tame new species more readily
    tending_scale: float = 1.0          # a species is tamed only where people have tended it wild this x its
                                        # tending_years (worldgen) at full engagement (odds from three quarters
                                        # of that, full at all of it)
    tending_floor: float = 0.2          # engagement of crowded foragers with a wild crop that is not their staple
                                        # (up to 1 as they live off it: + (1 - this) x suitability x wild_use; farmers always 1)
    tending_decay_years: float = 1000.0  # half-life of tending know-how where no one tends the species any more
                                         # (fading in full at no engagement, none at tending_floor or more)
    wild_harvest_taming: float = 3.0    # crops tamed (1 + this x wild harvest) as readily by settled wild-staple foragers
    animal_keeper_share: float = 0.02   # odds left for an animal among people who don't keep it (farming.KEEPERS)
    domestication_range_exponent: float = 0.25   # a species' total odds grow as (wild area) ** this
    domestication_reference_km2: float = 6e6     # wild area (suitability-weighted) at the plain rate
    holocene_start_year: int = 300      # before this the climate is too unstable for farming
    # Spread of farming and herding to neighbouring cells (about 1 km per year historically).
    spread_rate: float = 0.036          # yearly chance a suitable neighbouring cell takes it up
    river_corridor: float = 6.0         # ... this much more (x) along great rivers
    coast_corridor: float = 3.0         # ... and along coasts
    pioneer_rate: float = 0.001         # yearly chance per frontier cell on a river or coast that
    pioneer_km: tuple = (50, 300)       #   pioneers settle good land this far ahead
    sea_pioneer_rate: float = 0.01      # yearly chance per frontier cell on a coast that pioneers set out by boat (~5 km a year along coasts)
    sea_pioneer_km: tuple = (50, 300)   #   to good coast this far away, on any land mass (the Cardial farmers)
    sea_pioneer_floor: float = 0.12     #   landing where farming feeds no more than foraging: this share of the pace, and none where it feeds fewer
    crop_exchange_km: float = 500.0     # farmers take up crops kept by farmers this near (contact, trade),
    crop_exchange_rate: float = 0.0005  #   at this yearly chance (x how well it grows there),
    crop_exchange_every: int = 100      #   checked this often (years)
    green_sahara_herds: bool = True     # herds can live where the early-Holocene monsoon greens the desert (0.59):
                                        #   cattle, sheep and goats across the Sahara ~7000-4000 BCE, south with
                                        #   the drying rains to the Sahel and East Africa (the Pastoral Neolithic)
    forager_contact_gap: bool = True    # ... only foragers whom no chain of land where it grows links to its keepers
                                        #   (beyond the frontier's reach: the Nile across Sinai); 0.58
    forager_contact_share: float = 0.3  # foragers within crop_exchange_km of travel take them up at this share of that
                                        #   rate x how much better they'd eat (systems/contact.py; deserts tech_desert_travel)
    island_max_share: float = 0.002     # land masses up to this share of the globe (~1M km2) count as islands
    farming_advantage: float = 5.0      # foragers take up farming readily once it would feed this many
    frontier_floor: float = 0.12        #   times more people than foraging (less: this share of the pace)
    follower_lead: float = 0.1          # pulses, fibre and tree crops spread into foragers' land at this share (farming.STAPLES)
    flood_yield: float = 1.0            # floodplain harvests up to (1 + this) times others (yearly silt)
    volcanic_yield: float = 0.5         # young volcanic soil (worldgen 1.9 volcanic_soil) counts as this much
                                        # floodplain for the harvest: fresh ash renews it as silt does (Java, Mexico)
    canal_irrigation: float = 0.0       # canals everywhere, 0..1 (for tests; otherwise canals are dug
                                        # where people know them: the canals technology)
    tsetse_block: float = 0.5           # tsetse above this keeps cattle and horses out
    # Intensification (Boserup): crowded farmers work their land harder over the centuries
    # (shorter fallow, ploughs, manure, terraces, irrigation), so old farmland feeds many
    # times more people than new. `intensity` (0..1) per cell multiplies what farmland
    # feeds, up to its ceiling.
    # The ladder of methods (rain-fed land; x what new farmland feeds, before land quality):
    # hoe and fallow alone reach `hoe_ceiling`; each method farmers know adds its rung, so
    # farmland fills to what its methods allow and climbs again as new ones arrive.
    hoe_ceiling: float = 4.0            # hoe and fallow (long fallow shortened, hand tillage)
    plough_rung: float = 2.0            # + the ox plough
    manuring_rung: float = 2.0          # + manuring and rotation
    iron_rung: float = 1.6              # + iron tools (clearing, deeper tillage: Warring States China)
    heavy_plough_rung: float = 2.4      # + the heavy mouldboard plough on wet, heavy soils (~600 CE),
    heavy_plough_light: float = 0.25    #   this share of it on other soils
    rotation_rung: float = 2.4          # + field rotation with fodder and legumes (~800 CE)
    water_lift: float = 0.5             # water-lifting wheels water (1 + this) times the land canals reach
    terrace_slope: float = 30.0         # terraces stand in for the plough on land this steep (m/km) and steeper
    raised_fields: float = 0.6          # raised fields water this share of wet river and lake land in rainy country
    intercropping: float = 1.0          # grain and pulses grown together: this share of rotation's rung (the milpa
                                        # sustains maize as rotation does wheat; 0.6 before 0.23.0)
    irrigated_early: float = 0.5        # watered land reaches this share of irrigated_ceiling before iron tools and water-lifting
    double_crop: float = 1.4            # watered land with double cropping feeds this much more (x)
    second_crop_rain_mm: float = 50.0   # ... where the second (dry-season) crop is watered: by canals, or by rain
                                        #   in the driest month, fully at this many mm
    tank_share: float = 0.65            # tanks water up to this share of level paddy land (south India, Sri Lanka's dry zone)
    tank_rain_mm: float = 500.0         # ... where rain is above this (fully at twice it)
    tank_dry_mm: float = 60.0           # ... and the driest month below this (fully at a third of it)
    floodplain_floor: float = 11.0      # a farmed floodplain is cropped every year: at least this (x)
    steep_slope: float = 80.0           # m/km at which farmland is worth least (twice as steep with terraces)
    ceiling_quality_ref: float = 0.6    # the ceiling is x (arable / this) ** ceiling_quality_power,
    ceiling_quality_power: float = 2.0  #   so the best land repays intensifying most (was x arable / 0.6),
    ceiling_quality_min: float = 0.15   #   at least this share (was 0.3)
    ceiling_quality_max: float = 1.5    #   and at most this (was 1.0)
    quality_slope_km: float = 60.0      # land quality leaves out worldgen arable's share too steep to farm (slope / this)
    irrigated_ceiling: float = 25.5     # ... a floodplain, or dry irrigable land under a state (canals)
    canal_upkeep_stateless: float = 0.5 # canals on dry land keep this share of their water where no state rules
    canal_war_loss: float = 0.3         # ... a cell taken by another state loses this share of its canals' upkeep
    canal_silt_years: float = 50.0      # ... upkeep falls toward what is due with this half-life (silting)
    canal_repair_years: float = 100.0   # ... and climbs back with this one
    # Soil health (0..1, scales the ceiling): worn by hard work, salted by canals on dry land.
    soil_work_from: float = 0.3         # work above which farming wears soil (full at 1), where work =
    soil_work_ref: float = 12.0         #   (ceiling - 1) x intensity / this: how hard the land is worked
    soil_exhaustion: float = 0.01       # yearly loss on the poorest, hottest, wettest soils at full work
    soil_salting: float = 0.0003        # yearly loss to salt on fully dry canal land at full work
    soil_recovery: float = 0.01         # yearly recovery toward 1 on land farmed lightly or left
    soil_floor: float = 0.2             # soil health never falls below this
    salt_floor: float = 0.45            # salting stops at this soil health (fallow, barley): yields fall, then hold
    flood_time_none: float = 0.3        # a flood waters fields (no canals) only if this share of its river's water or more is summer rain,
    flood_time_full: float = 0.6        #   fully from this share (the Nile ~0.8; the Tigris and Euphrates ~0.27)
    flood_winter_none_c: float = 2.0    # ... and only where farmers sow after it drains: none with a coldest month this cold
    flood_winter_full_c: float = 8.0    #   (crops stand through the summer flood: the Danube, the Yellow River), fully from this
    salt_flush_from: float = 0.4        # a flood flushes salt once this share of its river's water is summer rain,
    salt_flush_full: float = 0.7        #   fully from this share (the Nile ~0.8; the Tigris and Euphrates ~0.3)
    manure_keeps_soil: float = 0.8      # share of wear that manure and rotation prevent
    drain_years: float = 3000.0         # time scale of villages draining a marsh's edges under full crowding
    drain_village: float = 0.3          # ... up to this share of it (ditches, field margins, levees)
    drain_market_years: float = 1500.0  # time scale of draining the rest for hungry towns and grain markets
    drain_works: float = 1.0            # ... both faster by x(1 + this) under a kingdom or empire (corvee)
    drain_decay_years: float = 300.0    # half-life of drained land where people are well below what it feeds
    drain_rice: float = 0.3             # rice farmers use at least this share of a marsh undrained
    manure_hot_wet: float = 0.75        # ... less by this share in fully hot, wet country (dung rots and leaches)
    flood_water_full_aridity: float = 0.3  # a flood's water counts fully where rain / evaporation is below this,
    flood_water_none_aridity: float = 1.0  #   not at all above this (it still brings silt; paddies always use it)
    canal_water_full_aridity: float = 0.5   # canals water dry land fully where rain / evaporation is below this,
    rain_response_humid: float = 0.33   # share of a swing in rain the harvest follows where rain is ample (wheat in
                                        # northern France hardly notices a dry decade; wet years can be the worse);
    rain_response_full_aridity: float = 0.5   # all of it where rain / evaporation is below this (water-limited),
    rain_response_none_aridity: float = 1.2   # ... rain_response_humid of it above this
    canal_water_none_aridity: float = 1.2   #   not at all above this, where a kingdom's corvee digs and keeps them;
    village_canal_full_aridity: float = 0.25  # villages dig them only where rain farming fails: fully below this,
    village_canal_none_aridity: float = 0.75  #   not at all above this (Mesopotamia, Egypt, Central Asia; not the Danube or North China)
    rainforest_clearing: float = 0.5   # share of rainforest farmland stone tools can't keep cleared (until iron)
    sod_breaking: float = 0.75          # share of grassland away from river bottoms hoes can't break (until the plough)
    # Temperate and boreal forest is worked hard only as far as it is cleared, and clearing is
    # work: Neolithic farmers of Europe and the Yangtze farmed it by forest fallow (slash and
    # burn, then decades of regrowth); permanent fields came as the forest fell, over millennia,
    # with the people who felled it (Gaul's under Rome, Germany's and Poland's in the medieval
    # clearances, ~1000-1300), so thin lands stayed wooded. Intensity counts on the cleared share.
    forest_clearing: bool = True        # off: all forest farmland can be worked hard the day farmers come
    forest_open: float = 0.15           # share of forest farmland open when farmers come (glades, burns,
    forest_open_dry: float = 0.6        # ... up to this in summer-dry (winter-rain) woodland: open evergreen oak
                                        #   and maquis that burns in the dry season and goats keep down (Greece,
                                        #   Italy, Anatolia: opened in the Neolithic and Bronze Age), rising from
    forest_dry_from: float = 0.4        #   this share of the rain in the colder half
    forest_dry_full: float = 0.7        #   to this
                                        #   light soils; floodplains as far as they flood)
    forest_clear_rate: float = 5e-5     # km2 a farmer clears a year (x the share still wooded):
                                        #   the cleared share grows by this x farmers per km2
    forest_clear_iron: float = 3.0      # ... x this with iron axes
    forest_regrow_years: float = 150.0  # half-life of clearings left unfarmed (back toward forest_open)
    # Farmers clear for need: a household keeps open only the land it works (fields, fallow,
    # meadow and the pasture for its beasts), so the cleared share stops at forest_open +
    # people per km2 x the land one person works; beyond that the fields go back to scrub.
    # Tools set how much one person works: hoe and digging stick, an ard and an ox pair, a
    # heavy plough's team (open land ran ~3-5 ha a head in medieval Europe).
    forest_work_hoe: float = 0.015      # km2 of open land a person keeps with hoes
    forest_work_plough: float = 0.035   # ... with the ard and oxen
    forest_work_heavy: float = 0.05     # ... with the heavy plough's team
    # Paddies are built by farmers' labour: bunds, levelled fields, channels. Early rice
    # farmers had small plots on wet margins (Tianluoshan, Caoxieshan ~4000 BCE); the valley
    # floors were levelled over millennia, faster with iron tools, and the lower Yangtze's
    # marsh became polders mostly under the Tang and Song. Paddy water and the paddy bonus
    # count only on the built share of a cell's level rice land; the rest is rain-fed rice.
    paddy_works: bool = True
    paddy_open: float = 0.15            # share in paddies before any building (natural wet margins)
    paddy_build_rate: float = 5e-5      # share a farmer per km2 builds a year (x share not yet built)
    paddy_build_iron: float = 3.0       # ... x this with iron tools
    paddy_decay_years: float = 150.0    # half-life of paddies left unfarmed (back toward paddy_open)
    raid_km: float = 300.0              # mounted herders raid farmland this far
    raid_share_full: float = 0.3        # ... fully where they hold this share of the land around
    raid_burden: float = 0.85           # share of open farmland's yield raids take at full pressure
    steppe_reach_km: float = 1500.0     # ... and their pressure carries on along open land, fading by e this far
                                        #   on grassland (x openness^2 elsewhere: scrub ~240 km, forest ~90 km)
    raid_state_shield: float = 0.5      # ... less this share inside a kingdom or empire
    malaria_burden: float = 0.4         # share of people a full malaria environment can't keep (Old World only on Earth)
    paddy_ceiling: float = 1.5          # ... and this much more where the rice-like grain grows well
    intensify_years: float = 1500.0     # time scale of intensification under full pressure
    intensify_pressure: float = 0.6     # it starts once people reach this share of what the land feeds
    intensify_density: float = 2.0      # ... at full pace with this many people per km2 (faster with more, up to 3x)
    intensify_floor: float = 0.5        # ... and at least this pace (x) where the land is full, however thin
    intensity_start: float = 0.2        # how slowly it begins (growth ~ this + intensity: compounding)
    intensity_borrow: float = 0.5       # farmers start from this share of the best methods within reach,
    intensity_reach_km: float = 400.0   # ... this far (across narrow seas too)
    frontier_methods: bool = True       # herders' land is judged at what farmers from within reach would bring
                                        # (intensity_borrow x the best methods there), so farming takes it once that
                                        # feeds more (Slavic and German settlers ploughing Poland's and Hungary's
                                        # pastures); off, herding land kept the first farmers' methods for ever
    intensity_neighbour: float = 1.0    # faster next to more intensive land (methods spread)
    state_intensify: float = 1.0        # faster inside a state (order, works, markets): x(1 + this)
    intensity_decay_years: float = 400.0  # half-life of intensity on emptied or abandoned land
    conquest_intensity_loss: float = 0.1  # share lost when a cell is taken in war

    # ---------------------------------------------------------- cultures
    # At year 0: language families and cultures per million km2 of settled land (more
    # of them, and smaller, where people have lived longest and are most numerous).
    families_per_mkm2: float = 0.25
    cultures_per_mkm2: float = 4.0
    family_min_km: float = 600.0        # family homelands at least this far apart
    culture_seed_min_km: float = 120.0  # culture homelands at least this far apart
    # How strongly a culture holds and spreads (x people per km2), by way of life.
    forager_prestige: float = 1.0
    herder_prestige: float = 3.0        # mobile, organised, often warlike
    farmer_prestige: float = 2.0
    farmers_replace: float = 0.75       # chance farming arriving among foragers brings the farmers' culture
    assimilation_rate: float = 0.0005   # yearly pull of a much stronger neighbour (x log of strength ratio)
    cohesion_rate: float = 0.01         # yearly pull on a cell surrounded (3+ sides) by another culture
    culture_check_years: int = 50       # how often cultures are checked for splits and endings
    culture_radius_km: float = 400.0    # a culture reaching further than this from its centre may split
                                        # (twice as far for herders)
    culture_split_years: float = 500.0  # typical wait before an over-wide culture splits
    isolation_split_years: float = 1500.0 # typical wait before a cut-off piece becomes its own culture
    min_culture_cells: int = 6          # smallest cut-off piece that can become a culture
    # Speech under rule (0.58). A cohesive state with towns and writing pulls its subjects' speech
    # toward its court's: schools, records, a written standard, soldiers and officials moved
    # about (one Latin under the empire; Arabic over Coptic in ~600 years; Chinese moving south).
    # As cohesion fails the pull stops and speech drifts apart again (Vulgar Latin's regional
    # forms already in the 3rd century; Romance by the 8th).
    speech_rule: bool = True
    speech_cohesion_from: float = 0.1   # no pull below this cohesion, full at
    speech_cohesion_full: float = 0.5
    speech_converge_years: float = 250.0  # half-life of a kindred subject people's own speech under full pull
    speech_shift_years: float = 600.0   # ... of a people of another family (also x the rulers' writing, x their
                                        #   settlers' share up to speech_settlers, at least a fifth)
    speech_settlers: float = 0.1
    speech_contact: float = 0.5         # pull x (1 + this) where roads, a navigable river or a town carry contact
    speech_merge_years: float = 400.0   # half-life of a lesser sister speech beside a greater one under one
                                        #   cohesive state (dialects merging: Egypt's nomes)
    # The court's speech: rulers who are few among their subjects take up the subjects' speech over a
    # few generations (Franks, Normans, Bulgars, Rus, Manchus; Seljuks and Mongols in Persia), the
    # slower when the rulers write and their subjects don't (Ptolemies kept Greek three centuries).
    court_shift_share: float = 0.2      # rulers' own people under this share of the realm
    court_shift_years: float = 150.0    # ... take up its main speech over about this
    court_shift_literate: float = 0.25  # ... x this when the rulers are the better lettered
    court_min_people: float = 100_000.0
    # How far one speech holds together: x (1 + this x the share of its people living on navigable
    # rivers - boats carry people daily: the Nile), x (1 + this x the pull of cohesive rule on it).
    culture_river_travel: float = 0.3   # travel effort along a great river for peoples and their speech (open plain 1,
                                        #   desert 3): families and cultures follow river valleys
    culture_river_reach: float = 1.5
    culture_rule_reach: float = 2.0

    # ------------------------------------------------------- settlements
    town_min: float = 2000.0            # people in a place to count as a (named) town
    town_rank_from: float = 0.15        # towns start to appear where social ranking (0..1, see rank_*) passes this
    town_rank_full: float = 0.75        # ... and reach their full potential at this (crafts, temples, chiefs)
    hinterland_km: float = 160.0        # a central place draws on the land about this far around it
    urban_share_max: float = 0.09       # most of a dense hinterland's people that live in its central places
    urban_density_ref: float = 3.0      # hinterland people per km2 for the full urban share
    central_place_share: float = 0.5    # share of those townspeople in the main place
    unstorable_towns: float = 0.3       # urban share where crops don't keep (roots, tubers, tree crops), x
    river_site: float = 0.5             # site bonus on a river (counted twice for great rivers)
    coast_site: float = 0.4             # site bonus on a sea coast
    incumbency: float = 0.5             # an existing town's advantage over a new site
    settlement_years: float = 150.0     # how quickly places grow or shrink toward their potential
    starve_years: float = 25.0          # ... but a place with more people than food empties this fast (hunger and
                                        # flight: Rome after the Vandals took Africa, Baghdad after the Sawad's canals)
    starve_event_size: float = 100_000.0  # a city this big that loses half its food is told in the chronicle
    largest_city_event_years: int = 300  # least years between "largest city" events
    # Towns eat the farmers' surplus, as much of it as can be carried to them (0.31).
    surplus_share: float = 0.06         # farmers grow this share more than they eat (shifting hoe farming),
    surplus_intensive: float = 0.12     # ... and up to this much more as farming intensifies (plough, canals, floods)
    grain_reach: float = 100.0          # food carried this far (km x freight cost) arrives at 1/e (37%)
    food_every: int = 50                # each farm's nearest town by freight is worked out every this many years
    collect_base: float = 0.2           # share of the food reaching a place that its villages' chiefs and temples gather,
    collect_state: float = 0.25         # ... rising toward all of it within a state (half that in a chiefdom),
    collect_writing: float = 0.25       # ... with writing (records, granaries),
    collect_officials: float = 0.25     # ... officials (bureaucracy),
    collect_coinage: float = 0.25       # ... and coinage (markets)
    collect_rank: float = 0.5           # ... and with social ranking before states (temples, chiefs: x ranking)
    tribute: float = 0.3                # share of its towns' gathered food a fully cohesive state sends its capital (x root of cohesion, 0.59)
                                        # (x cohesion; half in a chiefdom), less what is eaten on the way (Rome's annona)
    buy_market: float = 0.3             # a city short of food buys others' spare grain this readily without coinage
                                        # (all of it with coinage), along the chain of towns (Athens on Black Sea grain)
    freight_wheel_saving: float = 0.3   # bulk food's cost per km overland (plains on foot = 1) saved by carts,
    freight_roads_saving: float = 0.3   # ... and by roads inside a state
    freight_river: float = 0.15         # ... by boat on a big river where people sail (Diocletian's edict:
    freight_river_paddle: float = 0.3   #   sea, river and land ~1 : 5 : 30-50), by raft and barge without sail,
    freight_sea_sail: float = 0.03      # ... along coasts by sail,
    freight_sea_paddle: float = 0.5     # ... paddling along coasts,
    freight_open_sea: float = 0.03      # ... and across open water by seagoing ship

    # ------------------------------------------------------------ states
    state_town_min: float = 2000.0      # a town this big may become a chiefdom's seat
    state_formation_rate: float = 0.008 # yearly chance per stateless town (more for bigger towns)
    state_delay_years: float = 4000.0   # ... once farming there is this old (chiefs need surplus, time)
    rank_chief: float = 0.5             # chiefs rise where social ranking (0..1) reaches this (0: wait state_delay_years instead)
    rank_years: float = 1000.0          # ranking rises toward its pressure over about this many years,
    rank_fade_years: float = 3000.0     # ... and fades over this many when the pressure eases
    rank_density: float = 3.0           # pressure: land filling up x people per km2 (full at this),
    rank_town_weight: float = 0.3       #   + this x town size (full at rank_town),
    rank_town: float = 5000.0
    rank_trade_weight: float = 0.3      #   + this x how busy its trade is,
    rank_foragers: float = 0.5          #   x the share of food that keeps (foragers: this),
    rank_circumscription: float = 0.5   #   x (1 + this on hemmed-in land)
    rank_absorb: float = 0.6            # stateless villages resist a state's pull x (1 - this x their ranking)
    rank_carry: float = 0.8             # neighbours of one culture take on this share of a place's ranking
    chief_density: float = 1.5          # stateless farmers this dense (per km2) may also form a chiefdom
    chief_rate: float = 0.0005          # ... with this yearly chance per ~50 km cell
    circumscription_states: float = 4.0 # hemmed-in farmland (by desert, mountains, sea) forms states (1 + this)x as often
    circumscription_sooner: float = 0.4 # ... and up to this share sooner
    circumscription_km: float = 200.0   # how far around a cell counts as its surroundings
    circumscription_arable: float = 0.35  # farmland at least this good counts as good
    herder_state_density: float = 1.0   # herders per km2 for a confederation to form among them
    herder_state_rate: float = 0.01     # yearly chance one forms somewhere, where dense enough
    herder_military: float = 1.5        # herders with horses count this much extra in war
    # nomads (phase 6 step 3)
    surge_min_herders: float = 1e5      # a nomad state with this many herders may unite the steppe (a surge),
    surge_years_between: float = 500.0  #   about once in this many years each,
    surge_cooldown: float = 300.0       #   not again within this many years,
    surge_years: int = 80               #   lasting this long: cohesion and drive full,
    surge_military: float = 2.0         #   its riders fighting this many times their numbers,
    surge_aggression: float = 1.5       #   and warlike; bordering nomad states submit to it
    settle_share: float = 0.6           # after a surge, a nomad state this much farmers takes up their culture
    nomad_share: float = 0.5            # a state whose people are this much mounted herders is a nomad power, however
                                        #   it began (0.52)
    steppe_open: float = 0.6            # open land (farming's raid_open) a farming state cannot hold far from its fields:
    steppe_hold_km: float = 300.0       #   its herders there more than this from its farmland break away (Kievan Rus
    steppe_herd_land: float = 0.5       #   (herders' country: herding at least this share of the settled land within that reach)
    steppe_breakaway_years: float = 100.0  #   never held the steppe; Han and Tang only briefly), about once in this
                                        #   many years each, as a nomad confederation (0.52)
    great_migration_rate: float = 0.03  # yearly chance stressed herders in a great drought migrate en masse,
    migration_min_people: float = 1e5   #   if this many herders there exceed what their land feeds;
    migration_share: float = 0.3        #   this share of that people moves,
    migration_km: float = 800.0         #   into farmland within this distance of the drought,
    migration_dest_km: float = 150.0    #   taking the land within this distance of where they settle,
    migration_war_deaths: float = 0.1   #   this share of both sides dying in the fighting
    refugee_war: float = 1.0            # war desire added between neighbours swapping refugees (famine flight),
    refugee_war_share: float = 0.02     #   in full when refugees reach this share of the smaller one's people
    reach_km: float = 400.0             # how far a state's grip reaches (km of easy travel; grows
                                        # with its size; rough country counts as longer)
    reach_growth: float = 2.0           # reach x (1 + this x log10(1 + people / 100,000))
    reach_growth_unlettered: float = 0.5  # ... this share of that growth for rulers without writing (no records, no messengers)
    chiefdom_reach: float = 0.4        # chiefdoms reach only this share as far (~100 km; when chief_tiers is off)
    chief_tiers: bool = True            # a chief's reach comes from the lesser centres he rules, not his people:
    chief_reach_km: float = 50.0        #   a simple chiefdom (a seat over villages) about a day's walk,
    chief_paramount_km: float = 160.0   #   a paramount chiefdom (a seat over kingdom_centres lesser centres) this far;
                                        #   lesser centres: seats of other states in its land (taken in, or fallen
    seat_memory_years: float = 300.0    #   within this many years: their headmen's lineages still lead) and its vassals
    river_travel: float = 0.5           # along a great river boats carry rulers, soldiers and tribute: travel costs
    river_travel_flow: float = 1000.0   #   at most this (an open plain is 1) where a river this big (m3/s) runs (the Nile)
    unstorable_reach: float = 0.25      # reach x this for a state living on crops that don't keep (roots, tree crops)
    chiefdom_seed_cells: float = 0.5    # a new chiefdom: its seat and this many ~50 km cells around it
    chiefdom_fade: float = 1.0          # chiefs' hold fades this much faster than a kingdom's
    chiefdom_dissolve: float = 0.1     # a chiefdom whose cohesion falls below this dissolves
    peer_cohesion: float = 0.2          # rival states of one culture build cohesion at this share of a foreign frontier's
    chiefdom_war: float = 0.3           # chiefs go to war this much less readily (they raid)
    creep_pace: float = 0.5             # between bursts, states take in valuable stateless villages up to this share of the full pace,
    creep_from: float = 0.4             #   by value: dense farmers + goods + trade + rivalry, from this up (full at 1)
    creep_density: float = 10.0         #   farmers per km2 that count fully
    creep_trade: float = 0.5            #   a busy trade route counts this much
    creep_rival: float = 0.3            #   land a rival state also borders this much
    absorb_rate: float = 0.1           # yearly chance a strong state takes in a stateless village
    absorb_resistance: float = 1.6      # how hard stateless people resist (x square root of people per
                                        # 2,500 km2 at their density)
    worth_density: float = 0.25          # land is worth taking in fully with this many taxable people
                                        # per km2: farmers count fully,
    worth_foragers: float = 0.05        # ... foragers hardly,
    worth_herders: float = 0.3          # ... herders in part
    fallback_worth: float = 0.3         # land worth less than this beyond a weak state's reach may
    fallback_years: float = 300.0       # ... go back to governing itself (typical wait), and is let
                                        # go when a state collapses
    drive_years: float = 150.0          # a state's drive to expand fades over about this long
    dynasty_years: float = 150.0        # typical wait for a new ruling house to revive it
    digest_years: float = 50.0          # recent gains are digested over about this long ...
    digest_share: float = 0.3           # ... and gaining this share of the state halves the drive
    drive_floor: float = 0.2            # eagerness of an old or sated state (a young one: up to 2 - this)
    expand_from: float = 0.3           # a state takes in new land only while its drive is above this,
    expand_ramp: float = 0.25           # ... fully from this much above it
    cohesion_gain: float = 0.02         # cohesion growth on frontiers with other peoples (per year)
    cohesion_loss: float = 0.004        # cohesion fading in a state's quiet core (per year)
    crowding_cohesion: float = 0.002    # extra cohesion loss a year for a state whose people all live at what the land feeds
    crowding_from: float = 0.9          #   counted from people at this share of what their land feeds (to 1 at all of it)
    famine_cohesion: float = 3.0        # cohesion lost (as a share of it) per share of a state's people dying of famine
    granary_writing: float = 0.25       # ... less this share where its rulers write (stores counted),
    granary_bureaucracy: float = 0.25   # ... and this where they have officials (state granaries)
    hold_base: float = 800_000.0        # people a state holds before its size wears it down (x2 cohesion loss there),
    hold_chief: float = 100_000.0       # ... a chiefdom at most this many (a chief's span of control)
    invasion_reach_km: float = 1500.0   # a surging nomad power's riders strike along open land from its realm, fading by e
                                        #   this far x openness^2 (forest ~90 km, the Hungarian plain and Ukraine's
                                        #   forest-steppe reached through the gaps; 0.52)
    invasion_toll: float = 0.006        #   farmers killed or carried off a year where they strike fully,
    invasion_waste: float = 0.7         #   farmland left waste at most (the survivors fled or hid),
    invasion_recovery_years: float = 100.0  #   coming back to the plough with this half-life
    hold_nomad: float = 1_000_000.0     # ... a nomad confederation, through its tribes and decimal army units, this many
                                        #   (the Xiongnu, the Turks, the Mongols: ~1M people without a city; 0.52)
    hold_writing: float = 2.5           #   x these for each step of the ladder of rule its rulers know
    hold_bureaucracy: float = 3.0
    hold_law: float = 1.3
    hold_roads: float = 1.5
    hold_coinage: float = 1.5
    hold_provinces: float = 2.0
    hold_census: float = 1.5
    hold_post: float = 1.3
    hold_examinations: float = 1.5
    post_reach: float = 0.1             # royal roads and post carry rule this much further
    decision_years: int = 10            # rulers weigh war and alliances this often
    war_interval_years: float = 50.0    # typical wait before a clearly stronger state attacks
    war_margin: float = 0.2             # how much stronger (log ratio) a state must feel to attack
    rivalry: float = 0.03               # ... though neighbours of similar strength fight now and then
    peer_rivalry: float = 0.5           # ... and neighbours of one language family within peer_band of each other's
    peer_band: float = 1.5              #   strength contend for supremacy (desire, x temper; border length aside)
    # Natural lands (systems/lands.py): good, easy country set apart by sea, mountains, desert
    land_good_arable: float = 0.10     # good land: this farmable share (or irrigable)
    land_relief_m: float = 500.0        # lands are parted where the pass rises this far above the lower side
    land_corridor_m: float = 300.0      # ... less this along a river through desert (a thin bond)
    land_min_km2: float = 15_000.0      # smaller lands count as none
    land_max_km2: float = 600_000.0     # bigger ones are cut at their highest inner pass
    land_enclosed: float = 0.3          # a land must be closed in (sea, poor or higher land) on this share of its edge
    land_claim: float = 0.5             # war desire (x temper, x share held) for the rest of a land we mostly hold ...
    land_claim_from: float = 0.4        # ... once we hold this share of its people
    land_inside: float = 0.8            # a neighbour with this share of its people in that land lives inside it ...
    land_submit_ratio: float = 3.0      # ... and submits at this strength ratio (else submit_ratio)
    # Claims (systems/claims.py): land remembers the realm that ruled it; its heirs want it back.
    claim_hold_years: float = 50.0      # a realm must rule a cell this long to be remembered there
    claim_min_people: float = 150_000.0  # ... and be this big (a kingdom); smaller realms leave no claim
    claim_replace: float = 1.0          # a later realm replaces it in memory only if this x as big as it was ...
    claim_forget_years: float = 400.0   # ... or once it is this long gone
    claim_min_share: float = 1.0        # ... and its remembered land hold this x claim_min_people now
    claim_from: float = 0.1             # a claimant holding this share of the old realm's people claims the rest
    claim_min_held: float = 0.02        # ... from a neighbour holding at least this share of it
    claim_war: float = 0.4              # war desire x temper x claim strength (the larger of this and land_claim)
    claim_fade_years: float = 150.0     # oral memory: a claim fades e-fold in this many years after the land is lost
    claim_fade_written_years: float = 600.0  # ... where the claimant writes (king lists, chronicles)
    claim_spent: float = 0.5            # a war lost to the holder halves the claim on its land ...
    claim_spent_years: float = 100.0    # ... which comes back over this many years
    claim_front: float = 0.3            # x claim strength: extra push of the claimant's fronts (its old subjects)
    claim_restore_share: float = 0.8    # an heir seated in a fallen realm holding this share of its people restores it
    claim_restore_cohesion: float = 0.15  # ... and gains this much cohesion (legitimacy)
    unity_claims: bool = True           # the Two Lands: a natural land once held whole is claimed whole by those seated in it
    unity_share: float = 0.8            # ... held whole: one realm holds this share of its people
    unity_hold_years: float = 50.0      # ... for this long
    unity_claim_from: float = 0.2       # ... a state seated in it holding this share of its people claims the rest
    unity_fade_years: float = 300.0     # ... the memory fading e-fold in this many years since it was last whole,
    unity_fade_written_years: float = 1500.0  # ... this many where the claimant writes
    unity_vassal_share: float = 0.1     # a war for it won by this share of the loser's land makes a rival seated there a vassal
    unity_integrate: float = 2.0        # ... and such vassals are absorbed this x as fast
    border_pull: float = 0.2            # war desire for a weaker neighbour whose taking gives us a natural border
    border_restraint: float = 0.6       # a border wholly on a natural barrier cuts war desire by this share
    border_barrier_defence: float = 0.4 # an edge with this much defence (hills, a great river) is a full barrier ...
    border_barrier_rise_m: float = 400.0  # ... as is a rise this steep between two cells
    max_wars_per_state: int = 2
    min_war_people: float = 20_000.0    # smaller states don't start wars
    war_edge: float = 1.5               # how much strength counts along a front (higher: big states win more)
    war_rate: float = 0.08              # yearly chance a front cell changes hands (even fight: half)
    war_years: float = 18.0             # typical length of a war
    # Battles (histsim.battle; States._battles)
    battle_years: float = 3.0           # typical years between pitched battles in a war
    battle_morale: float = 0.5          # will to stand (cohesion) counts this much (log)
    battle_luck: float = 0.4            # fortune of battle (log strength)
    battle_winner_loss: float = 0.08    # share of the winner's men lost in an even fight
    battle_loser_loss: float = 0.15     # ... the loser's in a narrow defeat
    battle_rout_loss: float = 0.35      # ... and up to this more in a rout
    battle_army_share: float = 0.6      # the field army's share of a state's armies
    battle_recovery_years: float = 12.0 # armies lost are made good over about this long
    battle_momentum: float = 0.7        # a won battle pushes the war's fronts this much (log strength) ...
    battle_momentum_years: float = 5.0  # ... fading over about this long
    battle_weariness: float = 0.3       # a rout brings peace nearer (war weariness)
    battle_notable_margin: float = 1.0  # routs this bad are told
    battle_terms: float = 1.0           # a war whose fronts hardly moved goes to whoever's battles won this much (net margin) ...
    battle_crush: float = 2.5           # ... and crushingly (vassal or annexed) at this much
    tactic_edge: float = 0.4            # each tactic the enemy neither uses nor has learnt to meet (log strength)
    tactic_learn_lost: float = 0.25     # chance a side beaten by a tactic learns it (copies or meets it), per battle
    tactic_learn_won: float = 0.08      # ... a side that beat it anyway
    tactic_spread_years: float = 400.0  # in peace, neighbours take up each other's tactics over about this long
    truce_years: tuple = (30, 100)      # truce after a war, years (random in this range; see truce_terms)
    # Breakable truces and reputation (0.48.0).
    truce_terms: bool = False           # truce lengths follow the peace (else truce_years):
    truce_draw: tuple = (10, 25)        # ... a draw or a win that took nothing,
    truce_won: tuple = (20, 40)         # ... land or an indemnity (and at least as long as it is paid),
    truce_breakaway: tuple = (10, 30)   # ... a province that broke away and its old state
    truce_breakable: bool = True        # a truce restrains war rather than forbidding it:
    truce_restraint: float = 0.2        # ... war desire against a truce partner x this, x the factors below (at most 1),
    truce_new_ruler: float = 2.0        # ... x this if either throne changed hands since it was sworn,
                                        # ... x how much stronger than the partner we have grown since (if we have),
    truce_faith_differ: float = 1.5     # ... x this between differing organised faiths,
    truce_faith_shared: float = 0.5     # ... x this within one universal faith (the church backs oaths);
                                        # a payer stops paying only by refusing (which ends the truce)
    truce_break_cohesion: float = 0.05  # a ruler who breaks a truce loses this cohesion (perjury)
    truce_break_morale: float = 0.1     # ... and the wronged side fights with this much more morale
    reputation_halflife: float = 50.0   # reputation (0 = neutral, below = bad standing) returns toward 0 so fast
    reputation_break: float = 0.3       # breaking a truce costs this much reputation,
    reputation_refuse: float = 0.1      # ... refusing tribute or an indemnity this much,
    reputation_conquest: float = 0.0    # ... an unprovoked conquest this x the loser's people taken (off until coalitions)
    reputation_alliance: float = 2.0    # alliances form at x exp(this x (both sides' reputation)),
    reputation_truce: float = 2.0       # ... truces with a state hold others back x exp(-this x its reputation),
    reputation_coalition: float = 1.0   # ... and neighbours seek allies against it at a threat x exp(this x its reputation)
    conquest_loss: float = 0.05         # share of a cell's people lost when it is conquered
    hill_defence: float = 0.6           # defence bonuses (log strength) for rough ground,
    river_defence: float = 0.4          # ... a great river,
    town_defence: float = 0.3           # ... walls (per doubling of town size),
    capital_defence: float = 1.0        # ... and the capital
    submit_ratio: float = 6.0           # a neighbour this much weaker (along the border and overall) ...
    vassal_ratio: float = 3.0           # a neighbour this much weaker (and not 6x) may become a vassal,
    vassal_chance: float = 0.1          # ... this often each time rulers decide (x diplomacy)
    tribute_share: float = 0.3          # a vassal's strength that is its overlord's (tribute, levies)
    vassal_integrate_years: float = 100.0  # a vassal held this long may be absorbed, if its overlord can hold it,
    vassal_integrate: float = 0.5       # ... at this chance per century
    vassal_revolt: float = 0.006        # a vassal breaks free at this yearly rate x (1 - overlord's cohesion)^2 x (0.5 + overextension)
    peace_cede: float = 0.1             # a war won by this share of the loser's land ends with border districts ceded,
    cede_km: float = 150.0              # ... the loser's land this close to the winner's
    peace_crush: float = 0.35           # by this share (or a fallen capital): the loser becomes a vassal,
    peace_annex_hold: float = 1.0       # ... or is annexed if together they fit within this x what the winner holds
    win_cohesion: float = 0.05          # a won war adds this cohesion to the winner (the loser loses it)
    win_drive: float = 0.1              # ... and this drive to expand
    # Treasuries and richer peace terms (0.47.0): money a state puts by, spends on war and
    # pays or receives at a peace (indemnities, tribute without vassalage, port tolls).
    treasury: bool = True               # states keep treasuries; peace terms may be paid in money
    treasury_save: float = 0.1          # share of its revenue a state puts by each year of peace,
    treasury_cap_years: float = 3.0     # ... up to this many years' revenue
    treasury_war_cost: float = 0.3      # a year of war costs this share of revenue (nothing is put by)
    treasury_coinage: float = 0.5       # revenue (taxable people) x (1 + this) with coinage,
    treasury_bureaucracy: float = 0.5   # ... and x (1 + this) with officials
    treasury_soldiers: float = 0.1      # a full treasury hires up to this much more strength (mercenaries),
    treasury_refill: float = 1.0        # ... and makes lost armies good up to (1 + this) x as fast
    treasury_broke_weariness: float = 0.5  # a war led by a state with an empty treasury wearies this much faster
    treasury_broke_cohesion: float = 0.03  # cohesion lost a year x the share of revenue a state owes but cannot pay
    peace_money: bool = True            # peace terms in money and service (indemnity, tribute, provinces overseas)
    vassal_cost: float = 0.5            # a vassal keeps (1 - this x tribute_share) of its own strength
    indemnity_min: float = 0.02         # a war won by this share of the loser's land (or in the field) ends in an indemnity:
    indemnity_years: float = 2.0        # ... up to this many years of the loser's revenue,
    indemnity_term: float = 20.0        # ... paid over this many years (less for land ceded)
    pay_power: float = 1.0              # a payer loses this x the share of its revenue it pays, of its strength;
    receive_power: float = 0.5          # ... its payee gains this x what it receives / its own revenue (at most +50%)
    tributary_share: float = 0.15       # tribute without vassalage: this share of revenue a year, from a loser a
                                        # nomad winner, a smaller one or a distant one cannot rule, until ...
    tributary_refuse: float = 1.5       # ... the payer is this x as strong as its payee and stops
    indemnity_refuse: float = 1.5       # an indemnity or toll is refused once the payer is this x as strong
    default_war: float = 0.4            # war desire against a neighbour who stopped paying us (x temper),
    default_years: float = 50.0         # ... for this long after
    province_reach: float = 1.5         # a war for mines or a claim takes them within this x the winner's reach
                                        # of its capital (by land, or by sea from its coast), not only near the border
    forced_alliance: bool = False       # a beaten neighbour much weaker than its victor must fight in its wars:
    forced_alliance_ratio: float = 1.5  # ... when the victor is this x as strong,
    forced_alliance_years: tuple = (30, 80)  # ... for this long
    trade_rights: float = 0.0           # a winner takes this share of a trade-rich loser's tolls (its revenue beyond
    trade_rights_years: float = 50.0    # ... its share of trade), over this many years
    submit_kin: bool = True             # a whole state submits (or a vassal is absorbed) only to kin - one language
                                        #   family - or a house married into its own (Castile and Aragon, Poland and
                                        #   Lithuania, Brittany into France); others become vassals and keep their rulers
    submit_chance: float = 0.15         # ... may submit without war (chance each time rulers decide)
    alliance_threat: float = 3.0        # a neighbour this many times stronger makes states seek allies
    alliance_chance: float = 0.3        # chance a threatened state forms an alliance when it decides
    enclave_absorb: float = 0.5         # chance per check an enclave joins the state around it
    statelet_absorb: float = 0.3        # ... and a one- or two-cell statelet its strongest neighbour
    admin_years: int = 25               # how often distances, rebellions and kinds are checked
    related_gap: float = 0.4            # restlessness of subjects of a related culture
    foreign_gap: float = 0.6            # ... and of an unrelated one
    secession_threshold: float = 1.9    # restlessness (distance / reach + culture gap, x weakness)
                                        # above which a region may break away
    rebellion_years: float = 500.0
    # The sea as a highway (0.58): for a people who sail, the sea joins coasts more than it
    # parts them (Carthage's Spain and Sardinia, Athens' Aegean, Rome's provinces, Venice):
    # ruling by sea is counted along the water from the state's port, coasts a voyage apart
    # face each other in war, and seafaring states plant themselves on stateless coasts.
    sea_rule: bool = True
    sea_rule_cost: float = 0.8          # cost per km of ruling by sea (open plain on foot = 1; storms,
                                        #   sailing seasons, slow word dearer than freight's 0.03)
    sea_overseas_hold: float = 0.5      # strength of a state's land with no land route to its capital (overseas
                                        #   provinces: England's France, Venice's Greek ports - each army shipped,
                                        #   while a rival marches in by land)
    sea_whole: bool = False             # may states touching only by sea swallow one another whole (submission,
                                        #   annexation in a peace, a vassal absorbed)? No: overseas land is won
                                        #   district by district, or held as vassals that stay vassals
    # Fleets (0.57): what a state can send across the water is not its whole army but what its
    # seafaring coasts can man and its treasury can pay for - ships, crews, wages (the Athenian
    # fleet manned by thetes and paid from the tribute; Rome built fleets only when it had to,
    # the Mongols' Japanese fleets were levied from Korea and south China).
    fleet_sailors: float = 2.0          # the strength a state brings by sea is its strength x this x the share of
                                        #   its people on sailing coasts (weighted by 2 x their seafaring trait),
                                        #   at most its whole strength,
    fleet_money: float = 0.5            #   x (1 - this + this x how full its treasury is),
    sea_rule_km: float = 3000.0         # longest voyage (km of coastal sailing) that still counts toward ruling
    sea_front_km: float = 400.0         # km of coastal sailing (open water x3, paddling x15) across which
                                        #   coastal districts of two states face each other in war
    sea_front_weight: float = 0.25       # a sea front counts this much of a land border as long
    sea_war_rate: float = 0.03          # yearly chance a district across a sea front falls (x 2 x the
                                        #   attacker's share of strength, the defender's x (1 + sea_defence))
    sea_defence: float = 2.0
    sea_settle_rate: float = 0.02       # yearly chance a state takes in a stateless coast within sea_front_km
                                        #   (x what the coast is worth, x 2 x its people's coastal share, at most 1)
    # Rulers move their seat (0.59): not to the biggest town but to the best site - one
    # that can be fed (water, trade), central to the realm, facing its main threat,
    # defensible, among the rulers' own people (Memphis, Itjtawy, Pi-Ramesses, Nimrud,
    # Constantinople, Ravenna, Luoyang under the Wei, Baghdad, Beijing under the Ming);
    # most often when a new house takes the throne, when the capital can't be fed, or when
    # the main threat lies far from it. A seat chosen badly stays small (Daulatabad).
    capital_moves: bool = True
    capital_move_chance: float = 0.05   # chance per admin check that rulers weigh a move (x triggers)
    capital_move_new_house: float = 4.0 # ... x this after a new house took the throne
    capital_move_unfed: float = 2.0     # ... x this when the capital is under capital_move_unfed_share of its pull
    capital_move_unfed_share: float = 0.3
    capital_move_far_threat: float = 2.0  # ... x this when the main threat's border is over capital_threat_km away
    capital_threat_km: float = 1000.0
    capital_move_margin: float = 0.25   # the best site must beat the seat by this (site score) to move
    capital_move_cohesion: float = 0.9  # cohesion kept after a move (the old heartland's grudge)
    capital_site_food: float = 1.5      # site score weights: fed by water and trade,
    capital_site_centre: float = 0.6    #   central to the realm's people,
    capital_site_threat: float = 0.5    #   facing the main threat,
    capital_site_defence: float = 0.3   #   defensible,
    capital_site_home: float = 0.4      #   among the rulers' own people
    capital_min_people: float = 1_000_000.0  # states this big weigh moves
    capital_move_years: float = 100.0   # ... and not within this many years of their last move
    collapse_cohesion: float = 0.10     # a big state whose cohesion falls below this falls apart
    collapse_min_cells: int = 30        # ... if it has at least this many cells
    collapse_keep: float = 0.45         # ... keeping the land nearest its capital up to this share of its people;
    collapse_cells_per_successor: float = 60.0   # ... the rest splits into one successor per this many cells
    collapse_max_successors: int = 4    # ... at most this many
    min_rebel_cells: int = 4            # smallest region that can break away
    kingdom_people: float = 150_000.0   # people for a state to count as a kingdom
    kingdom_capital_min: float = 10_000.0  # ... with a capital city at least this big (or twice the people; when kingdom_tiers is off)
    kingdom_tiers: bool = False         # ... or instead (tried; it let churning chiefdoms of Europe become kingdoms first)
    kingdom_centres: int = 3            #   a seat over this many lesser centres (three tiers of rule
    kingdom_rank: float = 0.5           #   above the village, Wright and Johnson) and its people's ranking at least this
    empire_keep: float = 0.5            # an empire is one until it falls below this share of empire_min_people
    empire_min_people: float = 1_500_000.0  # an empire rules at least this many (with its vassals),
    empire_own_share: float = 0.35      # ... and rules others: under this share of its own people
    empire_peoples: int = 2             #     and this many other peoples, each 10%+ of its people,
    empire_people_share: float = 0.1    #     (that share)
    empire_subjects: int = 3            # ... or this many vassals and realms in union, or another family
    empire_keep_share: float = 0.5      # it stays one while its own people are under this share (or it
                                        #     still rules another family or a vassal)
    # Governments (systems/government.py)
    gov_every: float = 25.0             # governments may change this often
    gov_crisis_years: float = 30.0      # a crisis (lost war, overthrow, war of succession) fades over this
    gov_limited_weight: float = 0.5     # the ruler's values count this much under a limited monarchy,
    gov_republic_weight: float = 0.6    # ... in a republic,
    gov_confed_weight: float = 0.8      # ... in a confederation
    gov_limited_war: float = 0.8        # war desire (x): limited monarchies,
    gov_republic_war: float = 0.85      # ... republics,
    gov_merchant_war: float = 0.6       # ... merchant republics,
    gov_confed_war: float = 0.6         # ... confederations
    gov_limited_loss: float = 0.85      # cohesion loss (x) under a limited monarchy,
    gov_confed_loss: float = 1.2        # ... a confederation
    gov_limited_floor: float = 0.05     # cohesion floor added: limited monarchy,
    gov_theo_floor: float = 0.1         # ... theocracy (x share sharing the state faith)
    gov_first_republic: float = 0.15    # new states' odds (monarchy 0.5 + centralised): republic (x (2 open)^2),
    gov_first_merchant: float = 0.5     # ... merchant republic (x (2 mercantile)^3; needs coinage),
    gov_big_republic: float = 0.1       # ... (x this if more than a city-state)
    gov_first_theocracy: float = 0.03   # ... theocracy (x (2 pious)^3; an organised faith),
    gov_first_confed: float = 1.5       # ... confederation (mostly herders)
    gov_limit_rate: float = 0.001       # nobles bind the king (yearly; x crisis, weak ruler, trade, vassals; estates)
    gov_official_limit: float = 0.4     # ... x this where rulers have examined officials
    gov_fall_rate: float = 0.0003       # a king falls to a republic (x crisis, open, mercantile)
    gov_city_fall: float = 3.0          # ... x this in a city-state
    gov_absolute_rate: float = 0.0005   # a strong king throws off the council
    gov_master_rate: float = 0.001      # a republic gets a master (x size, crisis)
    gov_republic_big: float = 2_000_000.0   # ... (x (1 + people / this))
    gov_general_master: float = 4.0     # ... x this with a great general in the field (also a league's war leader)
    gov_empire_master: float = 2.0      # ... x this for a republic ruling an empire
    gov_secular_rate: float = 0.001     # a warlord takes power from the priests (x crisis)
    gov_unite_rate: float = 0.003       # a league's war leader makes himself king
    gov_priest_rate: float = 0.0005     # the priests take power (x crisis, pious; an organised faith)
    gov_term_years: float = 6.0         # a republic's leading magistrate serves this long on average
    gov_strife_cohesion: float = 0.05   # faction strife in a republic costs this much cohesion
    gov_confed_secede: float = 1.25     # a league's provinces lean this much more to breaking away
    gov_confed_defence: float = 0.3     # a league defends its land this much harder (log strength)
    gov_merchant_trade: float = 0.5     # a merchant republic's towns trade (1 + this) times as much
    gov_theo_hold: float = 0.3          # a theocracy's people take up other faiths this much less
    gov_theo_backing: float = 0.5       # its faith presses (1 + this) times as hard again
    magistrate_age: tuple = (35, 60)    # age of a new magistrate or priest-ruler
    largest_state_event_years: int = 300
    notable_share: float = 0.04         # chronicle wars and rebellions of states with this share of the
                                        # world's people (and at least 300,000)
    capital_share: float = 0.015        # share of a state's people drawn to its capital
    state_food_bonus: float = 0.0       # farmland in a state feeds this much more (now through
                                        # intensification: states speed it up, see state_intensify)
    ruling_prestige: float = 3.0        # the rulers' culture is this much stronger in its state

    # ------------------------------------------- technology of rule and war (phase 4 step 2)
    # A state uses what its capital's people know.
    copper_war: float = 0.1             # army strength + this with copper weapons,
    bronze_war: float = 0.25            # ... bronze (the best metal counts),
    iron_war: float = 0.4               # ... iron;
    chariot_war: float = 0.2            # ... and + this with chariots,
    armies_war: float = 0.3             # ... professional armies
    writing_reach: float = 0.2          # reach x (1 + these): records and messengers,
    roads_reach: float = 0.5            # ... roads,
    riding_reach: float = 0.2           # ... riders,
    bureaucracy_reach: float = 0.5      # ... officials
    floor_writing: float = 0.05         # a quiet heartland's cohesion drifts to a floor (not to 0):
    floor_bureaucracy: float = 0.10     #   + these for each institution its rulers know,
    floor_law: float = 0.05
    floor_roads: float = 0.05
    floor_faith: float = 0.10           #   + this x the share of its people sharing the rulers' faith,
    floor_centralised: float = 0.05     #   + up to this for a centralised people,
    floor_admin: float = 0.05           #   + up to this for an able administrator,
    floor_max: float = 0.4              #   at most this (chiefdoms: none)
    floor_river: float = 0.12           # + this (beyond floor_max) for a realm whose people all live on or beside a
    river_spine_from: float = 0.6       #   great boat river, counted from this share of them (the Nile: 1.0)
    floor_recovery: float = 0.0         # below its floor a state recovers this share of the gap a year (if above its drift),
    floor_recovery_river: float = 0.02  # ... a realm on a full river spine this share
    floor_rank: float = 0.0             # any state's floor is at least this x its people's ranking (chiefdoms too)
    law_cohesion: float = 0.25          # written law slows cohesion loss by this share,
    monument_cohesion: float = 0.15     # ... monuments by this share
    law_loyalty: float = 0.3            # written law lowers provinces' restlessness by this much
    walls_defence: float = 0.5          # walls add this share to town and capital defence
    siege_breach: float = 0.6           # siegecraft takes away this share of town and capital defence

    # --------------------------------------------------------- trade (systems/trade.py)
    trade_every: int = 50               # trade routes are worked out every this many years
    trade_town_min: float = 2_000.0     # places this big trade (and are the ends of routes)
    port_goods: float = 0.1             # ports of call: coasts near this much spices, incense or gold/silver,
    port_reach_km: float = 300.0        # ... within this many km of it,
    port_people: float = 1_000.0        # ... with this many farmers in the cell (0: no ports of call)
    port_size: float = 500.0            # ... trade as a place this big
    trade_link_cost: float = 600.0      # a town's own trading area: this far (km x travel cost)
    trade_reach: float = 3_000.0        # towns trade with others up to this far along the routes
    trade_near: float = 50.0            # (distances below this count as this, for the gravity rule)
    goods_share: float = 0.5           # valuable goods add this share of the gravity flows' volume (0.15)
    trade_goods_reach: float = 12_000.0 # valuable goods travel up to this far along the routes
    goods_density: float = 2.0          # people per km2 to work a good's land fully
    goods_court_demand: float = 0.5     # towns in kingdoms and empires want (1 + this) times as much
    grain_city: float = 40_000.0        # only cities this big buy grain from afar
    merchant_reach: float = 3_000.0     # merchants fetch dear goods from this far (km x travel cost) from a town
    merchant_value: float = 5.0         # ... goods worth at least this per weight (spices, silk, incense, ivory, furs, amber, gold)
    # Relay trade (0.55): dear, light goods passed hand to hand between villages and herders
    # long before towns traded (lapis from Badakhshan in Mesopotamia ~4000 BCE, amber in Mycenae).
    relay_density: float = 0.3          # people per km2 for a place to pass goods on (farmers or herders)
    relay_empty: float = 8.0            # emptier country costs this much more to cross
    relay_source: float = 0.3           # stones or amber this rich, where people live, are sent out
    relay_stone_km: float = 5_000.0     # ... as far as this (km x travel cost) to towns: the roads they take
    relay_metal_km: float = 1_000.0     # copper and tin go this far hand to hand on their own,
    relay_corridor: float = 0.25        # ... along the stones' roads at this x the cost (the same hands)
    open_sea_km: float = 800.0          # seagoing ships cross open water up to this far from land
    open_sea_cost: float = 0.6          # ... at this cost per km (sailing along a coast: sea_cost_sail)
    closed_sea_cost: float = 1e6        # open water for peoples without seagoing ships (impassable)
    monsoon_saving: float = 0.3         # tropical seas are this much cheaper for sailors
    trade_power: float = 0.15           # a state with (twice) its share of trade is up to this much stronger
    trade_min_flow: float = 0.05        # a pair trading this much counts toward the longest route
    goods_reach: float = 1_500.0        # ores and metals reach towns this far along the routes
    trade_half: float = 200.0            # trade volume at which a place counts as half "busy"
    wheel_saving: float = 0.2           # overland travel cost saved by the wheel,
    roads_saving: float = 0.4           # ... by roads inside a state
    river_cost: float = 0.3             # travel cost on a big river where people sail (plains = 1)
    sea_cost: float = 3.0               # ... along coasts without sailing (paddling)
    sea_cost_sail: float = 0.2          # ... and by sail
    trade_tech: float = 1.0             # how readily knowledge crosses a busy route
    trade_site: float = 0.5             # busy places make better town sites (x (1 + this))

    # --------------------------------------------------------- technology (histsim/tech.py)
    tech_every: int = 10                # technology is found, spread and lost every this many years
    tech_years: float = 1000.0          # a rarity-1 technology is found in about this many years by a
                                        # million people (with a million more within reach)
    tech_contact_km: float = 300.0      # people within this distance count as in contact
    tech_pressure_from: float = 0.8     # farming methods are found by farmers above this share of what their land feeds,
    tech_pressure_rate: float = 0.0005  #   each such community (800-px cell) this yearly chance / rarity
    # Counting and writing answer a need: accounts of food gathered by temples and palaces (Uruk's
    # tokens, sealed envelopes and tablets; Egypt's labels on royal goods), not sheer numbers -
    # the Danube's big unranked villages (Trypillia) never wrote. They are found among townspeople
    # whose food an institution gathers: town size x social ranking x (half, or all in a state).
    tech_admin_keys: tuple = ("counting", "writing")
    tech_admin_people: float = 400.0    # ... a weight of 1 per this many such townspeople
    tech_town_boost: float = 3.0        # people near towns find things this much more readily (+)
    tech_local_lag_groups: tuple = ("metals",)  # these mature (tech.LAG) in each place, the clock shared within tech_contact_km
    tech_local_keys: tuple = ("plough", "manuring", "heavy_plough", "rotation", "counting", "writing")  # ... and these field methods, and counting and writing (kept in towns)
    tech_practice_people: float = 300_000.0  # ... by practice: a place gains a year of experience a year with this many
                                        #   people practising the groundwork within tech_contact_km, fewer more slowly
    tech_practice_power: float = 0.5    #   (rate = (people / tech_practice_people) ** this, at most 1); LAG is the
                                        #   experience needed
    tech_practice_fade: float = 300.0   # ... experience halves in this many years where nobody can practise it
    # Field methods that answer one kind of land (0.57): the heavy plough is worked out and
    # taken up only on heavy, wet soil (the ard did as well on the Mediterranean's light
    # soils), rotation only where spring crops get summer rain (the Mediterranean kept two
    # fields); and they go farm to farm, not along trade routes (the mouldboard took
    # 300-400 years from the Frankish heartland to England and Poland).
    tech_heavy_soil: float = 0.3        # heavy soil (farming.heavy) from which the heavy plough pays
    tech_farm_to_farm: tuple = ("heavy_plough",)   # spread only by neighbours (and short sea crossings)
    # Statecraft passes from state to neighbouring state, not by far contact or trade: Gaul traded
    # with Greeks and Etruscans for centuries without taking up writing or officials; they came
    # with a state's own need or with conquest (Rome).
    tech_state_to_state: tuple = ("writing", "bureaucracy", "law", "provinces", "census", "post",
                                  "examinations")
    tech_need_floor: float = 0.2        # field methods found where they answer a need (heavy soil for the heavy plough,
                                        #   livestock for manuring and rotation): this share of the chance elsewhere
    tech_iron_tin_need: float = 2.0     # iron found this much more (+) readily by bronze users with no tin of their own
    tech_own_tin_km: float = 300.0      #   (no tin ore within this distance: theirs came by trade)
    tech_independent_km: float = 1500.0 # a find this far from anyone who knows it is a new invention,
                                        #   or nearer if no chain of places able to use it links them (gaps under tech_contact_km)
    tech_block_years: int = 50          # ... which links are worked out every this many years
    tech_cutoff_groups: tuple = ("rule",)  # ... for these kinds of technology only (others: tech_independent_km alone)
    tech_spread_km_year: float = 2.0    # how fast knowledge spreads overland
    tech_far_weight: float = 0.25       # ... from anyone within tech_contact_km over land (across deserts and passes),
                                        #   at this share of a neighbour's pull
    tech_desert_travel: float = 1.5     # ... that range counted in travel (a plain 1); deserts cost this (on known routes)
    tech_corridor: float = 2.0          # ... this much faster (+) along coasts and big rivers
    tech_state_spread: float = 1.0      # ... and inside a state
    tech_sea_km: float = 300.0          # coasts this near across the sea pass knowledge on (by boat)
    tech_seagoing_km: float = 800.0     # ... and this far from peoples with seagoing ships (their nearest coasts)
    tech_loss_half_life: float = 150.0  # knowledge whose keepers are gone halves in this many years
    tech_town_km: float = 150.0         # "towns" need: a town within this distance
    copper_reach_km: float = 500.0      # ore within reach (before trade carries it further)
    tin_reach_km: float = 500.0         # (2000 before 0.55: relay trade carries it farther)
    iron_reach_km: float = 500.0        # iron is first smelted within this distance of ore
    iron_ore_min: float = 0.15          # ... at least this rich (then anywhere: see tech.py)
    # Mining (systems/mining.py): deposits found, worked and worked out
    mine_every: int = 10                # years between prospecting and mining steps
    mine_people_density: float = 2.0    # people per km2 for a deposit to be searched and worked fully
    mine_craft_finds: float = 5.0       # people who work the matching craft find deposits this many times sooner
    mine_prospect_km: float = 500.0     # ... and send prospectors this far from where the craft is known
    mine_expedition: float = 0.3        # ... who search thinly peopled land as if this share were settled
    find_copper_years: float = 3000.0   # typical wait to find a full deposit with people on it (no craft)
    find_tin_years: float = 6000.0
    find_iron_years: float = 4000.0
    find_gold_years: float = 1500.0
    find_silver_years: float = 6000.0
    find_salt_years: float = 300.0
    mine_coin_value: float = 1.0        # gold and silver are worth (1 + this) times more where coins are struck
    mine_life_years: float = 1000.0     # a fully worked deposit runs down by e over this long
    mine_power: float = 0.15            # a state with (twice) its share of the world's mines is up to this much stronger
    resource_war: float = 0.3           # war desire (x temper) for a neighbour's mines near our border ...
    resource_war_value: float = 1.0     # ... in full at this mine yield (a rich worked deposit is ~1-2)
    resource_lack: float = 1.0          # ... (1 + this) times more if they work a metal we use but lack (tin)
    precious_reach_km: float = 1000.0   # gold or silver, for coinage
    irrigable_reach_km: float = 50.0
    dry_irrigable_aridity: float = 0.5  # canals are first dug where rain / evaporation is below this

    # --------------------------------------------------------- migration
    migration_rate: float = 0.08        # yearly share of crowding pressure that moves to neighbours
    famine_halving_years: float = 10.0  # how fast people beyond what the land can feed die off
    flight_share: float = 0.25          # share of the people beyond what the land feeds who flee rather than starve,
    flight_km: float = 400.0            #   to land with room within about this distance
    flight_deaths: float = 0.33         # share of those who flee who die on the way or in clashes where they arrive
    drought_event_people: float = 5e5   # a great drought killing or driving out this many makes the chronicle

    # ---------------------------------------------------------- disease (phase 6)
    epidemic_rate: float = 0.0015       # crowd-disease outbreaks a year per million townspeople
    epidemics_max_per_step: int = 3     # ... at most this many a step
    epidemic_deadliness_min: float = 0.03  # share of the unimmune an outbreak kills: a heavy-tailed spread from this,
    epidemic_deadliness_tail: float = 1.3  #   Pareto tail (smaller = more devastating ones: 1 in 20 kills 0.3+ at 1.3),
    epidemic_deadliness_max: float = 0.6   #   up to this (the Black Death killed a third to a half where it passed)
    epidemic_density: float = 10.0      # people per km2 at which an outbreak passes on fully (scattered people stop it)
    epidemic_spread: float = 0.6        # chance a round it passes into a neighbouring cell (x how densely peopled)
    epidemic_trade: float = 0.5         # ... and along each trade route from a stricken town
    epidemic_rounds: int = 40           # rounds of spread within the decade it breaks out
    immunity_half_life: float = 40.0    # survivors' immunity halves in this many years (new generations)
    epidemic_event_deaths: float = 1e6  # outbreaks killing this many make the chronicle
    # Plague lives in rats and their fleas, not in people: an outbreak this deadly takes root
    # in the land it struck and comes back as the rats breed back (Justinian's ~18 waves,
    # 541-750; the Black Death's every 10-20 years for three centuries), striking whatever
    # people's immunity (the newborn since the last wave, those it missed). It dies out as
    # the towns and trade that keep its rats and carry them shrink (0.57).
    plague_deadliness: float = 0.15     # outbreaks at least this deadly take root (~1 in 8)
    plague_wave_min: float = 8.0        # years between waves: from this ...
    plague_wave_max: float = 15.0       # ... to this
    plague_wave_deadliness: float = 0.4 # a wave kills this share of what the first outbreak did
    plague_end: float = 0.08            # chance a wave is the last in a land as busy as when it began
    plague_town_end: float = 0.5        # ... plus this x how far its towns and trade have shrunk since

    # Rulers and dynasties (phase 5 step 2; systems/rulers.py). A ruler's values (0..1) act as
    # 1 + strength x (value - 0.5) x 2.
    ruler_spread: float = 0.18          # spread of rulers' values around 0.5
    ruler_talent_share: float = 0.4     # share of administration, martial and diplomacy from one shared ability
    heir_likeness: float = 0.4          # an heir's values: this share from the parent, the rest drawn anew
    ruler_admin: float = 0.3            # administration: cohesion loss x(1 -/+), big realms hold x(1 +/-)
    ruler_admin_reach: float = 0.15     # ... and rule reaches this much further or less
    ruler_martial: float = 0.3          # martial: armies x(1 +/-), war-weariness (half this)
    ruler_diplomacy: float = 0.5        # diplomacy: alliances and submissions x(1 +/-), peace sooner
    ruler_death_base: float = 0.008     # yearly chance a ruler dies (war, accident, illness at any age),
    ruler_death_old: float = 0.006      #   plus this x exp((age - 30) / ruler_death_years)
    ruler_death_years: float = 11.0
    ruler_overthrow: float = 0.012      # yearly chance of being overthrown x (1 - cohesion)^2
    heir_age: tuple = (12, 40)          # an heir comes to the throne at an age in this range
    usurper_age: tuple = (25, 50)       # ... a new house's founder
    heir_chance: float = 0.75           # a ruler leaves a direct heir
    relative_new_house: float = 0.1     # with none and no crisis: a new house inherits (through a daughter, a cousin)
    crisis_chance: float = 0.35         # with none: chance of a war of succession (x (1.5 - cohesion))
    crisis_cohesion: float = 0.2        # ... which costs this much cohesion
    crisis_new_house: float = 0.3       # ... and puts a new house on the throne this often
    coup_new_house: float = 0.5         # an overthrow or fallen capital puts a new house on the throne this often (else a kinsman)
    marriage_rate: float = 0.02         # allied ruling houses marry at this yearly rate
    marriage_years: float = 60.0        # a marriage ties two houses for this long (about two generations)
    marriage_peace: float = 0.6         # war desire between married houses (x); alliances twice as likely
    union_chance: float = 0.2           # a throne without an heir passes to a married house this often (a personal union)
    capital_ruler_falls: float = 0.5    # a ruler falls with the capital this often
    reign_drive: float = 0.5            # a new reign's drive to expand: at least this x ambition
    name_reuse: float = 0.6             # an heir takes a name already borne in the house this often
    epithet_years: int = 15             # a reign this long with a value of at least
    epithet_value: float = 0.88         #   this earns an epithet,
    great_growth: float = 1.5           #   "the Great" if the realm grew this much in people
    general_rate: float = 0.01          # yearly chance a great general rises on a side at war (x martial)
    general_boost: float = 0.4          # ... lifting its armies by up to this until the war ends

    # Culture traits (phase 5 step 3; systems/culture.py). A trait (0..1) acts as
    # 1 + strength x (trait - 0.5) x 2.
    trait_start_spread: float = 0.06    # cultures at year 0: 0.5 +- this
    trait_split_noise: float = 0.03     # a daughter culture: its parent's +- this
    trait_years: float = 500.0          # traits close ~63% of the gap to what their people's life rewards in this long
    trait_gain: float = 1.0             # a trait's target: 0.5 + this x (its people's way of life - peoples' on the whole)
    trait_noise: float = 0.02           # and wander this much each 50 years
    trait_martial_war: float = 0.3      # martial: war desire
    trait_martial_army: float = 0.15    # ... armies
    trait_central_cohesion: float = 0.2 # centralised: cohesion loss (less)
    trait_central_reach: float = 0.1    # ... rule's reach
    trait_mercantile: float = 0.3       # mercantile: trade through its towns
    trait_seafaring: float = 0.25       # seafaring: sea links cheaper (low: overland routes cheaper)
    trait_pious_hold: float = 0.4       # pious: holds its faith against others
    trait_open_faith: float = 0.3       # open: takes up new faiths
    trait_open_tech: float = 0.3        # ... and neighbours' technology
    trait_ruler_lean: float = 0.3       # rulers lean toward their people: ambition (martial), administration (centralised)
    trait_event_people: float = 1e6     # a people this big turning warlike, mercantile or seafaring makes the chronicle
    trait_event_value: float = 0.75     # ... at this value

    # Religion (phase 5 step 1; systems/religion.py)
    faith_every: int = 10               # faiths found, spread and convert this often
    faith_found_rate: float = 2e-4      # universal faiths founded per year per million weighted literate townspeople
    faith_found_calm: float = 0.5       # weight of a calm state's towns (+ 1 - cohesion: hard times breed prophets)
    faith_found_trade: float = 1.0      # towns on busy routes up to this much more (ideas meet)
    faith_found_in_universal: float = 0.3  # ... in towns already following a universal faith
    faith_zeal_spread: float = 0.4      # zeal = exp(normal(0, this)): how hard a faith's followers spread it
    faith_spread: float = 0.01          # yearly conversion rate at a faith's frontier (x pressure, receptiveness)
    cult_spread: float = 0.15           # a temple cult's pull on neighbours, against a universal faith's 1
    cult_receptive: float = 0.4         # how readily cult followers convert (folk faiths 1)
    universal_receptive: float = 0.08   # how readily followers of a universal faith convert
    faith_backing: float = 1.0          # a faith its rulers hold presses (1 + this) times as hard
    faith_ruler_pull: float = 1.0       # subjects take up their rulers' faith (1 + this) times as readily
    faith_trade: float = 0.004          # yearly chance a trade route carries a faith to the town at its far end
    faith_ruler_conversion: float = 0.02  # yearly rate a ruler adopts a faith (x share of people following it + court)
    faith_court: float = 0.3            # ... its followers at court (the capital) count as this share
    faith_ruler_switch: float = 0.15    # ... from one universal faith to another, this much less readily
    faith_schism_years: int = 100       # how often faiths ruling several states may split
    faith_schism_rate: float = 0.1      # chance per check per extra state the faith rules
    faith_schism_people: float = 1e6    # a breakaway state needs this many people
    faith_cohesion: float = 0.15        # organised faith shared by rulers and people: cohesion loss x (1 - this x share)
    faith_unrest: float = 0.01          # yearly cohesion lost (as a share of it) per share of people of another universal faith
    holy_war: float = 1.25              # war desire against neighbours of a different organised faith
    faith_peace: float = 0.85           # ... against neighbours of the same universal faith
    faith_assimilation: float = 0.5     # a people sharing its neighbours' faith is absorbed (1 + this) times as readily

    def copy(self, **changes) -> "SimConfig":
        return replace(self, **changes)


DEFAULT = SimConfig()

# How much of the world people have reached by year 0 (10,000 BCE), for emptier or fuller
# worlds:  python -m histsim run --peopling sparse
# Each level changes a few peopling settings above. In a survey of 40 worlds, "some" left
# at least one large landmass empty in about 7 worlds in 10.
PEOPLING_LEVELS = {
    "sparse": {"max_sea_crossing_km": 150.0, "ancient_voyage_km": 0.0},  # short hops only, no voyages
    "some": {},                                                           # the defaults above
    "most": {"ancient_voyage_km": 2500.0},                                # longer voyages
    "all": {"ancient_voyage_km": float("inf"), "voyage_min_area": 0.0002,  # every landmass of
            "max_voyages": 200},                                           # ~100,000 km2 or more
}


def peopling(level: str, cfg: SimConfig = DEFAULT) -> SimConfig:
    """`cfg` with one of the PEOPLING_LEVELS applied."""
    if level not in PEOPLING_LEVELS:
        raise ValueError(f"peopling level must be one of {list(PEOPLING_LEVELS)}, not {level!r}")
    return cfg.copy(**PEOPLING_LEVELS[level])

# Earth's history, for checking runs: (simulation year, low, typical, high) world population.
# Simulation year 0 = 10,000 BCE; 10,000 = 1 CE.
POPULATION_TARGETS = [
    (0, 1e6, 4e6, 10e6),          # 10,000 BCE
    (5_000, 2e6, 10e6, 40e6),     # 5000 BCE
    (7_000, 7e6, 25e6, 60e6),     # 3000 BCE
    (10_000, 100e6, 250e6, 500e6),  # 1 CE (needs later phases: cities, iron, empires)
    (11_500, 200e6, 450e6, 800e6),  # 1500 CE
    (11_800, 400e6, 1e9, 2e9),     # 1800 CE
    (12_000, 2e9, 6e9, 12e9),      # 2000 CE
]
