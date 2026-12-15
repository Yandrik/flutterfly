"""Simulation configuration schema and reproducible historical templates."""
SCHEMA = {
    'grid': (int,8,1024,64,'Field resolution'),
    'experiment_mode': (int,0,1,0,'Run mode (0 = matched A/B/C, 1 = observe one world)'),
    'initial': (int,1,1000000,256,'Founding cells / world'),
    'capacity': (int,1,1000000,3072,'Cell capacity / world'),
    'ticks': (int,0,2147483647,100000,'Tick limit (0 = until stopped)'),
    'every': (int,1,2147483647,100,'Snapshot interval'),
    'seed': (int,0,2147483647,42,'World seed'),
    'slot': (int,0,999999,0,'Perturbed founding slot'),
    'delta': (float,-0.1,0.1,0.001,'Perturbation magnitude'),
    'supply': (int,0,400,75,'Resource supply (%)'),
    'basal': (int,1,128,10,'Basal energy cost'),
    'move_cost': (int,0,128,6,'Movement cost coefficient'),
    'crowd': (int,0,64,2,'Crowding cost / excess cell'),
    'max_age': (int,0,1000000,0,'Max age (0 = unlimited)'),
    'mutation_rate': (float,0,0.25,0.005,'Mutation probability / weight'),
    'mutation_step': (float,0,1,0.12,'Mutation step width'),
    'signal_decay': (int,2,256,16,'Signal decay divisor'),
    'signal_diff': (int,4,128,8,'Signal diffusion divisor'),
    'uptake': (int,1,128,64,'Maximum energy uptake'),
    'resource_mode': (int,0,2,2,'Energy sources'),
    'donation': (int,0,1,1,'Energy reserve exchange'),
    'pressure': (int,0,200,0,'Local density pressure (%)'),
    'affinity': (int,0,200,0,'Neural density affinity (%)'),
    'chemotaxis': (int,0,200,0,'Neural chemotaxis (%)'),
    'reach': (int,1,8,3,'Long-range gradient radius'),
    'source_period': (int,1,1000000,3000,'Source shift period (ticks)'),
    'source_radius': (int,1,128,7,'Source width (sigma)'),
    'reserve_diff': (int,4,128,32,'Reserve diffusion divisor'),
    'reserve_decay': (int,2,1024,128,'Reserve decay divisor'),
    'intervention_tick': (int,0,2147483647,0,'Intervention tick'),
    'weight_index': (int,0,8593,0,'Neural parameter index'),
    'target_mode': (int,0,3,0,'Target selection'),
    'morphogen_scale': (int,0,3,0,'Multiscale signal transport'),
    'sensor_frame': (int,0,3,0,'Sensor / motor mode'),
    'brain_period': (int,1,8,1,'Neural evaluation interval'),
    'memory_percent': (int,1,100,100,'Recurrent update (%)'),
    'birth_density': (int,0,32,0,'Birth crowding limit'),
    'controller_mode': (int,0,2,0,'Inheritance control'),
    'pulse_period': (int,0,1000000,0,'Energy pulse period (ticks)'),
    'signal_cost': (int,0,1,0,'Strict signal cost'),
    'cic': (int,0,1,0,'Continuous four-point coupling'),
    'ambient': (int,0,32,0,'Ambient energy / field unit / tick'),
    'immigration_period': (int,0,1000000,0,'New founder interval (ticks; 0 = off)'),
    'smooth_transport': (int,0,1,0,'Separable multiscale transport'),
    'directional_signals': (int,0,1,0,'Directional signal ports'),
    'hidden_size': (int,8,64,64,'Recurrent neurons'),
    'niche_strength': (int,0,200,0,'Evolved density preference (%)'),
    'chemistry_strength': (int,0,100,0,'Chemical metabolism (%)'),
    'age_cost': (int,0,400,0,'Age-dependent maintenance'),
    'division_cost': (int,0,1024,0,'Division energy cost'),
    'trait_mutation': (float,0,1,0.06,'Ecological gene mutation width'),
    'polar_signals': (int,0,1,0,'Directional vector field'),
    'alignment_strength': (int,0,200,0,'Neural alignment coupling'),
    'polar_turn': (int,1,100,15,'Polarity turn rate (%)'),
    'polar_decay': (int,2,1024,32,'Vector signal lifetime (divisor)'),
    'native_fields': (int,0,1,0,'Field solver'),
    'source_count': (int,0,48,3,'Hotspot count (0 = area-scaled)'),
    'resource_decay': (int,0,4096,0,'External energy lifetime (divisor; 0 = off)'),
    'founder_mode': (int,0,1,0,'Legacy founder initialization'),
    'genome_groups': (int,0,64,0,'Distinct founding genomes (0 = unique per cell)'),
    'medium_flow': (int,0,2,0,'Medium field (0 instant, 1 density, 2 flow)'),
    'daughter_noise': (int,-1,100,-1,'Daughter memory noise (% amplitude, -1 resets)'),
    'mutation_budget': (float,-1,64,-1,'Expected neural mutations / birth'),
    'identity_enabled': (int,0,1,1,'Persistent identity feedback (ablation switch)'),
    'developmental_controller': (int,0,1,0,'Persistent identity and richer neural outputs'),
    'developmental_lifecycle': (int,0,1,0,'Crowding-aware regulated lifecycle and steric pressure'),
    'quorum_metabolism': (int,0,1,0,'Quorum-dependent metabolism'),
    'corpse_field': (int,0,1,0,'Corpse chemistry (replaces reserve)'),
    'bilateral_sensing': (int,0,1,0,'Bilateral sensory encoding'),
    'resource_thermostat': (int,0,1,0,'Adaptive nutrient thermostat'),
    'population_pi': (int,0,1,0,'PI population regulation'),
    'quorum_eta_percent': (int,100,140,100,'Quorum maximum conversion (%)'),
    'cubic_sampling': (int,0,1,0,'Cubic B-spline sensing (0 = bilinear)'),
    'independent_steering': (int,0,1,0,'Dedicated steering outputs (0 = legacy coupling)'),
    'neural_tanh': (int,0,1,0,'Tanh activation (0 = softsign)'),
    'turnover_rate': (float,0,0.25,0,'Regulated turnover probability per tick (0 = starvation)'),
    'turnover_target': (int,1,95,56,'Turnover target (% of capacity)'),
    'medium_lifetime': (int,0,4096,0,'Medium signal lifetime (0 = derived)'),
    'long_lifetime': (int,0,4096,0,'Long signal lifetime (0 = derived)'),
    'emission_units': (int,1,256,32,'Peak chemical emission (field units)'),
    'emission_cost_divisor': (int,1,256,8,'Emission cost divisor (higher = cheaper)'),
    'relative_sensing': (int,0,1,0,'Relative concentration gradient sensing'),
    'effort_metabolism': (int,0,1,0,'Charge movement by motor effort instead of speed'),
    'initial_weight_percent': (int,100,400,100,'Core neural initialization (% of legacy scale)'),
    'initial_nutrient': (int,-1,4096,-1,'Initial nutrient per texel (-1 = legacy landscape)'),
    'founder_memory_percent': (int,0,25,0,'Founder recurrent state noise (std × 100)'),
    'flow_relax_percent': (int,0,20,0,'Polarity relaxation toward local momentum (%)'),
    'food_particles': (int,0,1,0,'Food particles (experimental)'),
    'predation': (int,0,1,0,'Predation (experimental)'),
    'food_spawn_permille': (int,0,1000,2,'Food spawn chance per 1000 ticks / empty bin'),
    'food_energy': (int,1,4096,256,'Energy per pellet'),
    'food_decay': (int,1,4096,2,'Pellet energy loss / tick'),
    'food_efficiency_percent': (int,0,100,80,'Grazing conversion (%)'),
    'predation_ratio_percent': (int,101,1000,150,'Hunter / prey energy ratio (%)'),
    'predation_efficiency_percent': (int,0,100,70,'Predation conversion (%)'),
    'energy_gated_turnover': (int,0,1,0,'Require energy for survival and regulated division'),
    'division_threshold': (int,1,4096,4096,'Division energy threshold before fee (units)'),
    'coarse_diffusion_divisor': (int,0,128,0,'Coarse signal spread divisor (0 = legacy)'),
    'nutrient_diffusion_divisor': (int,4,128,16,'Nutrient spread divisor'),
}
DEFAULT = {k:v[3] for k,v in SCHEMA.items()} | {'perturb':'weight','adapters':'auto','record_snapshots':False}
# One reference-oriented template; historical experiments remain reproducible.
SPARSE_MORPHOLOGY = dict(morphogen_scale=2, supply=75, source_radius=5, pulse_period=1200,
                  birth_density=4, signal_cost=1, pressure=25, affinity=0, chemotaxis=0,
                  intervention_tick=2000, target_mode=1, weight_index=8576, delta=.01,
                  ticks=20000)
# Keep the older sparse template as an explicit control. New defaults are experimental.
MORPHOLOGY = SPARSE_MORPHOLOGY | dict(initial=1536, capacity=3072, ambient=6,
    immigration_period=12, cic=1, smooth_transport=1, brain_period=2,
    supply=100, sensor_frame=1, ticks=20000)
LEGACY_MORPHOLOGY = MORPHOLOGY.copy()
# Small-network, low-mutation field ecology inspired by Yannik's independent implementation.
# Experimental values, not calibrated to his different physical units.
MORPHOLOGY = LEGACY_MORPHOLOGY | dict(hidden_size=16, niche_strength=55,
    chemistry_strength=45, age_cost=60, division_cost=128, trait_mutation=.06,
    mutation_rate=.0006, mutation_step=.12, ambient=4, basal=8, crowd=1,
    pressure=12, ticks=0)
PEER_BASELINE = MORPHOLOGY.copy()
MORPHOLOGY = PEER_BASELINE | dict(polar_signals=1, alignment_strength=60, polar_turn=15, polar_decay=32, sensor_frame=2, mutation_budget=.8364)
POLAR_BASELINE = MORPHOLOGY.copy()
STRUCTURAL_BASELINE = POLAR_BASELINE | dict(native_fields=1)
# New experimental peer-oriented ecology. Same state ABI and accounting as before.
MORPHOLOGY = STRUCTURAL_BASELINE | dict(sensor_frame=3,hidden_size=8,brain_period=1,
    ambient=2, resource_decay=192, immigration_period=48, supply=120,
    niche_strength=90, chemistry_strength=65, mutation_budget=.6, source_radius=6, source_count=0)
TEMPLATE = DEFAULT | MORPHOLOGY
# Peer v2026-12 source uses ambient-only clonal ecology. Approximate numerical mapping
# (1024 integer units per nominal peer energy), NOT identical physics or nutrient history.
REFERENCE_ENV = TEMPLATE | dict(supply=0, ambient=6, resource_mode=2,
    source_count=0, source_radius=44, source_period=3000, pulse_period=0, resource_decay=125,
    basal=11, uptake=49, move_cost=15, crowd=0, age_cost=0, division_cost=225,
    donation=0, immigration_period=0, birth_density=0, daughter_noise=8,
    signal_diff=4, signal_decay=32, medium_flow=0, pressure=12, niche_strength=90,
    affinity=0, chemotaxis=0, alignment_strength=0, polar_signals=1,
    controller_mode=0, genome_groups=0, founder_mode=0)
REFERENCE_TEMPLATE = REFERENCE_ENV | dict(grid=128, initial=625, capacity=5000,
    hidden_size=16, seed=42, ticks=0, perturb='none', intervention_tick=0)
REFERENCE_SINGLE = REFERENCE_TEMPLATE | dict(genome_groups=1, controller_mode=1,
    mutation_budget=0, trait_mutation=0)

ARCHIVED_PRESETS = [
    ('Reference (mapped)','Peer clonal resource schedule mapped to integer FLUTTER units, with local geometry. Physics and lifecycle differ; exact native config is downloadable.', REFERENCE_TEMPLATE),
    ('Reference · single genome','Same mapped environment, one frozen founding genome, no immigration. No intervention.', REFERENCE_SINGLE),
    ('Reference · no custom cohesion','Single-genome reference with passive density preference, pressure and direct alignment disabled. Neural motor remains active.', REFERENCE_SINGLE | dict(niche_strength=0,pressure=0,affinity=0,chemotaxis=0,alignment_strength=0)),
    ('Morphology lab','Polar gradient motor, finite-lived resources and native density. Look for self-maintained groups separated by voids.', MORPHOLOGY),
    ('Structural fields (v0.13)','Previous native-grid ecology with Cartesian motor and unlimited external energy lifetime.', STRUCTURAL_BASELINE),
    ('Clonal founders','Identical founding genomes, distinct individual identities. Mutations and immigration remain configurable.', MORPHOLOGY | dict(founder_mode=1,immigration_period=0)),
    ('Polar fields (v0.12)','Matched legacy single-grid signal transport.', POLAR_BASELINE),
    ('Cohesive ecology (v0.11)','Prior scalar-field baseline; same neural width, no vector signal.', PEER_BASELINE),
    ('Living soup (v0.10)','Original full-size controller and ecology for comparison.', LEGACY_MORPHOLOGY),
    ('Sparse morphology (v0.8)','Previous low-background template; useful as a historical comparison.', SPARSE_MORPHOLOGY),
    ('Moving energy','Changing energy hotspots with neural reserve exchange.', {}),
    ('Quick validation','Small no-op experiment; checks A/B/C equality.', dict(grid=24,initial=64,capacity=128,ticks=200,every=20,perturb='none',source_radius=4,source_period=40,cic=1,ambient=6,immigration_period=12,smooth_transport=1,morphogen_scale=2)),
    ('Static control','Same neural architecture; static supply instead of moving sources.',dict(resource_mode=0)),
    ('No exchange','Matched Moving energy preset with reserve exchange disabled.',dict(donation=0)),
    ('Scarce energy','Lower replenishment and stronger selection.',dict(supply=45,basal=13,crowd=3,source_radius=6)),
    ('Energy commons','Persistent local energy reserves and slower diffusion.',dict(reserve_decay=512,reserve_diff=64,signal_decay=64,signal_diff=16)),
    ('Fast-changing niches','Energy sources shift more frequently.',dict(source_period=600)),
    ('Density experiment','Optional engineered field forces; compare against Moving energy.',dict(pressure=65,affinity=160,chemotaxis=120,reach=4)),
    ('Turnover experiment','Optional finite lifespan, not part of the reference model.',dict(max_age=3000)),
    ('Delayed intervention','Let the ecosystem evolve before changing one output bias in a living cell.',dict(intervention_tick=2000,target_mode=1,weight_index=8576,delta=0.01)),
    ('Sensitivity check','Small movement-output bias intervention; compare with Moving energy.',dict(weight_index=8576,delta=0.05,ticks=10000)),
    ('Multiscale fields','Short, medium and long signal transport; no added cohesion forces.',dict(morphogen_scale=2)),
    ('Multiscale oases','Long-range signals, pulsing localized resources and crowding birth gate.',dict(morphogen_scale=2,supply=100,source_radius=5,pulse_period=1200,birth_density=4,signal_cost=1,pressure=25)),
    ('Cartesian morphogens','Same as Multiscale fields with world-frame sensors.',dict(morphogen_scale=2,sensor_frame=1)),
    ('Slow neural clock','Same as Multiscale fields with staggered RNN evaluation.',dict(morphogen_scale=2,brain_period=4,memory_percent=50)),
    ('Frozen inheritance','Multiscale fields, mutation disabled by copying parent genomes unchanged.',dict(morphogen_scale=2,controller_mode=1)),
    ('Fresh offspring','Multiscale fields with independent random genomes at each birth.',dict(morphogen_scale=2,controller_mode=2)),
    ('Small microscope','Fewer cells and a smaller world for inspection.',dict(grid=32,initial=32,capacity=512,source_radius=4,every=25)),
]



# All active templates use FLUTTER's single simulator and configuration schema.
# Historical defaults remain available for explicit CLI controls, not another runtime.
LEGACY_REFERENCE_TEMPLATE = REFERENCE_TEMPLATE.copy()
LEGACY_REFERENCE_ENV = REFERENCE_ENV.copy()
UNIFIED_ENV = REFERENCE_ENV | dict(cubic_sampling=1, independent_steering=1, neural_tanh=1,
    memory_percent=35, pressure=12, niche_strength=0, chemistry_strength=0, signal_cost=1,
    medium_lifetime=96, long_lifetime=256, daughter_noise=8, affinity=0, chemotaxis=0,
    alignment_strength=0, directional_signals=0, immigration_period=0)
UNIFIED_TEMPLATE = UNIFIED_ENV | dict(grid=128, initial=625, capacity=5000, hidden_size=16,
    seed=42, ticks=0, perturb='none', intervention_tick=0, genome_groups=0, controller_mode=0)
UNIFIED_SHARED = UNIFIED_TEMPLATE | dict(genome_groups=1, controller_mode=1, mutation_budget=0, trait_mutation=0)
UNIFIED_TURNOVER = UNIFIED_SHARED | dict(turnover_rate=.02, turnover_target=56)
V023_PRESETS = [
    ('Evolution','Independent heritable genomes; field-mediated steering and energy-limited reproduction.',UNIFIED_TEMPLATE),
    ('Shared genome','One immutable genome, independent recurrent memory; energy-limited reproduction.',UNIFIED_SHARED),
    ('Development','Shared genome with explicit stochastic population feedback; energy is conserved at division.',UNIFIED_TURNOVER),
    ('Four cohorts','Four immutable genome banks in the same regulated ecology.',UNIFIED_TURNOVER | dict(genome_groups=4)),
    ('Resource islands','Private evolution with moving energy patches.',UNIFIED_TEMPLATE | dict(supply=100,ambient=2,source_count=6,source_radius=12)),
    ('Quick validation','Tiny finite no-op test of the unified kernel.',UNIFIED_TEMPLATE | dict(grid=24,initial=64,capacity=128,ticks=200,every=20)),
]
# Peer search_default(): 512², 45,000 founders, 100,000 cap, 60,000 target.
# Divide populations by 16 for 128², keep model coefficients at the same units.
# We retain FLUTTER's integer nutrient/field solver and do not claim native peer parity.
DEVELOPMENT_TEMPLATE = UNIFIED_SHARED | dict(grid=128,initial=2813,capacity=6250,
    seed=42,experiment_mode=1,developmental_controller=1,developmental_lifecycle=1,
    turnover_rate=.012,turnover_target=60,uptake=97,basal=11,move_cost=15,
    pressure=175,medium_flow=1,polar_turn=10,memory_percent=50,
    division_cost=225,signal_decay=32,medium_lifetime=96,long_lifetime=256,
    perturb='none',intervention_tick=0,target_mode=0,slot=0)
# Peer-derived ecology, separate from the established Development control.
COUPLED_TEMPLATE = DEVELOPMENT_TEMPLATE | dict(quorum_metabolism=1,corpse_field=1,
    bilateral_sensing=1,resource_thermostat=1,population_pi=1,quorum_eta_percent=140,
    donation=0,chemistry_strength=0)
# Separate developmental search from actual genetic selection. Preserve v0.32 recipes.
# Peer core scale .28*4; identity mapping unchanged, stronger coarse transport is an analogue.
PEER_DEVELOPMENT = COUPLED_TEMPLATE | dict(initial_weight_percent=400,initial_nutrient=1024,
    founder_memory_percent=15,medium_flow=2,flow_relax_percent=3,
    coarse_diffusion_divisor=5,nutrient_diffusion_divisor=8,division_threshold=2406,
    emission_units=164,emission_cost_divisor=164,relative_sensing=1,effort_metabolism=1,age_cost=400)
ENERGY_SELECTION = PEER_DEVELOPMENT | dict(turnover_rate=0,resource_thermostat=0,population_pi=0,
    quorum_eta_percent=100,initial_weight_percent=200,division_threshold=2181,energy_gated_turnover=1)
EVOLUTION_033 = ENERGY_SELECTION | dict(genome_groups=0,controller_mode=0,mutation_budget=.6,trait_mutation=.06)
# Preserve useful controls as complete templates; no presets promise morphology.
ACTIVE_PRESETS = [
    ('Development','Peer-inspired coupled ecology; shared genome, strong initialization and momentum sensing. Regulated turnover is not starvation selection.',PEER_DEVELOPMENT),
    ('Four cohorts','Four frozen genome banks in the coupled developmental ecology.',PEER_DEVELOPMENT | dict(genome_groups=4)),
    ('Evolution','Private genomes, nonzero mutation, starvation and energy-gated reproduction. Extinction is possible.',EVOLUTION_033),
    ('Resource islands','Coupled development under moving resource gradients, not preprogrammed organisms.',PEER_DEVELOPMENT | dict(supply=100,ambient=2,source_count=6,source_radius=12)),
    ('Delayed intervention','Three matched worlds; perturb one living cell at tick 5,000.',PEER_DEVELOPMENT | dict(experiment_mode=0,perturb='position',intervention_tick=5000,target_mode=1,delta=.01)),
    ('Quick validation','Tiny finite matched no-op control. Not a morphology preset.',DEVELOPMENT_TEMPLATE | dict(experiment_mode=0,grid=24,initial=99,capacity=220,ticks=200,every=20)),
    ('Coupled ecology · v0.32 control','Previous coupled ecology, legacy initialization and field transport.',COUPLED_TEMPLATE),
    ('Energy selection','Frozen genome, starvation and energy-funded division; 100% conversion cap. Extinction is possible.',ENERGY_SELECTION),
    ('Food and predation (experimental)','Energy-selected four frozen cohorts with food pellets and local predation. Feeding is optional and native validation is required.',ENERGY_SELECTION | dict(genome_groups=4,food_particles=1,predation=1)),
    ('Energy-gated turnover · experimental','Regulated turnover with hard starvation and minimum division energy.',PEER_DEVELOPMENT | dict(energy_gated_turnover=1)),
]
# Archive earlier recipes rather than duplicate active labels.
PRESETS = ACTIVE_PRESETS + [('Development · v0.32 control','Previous non-quorum developmental default.',DEVELOPMENT_TEMPLATE),('Evolution · v0.32 control','Previous energy-limited non-quorum evolution.',DEVELOPMENT_TEMPLATE | dict(genome_groups=0,controller_mode=0,turnover_rate=0,mutation_budget=.6,trait_mutation=.06))] + [('v0.23 · '+n,d,p) for n,d,p in V023_PRESETS] + ARCHIVED_PRESETS
REFERENCE_TEMPLATE = PEER_DEVELOPMENT
# Profile categories remain independent of run mode and controller architecture.
# Category reference controls retain v0.32 mappings; the startup preset is PEER_DEVELOPMENT.
REFERENCE_ENV = DEVELOPMENT_TEMPLATE.copy()

