"""Simulation configuration schema and reproducible historical templates."""
SCHEMA = {
    'grid': (int,8,1024,64,'Field resolution'),
    'initial': (int,1,1000000,256,'Founding cells / world'),
    'capacity': (int,1,1000000,3072,'Cell capacity / world'),
    'ticks': (int,0,2147483647,100000,'Tick limit (0 = until stopped)'),
    'every': (int,1,2147483647,100,'Snapshot interval'),
    'seed': (int,0,2147483647,42,'Random seed'),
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
    'uptake': (int,1,64,64,'Maximum energy uptake'),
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
    'age_cost': (int,0,100,0,'Age-dependent maintenance'),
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

PRESETS = [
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


