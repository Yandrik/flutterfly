"""Curated configuration experiments, not organism templates or fitness rules.

The catalog is shared by the browser and portable checks. Values are in existing
engine units. Category resets use the mapped peer Reference. Historical profile values are retained.
"""
from config import TEMPLATE, REFERENCE_ENV


def profile(name, description, **values):
    return dict(name=name, description=description, values=values)


CATEGORIES = [
    dict(id='energy', name='Energy landscape', keys=['initial_nutrient','nutrient_diffusion_divisor','supply','ambient','resource_mode','source_count','source_radius','source_period','pulse_period','resource_decay','resource_thermostat'], profiles=[
        profile('Scarce oases','Little background energy; small transient patches. Look for migration and extinction.',supply=85,ambient=0,resource_mode=2,source_count=0,source_radius=5,source_period=3000,pulse_period=1200,resource_decay=128),
        profile('Broad oases','Six broad drifting patches; radius is 8.6% of world width when applied. Peer-inspired geometry, not exact peer energy economics.',supply=120,ambient=0,resource_mode=2,source_count=6,source_radius=6,source_period=6000,pulse_period=0,resource_decay=384),
        profile('Stable islands','Static hashed resource islands with finite lifetime. Hotspot width/count/shift do not apply in this mode. Test territorial persistence.',supply=105,ambient=1,resource_mode=1,source_count=3,source_radius=7,source_period=3000,pulse_period=0,resource_decay=384),
        profile('Pulsing niches','Rapidly changing moving resources. Test whether groups migrate or dissolve.',supply=140,ambient=1,resource_mode=2,source_count=0,source_radius=6,source_period=900,pulse_period=600,resource_decay=96),
        profile('Rich background','More diffuse energy alongside patches. Test coexistence; saturation is possible.',supply=100,ambient=5,resource_mode=2,source_count=0,source_radius=8,source_period=5000,pulse_period=0,resource_decay=384),
        profile('Uniform bath','Ambient supply only. Isolates organization from external spatial gradients.',supply=0,ambient=5,resource_mode=2,source_count=0,source_radius=6,source_period=3000,pulse_period=0,resource_decay=192),
    ]),
    dict(id='metabolism', name='Metabolism & resources', keys=['food_particles','predation','food_spawn_permille','food_energy','food_decay','food_efficiency_percent','predation_ratio_percent','predation_efficiency_percent','effort_metabolism','emission_cost_divisor','division_threshold','basal','move_cost','crowd','max_age','uptake','donation','reserve_diff','reserve_decay','chemistry_strength','age_cost','division_cost','quorum_metabolism','quorum_eta_percent','corpse_field'], profiles=[
        profile('Low expenditure','Lower maintenance and movement costs; watch saturation.',basal=6,move_cost=3,crowd=1,age_cost=25,division_cost=64),
        profile('Strong selection','Higher maintenance, crowding and reproductive costs; extinction possible.',basal=12,move_cost=9,crowd=3,age_cost=75,division_cost=192),
        profile('Energy commons','Long-lived reserves and stronger chemical affinity. Test shared resource persistence.',basal=8,move_cost=5,crowd=1,donation=1,reserve_diff=64,reserve_decay=512,chemistry_strength=85),
        profile('No reserve exchange','Matched control: disables voluntary energy exchange.',donation=0),
        profile('Chemical neutrality','Matched control: disables chemical-dependent conversion efficiency.',chemistry_strength=0),
    ]),
    dict(id='population', name='Population & inheritance', keys=['energy_gated_turnover','immigration_period','birth_density','controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','turnover_rate','turnover_target','developmental_lifecycle','population_pi'], profiles=[
        profile('Closed population','No immigration. Genome allocation is configured independently.',immigration_period=0,mutation_budget=.6,trait_mutation=.06),
        profile('Quiet evolution','Low mutation and sparse immigration. Test retention of established behaviors.',immigration_period=192,mutation_budget=.25,mutation_step=.06,trait_mutation=.02,birth_density=4),
        profile('Open ecosystem','More immigrants and moderate mutation. Test diversity and competition.',immigration_period=16,mutation_budget=.9,mutation_step=.12,trait_mutation=.08),
        profile('Rapid adaptation','More mutations per birth; useful behavior may also be disrupted.',immigration_period=48,mutation_budget=2,mutation_step=.16,trait_mutation=.1),
        profile('Frozen genomes','Control: heritable genomes copied without mutation, no immigration.',controller_mode=1,immigration_period=0,mutation_budget=0,trait_mutation=0),
        profile('Inherited memory','Experimental daughter recurrent memory with small noise; prior short studies did not show consistent gains.',daughter_noise=8),
    ]),
    dict(id='genomes', name='Genome configuration', keys=['genome_groups','founder_mode','initial_weight_percent','founder_memory_percent'], independent=True, profiles=[
        profile('Unique genomes','Each founder starts with an independently seeded genome.',genome_groups=0),
        profile('Single genome','All founders use one genome. Frozen inheritance stores one GPU record. Each cell has private memory.',genome_groups=1),
        *[profile(f'{n} genomes · 1/{n} each',f'Balanced founding cohorts sharing {n} independently seeded genomes. Frozen mode keeps separate founder identities.',genome_groups=n) for n in (2,4,8,16,32,64)],
        profile('Legacy clonal founders','Historical single initial genome with separate founder labels.',founder_mode=1,genome_groups=0),
    ]),
    dict(id='fields', name='Fields & movement', keys=['relative_sensing','emission_units','flow_relax_percent','coarse_diffusion_divisor','medium_flow','signal_decay','signal_diff','native_fields','morphogen_scale','sensor_frame','bilateral_sensing','brain_period','memory_percent','signal_cost','cic','smooth_transport','directional_signals','polar_signals','alignment_strength','polar_turn','polar_decay','niche_strength','pressure','affinity','chemotaxis','reach','cubic_sampling','independent_steering','neural_tanh','medium_lifetime','long_lifetime','developmental_controller','identity_enabled'], profiles=[
        profile('Persistent morphogens','Longer signal lifetimes and slow decay. Test spatial memory.',signal_decay=64,signal_diff=16,polar_decay=128,memory_percent=65,alignment_strength=45),
        profile('Rapid signals','Short signal lifetime with quicker polarity response.',signal_decay=8,signal_diff=8,polar_decay=8,polar_turn=35,alignment_strength=85),
        profile('Density memory','Experimental medium-grid transported density, no new force.',medium_flow=1),
        profile('Density + momentum','Experimental medium-grid density and flow. Prior short tests did not establish a gain.',medium_flow=2),
        profile('Weak coordination','Reduced density preference and no direct alignment response.',niche_strength=30,alignment_strength=0,pressure=5),
        profile('Strong density preference','Larger evolved density response without explicit bonds.',niche_strength=145,pressure=25,alignment_strength=45),
        profile('No custom cohesion','Ablation: removes extra passive forces and direct alignment; gradient motor still responds to fields.',niche_strength=0,pressure=0,affinity=0,chemotaxis=0,alignment_strength=0),
        profile('Scalar control','Native grids without polar vector signals; gradient sensing without polar motor.',sensor_frame=2,polar_signals=0,alignment_strength=0,medium_flow=0),
    ]),
]
# Controls are intentional but not sampled in the general randomizer.
EXCLUDE_RANDOM={'FLUTTER v0.19','No custom cohesion','No reserve exchange','Chemical neutrality','Frozen genomes','Inherited memory','Scalar control','Legacy clonal founders'}
for category in CATEGORIES:
    if not category.get('independent'):category['profiles'].append(profile('FLUTTER v0.19','Original FLUTTER category for reproducible comparison.'))
    category['profiles'].insert(0,profile('Reference','Restore this category to the unified FLUTTER baseline.'))
    for p in category['profiles']:
        p['values']={k:p['values'].get(k,(TEMPLATE if p['name']=='FLUTTER v0.19' else REFERENCE_ENV)[k]) for k in category['keys']}
        if category['id']=='fields' and (p['values']['sensor_frame']!=3 or not p['values']['polar_signals'] or any(p['values'][k] for k in ('affinity','chemotaxis','alignment_strength','directional_signals'))):p['values']['independent_steering']=0
        p['randomizable']=p['name'] not in EXCLUDE_RANDOM
        if category['id']=='genomes' and p['name']=='Reference':p['label']='Single shared genome'
        if category['id']=='population' and p['values']['immigration_period']:
            p['values'].update(turnover_rate=0,controller_mode=0)
        if p['name']=='Broad oases':p['relative_radius']=44/512

SCENARIOS = [
    dict(name='Reference ecology', description='Historical v0.32 mapped category reset; use Development preset for v0.33 coupled defaults.', picks={}),
    dict(name='FLUTTER v0.19', description='Previous FLUTTER environment, unchanged physics.',picks={k:'FLUTTER v0.19' for k in ('energy','metabolism','population','fields')}),
    dict(name='Moving refuges', description='Scarce oases and persistent morphogens. Look for coherent migration away from a depleted patch.', picks={'energy':'Scarce oases','fields':'Persistent morphogens','metabolism':'Low expenditure'}),
    dict(name='Peer-scale oases', description='Six broad oases, quiet evolution and density/flow memory. Peer-inspired, not full Peer Ecology parity.', picks={'energy':'Broad oases','population':'Quiet evolution','fields':'Density + momentum','metabolism':'Low expenditure'}),
    dict(name='Territorial colonies', description='Stable islands, clonal founders and persistent signals. Check cohesion away from the source.', picks={'energy':'Stable islands','population':'Closed population','genomes':'Single genome','fields':'Persistent morphogens'}),
    dict(name='Energy-sharing niches', description='Persistent reserves and chemical affinity with stronger density preference. Compare against No reserve exchange.', picks={'energy':'Broad oases','metabolism':'Energy commons','fields':'Strong density preference'}),
    dict(name='Seasonal selection', description='Rapidly moving pulsing energy and greater selection pressure. Watch turnover and recovery.', picks={'energy':'Pulsing niches','metabolism':'Strong selection','population':'Rapid adaptation','fields':'Rapid signals'}),
    dict(name='Living background', description='Rich background with immigration; look for rare structures, not simply more cells.', picks={'energy':'Rich background','population':'Open ecosystem','fields':'Strong density preference'}),
    dict(name='Uniform control', description='Ambient-only resources, no direct alignment or strong density response. Control for externally organized clusters.', picks={'energy':'Uniform bath','fields':'Weak coordination'}),
]

# Only retain distinctive environment variants in the visible selector; full historical
# experiment templates remain importable. Profile-level advanced controls remain available.
SCENARIOS = [s for s in SCENARIOS if s['name'] in ('Reference ecology','Moving refuges','Seasonal selection','Uniform control','FLUTTER v0.19')]
# Explicit geometry profiles maintain Yannik search_default area density.
WORLDS = [
    dict(name='Local · 128²',grid=128,initial=2813,capacity=6250,local=True),
    dict(name='Tiny · 64²',grid=64,initial=703,capacity=1563,local=True),
    dict(name='Expanded · 192²',grid=192,initial=6328,capacity=14063,local=True),
    dict(name='Large · 256²',grid=256,initial=11250,capacity=25000,local=False),
    dict(name='Peer search · 512²',grid=512,initial=45000,capacity=100000,local=False),
    dict(name='Server · 1024²',grid=1024,initial=180000,capacity=400000,local=False),
]

def catalog():
    return {'categories':CATEGORIES,'scenarios':SCENARIOS,'worlds':WORLDS}
