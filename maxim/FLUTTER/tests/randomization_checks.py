"""Optional Node + Python cross-layer check of actual randomized settings."""
import json,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'))
import launch
from config import ENERGY_SELECTION,EVOLUTION_033,PEER_DEVELOPMENT
base=launch.REFERENCE_TEMPLATE
configs=[base,base|dict(genome_groups=4,cohort_percent=[10,20,30,40],genome_seed=17,spatial_seed=29),base|dict(genome_groups=4,cohort_percent=[10,20,30,40],experiment_mode=0,perturb='weight',target_mode=2,slot=3),*[launch.DEFAULT|v for _,_,v in launch.PRESETS[:7]],launch.TEMPLATE|dict(grid=25,native_fields=0,medium_flow=0,independent_steering=0),base|dict(hidden_size=64,developmental_controller=0,identity_enabled=0),base|dict(genome_groups=0,turnover_rate=0,immigration_period=100,resource_thermostat=0,population_pi=0,controller_mode=0)]
configs.extend([ENERGY_SELECTION,EVOLUTION_033,ENERGY_SELECTION|dict(genome_groups=4,food_particles=1,predation=1),PEER_DEVELOPMENT|dict(grid=512,initial=45000,capacity=100000),PEER_DEVELOPMENT|dict(resource_thermostat=0,population_pi=0)])
meta=dict(catalog=launch.catalog(),configs=configs,schema={k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()})
rows=json.loads(subprocess.check_output(['node',str(root/'tests/randomization_checks.js')],input=json.dumps(meta).encode()))
for i,c in enumerate(rows):
 try:launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock GPU')})
 except Exception as e:raise AssertionError((i,c,e)) from e
print(f'PASS: {len(rows)} random configurations; engine argument validation, genome/seed preservation, repeated exploration, category scope and edge draws.')
