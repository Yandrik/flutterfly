"""Portable regime and transport contracts; no native GPU execution."""
import random,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import config,launch,study,discover,benchmark
FOUND={0:('DiscreteGpu','Vulkan','Mock GPU')}
KEYS=('initial_weight_percent','initial_nutrient','founder_memory_percent','flow_relax_percent','energy_gated_turnover','division_threshold','coarse_diffusion_divisor','nutrient_diffusion_divisor','emission_units','emission_cost_divisor','relative_sensing','effort_metabolism')
class Realignment(unittest.TestCase):
    def test_presets_and_cli(self):
        for name,_,raw in config.ACTIVE_PRESETS:
            c,ids=launch.validate(raw,FOUND);args=launch.engine_args('engine',c,ids,'.')
            for k in KEYS:self.assertEqual(args[args.index('--'+k.replace('_','-'))+1],str(c[k]))
        a=config.PEER_DEVELOPMENT;b=config.ENERGY_SELECTION;e=config.EVOLUTION_033
        self.assertEqual(config.REFERENCE_TEMPLATE,a)
        self.assertEqual((a['initial_weight_percent'],a['initial_nutrient'],a['founder_memory_percent'],a['controller_mode'],a['genome_groups']),(400,1024,15,1,1))
        self.assertEqual((b['turnover_rate'],b['population_pi'],b['resource_thermostat'],b['energy_gated_turnover'],b['quorum_eta_percent']),(0,0,0,1,100))
        self.assertEqual((e['controller_mode'],e['genome_groups']),(0,0));self.assertGreater(e['mutation_budget'],0)
        for k in KEYS:self.assertEqual(config.DEVELOPMENT_TEMPLATE[k],config.DEFAULT[k])
    def test_ablation_and_search(self):
        arms=study.arms(42,2000,200,peer033=True);self.assertEqual(len(arms),15)
        for name,c in arms:launch.validate(c,FOUND)
        for base in (config.PEER_DEVELOPMENT,config.EVOLUTION_033):
            seen=set();rng=random.Random(44)
            for i in range(100):
                c,_,_=discover.candidate(base,i,{},rng,seen,'vary','wide');launch.validate(c,FOUND)
                self.assertEqual(c['controller_mode'],base['controller_mode'])
    def test_invalid_combinations(self):
        for patch in (dict(coarse_diffusion_divisor=3),dict(flow_relax_percent=3,medium_flow=1),dict(energy_gated_turnover=1,developmental_lifecycle=0),dict(initial_weight_percent=401),dict(emission_cost_divisor=0)):
            with self.assertRaises(ValueError):launch.validate(config.PEER_DEVELOPMENT|patch,FOUND)
    def test_integer_transport(self):
        # Periodic outgoing quotient and four incoming quotients, before decay/clamp.
        rng=random.Random(21);g=24
        for k in (4,5,8,16,128):
            for signed in (False,True):
                a=[rng.randint(-8192 if signed else 0,8192) for _ in range(g*g)]
                q=[int(x/k) for x in a];b=[]
                for y in range(g):
                    for x in range(g):
                        j=y*g+x;b.append(a[j]-4*q[j]+q[y*g+(x-1)%g]+q[y*g+(x+1)%g]+q[((y-1)%g)*g+x]+q[((y+1)%g)*g+x])
                self.assertEqual(sum(a),sum(b))
                if not signed:self.assertGreaterEqual(min(b),0)
    def test_batch_modes(self):
        for n in (4,8,16):self.assertEqual(benchmark.MODES[f'batch{n}'],['--batch',str(n)])
if __name__=='__main__':unittest.main(verbosity=2)
