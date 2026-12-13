"""Validate all profile cross-products, scenario scope and the preserved defaults."""
import sys, unittest, itertools, math, random
import collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from config import TEMPLATE, REFERENCE_ENV, REFERENCE_TEMPLATE, SCHEMA
from environments import CATEGORIES, SCENARIOS, WORLDS
from launch import validate, engine_args
import discover
FOUND={0:('DiscreteGpu','Vulkan','Fixture')}

def resolve(p,g):
    c=dict(p['values'])
    if 'relative_radius' in p:c['source_radius']=max(1,min(128,math.floor(g*p['relative_radius']+.5)))
    return c

class EnvironmentChecks(unittest.TestCase):
    def test_partition(self):
        keys=[k for c in CATEGORIES for k in c['keys']]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(set(keys),set(SCHEMA)-{'grid','initial','capacity','ticks','every','seed','hidden_size','experiment_mode','slot','delta','intervention_tick','weight_index','target_mode'})
        for category in CATEGORIES:
            self.assertEqual(category['profiles'][0]['name'],'Reference')
            self.assertEqual(category['profiles'][0]['values'],{k:REFERENCE_ENV[k] for k in category['keys']})
            for p in category['profiles']:self.assertEqual(set(p['values']),set(category['keys']))
    def test_genome_modes(self):
        for n in (0,1,2,4,8,16,32,64):
            c,_=validate(TEMPLATE|dict(genome_groups=n),FOUND)
            args=engine_args('engine',c,[0],'.')
            self.assertEqual(args[args.index('--genome-groups')+1],str(n))
            for initial in (1,3,13,1536):
                if not n:continue
                effective=min(n,initial)
                sizes=collections.Counter(i%effective for i in range(initial))
                self.assertEqual(len(sizes),effective)
                self.assertLessEqual(max(sizes.values())-min(sizes.values()),1)
        for cfg in (dict(genome_groups=65),dict(genome_groups=2,founder_mode=1)):
            with self.assertRaises(ValueError):validate(TEMPLATE|cfg,FOUND)
        self.assertEqual(validate({'grid':64},FOUND)[0]['genome_groups'],0)
    def test_frozen_search(self):
        base=TEMPLATE|dict(genome_groups=4,controller_mode=1,immigration_period=0)
        for policy in ('fixed','vary'):
            rng=random.Random(701);seen=set()
            for index in range(80):
                c,_,_=discover.candidate(base,index,{},rng,seen,policy,'wide')
                self.assertEqual((c['genome_groups'],c['controller_mode'],c['immigration_period']),(4,1,0))
                validate(c,FOUND)
    def test_worlds(self):
        for w in WORLDS:
            validate(TEMPLATE|{k:w[k] for k in ('grid','initial','capacity')},FOUND)
            self.assertTrue(w['grid']%8==0)
            if w['local']:self.assertLessEqual(w['capacity'],20000)
    def test_profiles(self):
        for g in (24,64,96,128,256,512,1024):
            for combo in itertools.product(*(c['profiles'] for c in CATEGORIES)):
                config=TEMPLATE|{'grid':g}
                for p in combo:config.update(resolve(p,g))
                validate(config,FOUND)
    def test_scenarios(self):
        for g in (64,128,256,512):
            for scenario in SCENARIOS:
                config=TEMPLATE|{'grid':g}
                for c in CATEGORIES:
                    name=scenario['picks'].get(c['id'],'Reference')
                    config.update(resolve(next(p for p in c['profiles'] if p['name']==name),g))
                validate(config,FOUND)
                if scenario['name']=='Reference ecology':self.assertEqual({k:config[k] for cat in CATEGORIES for k in cat['keys']},{k:REFERENCE_ENV[k] for cat in CATEGORIES for k in cat['keys']})
                if scenario['name']=='FLUTTER v0.19':self.assertEqual({k:config[k] for cat in CATEGORIES if cat['id']!='genomes' for k in cat['keys']},{k:TEMPLATE[k] for cat in CATEGORIES if cat['id']!='genomes' for k in cat['keys']})
if __name__=='__main__':unittest.main(verbosity=2)
