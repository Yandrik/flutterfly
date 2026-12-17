"""Reference checks for new transport, scheduling and discovery. No GPU execution."""
import json, random, tempfile, unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import launch,discover

class Checks(unittest.TestCase):
    def test_genome_only_fixed_environment(self):
        base=launch.REFERENCE_TEMPLATE|dict(genome_groups=2,controller_mode=1,cohort_percent=[25,75])
        seen=set()
        rng=random.Random(701)
        worlds=[discover.candidate(base,i,{},rng,seen,'vary','genome')[0] for i in range(12)]
        self.assertEqual(len({c.get('genome_seed',c['seed']) for c in worlds}),12)
        for c in worlds:
            self.assertEqual({k:v for k,v in c.items() if k!='genome_seed'},base)
            launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock')})
        for patch in [dict(initial=1),dict(immigration_period=1),dict(cohort_percent=[0,100]),dict(cohort_percent=[40,55]),dict(cohort_percent=[1,99],initial=2)]:
            with self.assertRaises(ValueError):launch.validate(base|patch,{0:('DiscreteGpu','Vulkan','Mock')})
    def test_transport_conservation(self):
        rng=random.Random(123)
        for _ in range(1000):
            n=rng.choice([8,13,24]); stride=rng.choice([2,4,8,16,32]);k=rng.choice([8,16,32,128]);lk=max(16,k*2)
            a=[rng.randrange(-8192,8193) for i in range(n*n)]
            def at(x,y):return a[(y%n)*n+x%n]
            b=[]
            for y in range(n):
                for x in range(n):
                    v=at(x,y);z=v-4*int(v/k)+sum(int(at(x+dx,y+dy)/k) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
                    z+=sum(int(at(x+dx,y+dy)/lk) for dx,dy in ((stride,0),(-stride,0),(0,stride),(0,-stride)))-4*int(v/lk);b.append(z)
            self.assertEqual(sum(a),sum(b));self.assertLessEqual(max(b),max(a)+8);self.assertGreaterEqual(min(b),min(a)-8)
            life=rng.randrange(2,2049);decayed=[z-((abs(z)+life-1)//life)*(1 if z>=0 else -1) for z in b]
            self.assertTrue(all(abs(x)<=abs(y) for x,y in zip(decayed,b)))
    def test_schedules(self):
        for k in range(1,9):
            for j in range(32):self.assertEqual(sum(t%k==j%k for t in range(8*k)),8)
    def test_scores(self):
        self.assertAlmostEqual(discover.gini([1,1,1]),0);self.assertAlmostEqual(discover.gini([0,0,9]),2/3)
        self.assertEqual(discover.distribution_distance([1,0],[0,1]),1)
        self.assertEqual(discover.distribution_distance([1,2],[2,4]),0)
        cfg=launch.DEFAULT|dict(ticks=1000,initial=64,capacity=128)
        w=dict(population=64,births=200,deaths=200,density=[0]*32+[4]*16,resources=[0]*32+[5]*16,lineages=4,generations=5)
        frame=dict(tick=1000,worlds=[w]);records=[dict(tick=i*100,population=[64],density_signature=[[i+1]+[64-i]*63]) for i in range(1,11)]
        row=discover.score(cfg,frame,records);self.assertTrue(row['valid']);self.assertGreater(row['turnover'],0)
        ar={};discover.archive_update(ar,row|{'id':0});discover.archive_update(ar,row|{'id':1,'score':row['score']-1});self.assertEqual(list(ar.values())[0]['id'],0)
        discover.archive_update(ar,row|{'id':2,'score':row['score']+1});self.assertEqual(list(ar.values())[0]['id'],2)
        self.assertFalse(discover.score(cfg,frame|{'worlds':[w|{'population':0}]},records)['valid'])
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);discover.write_archive(folder,[],{});self.assertTrue((folder/'atlas.html').exists())
    def test_mutation(self):
        rng=random.Random(123);found={0:('DiscreteGpu','Vulkan','Mock')}
        for i in range(1000):
            cfg=discover.mutate(launch.DEFAULT,rng);launch.validate(cfg,found);self.assertEqual(cfg['affinity'],0);self.assertEqual(cfg['controller_mode'],0)
    def test_shader_host_layout(self):
        root=Path(__file__).resolve().parents[1];import re
        def params(p):return re.search(r'struct Params \{([^}]+)\}',p.read_text()).group(1).strip().rstrip(',').replace(' ','').replace('\n','')
        self.assertEqual(params(root/'src/engine.rs'),params(root/'src/sim.wgsl'))
        self.assertEqual(len(params(root/'src/engine.rs').split(',')),50)
if __name__=='__main__':unittest.main(verbosity=2)
