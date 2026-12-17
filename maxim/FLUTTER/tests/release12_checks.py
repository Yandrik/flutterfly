"""Reference tests for polar field mechanics; not WGSL execution."""
import math, random, unittest, sys, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch, study, morphology_study as m
FOUND={0:('DiscreteGpu','Vulkan','Mock')}
class PolarChecks(unittest.TestCase):
    def test_signed_vector_and_budget(self):
        rng=random.Random(128)
        for _ in range(10000):
            a=rng.random()*2*math.pi;em=rng.uniform(-1,1);gain=rng.uniform(-1,1)
            sx=int(math.cos(a)*em*32);sy=int(math.sin(a)*em*32)
            self.assertLessEqual(math.hypot(sx,sy),32.00001)
            fee=math.ceil(math.hypot(sx,sy)/8);energy=rng.randrange(1,8193)
            left=energy-fee if energy>fee else energy
            self.assertGreater(left,0);self.assertLessEqual(left,energy)
            x,y=rng.uniform(-16,16),rng.uniform(-16,16);length=math.hypot(x,y)
            dx=.0025*200*gain*x/(1+length);dy=.0025*200*gain*y/(1+length)
            self.assertLessEqual(math.hypot(dx,dy),.5)
            self.assertGreaterEqual(gain*(dx*x+dy*y),-1e-12)
            life=rng.randrange(2,1025);v=rng.randrange(-8192,8193)
            loss=(abs(v)+life-1)//life;new=v-(loss if v>=0 else -loss)
            self.assertLessEqual(abs(new),abs(v))
    def test_gradient(self):
        rng=random.Random(87)
        for _ in range(1000):
            a,b,c,d=[rng.uniform(-1,1) for _ in range(4)];x,y=[rng.random() for _ in range(2)]
            def f(x,y):return (a*(1-x)+b*x)*(1-y)+(c*(1-x)+d*x)*y
            dx=(b-a)*(1-y)+(d-c)*y;dy=(c-a)*(1-x)+(d-b)*x
            self.assertAlmostEqual(dx,(f(x+1e-5,y)-f(x-1e-5,y))/2e-5,places=8)
            self.assertAlmostEqual(dy,(f(x,y+1e-5)-f(x,y-1e-5))/2e-5,places=8)
    def test_config_and_legacy(self):
        base=launch.DEFAULT|launch.POLAR_BASELINE
        self.assertEqual(base['polar_signals'],1);self.assertEqual(base['sensor_frame'],2)
        for h in [8,16,32,64]:
            c=base|{'hidden_size':h};launch.validate(c,FOUND);p=h*(51+h+1)+18*(h+1)
            self.assertAlmostEqual(p*(c['mutation_budget']/p),.8364)
        legacy=launch.DEFAULT|launch.PEER_BASELINE
        self.assertEqual(legacy['polar_signals'],0);self.assertEqual(legacy['mutation_budget'],-1);self.assertEqual(legacy['sensor_frame'],1)
        with self.assertRaises(ValueError):launch.validate(base|{'mutation_budget':-.5},FOUND)
        arms=study.arms(42,20000,200,polar=True);self.assertEqual(len(arms),4)
        for _,c in arms:launch.validate(c,FOUND)
        self.assertEqual([k for k in arms[0][1] if arms[0][1][k]!=arms[1][1][k]],['alignment_strength'])
        self.assertEqual([k for k in arms[0][1] if arms[0][1][k]!=arms[2][1][k]],['polar_signals'])
    def test_retention_and_alignment(self):
        a=[(0,0,15.9,2,.1,0),(1,0,.1,2,.1,0)]
        b=[(0,0,15.9,2,.1,0),(1,0,.1,2,-.1,0)]
        c=[a[0],(1,99,.1,2,.1,0)]
        r=m.measure([dict(tick=0,morphology_points=a),dict(tick=100,morphology_points=b)],16)
        self.assertEqual(r['neighbor_retention_all'],1);self.assertEqual(r['local_velocity_alignment'],0)
        r=m.measure([dict(tick=0,morphology_points=a),dict(tick=100,morphology_points=c)],16)
        self.assertIsNone(r['neighbor_retention']);self.assertEqual(r['neighbor_pair_survival'],0);self.assertEqual(r['neighbor_retention_all'],0)
    def test_source(self):
        s=(ROOT/'src/sim.wgsl').read_text();h=(ROOT/'src/engine.rs').read_text()
        self.assertIn('!is_polar_channel(c)',s);self.assertIn('cells[j].a[16]*polar/(1.0+length(polar))',s)
        self.assertIn('cfg.polar_signals==1u && cfg.alignment_strength>0u',s)
        self.assertIn('self.mutation_budget/self.parameters()asf32',re.sub(r'\s+','',h))
        self.assertIn('id*CELL_STRIDE_WORDS',(ROOT/'src/live.wgsl').read_text())
if __name__=='__main__':unittest.main(verbosity=2)
