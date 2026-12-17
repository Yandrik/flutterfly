"""v0.13 native signal grid reference tests. No native GPU execution."""
import unittest, sys, random, math, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,study,discover
from continuous_field_checks import footprint,split
FOUND={0:('DiscreteGpu','Vulkan','Mock')}
class CheckpointChecks(unittest.TestCase):
    def test_native_layout_and_flux(self):
        rng=random.Random(130)
        for g in (8,24,64,96,128):
            medium=g*g;large=medium+(g//2)**2;total=large+(g//8)**2
            for stride,off in [(2,medium),(8,large)]:
                n=g//stride;limit=8192*stride*stride
                for _ in range(100):
                    pos=(rng.uniform(-g,2*g),rng.uniform(-g,2*g));value=rng.randrange(-32,33)
                    ps=split(abs(value),footprint(pos[0]/stride,pos[1]/stride,n));self.assertEqual(sum(d for _,d in ps),abs(value));self.assertTrue(all(off<=off+i<total for i,d in ps))
                    self.assertEqual(ps,split(abs(value),footprint(pos[0]/stride+n,pos[1]/stride-n,n)))
                # 20 random native fields, exact conservation before decay and clipping.
                for _ in range(20):
                    a=[rng.randrange(-limit,limit+1) for i in range(n*n)];k=rng.choice([8,16,32]);at=lambda x,y:a[(y%n)*n+x%n]
                    b=[at(x,y)-4*int(at(x,y)/k)+sum(int(at(x+dx,y+dy)/k) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))) for y in range(n) for x in range(n)]
                    self.assertEqual(sum(a),sum(b));life=16*(3 if stride==2 else 8)
                    dec=[v-((abs(v)+life-1)//life)*(1 if v>=0 else -1) for v in b];self.assertTrue(all(abs(d)<=abs(v) for d,v in zip(dec,b)))
    def test_native_gradient_units(self):
        rng=random.Random(131)
        for stride in [2,8]:
            for _ in range(500):
                a,b,c,d=[rng.uniform(-1,1) for _ in range(4)];x,y=[rng.uniform(.1,.9)*stride for _ in range(2)]
                f=lambda x,y:(a*(1-x/stride)+b*x/stride)*(1-y/stride)+(c*(1-x/stride)+d*x/stride)*y/stride
                gx=((b-a)*(1-y/stride)+(d-c)*y/stride)/stride;gy=((c-a)*(1-x/stride)+(d-b)*x/stride)/stride
                self.assertAlmostEqual(gx,(f(x+1e-5,y)-f(x-1e-5,y))/2e-5,places=8);self.assertAlmostEqual(gy,(f(x,y+1e-5)-f(x,y-1e-5))/2e-5,places=8)
    def test_controls_and_legacy_import(self):
        self.assertEqual(launch.TEMPLATE['native_fields'],1)
        self.assertEqual(launch.validate(launch.POLAR_BASELINE,FOUND)[0]['native_fields'],0)
        for _,c in study.arms(42,2000,200,structural=True):launch.validate(c,FOUND)
        a=study.arms(42,2000,200,structural=True);self.assertEqual([k for k in a[0][1] if a[0][1][k]!=a[1][1][k]],['native_fields']);self.assertEqual([k for k in a[0][1] if a[0][1][k]!=a[2][1][k]],['alignment_strength'])
        with self.assertRaises(ValueError):launch.validate(launch.TEMPLATE|{'grid':63},FOUND)
        for i in range(100):
            c=discover.mutate(launch.TEMPLATE,random.Random(i));launch.validate(c,FOUND);self.assertEqual(c['morphogen_scale'],launch.TEMPLATE['morphogen_scale']);self.assertEqual(c['smooth_transport'],launch.TEMPLATE['smooth_transport'])
    def test_source_contract(self):
        s=(ROOT/'src/sim.wgsl').read_text();h=re.sub(r'\s+','',(ROOT/'src/engine.rs').read_text())
        self.assertIn('level_footprint(port_pos,signal_stride(c+2u))',s);self.assertIn('native_diffuse(j)',s);self.assertIn('o.field_slots()*64',h);self.assertIn('ifi==11{continue;}',h);self.assertIn('project_coarse',s)
        self.assertEqual(list(ROOT.glob('*.cmd')),[ROOT/'Start-FLUTTER.cmd'])
        for n in ['app.js','optics.js','morphology.js','style.css']: self.assertTrue((ROOT/'web'/n).is_file())
if __name__=='__main__':unittest.main(verbosity=2)
