"""Independent reference checks for finite resources, heading-frame motor and scaled worlds.
These checks don't compile or execute GPU shaders.
"""
import math,random,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,study,morphology_study
FOUND={0:('DiscreteGpu','Vulkan','Mock')}
class Release14(unittest.TestCase):
    def test_decay(self):
        for life in [2,96,192,4096]:
            for v in range(4097):
                after=max(0,v-(v+life-1)//life)
                self.assertTrue(0<=after<=v)
                if v:self.assertLess(after,v)
    def test_relative_motor_rotation(self):
        rng=random.Random(14)
        for _ in range(2000):
            theta=rng.uniform(-math.pi,math.pi);co,si=math.cos(theta),math.sin(theta)
            rot=lambda v:(v[0]*co-v[1]*si,v[0]*si+v[1]*co)
            axis=(1.,0.);g=[(rng.uniform(-2,2),rng.uniform(-2,2)) for i in range(5)];coeff=[rng.uniform(-1,1) for i in range(6)];vel=(.1,.2)
            def motor(p,v,gs):
                x,y=coeff[0]*p[0],coeff[0]*p[1]
                for a,b in zip(coeff[1:],gs):
                    den=1+math.hypot(*b);x+=a*b[0]/den;y+=a*b[1]/den
                den=max(1.,math.hypot(x,y));x=.68*v[0]+.19*x/den;y=.68*v[1]+.19*y/den
                den=max(1.,math.hypot(x,y)/.5);return x/den,y/den
            a=motor(axis,vel,g);b=motor(rot(axis),rot(vel),[rot(x) for x in g]);want=rot(a)
            self.assertAlmostEqual(b[0],want[0]);self.assertAlmostEqual(b[1],want[1]);self.assertLessEqual(math.hypot(*b),.500001)
    def test_scaled_worlds_and_legacy(self):
        t=launch.TEMPLATE;self.assertEqual(t['sensor_frame'],3);self.assertEqual(t['hidden_size'],8);self.assertEqual(t['source_count'],0)
        for grid,count in [(64,3),(96,7),(128,12),(192,27)]:
            ratio=(grid/64)**2;cfg=t|dict(grid=grid,initial=round(t['initial']*ratio),capacity=round(t['capacity']*ratio));launch.validate(cfg,FOUND)
            self.assertEqual(min(48,max(1,(3*grid*grid+2048)//4096)),count)
        for cfg in [dict(resource_decay=1),dict(polar_signals=0),dict(capacity=1000001),dict(source_count=49)]:
            with self.assertRaises(ValueError):launch.validate(t|cfg,FOUND)
        old=launch.DEFAULT|launch.STRUCTURAL_BASELINE;launch.validate(old,FOUND);self.assertEqual(old['resource_decay'],0);self.assertEqual(old['source_count'],3);self.assertEqual(old['sensor_frame'],2)
        arms=study.arms(42,20000,200,structural=True);self.assertEqual(len(arms),6)
        for _,c in arms:launch.validate(c,FOUND)
        for (_,c),key in zip(arms[1:],['native_fields','alignment_strength','sensor_frame','resource_decay','founder_mode']):self.assertEqual([k for k in c if c[k]!=arms[0][1][k]],[key])
    def test_voids(self):
        pts=[(i,0,.1+i*.01,.1) for i in range(50)];x=morphology_study.mixed_density_profile(pts,16)
        self.assertEqual(x['void_fraction_4'],15/16);self.assertAlmostEqual(x['uniform_void_fraction_4'],(15/16)**50)
    def test_medium_density(self):
        rng=random.Random(123)
        for g in (8,64,96,192):
            f=[rng.randrange(4096) for _ in range(g*g)];med=[sum(f[(2*y+dy)*g+2*x+dx] for dx in (0,1) for dy in (0,1)) for y in range(g//2) for x in range(g//2)]
            self.assertEqual(sum(f),sum(med));self.assertAlmostEqual(sum(f)/(g*g),sum(med)/4/len(med))
if __name__=='__main__':unittest.main(verbosity=2)
