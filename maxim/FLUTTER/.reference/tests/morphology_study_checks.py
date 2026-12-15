import sys, unittest, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import morphology_study as m,study,launch
class Test(unittest.TestCase):
    def test_ring_and_wrap(self):
        def ring(dx):return [(i,0,(x+dx)%16+.1,y+.1) for i,(x,y) in enumerate((x,y) for x in range(3,9) for y in range(3,9) if x in (3,8) or y in (3,8))]
        for dx in (0,10):self.assertEqual([h['area'] for h in m.cavities(ring(dx),16)],[16])
        self.assertEqual(m.cavities([],16),[])
        p=ring(0);self.assertEqual(m.cavities([x for x in p if (int(x[2]),int(x[3]))!=(3,5)],16),[])
        r=m.measure([dict(tick=t,morphology_points=p) for t in (0,100,200)],16);self.assertEqual(r['neighbor_retention'],1);self.assertEqual(r['overlap_intervals'],2);self.assertEqual(r['cavity_fraction'],1)
    def test_neighbor_identity(self):
        p=[(0,0,15.8,2),(1,0,.2,2)];self.assertEqual(len(m.pairs(p,16)),1)
        r=m.measure([dict(tick=0,morphology_points=p),dict(tick=100,morphology_points=[p[0],(1,99,.2,2)])],16);self.assertIsNone(r['neighbor_retention'])
        self.assertIsNone(m.measure([],16)['cavity_fraction'])
    def test_matched(self):
        a=study.arms(42,20000,200);base=a[0][1]
        for (_,c),changed in zip(a[1:],['morphogen_scale','controller_mode']):self.assertEqual([k for k in c if c[k]!=base[k]],[changed])
        for _,c in a:launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock')})
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);study.write_report(folder,[]);self.assertTrue((folder/'study.html').exists())
if __name__=='__main__':unittest.main(verbosity=2)
