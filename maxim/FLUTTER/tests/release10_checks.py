"""CPU/source reference checks; actual Rust/Naga and GPU checks run separately."""
import sys,unittest,struct,math,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import morphology_study as m,study,launch,preview

class Checks(unittest.TestCase):
    def test_ports_mass(self):
        rng=random.Random(42)
        for _ in range(5000):
            x,y=rng.uniform(-1,65),rng.uniform(-1,65);q=x-math.floor(x);r=y-math.floor(y)
            a=int((1-q)*(1-r)*256);b=int(q*(1-r)*256);c=int((1-q)*r*256);cuts=[0,a,a+b,a+b+c,256]
            v=rng.randrange(-32,33);amount=abs(v);parts=[(amount*hi//256-amount*lo//256)*(-1 if v<0 else 1) for lo,hi in zip(cuts,cuts[1:])]
            self.assertEqual(sum(parts),v)
    def test_moving_rim(self):
        ring=[(i,0,x+.1,y+.1) for i,(x,y) in enumerate((x,y) for x in range(3,9) for y in range(3,9) if x in (3,8) or y in (3,8))]
        moved=[(i,b,(x+8)%16,y) for i,b,x,y in ring]
        a=m.measure([dict(tick=0,morphology_points=ring),dict(tick=100,morphology_points=moved)],16)
        self.assertEqual(a['overlap_intervals'],0);self.assertEqual(a['max_rim_track_span'],100)
        fresh=[(i,1,x,y) for i,b,x,y in moved]
        self.assertEqual(m.measure([dict(tick=0,morphology_points=ring),dict(tick=100,morphology_points=fresh)],16)['max_rim_track_span'],0)
    def test_packed_offsets(self):
        raw=struct.pack('<98I',*range(98));words=struct.unpack('<98I',raw)
        packed=[words[i] for i in (5,7,6,0,1,2,3,4,9,8,93)]+[0]
        self.assertEqual(len(struct.pack('<12I',*packed)),48)
        self.assertEqual(packed,[5,7,6,0,1,2,3,4,9,8,93,0])
        shader=(ROOT/'src/live.wgsl').read_text();self.assertIn('CELL_ACTION_OFFSET: u32 = 93u',shader);self.assertIn('CELL_STRIDE_WORDS: u32 = 98u',shader);self.assertIn('a+CELL_ACTION_OFFSET',shader);self.assertIn('id*CELL_STRIDE_WORDS',shader)
    def test_template(self):
        base=launch.TEMPLATE;self.assertEqual(base['directional_signals'],0)
        arms=study.arms(42,20000,200,cohesion=True);self.assertEqual(len(arms),2)
        self.assertEqual([k for k in arms[0][1] if arms[0][1][k]!=arms[1][1][k]],['directional_signals'])
    def test_quiet_preview(self):
        a=preview.quiet_raster([dict(x=7.5,y=8),dict(x=8.5,y=8)],16,128)
        at=lambda x,y:tuple(a[(y*128+x)*3:(y*128+x)*3+3]);self.assertEqual(at(60,64),(148,196,199));self.assertEqual(at(63,64),(24,36,44));self.assertEqual(at(5,5),(7,13,20))

if __name__=='__main__':unittest.main(verbosity=2)
