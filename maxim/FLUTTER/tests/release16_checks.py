"""Regression tests for v0.16; no physical GPU is required."""
import colorsys, json, math, random, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import discover,launch,preview,morphology_study as m
FOUND={0:('DiscreteGpu','Vulkan','Mock')}

class Release16(unittest.TestCase):
    def test_candidates(self):
        base=launch.TEMPLATE|dict(ticks=20000,every=200,intervention_tick=0,perturb='none')
        def build(policy,mode):
            seen=set();rng=random.Random(701);out=[];archive={}
            for i in range(100):
                c,parent,label=discover.candidate(base,i,archive,rng,seen,policy,mode)
                launch.validate(c,FOUND);out.append(c)
                archive[(i,)]=dict(config=c,id=i,descriptor=[i],score=1)
            self.assertEqual(len(seen),100);return out
        a=build('vary','wide');self.assertEqual(a,build('vary','wide'));self.assertEqual(a[0],base)
        self.assertGreater(len({c['seed'] for c in a}),95)
        self.assertEqual({c['seed'] for c in build('fixed','wide')},{base['seed']})
        self.assertEqual({c['seed'] for c in build('fixed','focused')},{base['seed']})
        self.assertGreater(len({(c['supply'],c['ambient'],c['source_period']) for c in a[:9]}),3)
    def test_representatives(self):
        a={(i,):dict(id=i,score=1-i/100,descriptor=[i],features=[i/100]) for i in range(100)}
        rows=discover.representative_rows(a,8);self.assertEqual(rows[0]['id'],0);self.assertIn(99,[r['id'] for r in rows]);self.assertEqual(len(rows),8)
    def test_archive_novelty(self):
        a={};base=dict(valid=True,descriptor=[1,1,1,1],features=[.1]*12,score=.5,id=0)
        discover.archive_update(a,base);self.assertEqual(len(a),1)
        similar=base|dict(id=1,features=[.11]*12,score=.4);discover.archive_update(a,similar);self.assertEqual(len(a),1);self.assertEqual(similar['archive_decision'],'similar phenotype')
        better=similar|dict(id=2,score=.6);discover.archive_update(a,better);self.assertEqual(list(a.values())[0]['id'],2)
        distinct=base|dict(id=3,features=[.8]*12);discover.archive_update(a,distinct);self.assertEqual(len(a),2)
    def test_preview_founder(self):
        p=[dict(x=2.1,y=2.1,founder=1),dict(x=7.1,y=7.1,founder=2)]
        img=preview.quiet_raster(p,8,size=80)
        for q in p:
            j=(int(q['y']*10)*80+int(q['x']*10))*3;h=math.floor(q['founder']*137.508%360+.5)%360
            self.assertEqual(tuple(img[j:j+3]),tuple(round(x*255) for x in colorsys.hls_to_rgb(h/360,.66,.62)))
        self.assertNotEqual(img[(21*80+21)*3:(21*80+21)*3+3],img[(71*80+71)*3:(71*80+71)*3+3])
    def test_pairs_exact(self):
        r=random.Random(501)
        for grid in (4,8,64):
            for radius in (.5,1.5,2.5):
                pts=[(i,0,r.random()*grid,r.random()*grid) for i in range(250)]
                pts.extend([(250,0,0.,0.),(251,0,grid-radius,0.)])
                r.shuffle(pts)
                truth=set()
                for a in pts:
                    for b in pts:
                        if a[:2]>=b[:2]:continue
                        dx=(b[2]-a[2]+grid/2)%grid-grid/2;dy=(b[3]-a[3]+grid/2)%grid-grid/2
                        if dx*dx+dy*dy<=radius*radius:truth.add((a[:2],b[:2]))
                self.assertEqual(m.pairs(pts,grid,radius),truth)
    def test_streaming_measurement(self):
        r=random.Random(42);samples=[dict(tick=t*100,population=[50],morphology_points=[(i,0,r.random()*8,r.random()*8,0,0) for i in range(50)]) for t in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'sim.log';p.write_text('\n'.join(map(json.dumps,samples))+'\nnot JSON')
            self.assertTrue(all('morphology_points' not in x for x in discover.read_records(p)))
            self.assertEqual(m.measure(samples,8),m.measure(discover.iter_records(p),8))
if __name__=='__main__':unittest.main(verbosity=2)
