"""Portable wire contract tests (Python fixture producer, Python & actual JS decoders)."""
import json, random, struct, sys, tempfile, subprocess, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from analysis_wire import decode, json_payload, POINT

def fixture(grid=8,pop=3,worlds=1):
    rng=random.Random(42);f={'tick':23,'grid':grid,'seed':42,'model':'fixture','intervention':{'status':'none','kind':'none','slot':0,'before':0,'after':0},'trace':{},'worlds':[]}
    blocks=[]
    for i in range(worlds):
        w={'name':chr(65+i),'population':pop,'adapter':'fixture','births':12,'deaths':4,'lineages':3,'mean_age':1.5,'mean_generation':2,'generations':3};f['worlds'].append(w);points=[];raw=bytearray()
        for j in range(pop):
            v=[struct.unpack('<f',struct.pack('<f',rng.uniform(-1,grid)))[0] for _ in range(4)]; ints=[123,44,0xffffffff if j%2==0 else 2,8,j,9,10,11];pol=[.5,-.5];a=[rng.randrange(-1000,1001) for _ in range(18)];h=[rng.randrange(-1000,1001) for _ in range(64)]
            raw+=POINT.pack(*v,*ints,*pol,*a,*h);p=dict(zip('x y vx vy energy founder cohort genome_index slot born age generation'.split(),v+ints));p['cohort']=None if p['cohort']==0xffffffff else p['cohort'];p.update(polarity=pol,actions=a,hidden=h);points.append(p)
        planes=[[rng.randrange(0,10000) for _ in range(grid*grid)] for _ in range(3)]+[[rng.randrange(-10000,10001) for _ in range(grid*grid)] for _ in range(13)]
        for j,plane in enumerate(planes):raw+=struct.pack('<'+('I' if j<3 else 'i')*len(plane),*plane)
        blocks.append((raw,points,planes))
    meta=json.dumps(f,separators=(',',':')).encode();header=b'FLA1'+struct.pack('<I',len(meta))+meta;header+=b'\0'*(-len(header)%4)
    for w,(_,points,planes) in zip(f['worlds'],blocks):w.update(points=points,density=planes[0],resources=planes[1],reserve=planes[2],signals=planes[3:])
    return header+b''.join(x[0] for x in blocks),f

class Wire(unittest.TestCase):
    def test_roundtrip(self):
        for n in (0,1,3):
            for k in (1,3):
                b,f=fixture(pop=n,worlds=k);self.assertEqual(decode(b),f);self.assertEqual(json.loads(json_payload(b)),f)
        self.assertEqual(json_payload(b'{"a":1}'),b'{"a":1}')
    def test_bad_packet(self):
        b,_=fixture()
        for raw in (b'',b'NOPE'+b[4:],b[:-1],b+b'\0',b[:4]+b'\xff'*4+b[8:]):
            with self.assertRaises(ValueError):decode(raw)
    def test_js(self):
        import shutil
        if not shutil.which('node'):self.skipTest('Node unavailable')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);b,f=fixture(worlds=3);(p/'x.bin').write_bytes(b);(p/'x.json').write_text(json.dumps(f))
            subprocess.run(['node',str(ROOT/'tests/analysis_wire_checks.js'),str(p/'x.bin'),str(p/'x.json')],check=True)
if __name__=='__main__':unittest.main(verbosity=2)
