"""Portable algebra, configuration and source-contract checks. Not native GPU validation."""
import itertools, math, json, random, struct, subprocess, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,config,kernel_lab,evaluation_map,discover
FOUND={0:('DiscreteGpu','Vulkan','Mock GPU')}
FLAGS=('quorum_metabolism','corpse_field','bilateral_sensing','resource_thermostat','population_pi')
MASK=0xffffffff

def periodic(v,g):
    if v>=0:return v%g
    rem=((0-(v&MASK))&MASK)%g
    return g-rem if rem else 0

def chemical(m,corpse,eta):
    chem=m/(abs(m)+.30)-.30*corpse
    return eta*max(0,math.tanh(2.8*(chem-.08))),eta*max(0,math.tanh(-2.8*chem))

class Consolidation(unittest.TestCase):
    def test_config_ablations(self):
        base=config.DEVELOPMENT_TEMPLATE
        self.assertTrue(all(not base[k] for k in FLAGS))
        self.assertTrue(all(config.COUPLED_TEMPLATE[k] for k in FLAGS))
        for bits in itertools.product((0,1),repeat=len(FLAGS)):
            cfg=config.COUPLED_TEMPLATE|dict(zip(FLAGS,bits));launch.validate(cfg,FOUND)
        for patch in (dict(corpse_field=1,donation=1),dict(bilateral_sensing=1,sensor_frame=2),dict(resource_thermostat=1,native_fields=0),dict(population_pi=1,turnover_rate=0)):
            with self.assertRaises(ValueError):launch.validate(config.COUPLED_TEMPLATE|patch,FOUND)
    def test_discovery_compatible(self):
        base=config.COUPLED_TEMPLATE;rng=random.Random(44);seen=set()
        for i in range(100):
            c,_,_=discover.candidate(base,i,{},rng,seen,'vary','wide');launch.validate(c,FOUND)
            self.assertTrue(all(c[k]==base[k] for k in FLAGS));self.assertEqual(c['donation'],0)
    def test_periodic(self):
        rng=random.Random(831)
        values=[-2**31,-2**31+1,-1025,-129,-13,-12,-1,0,1,12,13,129,2**31-1]+[rng.randint(-2**31,2**31-1) for _ in range(500)]
        for g in range(1,1025):
            for v in values:self.assertEqual(periodic(v,g),v%g)
        s=(ROOT/'src/sim.wgsl').read_text();self.assertIn('(0u-bitcast<u32>(v))%g',s);self.assertIn('periodic_coord(y,g)*g+periodic_coord(x,g)',s)
    def test_quorum_and_corpse(self):
        for eta in (1,1.4):
            for m in (-10,-1,0,.1,1,10):
                for c in (0,.5,2,10):
                    gain,loss=chemical(m,c,eta);self.assertTrue(0<=gain<=eta and 0<=loss<=eta);self.assertEqual(gain*loss,0)
                    self.assertLessEqual(chemical(m,c+1,eta)[0],gain)
        self.assertEqual(chemical(0,0,1),(0,0))
        self.assertGreater(chemical(1,0,1.4)[0],1)
        for a,b,c in ((0,0,0),(64,128,192),(253,254,255),(256,256,256)):
            cuts=(0,a,b,c,256);parts=[1843*cuts[i+1]//256-1843*cuts[i]//256 for i in range(4)];self.assertEqual(sum(parts),1843);self.assertGreaterEqual(min(parts),0)
        for start in range(8193):
            v=start-(start+32)//33;self.assertTrue(0<=v<=start)
        s=(ROOT/'src/sim.wgsl').read_text();self.assertEqual(s.count('deposit_corpse(fp);'),3);self.assertIn('if cfg.supply>0u',s)
    def test_feedback_bounds(self):
        goal=15000;ratio=.75;integral=0;last=0
        for n in [25000]*100+[1000]*100+[15000]*100:
            r=n/goal;ratio=round((.94*ratio+.06*r)*65536)/65536
            prop=max(-6,min(6,.4/.012*(r-1)));err=r-1;unsat=integral+prop
            if not (unsat>=6 and err>0) and not (unsat<=-6 and err<0) and abs(prop)<2.5:integral=max(-6,min(6,integral+max(-.35,min(.35,.05/.012*err))))
            mu=max(-8,min(8,integral+prop));scale=max(.02,min(10,(1/max(ratio,1/goal))**1.8))
            self.assertTrue(-8<=mu<=8 and .02<=scale<=10)
            if n==25000:self.assertGreater(mu,0)
            if n==1000:self.assertLess(mu,0)
            last=scale
        self.assertAlmostEqual(last,1,delta=.01)
    def test_clone_history_mapping(self):
        rng=random.Random(42);groups=4;stride=28;initial=16;cap=64
        pool=[rng.randbytes(stride) for _ in range(groups)]+[bytes(stride)]
        history=[(i%groups,0) if i<initial else (0,0) for i in range(cap)]
        for slot in (0,3,7,31,37,63):history[slot]=(rng.randrange(groups),20+slot)
        raw=b''.join(pool[founder if i<initial or born else groups] for i,(founder,born) in enumerate(history))
        for _ in range(200):
            start=rng.randrange(len(raw));end=rng.randrange(start+1,len(raw)+1);out=bytearray()
            for slot in range(start//stride,(end-1)//stride+1):
                founder,born=history[slot];row=founder if slot<initial or born else groups;lo=max(start,slot*stride)-slot*stride;hi=min(end,(slot+1)*stride)-slot*stride;out+=pool[row][lo:hi]
            self.assertEqual(bytes(out),raw[start:end])
        host=kernel_lab.host_variant((ROOT/'src/engine.rs').read_text(),'clone-pool');self.assertIn('nonidentical clone rows',host);self.assertIn('self.perturb!="weight"',host);self.assertIn('self.trait_mutation==0.0',host)
    def test_map(self):
        data=b'FLE1'+struct.pack('<5I',256,256,37,128,24)+struct.pack('<IiiIII',2,512,0,1024,500,7)+bytes((256*256-1)*24)
        s=evaluation_map.summary(data);self.assertEqual(s['population'],2);self.assertEqual(s['occupied_bins'],1);self.assertEqual(s['mean_energy'],1000);self.assertEqual(s['polar_order'],.5)
        with self.assertRaises(ValueError):evaluation_map.decode(data[:-1])
        self.assertLess(1_000_000*2048,2**32);self.assertLess(1_000_000*1024,2**31)
    def test_js_seam_split(self):
        subprocess.run(['node',str(ROOT/'tests/seam_checks.js')],check=True)
if __name__=='__main__':unittest.main(verbosity=2)
