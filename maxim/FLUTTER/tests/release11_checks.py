"""Reference checks for peer-inspired physics and ABI. No actual GPU execution."""
import math,random,re,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,study,discover
FOUND={0:('DiscreteGpu','Vulkan','Mock')}

class Checks(unittest.TestCase):
    def test_gene_sizes(self):
        for h,p in ((8,642),(16,1394),(32,3282),(64,8594)):
            self.assertEqual(h*(51+h+1)+18*(h+1),p)
            c=launch.TEMPLATE|{'hidden_size':h,'weight_index':8576}
            launch.validate(c,FOUND)
            self.assertLessEqual(p-18+17,p-1)
            if h<64:
                with self.assertRaises(ValueError):launch.validate(c|{'weight_index':p},FOUND)
        with self.assertRaises(ValueError):launch.validate(launch.TEMPLATE|{'hidden_size':12},FOUND)
    def test_energy(self):
        rng=random.Random(731)
        for _ in range(10000):
            grant=rng.randrange(65);s=[rng.uniform(-1,1) for _ in range(3)];g=[rng.uniform(-1,1) for _ in range(3)]
            dot=sum(a*b for a,b in zip(s,g))/(math.sqrt(sum(a*a for a in s))+.25)
            eta=.6+.4*max(-1,min(1,dot));strength=rng.randrange(101)/100
            gain=min(grant,int(grant*(1+(eta-1)*strength)))
            self.assertLessEqual(gain,grant);self.assertGreaterEqual(gain,0)
            energy=rng.randrange(5120,8193);cost=rng.randrange(1025);child=(energy-cost)//2;parent=energy-child-cost
            self.assertEqual(parent+child+cost,energy);self.assertGreater(parent,0)
            age=rng.randrange(2147483648);a=rng.randrange(101);basal=rng.randrange(1,129)
            fee=basal*min(4000,min(age,100000)*a//1000)//1000;self.assertLessEqual(fee,4*basal)
    def test_density_restoring_force(self):
        for gene in (-1,0,1):
            preferred=.15+(gene+1)*.8
            def force(u):
                q=(u-preferred)/.55
                return -q*math.exp(-.5*q*q)/.55
            self.assertGreater(force(preferred-.2),0);self.assertAlmostEqual(force(preferred),0);self.assertLess(force(preferred+.2),0)
    def test_controls(self):
        c=launch.TEMPLATE;self.assertEqual(c['ticks'],0);launch.validate(c,FOUND)
        with self.assertRaises(ValueError):launch.validate(c|{'ticks':1000},FOUND)
        rows=study.arms(42,20000,200,peer=True);self.assertEqual(len(rows),5)
        for _,v in rows:launch.validate(v,FOUND)
        for _,v in rows[1:4]:self.assertEqual(len([k for k in v if v[k]!=rows[0][1][k]]),1)
        self.assertAlmostEqual(rows[0][1]['mutation_rate']*1394,rows[-1][1]['mutation_rate']*8594)
        rng=random.Random(11)
        for _ in range(100):launch.validate(discover.mutate(c,rng),FOUND)
    def test_source_abi_and_binding(self):
        host=(ROOT/'src/engine.rs').read_text();shader=(ROOT/'src/sim.wgsl').read_text()
        self.assertIn('const GENE_STRIDE: u32 = P+4u;',shader)
        self.assertNotRegex(shader,r'\b(?:j|dst)\*P\b')
        self.assertIn('o.genome_stride()',host);self.assertIn('o.resolved_weight()',host)
        self.assertIn('stop.request',host)

if __name__=='__main__':unittest.main(verbosity=2)
