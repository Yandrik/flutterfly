"""Portable feeding contract oracle, not execution of the WGSL shader."""
import random,sys,unittest,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch
from config import DEFAULT,PEER_DEVELOPMENT,ENERGY_SELECTION

def choose(cells,point,grid,radius,prey=None,threatened=(),order=None,ratio=150,cap=5120):
    good=[]
    for i in order if order is not None else range(len(cells)):
        x,y,en,founder,appetite=cells[i]
        if en<0 or en>=cap or appetite<=0:continue
        if prey is not None:
            if i==prey or founder==cells[prey][3] or en<=cells[prey][2] or en*100<cells[prey][2]*ratio:continue
        elif i in threatened:continue
        dx=abs(x-point[0]);dy=abs(y-point[1]);dx=min(dx,grid-dx);dy=min(dy,grid-dy)
        if dx*dx+dy*dy<=radius*radius:good.append((-en,i))
    return min(good)[1] if good else None

def reaction(cells,pellets,stocks,used,grid,rng,cap=5120):
    """Integer reference for one feeding phase. Does not simulate motion or lifecycle."""
    credit=[0]*len(cells);kills=grazes=loss=0
    before=sum(c[2] for c in cells)+sum(pellets)+sum(stocks)-sum(used)
    order=list(range(len(cells)));rng.shuffle(order)
    hunters=[choose(cells,c[:2],grid,1.25,prey=i,order=order,cap=cap) if c[2]*70//100>0 else None for i,c in enumerate(cells)]
    assert hunters==[choose(cells,c[:2],grid,1.25,prey=i,order=list(reversed(order)),cap=cap) if c[2]*70//100>0 else None for i,c in enumerate(cells)]
    killed={i for i,h in enumerate(hunters) if h is not None and hunters[h] is None}
    for i in killed:
        e=cells[i][2];h=hunters[i];meal=e*70//100;credit[h]+=meal;loss+=e-meal;kills+=1
    for i,e in enumerate(pellets):
        if e:
            h=choose(cells,(i%grid+.5,i//grid+.5),grid,.8,threatened={i for i,v in enumerate(hunters) if v is not None},order=order,cap=cap) if e*80//100>0 else None
            if h is not None:
                meal=e*80//100;credit[h]+=meal;loss+=e-meal;pellets[i]=0;grazes+=1
            else:
                d=min(e,2);pellets[i]-=d;loss+=d
        elif stocks[i]-used[i]>=256 and rng.randrange(1000)<2:
            used[i]+=256;pellets[i]=256
    energies=[]
    for i,c in enumerate(cells):
        if i in killed:energies.append(0);assert credit[i]==0
        else:
            gain=min(cap-c[2],credit[i]);energies.append(c[2]+gain);loss+=credit[i]-gain
    after=sum(energies)+sum(pellets)+sum(stocks)-sum(used)
    assert before==after+loss,(before,after,loss)
    return kills,grazes

class Feeding(unittest.TestCase):
    def test_conflicts_seams(self):
        cells=[(.1,.5,1000,1,1),(7.9,.5,400,2,1),(.2,.5,800,1,1)]
        self.assertEqual(choose(cells,cells[1][:2],8,1.25,prey=1),0)
        self.assertEqual(choose(cells,(.5,.5),8,.8,order=[2,1,0]),0)
        self.assertIsNone(choose(cells,cells[0][:2],8,1.25,prey=0))
        same=[(.1,.5,1000,1,1),(.1,.5,1000,1,1),(.1,.5,200,2,1)]
        self.assertEqual(choose(same,same[2][:2],8,1.25,prey=2,order=[1,0,2]),0)
    def test_capacity_and_zero_yield(self):
        cells=[(.1,.5,5120,1,1),(.2,.5,900,1,1),(7.9,.5,200,2,1)]
        self.assertEqual(choose(cells,cells[2][:2],8,1.25,prey=2),1)
        self.assertEqual(choose(cells,(.5,.5),8,.8),1)
        self.assertIsNone(choose(cells[:1],(.5,.5),8,.8))
        pellets=[0]*64;pellets[0]=1
        self.assertEqual(reaction(cells[:2],pellets,[0]*64,[0]*64,8,random.Random(1)),(0,0))
        self.assertEqual(pellets[0],0) # decay, not a counted zero-energy meal
    def test_random_ledger(self):
        rng=random.Random(31038)
        totals=[0,0]
        for _ in range(500):
            grid=8;cells=[(rng.random()*grid,rng.random()*grid,rng.randrange(1,5121),rng.randrange(4),rng.uniform(-1,1)) for _ in range(40)]
            stocks=[rng.randrange(4097) for _ in range(grid*grid)];used=[rng.randrange(s+1) for s in stocks];pellets=[rng.choice([0,0,256,1,13,4096]) for _ in stocks]
            for i,n in enumerate(reaction(cells,pellets,stocks,used,grid,rng)):totals[i]+=n
        self.assertTrue(all(totals));print('500 randomized feeding-phase ledgers; exact integer energy balance and deterministic hunter ordering',totals)
    def test_config(self):
        found={0:('DiscreteGpu','Vulkan','Mock GPU')}
        for _,_,c in launch.PRESETS:launch.validate(c,found)
        import study
        arms=study.arms(42,2000,100,feeding038=True)
        self.assertEqual(len(arms),6)
        for _,c in arms:launch.validate(c,found)
        with self.assertRaises(ValueError):launch.validate(PEER_DEVELOPMENT|dict(food_particles=1),found)
        for flags in [(0,0),(1,0),(0,1),(1,1)]:
            c,_=launch.validate(ENERGY_SELECTION|dict(food_particles=flags[0],predation=flags[1]),found)
            self.assertEqual((c['food_particles'],c['predation']),flags)
        for k,v in [('food_energy',4097),('food_decay',0),('predation_ratio_percent',100),('predation_efficiency_percent',101)]:
            with self.assertRaises(ValueError):launch.validate(ENERGY_SELECTION|{k:v},found)
    def test_source_contract(self):
        host=(ROOT/'src/engine.rs').read_text();shader=(ROOT/'src/feeding.wgsl').read_text();cp=(ROOT/'src/checkpoint.rs').read_text()
        self.assertIn('if i==6 {if let Some(feed)',host);self.assertIn('sources.push((&feed.state',host);self.assertIn('include_bytes!("feeding.wgsl")',cp)
        self.assertIn('atomicAdd(&acc[i].used,FOOD_ENERGY)',shader);self.assertIn('atomicCompareExchangeWeak',shader);self.assertIn('cells[i].deaths+=1u',shader);self.assertIn('cells[j].founder==cells[v].founder',shader)
        self.assertIn('feeding is not yet qualified with experimental kernels',host)
if __name__=='__main__':unittest.main(verbosity=2)
