import random,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from metabolism_lab import *
class Metabolism(unittest.TestCase):
    def test_examples(self):
        d={x['name']:x for x in demonstration()}
        self.assertTrue(all(x['ledger_residual']==0 for x in d.values()))
        self.assertTrue(d['producer_consumer']['cells'][1]['alive'])
        self.assertGreater(d['producer_consumer']['cells'][1]['recovered'],0)
        for k in ('wrong_compound','consumer_alone','short_lived'):
            self.assertFalse(d[k]['cells'][-1]['alive'])
        self.assertFalse(d['scarce_input']['cells'][1]['alive'])
    def test_no_free_energy(self):
        rng=random.Random(31034)
        for _ in range(300):
            cells=[]
            for i in range(rng.randrange(1,12)):
                b=BUDGET; a=[]
                for j in range(1+2*K):
                    n=rng.randrange(b+1);b-=n;a.append(n)
                rng.shuffle(a);cells.append(Cell(Enzymes(a[0],tuple(a[1:5]),tuple(a[5:])),rng.randrange(1,200)))
            p=Patch(cells, compounds=[rng.randrange(200) for _ in range(K)], lifetime=rng.randrange(1,100),stock_cap=rng.randrange(100,300),cell_cap=rng.randrange(200,1000),basal=rng.randrange(1,40))
            for i in range(100):p.step(rng.randrange(0,300))
            before=p.stock()
            for i in range(20):p.step(0);self.assertLessEqual(p.stock(),before);before=p.stock()
    def test_fair_grants(self):
        for n in range(100):
            claims=[1,4,0,9,13]
            grants=allocate(n,claims)
            self.assertLessEqual(sum(grants),n)
            self.assertTrue(all(0<=g<=c for g,c in zip(grants,claims)))
        with self.assertRaises(ValueError):Enzymes(100,(1,0,0,0),(0,)*K)
    def test_committed_epoch(self):
        p=Patch([Cell(Enzymes(0,(100,0,0,0),(0,)*K)),Cell(Enzymes(0,(0,)*K,(100,0,0,0)))])
        p.step(100);self.assertEqual(p.cells[1].digested,0);p.step(100);self.assertGreater(p.cells[1].digested,0)
if __name__=='__main__':unittest.main(verbosity=2)
