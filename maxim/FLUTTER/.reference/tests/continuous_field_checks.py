"""Independent CPU reference checks for v0.9 integer coupling, smoothing and arrivals.
No claim of WGSL execution: cargo test and manager GPU smoke are mandatory locally.
"""
import math, random, unittest, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import launch, morphology_study as m, preview, study


def footprint(x,y,n):
    gx,gy=math.floor(x),math.floor(y);qx,qy=x-gx,y-gy
    a=int((1-qx)*(1-qy)*256);b=min(256-a,int(qx*(1-qy)*256));c=min(256-a-b,int((1-qx)*qy*256))
    return [((gy+dy)%n*n+(gx+dx)%n,cut) for (dx,dy),cut in zip(((0,0),(1,0),(0,1),(1,1)),(a,a+b,a+b+c,256))]


def split(amount,fp):
    sign=1 if amount>=0 else -1;amount=abs(amount);prev=0;out=[]
    for i,cut in fp:
        val=amount*cut//256;out.append((i,sign*(val-prev)));prev=val
    return out


class Checks(unittest.TestCase):
    def test_coupling(self):
        rng=random.Random(234);n=12
        self.assertEqual(split(256,footprint(11.5,11.5,n)),[(143,64),(132,64),(11,64),(0,64)])
        for _ in range(10000):
            x,y=rng.random()*n,rng.random()*n;d=rng.randrange(-8192,8193)
            out=split(d,footprint(x,y,n));self.assertEqual(sum(v for _,v in out),d);self.assertTrue(all(v*d>=0 for _,v in out))
            self.assertEqual(split(d,footprint(x+n,y-n,n)),out)
    def test_contended_grants(self):
        rng=random.Random(72);n=8
        for _ in range(1000):
            demands=[split(rng.randrange(65),footprint(rng.random()*n,rng.random()*n,n)) for _ in range(64)]
            energy=[rng.randrange(4097) for _ in range(n*n)];totals=[0]*(n*n);used=[0]*(n*n)
            for row in demands:
                for i,d in row:totals[i]+=d
            for row in demands:
                for i,d in row:
                    got=d*min(energy[i],totals[i])//totals[i] if totals[i] else 0;self.assertLessEqual(got,d);used[i]+=got
            self.assertTrue(all(0<=g<=e for g,e in zip(used,energy)))
    def test_separable_mass(self):
        rng=random.Random(13)
        for _ in range(1000):
            n=rng.choice([8,13,16]);d=rng.choice([1,2,4,8,12]);v=[rng.randrange(-8192,8193) for _ in range(n*n)]
            def axis(a,xdir):
                def at(x,y,k):return a[((y+(0 if xdir else k))%n)*n+(x+(k if xdir else 0))%n]
                return [at(x,y,0)-2*int(at(x,y,0)/4)-2*int(at(x,y,0)/16)+sum(int(at(x,y,k)/4) for k in (-d,d))+sum(int(at(x,y,k)/16) for k in (-2*d,2*d)) for y in range(n) for x in range(n)]
            self.assertEqual(sum(axis(axis(v,True),False)),sum(v))
        # Flat field stays flat, no axis-aligned artificial structure in a uniform field.
        self.assertEqual(axis([97]*(n*n),True),[97]*(n*n))
    def test_immigrant_accounting(self):
        rng=random.Random(42);cap=128;slots=[dict(alive=i<32,b=0,d=0,im=0) for i in range(cap)]
        for tick in range(1,10001):
            a,b=rng.randrange(cap),rng.randrange(cap)
            if slots[a]['alive'] and not slots[b]['alive']:
                slots[a]['b']+=1;slots[b]['alive']=True
            j=rng.randrange(cap)
            if slots[j]['alive']:slots[j]['d']+=1;slots[j]['alive']=False
            if tick%12==0:
                j=rng.randrange(cap)
                if not slots[j]['alive']:slots[j]['im']+=1;slots[j]['alive']=True
            self.assertEqual(32+sum(s['b']+s['im']-s['d'] for s in slots),sum(s['alive'] for s in slots))
        self.assertEqual(len({cap+t for t in range(1,10001)}),10000)
    def test_mixed_geometry_and_preview(self):
        # A sparse compact blob alone cannot beat a similarly compact blob amid a populated lawn.
        n=32;bg=[(i,0,2*x+.5,2*y+.5) for i,(x,y) in enumerate((x,y) for y in range(16) for x in range(16))]
        blob=[(1000+i,0,12.2+i%4*.25,12.2+(i//4)%4*.25) for i in range(32)] + [(2000+i,0,14.2+i%4*.25,12.2+(i//4)%4*.25) for i in range(32)]
        self.assertGreater(m.mixed_density_profile(bg+blob,n)['mixed_score'],m.mixed_density_profile(blob,n)['mixed_score'])
        self.assertEqual(m.mixed_density_profile(bg,n)['mixed_score'],0)
        pts=[dict(x=7.5,y=8,vx=1,vy=0),dict(x=8.5,y=8,vx=-1,vy=0)]
        a=preview.raster(pts,16,128,radius=1.3);self.assertEqual(len(a),128*128*3)
        def lum(x,y):return sum(a[(y*128+x)*3:(y*128+x)*3+3])
        self.assertLess(lum(63,64),lum(60,64));self.assertLess(lum(64,64),lum(68,64))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'preview.png';preview.write_preview(p,pts,16);self.assertTrue(p.read_bytes().startswith(b'\x89PNG'))
    def test_template_and_controls(self):
        self.assertEqual(launch.TEMPLATE['initial'],1536)
        self.assertEqual(launch.TEMPLATE['cic'],1)
        self.assertEqual(launch.TEMPLATE['smooth_transport'],1)
        arms=study.arms(42,2000,100,True);self.assertEqual(len(arms),8);base=arms[0][1]
        for (_,c),key in zip(arms[1:],['morphogen_scale','controller_mode','immigration_period','ambient','cic','smooth_transport','directional_signals']):self.assertEqual([k for k in c if c[k]!=base[k]],[key])

if __name__=='__main__':unittest.main(verbosity=2)
