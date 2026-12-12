"""Reference formulas for new forces, not WGSL execution."""
import math, random

def slope(sample,x,y,r):
    gx=(2*sample(x+r,y)+sample(x+r,y+r*.5)+sample(x+r,y-r*.5)-2*sample(x-r,y)-sample(x-r,y+r*.5)-sample(x-r,y-r*.5))*.25
    gy=(2*sample(x,y+r)+sample(x+r*.5,y+r)+sample(x-r*.5,y+r)-2*sample(x,y-r)-sample(x+r*.5,y-r)-sample(x-r*.5,y-r))*.25
    return gx,gy

def squash(x): return x/(1+abs(x))
def advance(v,act,near,far,chem,pressure,affinity,chemotaxis,gate_a,gate_c):
    z=[v[i]*.75+.125*act[i] for i in range(2)]
    if not (pressure or affinity or chemotaxis):return z
    return [max(-.5,min(.5,z[i]-.00125*pressure*squash(near[i]*8)+.0025*affinity*gate_a*squash(far[i]*8)+.0025*chemotaxis*gate_c*squash(chem[i]*4))) for i in range(2)]
assert slope(lambda x,y:3,2,3,4)==(0,0)
assert slope(lambda x,y:x+2*y,1,2,1)==(2,4)
assert advance([0,0],[0,0],[.1,0],[0,0],[0,0],100,0,0,0,0)[0]<0
assert advance([0,0],[0,0],[0,0],[.1,0],[0,0],0,100,0,1,0)[0]>0
assert advance([0,0],[0,0],[0,0],[.1,0],[0,0],0,100,0,-1,0)[0]<0
rng=random.Random(42)
for _ in range(10000):
    a=[[rng.uniform(-1,1) for _ in range(2)] for _ in range(5)]
    assert advance(*a,0,0,0,1,1)==[a[0][i]*.75+.125*a[1][i] for i in range(2)]
    assert all(math.isfinite(x) and abs(x)<=.5 for x in advance(*a,200,200,200,1,-1))
print('PASS: uniform/linear field slopes, repulsion and signed affinity, 10,000 disabled-force and bounded-velocity fixtures (Python formulas only).')
