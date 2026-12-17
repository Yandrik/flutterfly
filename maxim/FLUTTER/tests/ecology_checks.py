"""Reference-only checks for the expanded ABI, moving sources and reserve energy.
These do not compile or execute WGSL; cargo test and no-op GPU validation do that locally.
"""
import math,random,re,struct
from pathlib import Path
root=Path(__file__).resolve().parent.parent
shader=(root/'src/sim.wgsl').read_text(); host=(root/'src/engine.rs').read_text()
expected={'F':16,'I':51,'H':64,'O':18,'P':8594}
for k,n in expected.items():
    assert re.search(rf'const {k}: u32 = {n}u;',shader)
    if k!='P':assert re.search(rf'const {k}: usize = {n};',host)
assert 64*(51+64+1)+18*(64+1)==8594
assert struct.calcsize('<4f8I64f18f2I2f')==392
assert struct.calcsize('<16i')==64
assert 4*(4+13+3)==80
assert 50*4==200
wgsl_params=re.search(r'struct Params \{([^}]+)\}',shader).group(1)
rust_params=re.search(r'struct Params \{([^}]+)\}',host).group(1)
assert [(x.strip(),y.strip()) for x,y in re.findall(r'(\w+)\s*:\s*(\w+)',wgsl_params)]==[(x.strip(),y.strip()) for x,y in re.findall(r'(\w+)\s*:\s*(\w+)',rust_params)]
assert len(re.findall(r'\w+\s*:\s*\w+',wgsl_params))==50
assert 'h: array<f32,64>, a: array<f32,18>' in shader
assert 'v: array<i32,16>' in shader
assert 'signal: array<atomic<i32>,13>' in shader
assert 'const CELL_CANONICAL_BYTES: usize = 392;' in host and 'chunks_exact(CELL_CANONICAL_BYTES)' in host and 'chunks_exact(64)' in host
assert 'field_slots()*80' in re.sub(r'\s+','',host) and 'field_slots()*64' in re.sub(r'\s+','',host)
rng=random.Random(837)
# Independent pool arbitration. Deposits can never fund a withdrawal in the same tick.
for _ in range(10000):
    n=rng.randrange(1,129); available=rng.randrange(4097)
    requests=[rng.randrange(65) for _ in range(n)];total=sum(requests)
    grants=[r*min(available,total)//total if total else 0 for r in requests]
    en=[rng.randrange(1,8193) for _ in range(n)]
    gifts=[min(e-1,rng.randrange(65)) for e in en]
    raw=available-sum(grants)+sum(gifts); committed=min(4096,raw)
    lost=raw-committed
    assert 0<=sum(grants)<=available and all(0<=v<=r for v,r in zip(grants,requests))
    assert all(e-g>=1 for e,g in zip(en,gifts))
    assert sum(en)+available == sum(e+v-g for e,v,g in zip(en,grants,gifts))+committed+lost
# Moving Gaussian: toroidal distance and interpolation endpoints, repeatability.
MASK=0xffffffff
def hash32(x):
    x=((x^(x>>16))*0x7feb352d)&MASK;x=((x^(x>>15))*0x846ca68b)&MASK;return x^(x>>16)
def rand01(v):return (hash32(v)>>8)/16777216

def delta(d,g):return d-math.floor(d/g+.5)*g

def source(x,y,tick,seed=42,g=64,period=3000,sigma=7,supply=75):
    epoch,t=divmod(tick,period);t/=period;blend=t*t*(3-2*t);out=0
    for k in range(3):
        a=hash32(seed^hash32(epoch)^hash32(0x517c+k));b=hash32(seed^hash32(epoch+1)^hash32(0x517c+k))
        x0,y0=rand01(a)*g,rand01(a^0xa53)*g;x1,y1=rand01(b)*g,rand01(b^0xa53)*g
        cx=x0+delta(x1-x0,g)*blend;cy=y0+delta(y1-y0,g)*blend
        out+=24*math.exp(-(delta(x-cx,g)**2+delta(y-cy,g)**2)/(2*sigma*sigma))
    return int(out*supply/100)
for _ in range(1000):
    x,y=rng.randrange(64)+.5,rng.randrange(64)+.5;t=rng.randrange(100000)
    val=source(x,y,t)
    assert 0<=val<=54 and val==source(x+64,y-64,t) and val==source(x,y,t)
    assert source(x,y,t,supply=0)==0
assert any(source(x+.5,y+.5,0)!=source(x+.5,y+.5,3000) for x in range(0,64,4) for y in range(0,64,4))
print('PASS: expanded ABI formulas; 10,000 reserve budget fixtures; 1,000 moving source fixtures (Python reference only).')
