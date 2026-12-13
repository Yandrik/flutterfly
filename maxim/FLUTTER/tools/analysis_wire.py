"""Decode FLA1 only for legacy HTTP clients or explicit JSON report export.
The normal binary browser path never decodes/re-encodes in the manager.
"""
import array, json, struct, sys
MAGIC=b'FLA1'
POINT=struct.Struct('<4f8I2f82h')

def decode(data):
    if len(data)<8 or data[:4]!=MAGIC:raise ValueError('Invalid FLA1 magic')
    m=struct.unpack_from('<I',data,4)[0];at=(8+m+3)&~3
    if m>1048576 or at>len(data):raise ValueError('Invalid FLA1 metadata')
    f=json.loads(data[8:8+m]);g=f['grid'];worlds=f['worlds']
    if type(g) is not int or not 1<=g<=1024 or len(worlds) not in (1,3):raise ValueError('Invalid FLA1 geometry')
    n=g*g;expected=at
    for w in worlds:
        p=w['population']
        if type(p) is not int or not 0<=p<=1000000:raise ValueError('Invalid FLA1 population')
        expected+=p*POINT.size+n*64
    if expected!=len(data):raise ValueError('Invalid FLA1 length')
    def plane(code):
        nonlocal at
        a=array.array(code);a.frombytes(data[at:at+4*n]);at+=4*n
        if sys.byteorder!='little':a.byteswap()
        return a.tolist()
    names='x y vx vy energy founder cohort genome_index slot born age generation'.split()
    for w in worlds:
        points=[]
        for _ in range(w['population']):
            v=POINT.unpack_from(data,at);at+=POINT.size;p=dict(zip(names,v[:12]));p['cohort']=None if p['cohort']==0xffffffff else p['cohort'];p.update(polarity=list(v[12:14]),actions=list(v[14:32]),hidden=list(v[32:]));points.append(p)
        w.update(points=points,density=plane('I'),resources=plane('I'),reserve=plane('I'),signals=[plane('i') for _ in range(13)])
    return f

def json_payload(data):
    return json.dumps(decode(data),separators=(',',':'),allow_nan=False).encode() if data[:4]==MAGIC else data
