"""Read FLUTTER FLE1 GPU evaluation maps, with no simulation dependencies."""
import argparse,struct,json
from pathlib import Path

def decode(data):
    if len(data)<24 or data[:4]!=b'FLE1':raise ValueError('not FLE1')
    w,h,tick,grid,stride=struct.unpack_from('<5I',data,4)
    if (w,h,stride)!=(256,256,24) or len(data)!=24+w*h*stride:raise ValueError('FLE1 length or layout mismatch')
    return dict(width=w,height=h,tick=tick,grid=grid),struct.iter_unpack('<IiiIII',memoryview(data)[24:])

def summary(data):
    meta,bins=decode(data);n=vx=vy=speed=energy=occupied=0;founders=set()
    for count,x,y,s,e,f in bins:
        if count:occupied+=1;founders.add(f)
        n+=count;vx+=x;vy+=y;speed+=s;energy+=e
    return meta|dict(population=n,occupied_bins=occupied,representative_founders=len(founders),mean_speed=speed/max(1,n)/1024,mean_energy=energy*4/max(1,n),polar_order=(vx*vx+vy*vy)**.5/max(1,speed))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('map',type=Path);a=p.parse_args();print(json.dumps(summary(a.map.read_bytes()),indent=2))
