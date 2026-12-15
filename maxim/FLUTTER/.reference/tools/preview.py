"""Stdlib optical archive thumbnails from actual point data. No generated geometry.
Equal-radius nearest-site raster, distance attenuation, and distinct-site seams.
"""
import colorsys, math, struct, zlib
from array import array


def raster(points,grid,size=192,radius=1.3):
    side=size;maxr=radius*size/grid;rsq=maxr*maxr
    owners=array('i',[-1])*(side*side);dist=array('f',[1.0])*(side*side)
    rgb=[]
    for j,p in enumerate(points):
        hue=(math.atan2(p.get('vy',0),p.get('vx',0))/(2*math.pi))%1
        rgb.append(colorsys.hls_to_rgb(hue,.62,.78))
        x=p['x']/grid*side;y=p['y']/grid*side
        for yy in range(math.floor(y-maxr),math.ceil(y+maxr)+1):
            dy=(yy+.5-y)**2
            for xx in range(math.floor(x-maxr),math.ceil(x+maxr)+1):
                d=((xx+.5-x)**2+dy)/rsq
                if d>=1:continue
                at=(yy%side)*side+(xx%side)
                if d<dist[at]:dist[at]=d;owners[at]=j
    out=bytearray(side*side*3);bg=(6,12,18)
    for i,j in enumerate(owners):
        if j<0:out[3*i:3*i+3]=bytes(bg);continue
        x,y=i%side,i//side
        seam=any(owners[k]>=0 and owners[k]!=j for k in (y*side+(x-1)%side,y*side+(x+1)%side,((y-1)%side)*side+x,((y+1)%side)*side+x))
        d=dist[i];alpha=math.exp(-4.3*d)*min(1,(1-math.sqrt(d))*maxr);lum=.60+.40*math.exp(-2.5*d)
        for k in range(3):out[3*i+k]=round(bg[k]*(1-alpha)+255*rgb[j][k]*alpha*lum*(.32 if seam else 1))
    return out


def quiet_raster(points,grid,size=192,radius=0.65):
    # Same nearest-site geometry, no filled Voronoi cells. Pixel-limited points.
    side=size;rr=radius*side/grid;rr2=rr*rr
    owners=array('i',[-1])*(side*side);dist=array('f',[1.0])*(side*side)
    for j,p in enumerate(points):
        x=p['x']/grid*side;y=p['y']/grid*side
        for yy in range(math.floor(y-rr),math.ceil(y+rr)+1):
            for xx in range(math.floor(x-rr),math.ceil(x+rr)+1):
                d=((xx+.5-x)**2+(yy+.5-y)**2)/rr2
                at=(yy%side)*side+xx%side
                if d<dist[at]:dist[at]=d;owners[at]=j
    out=bytearray(bytes((7,13,20))*(side*side))
    for i,j in enumerate(owners):
        if j<0:continue
        x,y=i%side,i//side
        if any(owners[k]>=0 and owners[k]!=j for k in (y*side+(x-1)%side,y*side+(x+1)%side,((y-1)%side)*side+x,((y+1)%side)*side+x)):
            out[3*i:3*i+3]=bytes((24,36,44))
    palette={}
    for p in points:
        x=int(p['x']/grid*side)%side;y=int(p['y']/grid*side)%side;i=(y*side+x)*3
        founder=p.get('founder')
        if founder is None:
            out[i:i+3]=bytes((148,196,199));continue
        if founder not in palette:
            hue=math.floor((founder*137.508%360)+.5)%360
            palette[founder]=bytes(round(v*255) for v in colorsys.hls_to_rgb(hue/360,.66,.62))
        out[i:i+3]=palette[founder]
    return out


def write_preview(path,points,grid,size=256):
    rgb=quiet_raster(points,grid,size)
    raw=b''.join(b'\0'+rgb[y*size*3:(y+1)*size*3] for y in range(size))
    def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',size,size,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b'')
    path.write_bytes(png)
