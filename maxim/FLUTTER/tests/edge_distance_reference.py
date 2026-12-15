"""CPU reference for the native optical distance-field algorithm.

Tests the raster seed, bounded weighted JFA+1, exposed envelope and analytic
mutual-contact resolve on synthetic scenes. Not a WGSL compiler or GPU measurement.
"""
import math


def smooth(a, b, x):
    t = min(1.0, max(0.0, (x-a)/(b-a)))
    return t*t*(3-2*t)


def fade_pixels(fp,fade):
    relative=.075+(.22-.075)*smooth(18,64,fp)
    return min(2.25+20*fade,max(.55,fp*relative))


def profile(d,width,fp=None):
    floor=1.15 if fp is None else .55+.60*smooth(18,36,fp)
    return .58*(1-smooth(0,min(width,1.85,max(floor,width*.28)),d))+.42*(1-smooth(0,width,d))


def analytic_exterior(ids,centers,radius,width,fp):
    h,w=len(ids),len(ids[0]);out=[]
    width=min(width,2.5);reach=max(1,math.ceil(width))
    for y in range(h):
        row=[]
        for x in range(w):
            a=ids[y][x];sites={a} if a else set()
            if not a:
                for step in {1,reach}:
                    for dy in (-1,0,1):
                        for dx in (-1,0,1):
                            xx,yy=x+dx*step,y+dy*step
                            if 0<=xx<w and 0<=yy<h and ids[yy][xx]:sites.add(ids[yy][xx])
            d=min((math.hypot(x+.5-centers[i-1][0],y+.5-centers[i-1][1]) for i in sites),default=1e20)
            row.append(profile(abs(radius-d),width,fp))
        out.append(row)
    return out


def distance(seed, x, y):
    sx,sy,vertical,_,_internal = seed
    dx,dy=abs(sx-x),abs(sy-y)
    return math.hypot(max(0,dx-(not vertical)),max(0,dy-vertical))


def response(a,b,mode,founders,signatures):
    if a==b: return 0
    if not a or not b: return float(mode in ('lineage','neural'))
    if mode=='lineage': return float(founders[a]!=founders[b])
    if mode=='neural':
        return smooth(.06,.40,math.sqrt(sum((x-y)**2 for x,y in zip(signatures[a],signatures[b]))/8))
    return 1


def solve(ids, mode, founders, signatures, width, centers=None, radius=0, footprint=None):
    h,w=len(ids),len(ids[0]); sh,sw=(h+1)//2,(w+1)//2
    detail=1 if footprint is None else smooth(8,18,footprint)
    contact=1 if footprint is None else smooth(20,32,footprint)
    if detail==0:return [[0.0]*w for _ in range(h)]
    if footprint is not None and footprint<=20 and centers:
        return [[detail*v for v in row] for row in analytic_exterior(ids,centers,radius,width,footprint)]
    field=[[None]*sw for _ in range(sh)]
    for y in range(h):
        for x in range(w):
            for dx,dy in ((1,0),(0,1)):
                if x+dx>=w or y+dy>=h: continue
                a,b=ids[y][x],ids[y+dy][x+dx]
                if a==b: continue
                strength=response(a,b,mode,founders,signatures)*contact if a and b else (1 if mode in ('lineage','neural') else 1-contact)
                if strength<1/255: continue
                c=(x+.5+dx*.5,y+.5+dy*.5,bool(dx),round(strength*255)/255,bool(ids[y][x] and ids[y+dy][x+dx]))
                i,j=y//2,x//2; old=field[i][j]
                key=lambda v: v[3]-.01*distance(v,2*j+1,2*i+1)
                if old is None or key(c)>key(old): field[i][j]=c
    reach=math.ceil(width*.5)+2
    level=max(0,(reach-1).bit_length()-1)
    for step in [1<<i for i in range(level,-1,-1)]+[1]:
        out=[[None]*sw for _ in range(sh)]
        for y in range(sh):
            for x in range(sw):
                candidates=[field[yy][xx] for yy in range(y-step,y+step+1,step) for xx in range(x-step,x+step+1,step) if 0<=xx<sw and 0<=yy<sh and field[yy][xx] is not None]
                def key(v):
                    d=distance(v,2*x+1,2*y+1)
                    return v[3]*profile(d,width,footprint),-d
                if candidates: out[y][x]=max(candidates,key=key)
        field=out
    result=[]
    for y in range(h):
        row=[]
        for x in range(w):
            cx,cy=(x-.5)/2,(y-.5)/2
            bx,by=math.floor(cx),math.floor(cy)
            fx,fy=cx-bx,cy-by
            outer=halo=0.0
            for dx in range(2):
                for dy in range(2):
                    seed=field[min(sh-1,max(0,by+dy))][min(sw-1,max(0,bx+dx))]
                    if seed is None: continue
                    d=distance(seed,x+.5,y+.5)
                    if seed[4]:
                        halo+=(fx if dx else 1-fx)*(fy if dy else 1-fy)*seed[3]*(1-smooth(0,width,d))
                    else: outer=max(outer,seed[3]*profile(d,width,footprint))
            local=contact*contact_rim(ids,x,y,mode,founders,signatures,width,centers,radius) if centers and contact>0 else 0
            row.append(detail*max(outer,.58*local+.42*max(halo,local)))
        result.append(row)
    return result


def contact_rim(ids,x,y,mode,founders,signatures,width,centers,radius):
    """Pixel-space reference of the shader's continuous mutual-contact ridge."""
    owner=ids[y][x]
    if not owner: return 0.0
    h,w=len(ids),len(ids[0]); seen=set()
    for dx,dy in ((-1,-1),(0,-2),(1,-1),(-2,0),(2,0),(-1,1),(0,2),(1,1)):
        xx,yy=x+dx,y+dy
        if 0<=xx<w and 0<=yy<h and ids[yy][xx] not in (0,owner):
            seen.add(ids[yy][xx])
    a=centers[owner-1]; da=(a[0]-x-.5,a[1]-y-.5)
    peak=0.0; rw=min(1.85,max(1.45,width*.28))
    for other in seen:
        b=centers[other-1]; db=(b[0]-x-.5,b[1]-y-.5)
        axis=(db[0]-da[0],db[1]-da[1]); length=math.hypot(*axis)
        if length<=1e-5: continue
        d=abs(sum((da[k]+db[k])*axis[k] for k in (0,1)))/(2*length)
        support=1-smooth(radius-1,radius+1,max(math.hypot(*da),math.hypot(*db)))
        v=response(owner,other,mode,founders,signatures)*support*(1-smooth(0,rw,d))
        peak=max(peak,v)
    return peak


def discs(w,h,centers,radius):
    out=[]
    for y in range(h):
        row=[]
        for x in range(w):
            ds=[math.hypot(x+.5-a,y+.5-b) for a,b in centers]
            idx=min(range(len(ds)),key=ds.__getitem__)
            row.append(idx+1 if ds[idx]<radius else 0)
        out.append(row)
    return out


def main():
    centers=[(34,40),(62,40)]; ids=discs(96,80,centers,22)
    founders={1:1,2:2}; equal={1:[.7]*8,2:[.7]*8}; opposite={1:[.7]*8,2:[-.7]*8}
    same=solve(ids,'neural',founders,equal,6,centers,22)
    diff=solve(ids,'neural',founders,opposite,6,centers,22)
    lineage=solve(ids,'lineage',founders,equal,6,centers,22)
    assert same[40][48]<.001 and diff[40][48]>.7 and lineage[40][48]>.7
    assert max(same[40][10:15])>.8 and same[40][1]==0
    assert all(0<=v<=1 for row in diff for v in row)
    # Test the upper circle intersection of two identical-phenotype cells. The
    # seam between owners is intentionally absent, but the outer envelope must
    # remain connected at the junction on either side of the ownership switch.
    boundary=[]
    for x in range(35,61):
        top=next(y for y in range(80) if ids[y][x])
        boundary.append(max(same[y][x] for y in range(top-1,top+2)))
    assert min(boundary)>.35, boundary
    # A three-cell junction with no internal neural edges also retains a rim.
    tc=[(34,40),(62,40),(48,57)]; tri=discs(96,80,tc,22)
    t=solve(tri,'neural',{1:1,2:2,3:3},{k:[.7]*8 for k in (1,2,3)},6,tc,22)
    assert t[40][48]==0
    assert all(max(t[y][x] for y in range(next(j for j in range(80) if tri[j][x])-1,next(j for j in range(80) if tri[j][x])+2))>.35 for x in range(35,61))
    # Uniform coverage at the viewport border is not an empty-space edge.
    solid=solve([[1]*13 for _ in range(11)],'neural',{1:1},{1:[0]*8},6)
    assert not any(v for row in solid for v in row)
    assert profile(0,6)==1 and profile(6,6)==0
    assert all(profile(x/10,6)>=profile((x+1)/10,6) for x in range(60))
    # Move a fixed pair through subpixel phases without changing lineage, neural
    # state or colour. The ridge must not disappear or change integrated energy
    # abruptly at half-resolution seed boundaries. Check both axes and a diagonal.
    for angle in (0,math.pi/2,math.pi/4,.31):
        nx,ny=math.cos(angle),math.sin(angle)
        peaks=[]; energies=[]
        for i in range(17):
            shift=i/8
            cx,cy=24+shift*nx,24+shift*ny
            cc=[(cx-8*nx,cy-8*ny),(cx+8*nx,cy+8*ny)]
            grid=discs(48,48,cc,18)
            ridge=[]
            for yy in range(18,30):
                for xx in range(18,30):
                    normal=(xx+.5-cx)*nx+(yy+.5-cy)*ny
                    tangent=-(xx+.5-cx)*ny+(yy+.5-cy)*nx
                    if abs(normal)<3 and abs(tangent)<4:
                        ridge.append(contact_rim(grid,xx,yy,'lineage',founders,equal,6,cc,18))
            peaks.append(max(ridge)); energies.append(sum(ridge))
        assert min(peaks)>.69,(angle,peaks)
        assert min(energies)/max(energies)>.83,(angle,energies)
    # Exercise complete coarse-halo + exact-rim resolve (not just the rim) on
    # two moving contact angles. No temporal smoothing or saved prior frame.
    for angle in (0,math.pi/4):
        nx,ny=math.cos(angle),math.sin(angle)
        energies=[]
        for shift in (0,.25,.5,.75,1,1.25,1.5,1.75):
            cx,cy=24+shift*nx,24+shift*ny
            cc=[(cx-8*nx,cy-8*ny),(cx+8*nx,cy+8*ny)]
            image=solve(discs(48,48,cc,18),'lineage',founders,equal,6,cc,18)
            values=[image[yy][xx] for yy in range(18,30) for xx in range(18,30)
                    if abs((xx+.5-cx)*nx+(yy+.5-cy)*ny)<4
                    and abs(-(xx+.5-cx)*ny+(yy+.5-cy)*nx)<4]
            assert max(values)>.8,(angle,shift)
            energies.append(sum(values))
        assert min(energies)/max(energies)>.90,(angle,energies)
    # Same fixed contact in all modes: medium view has exterior only, close
    # view has contacts, and unresolved footprints have no edges at all.
    for mode in ('lineage','neural','soft','color'):
        close=solve(ids,mode,founders,opposite,4,centers,22,32)
        mid=solve(ids,mode,founders,opposite,fade_pixels(18,.18),centers,22,18)
        far=solve(ids,mode,founders,opposite,fade_pixels(8,.18),centers,22,8)
        assert close[40][48]>.7 and mid[40][48]==0 and max(mid[40][10:15])>.25,mode
        assert not any(v for row in far for v in row),mode
    assert fade_pixels(100,.18)==fade_pixels(200,.18)
    assert fade_pixels(10,.18)<fade_pixels(100,.18)
    assert all(smooth(20,32,k)<=smooth(20,32,k+1) for k in range(40))
    # Exterior-only path uses nearest-cell distance to the union, never a
    # raster owner transition. Narrow support at medium magnification.
    for fp in range(9,21):
        width=fade_pixels(fp,1.)
        assert width<=fp*.10+.01
        ext=analytic_exterior(ids,centers,22,width,fp)
        assert ext[40][48]==0 and max(ext[40][10:15])>0
        assert ext[40][8]==0
    print('Distance-field CPU reference: neural merge, contrast, exterior, junctions, clipping, fade and subpixel contact stability passed')


if __name__=='__main__': main()
