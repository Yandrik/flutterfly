"""CPU reference for v0.52 scale-capped finite Voronoi core and halo inset (no GPU claim).

The GPU reads nearest-site IDs; a circumscribed octagon verifies padding without
building a second distance field. Test against exact convex half-plane distances.
"""
import math
import random

DIRS = [(math.cos(i*math.pi/4), math.sin(i*math.pi/4)) for i in range(8)]


def smooth(a, b, x):
    t = max(0., min(1., (x-a)/(b-a)))
    return t*t*(3-2*t)


def fade_width(footprint, fade, ss=1):
    relative=.075+(.22-.075)*smooth(18,64,footprint)
    return min(2.25+20*max(0.,min(1.,fade)),max(.55,relative*footprint))*ss


def margin(footprint, fade, ss=1, core=None):
    core=.42*footprint*ss if core is None else core
    return min(1.5*fade_width(footprint,fade,ss),core*(.16+(.45-.16)*smooth(30,90,footprint)))*smooth(14,36,footprint)

def raster(sites, radius, w, h):
    result = []
    for y in range(h):
        row = []
        for x in range(w):
            d, i = min(((x+.5-sx)**2+(y+.5-sy)**2, i+1) for i,(sx,sy) in enumerate(sites))
            row.append(i if d < radius**2 else 0)
        result.append(row)
    return result


def ring(ids, x, y, owner, inset):
    if inset<=0:return True
    h,w=len(ids),len(ids[0]); reach=(inset+.75)*1.0823922
    for dx,dy in DIRS:
        qx=max(0,min(w-1,math.floor(x+dx*reach)))
        qy=max(0,min(h-1,math.floor(y+dy*reach)))
        if ids[qy][qx]!=owner: return False
    return True


def optical_alpha(ids,sites,x,y,core,radius,pad,ss=1,halo=0.):
    owner=ids[int(y)][int(x)]
    if not owner:return (0.,0.)
    sx,sy=sites[owner-1];dist=math.hypot(x-sx,y-sy)
    disk=core-dist;outer=radius-dist-pad
    if min(disk,outer)<=-halo:return (0.,0.)
    aa=min(.85*ss,max(.35*ss,core*.18));rounding=max(aa,min(2*ss,core*.16));reach=aa+rounding
    clearance=reach
    if not ring(ids,x,y,owner,pad+reach):
        lo,hi=max(0.,pad-halo),pad+reach
        if not ring(ids,x,y,owner,lo):return (0.,0.)
        for _ in range(5):
            mid=(lo+hi)*.5
            if ring(ids,x,y,owner,mid):lo=mid
            else:hi=mid
        clearance=lo-pad
    b=min(outer,clearance)
    h=max(rounding-abs(disk-b),0.)/rounding
    d=min(disk,b)-.25*rounding*h*h
    solid=smooth(0.,aa,d)
    wall=smooth(0.,max(aa,min(halo,pad+aa)),clearance+pad)*smooth(0.,max(aa,min(halo,pad+aa)),outer+pad)
    glow=.24*(1-smooth(0.,max(halo,1e-4),max(0.,-d)))*wall if halo>0 else 0.
    return solid,(1-solid)*glow


def alpha(ids,sites,x,y,core,radius,pad,ss=1):
    return optical_alpha(ids,sites,x,y,core,radius,pad,ss)[0]

def exact_clearance(sites, radius, owner, x,y):
    sx,sy=sites[owner-1]; da=(x-sx)**2+(y-sy)**2
    d=radius-math.sqrt(da)
    for i,(tx,ty) in enumerate(sites):
        if i==owner-1: continue
        length=math.hypot(tx-sx,ty-sy)
        if length>1e-9:
            d=min(d, ((x-tx)**2+(y-ty)**2-da)/(2*length))
    return d


def fixture(sites, radius, core, pad, w=128,h=128,ss=1):
    ids=raster(sites,radius,w,h)
    counts=[0]*len(sites); minimum=1e9; translucent=0
    # Skip the viewport crop: GPU clamps off-screen probes by design.
    guard=math.ceil((pad+2.85*ss+.75)*1.0823922)+1
    for y in range(guard,h-guard):
        for x in range(guard,w-guard):
            a=alpha(ids,sites,x+.5,y+.5,core,radius,pad,ss)
            if a<=0: continue
            owner=ids[y][x]; assert owner
            sx,sy=sites[owner-1]
            assert math.hypot(x+.5-sx,y+.5-sy)<=core+1e-8
            clearance=exact_clearance(sites,radius,owner,x+.5,y+.5)
            minimum=min(minimum,clearance)
            assert clearance>=pad-1e-6,(clearance,pad,sites,x,y)
            counts[owner-1]+=1
            translucent+=a<.999
    return counts,minimum,translucent


def main():
    assert margin(10,.18)==0
    assert margin(20,.18)<margin(26,.18)
    assert abs(margin(100,.18)-8.775)<1e-9
    assert margin(100,.18,2)==2*margin(100,.18)
    pair=[(50.,64.),(78.,64.)]; pad=margin(100,.18)
    ids=raster(pair,48,128,128)
    assert alpha(ids,pair,63.5,64.5,30,48,pad)==0
    assert alpha(ids,pair,64.5,64.5,30,48,pad)==0
    assert alpha(ids,pair,44.5,64.5,30,48,pad)>.99
    assert alpha(ids,pair,83.5,64.5,30,48,pad)>.99
    counts,minimum,aa=fixture(pair,48,30,pad)
    assert min(counts)>100 and aa>0
    # Three cells, oblique contacts and translations across the raster grid.
    # No alpha may reach the requested inset boundary in the exact geometry.
    rng=random.Random(51)
    scenes=0; min_slack=1e9
    for k in range(12):
        t=k*math.pi/12
        sites=[(64+math.cos(t+i*2*math.pi/3)*17+rng.random(),64+math.sin(t+i*2*math.pi/3)*17+rng.random()) for i in range(3)]
        counts,d,aa=fixture(sites,42,27,pad)
        assert min(counts)>40 and aa>0
        min_slack=min(min_slack,d-pad); scenes+=1
    # Exterior radius also constrains a core, even if the radius cap is smaller.
    ids=raster([(64.,64.)],22,128,128)
    assert alpha(ids,[(64.,64.)],80.5,64.5,30,22,pad)==0
    assert alpha(ids,[(64.,64.)],64.5,64.5,30,22,pad)>.99
    # 2x internal supersampling uses twice the output margin.
    counts,_,aa=fixture([(90.,120.),(150.,120.)],80,50,2*pad,240,240,2)
    assert min(counts)>100 and aa>0
    # The inset cannot consume a fixed fraction of an already tiny core.
    for fp in range(10,35):
        for cr in (1.,2.,4.,.42*fp):
            assert margin(fp,.95,core=cr)<=.20*cr
    # Halo and core share the same ownership/rounded intersection; neither
    # spills into void or another owner's region. Exterior halo fades to zero.
    sites=[(42.,48.),(65.,48.)];radius=28.;cr=20.;pad=3.;halo=8.
    ids=raster(sites,radius,108,96)
    glow_count=0
    for y in range(96):
        for x in range(108):
            solid,glow=optical_alpha(ids,sites,x+.5,y+.5,cr,radius,pad,halo=halo)
            if not ids[y][x]:assert solid==glow==0
            if solid:assert exact_clearance(sites,radius,ids[y][x],x+.5,y+.5)>=pad-1e-6
            assert 0<=glow<=.24+1e-8
            glow_count+=glow>0
    assert glow_count>100
    assert sum(optical_alpha(ids,sites,53.5,48.5,cr,radius,pad,halo=halo))<.18
    print(f'core inset reference: pair, exterior, {scenes} rotated/translated junctions and 2x supersampling passed; minimum junction margin slack {min_slack:.3f} px')

if __name__=='__main__': main()
