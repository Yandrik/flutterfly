"""Focused morphology measurements on real headless samples. No cell fitness.
Candidates are spatial proxies, never a claim of membrane or adhesion.
"""
from collections import defaultdict, deque
import math


def pairs(points, grid, radius=1.5):
    # Index by field bin; stable identity is (slot,birth tick).
    bins=defaultdict(list)
    for slot,born,x,y,*_ in points:
        bins[(math.floor(x)%grid,math.floor(y)%grid)].append(((slot,born),x,y))
    result=set(); reach=math.ceil(radius)
    half=grid/2; r2=radius*radius
    for (bx,by),items in bins.items():
        home=(bx,by)
        neighbors={((bx+dx)%grid,(by+dy)%grid) for dx in range(-reach,reach+1) for dy in range(-reach,reach+1)}
        for b in neighbors:
            if b<home or b not in bins:continue
            other_items=bins[b]
            for i,(key,x,y) in enumerate(items):
                start=i+1 if b==home else 0
                for j in range(start,len(other_items)):
                    other,xx,yy=other_items[j]
                    if key==other:continue
                    # Preserve original arithmetic direction (identity order),
                    # including exact radius-boundary floating point behavior.
                    if key<other:
                        dx=(xx-x+half)%grid-half;dy=(yy-y+half)%grid-half
                    else:
                        dx=(x-xx+half)%grid-half;dy=(y-yy+half)%grid-half
                    if dx*dx+dy*dy<=r2:result.add((key,other) if key<other else (other,key))
    return result


def cavities(points,grid):
    # Raw occupancy, four-connected empty space, periodic topology. A wrapping
    # empty component is not an enclosed lumen. Do not count tiny pixel holes.
    rim_cells=defaultdict(set)
    for p in points:rim_cells[(math.floor(p[2])%grid,math.floor(p[3])%grid)].add((p[0],p[1]))
    occupied=set(rim_cells)
    seen=set(); result=[]
    for y in range(grid):
        for x in range(grid):
            start=(x,y)
            if start in occupied or start in seen:continue
            lift={start:(x,y)};q=deque([start]);seen.add(start);wrap=False;rim=set()
            while q:
                u=q.popleft();ux,uy=lift[u]
                for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                    v=((u[0]+dx)%grid,(u[1]+dy)%grid);lv=(ux+dx,uy+dy)
                    if v in occupied:rim.add(v);continue
                    if v in lift:
                        if lift[v]!=lv:wrap=True
                    else:lift[v]=lv;seen.add(v);q.append(v)
            if not wrap and 4<=len(lift)<=grid*grid//8 and len(rim)>=8:
                result.append({'area':len(lift),'rim_bins':len(rim),'bins':set(lift),'rim_ids':set().union(*(rim_cells[b] for b in rim))})
    return result


def mixed_density_profile(points,grid):
    """Coexisting background and rare dense groups, not an organism classifier.

    Count in ~2-unit bins; find 4-connected supra-Poisson-threshold regions.
    Background occupancy is measured only outside qualifying dense groups.
    Uniform null controls population count and grid, not external hotspots.
    """
    m=max(4,grid//2);n=len(points);counts=[0]*(m*m)
    for p in points:
        x=int(p[2]%grid*m/grid);y=int(p[3]%grid*m/grid);counts[y*m+x]+=1
    mean=n/(m*m);threshold=max(3,math.ceil(mean+2*math.sqrt(mean)))
    seen=set();dense=set();largest=0
    for i,v in enumerate(counts):
        if v<threshold or i in seen:continue
        group=[i];seen.add(i)
        for j in group:
            x,y=j%m,j//m
            for k in (y*m+(x+1)%m,y*m+(x-1)%m,((y+1)%m)*m+x,((y-1)%m)*m+x):
                if k not in seen and counts[k]>=threshold:seen.add(k);group.append(k)
        mass=sum(counts[j] for j in group)
        if len(group)>=2 and mass>=12:dense.update(group);largest=max(largest,mass)
    fraction=sum(counts[j] for j in dense)/max(1,n)
    background=sum(v>0 and j not in dense for j,v in enumerate(counts))/max(1,len(counts)-len(dense))
    # A clump in an empty world and a featureless uniform soup both score low.
    # The score is only a heuristic for deciding which worlds to inspect.
    mixed=math.sqrt(background*fraction*(1-fraction))
    vm=max(1,grid//4)
    occupied={(int(p[2]%grid*vm/grid),int(p[3]%grid*vm/grid)) for p in points}
    void_fraction=1-len(occupied)/(vm*vm)
    void_null=(1-1/(vm*vm))**n if n else 1.
    return dict(background_coverage=background,dense_fraction=fraction,largest_dense_group=largest,mixed_score=mixed,void_fraction_4=void_fraction,uniform_void_fraction_4=void_null)


def measure(samples,grid):
    previous=None;prev_holes=[];retention=[];survival=[];durable=[];velocity_alignment=[];hole_counts=[];hole_areas=[];persistent=0;matched_steps=0;last_tick=None;intervals=[];profiles=[];rim_span=0;rim_matches=0;rim_track=[]
    for sample in samples:
        pts=sample.get('morphology_points')
        if pts is None or (last_tick is not None and sample['tick']<=last_tick):continue
        if last_tick is not None:intervals.append(sample['tick']-last_tick)
        last_tick=sample['tick']; ids={(p[0],p[1]) for p in pts}; edges=pairs(pts,grid); holes=cavities(pts,grid)
        # Local velocity correlation is measured only for real nearby pairs with
        # two nonzero velocities. Old position-only samples remain supported.
        velocities={(p[0],p[1]):(p[4],p[5]) for p in pts if len(p)>=6}
        dot_sum=0.;dot_n=0
        for a,b in edges:
            if a not in velocities or b not in velocities:continue
            ax,ay=velocities[a];bx,by=velocities[b];den=math.hypot(ax,ay)*math.hypot(bx,by)
            if den>1e-8:dot_sum+=max(-1.,min(1.,(ax*bx+ay*by)/den));dot_n+=1
        if dot_n:velocity_alignment.append(dot_sum/dot_n)
        profiles.append(mixed_density_profile(pts,grid));hole_counts.append(len(holes));hole_areas.append(sum(h['area'] for h in holes))
        if previous is not None:
            old,old_ids=previous
            eligible={p for p in old if p[0] in ids and p[1] in ids}
            if eligible:retention.append(len(eligible&edges)/len(eligible))
            if old:
                survival.append(len(eligible)/len(old))
                durable.append(len(old&edges)/len(old))
            if prev_holes or holes:matched_steps+=1
            # Stationary/overlapping voids only; a moving lumen may not match.
            if any(len(a['bins']&b['bins'])/len(a['bins']|b['bins'])>=.3 for a in prev_holes for b in holes):persistent+=1
        # Match moving cavities by membership of their actual surrounding cells, not the screen position.
        candidates=[]
        for j,h in enumerate(holes):
            for k,old_h in enumerate(rim_track):
                shared=len(h['rim_ids'] & old_h['rim_ids']);union=len(h['rim_ids'] | old_h['rim_ids'])
                if shared>=4 and union and shared/union>=.25:candidates.append((shared/union,j,k))
        used_j=set();used_k=set();next_track=[]
        for h in holes:next_track.append({'rim_ids':h['rim_ids'],'start':sample['tick']})
        for _,j,k in sorted(candidates,reverse=True):
            if j in used_j or k in used_k:continue
            used_j.add(j);used_k.add(k);next_track[j]['start']=rim_track[k]['start'];rim_matches+=1
            rim_span=max(rim_span,sample['tick']-next_track[j]['start'])
        rim_track=next_track
        previous=(edges,ids);prev_holes=holes
    n=len(hole_counts)
    return {'morph_samples':n,'sample_interval_min':min(intervals,default=0),'sample_interval_max':max(intervals,default=0),
            'neighbor_retention':sum(retention)/len(retention) if retention else None,'neighbor_intervals':len(retention),
            'neighbor_pair_survival':sum(survival)/len(survival) if survival else None,
            'neighbor_retention_all':sum(durable)/len(durable) if durable else None,
            'local_velocity_alignment':sum(velocity_alignment)/len(velocity_alignment) if velocity_alignment else None,
            'cavity_fraction':sum(v>0 for v in hole_counts)/n if n else None,'max_cavities':max(hole_counts,default=0),
            'max_cavity_area':max(hole_areas,default=0),'overlap_intervals':persistent,'cavity_intervals':matched_steps,
            'max_rim_track_span':rim_span,'rim_track_matches':rim_matches,
            'mean_background_coverage':sum(p['background_coverage'] for p in profiles)/n if n else None,
            'mean_dense_fraction':sum(p['dense_fraction'] for p in profiles)/n if n else None,
            'peak_largest_dense_group':max((p['largest_dense_group'] for p in profiles),default=0),
            'mean_mixed_score':sum(p['mixed_score'] for p in profiles)/n if n else None}
