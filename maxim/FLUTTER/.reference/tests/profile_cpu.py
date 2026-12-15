"""Portable CPU-only measurements against the 0.15 algorithms, not GPU timings."""
import argparse, json, math, random, statistics, sys, tempfile, time, tracemalloc
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import discover, morphology_study


def previous_pairs(points,grid,radius=1.5):
    bins=defaultdict(list)
    for slot,born,x,y,*_ in points:
        bins[(math.floor(x)%grid,math.floor(y)%grid)].append(((slot,born),x,y))
    result=set();reach=math.ceil(radius)
    for (bx,by),items in bins.items():
        neighbors={((bx+dx)%grid,(by+dy)%grid) for dx in range(-reach,reach+1) for dy in range(-reach,reach+1)}
        for key,x,y in items:
            for b in neighbors:
                for other,xx,yy in bins.get(b,()):
                    if key>=other:continue
                    dx=(xx-x+grid/2)%grid-grid/2;dy=(yy-y+grid/2)%grid-grid/2
                    if dx*dx+dy*dy<=radius*radius:result.add((key,other))
    return result


def previous_records(path):
    out=[]
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if isinstance(r,dict) and 'tick' in r:out.append(r)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cells',type=int,default=8192);p.add_argument('--grid',type=int,default=128);p.add_argument('--samples',type=int,default=32);p.add_argument('--repeat',type=int,default=3);a=p.parse_args()
    rng=random.Random(42);pts=[(i,0,rng.random()*a.grid,rng.random()*a.grid,.01,.02) for i in range(a.cells)]
    assert previous_pairs(pts,a.grid)==morphology_study.pairs(pts,a.grid)
    def median(fn):
        times=[]
        for _ in range(a.repeat):t=time.perf_counter();fn();times.append(time.perf_counter()-t)
        return statistics.median(times)
    timings={k:median(lambda:fn(pts,a.grid)) for k,fn in [('v15',previous_pairs),('v16',morphology_study.pairs)]}
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'samples.jsonl'
        with path.open('w') as f:
            for i in range(a.samples):f.write(json.dumps(dict(tick=i*100,population=[a.cells],morphology_points=pts))+'\n')
        mem={}
        for name,fn in [('v15',previous_records),('v16',discover.read_records)]:
            tracemalloc.start();t=time.perf_counter();data=fn(path);dt=time.perf_counter()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();mem[name]=dict(peak_mib=peak/1048576,parse_seconds=dt);del data
    print(json.dumps(dict(cells=a.cells,grid=a.grid,samples=a.samples,repeat=a.repeat,pair_set_equal=True,pair_seconds=timings,log_parsing=mem,notes='Synthetic uniform population; peak Python allocation measured for scoring-log parse only. v16 streams a second pass for morphology, which is not included in these memory/time numbers. Not GPU or end-to-end throughput.'),indent=2))
if __name__=='__main__':main()
