"""Native exactness gates; no GPU claims until run. Temporary output only."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,benchmark
from config import ENERGY_SELECTION
NEW_KEYS=('food_particles','predation','food_spawn_permille','food_energy','food_decay','food_efficiency_percent','predation_ratio_percent','predation_efficiency_percent')
def run(exe,c,adapter,folder,old=False):
    folder.mkdir();out=folder/'out';out.mkdir();(out/'view.settings').write_text('0 0')
    cp=folder/'world.flcp';args=launch.engine_args(str(exe),c,[adapter]*(1 if c['experiment_mode']==1 else 3),out)
    if old:
        for k in NEW_KEYS:
            j=args.index('--'+k.replace('_','-'));del args[j:j+2]
    with (folder/'run.log').open('wb') as f:subprocess.run(args+['--hash-genomes','--final-only-files','--checkpoint',str(cp)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
    frame=json.loads((out/'latest.json').read_text());assert frame['tick']==c['ticks']
    if c['experiment_mode']!=1:assert frame['control_matches_twin'] and frame['genomes_match_at_final']
    return dict(raw=benchmark.checkpoint_payload(cp,c),hashes=[w['state_hash'] for w in frame['worlds']],genome=frame['final_genome_hash'],totals=[{k:w.get(k,0) for k in ('population','births','deaths','food_energy','kills','grazes')} for w in frame['worlds']])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',type=Path,required=True);p.add_argument('--baseline',type=Path,help='Optional v0.37.1 binary, only for disabled cross-build payload comparison');p.add_argument('--adapter',type=int,default=0);p.add_argument('--ticks',type=int,default=128);a=p.parse_args();exe=a.engine.resolve(strict=True)
    found=launch.parse_adapters(subprocess.check_output([str(exe),'--list-adapters'],text=True))
    c,_=launch.validate(ENERGY_SELECTION|dict(grid=24,initial=129,capacity=257,genome_groups=4,seed=42,experiment_mode=1,perturb='none',ticks=a.ticks,every=a.ticks,intervention_tick=0,slot=0,adapters=str(a.adapter)),found)
    results={}
    with tempfile.TemporaryDirectory(prefix='flutter-feeding-') as td:
        r=Path(td)
        off=run(exe,c,a.adapter,r/'off');results['disabled']=off
        if a.baseline:
            prev=run(a.baseline.resolve(strict=True),c,a.adapter,r/'baseline',True);assert off==prev,(off,prev);results['disabled_cross_build_exact']=True
        for label,f,pred in [('food',1,0),('predation',0,1),('both',1,1)]:
            conf=c|dict(food_particles=f,predation=pred,food_spawn_permille=50)
            result=run(exe,conf,a.adapter,r/label);other=run(exe,conf,a.adapter,r/(label+'-repeat'));assert result==other,(result,other)
            payload=benchmark.checkpoint_check(exe,a.adapter,conf,r/(label+'-continuation'),argparse.Namespace(worlds=1,timeout=600,compact_verified=True))
            assert result['raw']==payload
            abc=run(exe,conf|dict(experiment_mode=0),a.adapter,r/(label+'-abc'));assert abc['hashes'][0]==abc['hashes'][2]
            results[label]=dict(repeat_exact=True,checkpoint_exact=True,twin_exact=True,signature=result)
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
