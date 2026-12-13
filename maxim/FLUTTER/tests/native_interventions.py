"""Cross-engine Vulkan intervention and full analysis comparison on small worlds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import launch
import benchmark


def compare(engine, adapter, config, folder):
    out=folder/'out'
    out.mkdir(parents=True)
    (out/'view.settings').write_text('0 0')
    args=launch.engine_args(str(engine),config,[adapter]*3,out)
    args+=['--hash-genomes','--final-only-files','--checkpoint',str(folder/'a.flcp')]
    log=folder/'simulation.log'
    with log.open('wb') as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
    frame=launch.read_frame(out)
    assert frame['tick']==config['ticks']
    assert frame['intervention']['status']=='applied'
    assert frame['control_matches_twin'] and frame['genomes_match_at_final']
    trace=benchmark.trace_from_log(log)
    assert [r['tick'] for r in trace]==list(range(config['ticks']+1))
    assert all(r['hashes'][0]==r['hashes'][2] for r in trace)
    assert frame['trace']['ab_genomes_equal_final'] is False
    return dict(trace=trace,intervention=frame['intervention'],
                worlds=hashlib.sha256(json.dumps(frame['worlds'],sort_keys=True).encode()).hexdigest(),
                payload=benchmark.checkpoint_payload(folder/'a.flcp',config))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--adapter',type=int,default=0)
    args=parser.parse_args()
    engines=[p.resolve(strict=True) for p in (args.engine,args.candidate)]
    found=launch.parse_adapters(subprocess.check_output([engines[0],'--list-adapters'],text=True))
    result=dict(engines=[benchmark.sha(p) for p in engines],cases=[])
    with tempfile.TemporaryDirectory(dir=ROOT/'target') as d:
        for mode,scope,slot in [(0,0,31),(0,0,32),(1,0,1),(1,2,1),(1,3,0)]:
            config=launch.DEFAULT|launch.REFERENCE_TEMPLATE|dict(grid=24,capacity=129,initial=95,
                ticks=4,every=1,experiment_mode=0,controller_mode=mode,genome_groups=4,
                perturb='weight',target_mode=scope,slot=slot,intervention_tick=0,delta=0.1,
                weight_index=8576,adapters=','.join([str(args.adapter)]*3))
            config,_=launch.validate(config,found)
            pair=[compare(e,args.adapter,config,Path(d)/str(len(result['cases']))/str(i))
                  for i,e in enumerate(engines)]
            assert pair[0]==pair[1],(mode,scope,slot,pair)
            result['cases'].append(dict(config=config,match=True,signature=pair[0]))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
