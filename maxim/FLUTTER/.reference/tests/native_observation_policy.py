"""Same-build simulation isolation checks across observation and image modes.
Compares final state, lifecycle, genome hash and optional raw FLCP01 payloads for
periodic detail, on-demand detail, and actual forced native RGBA/JPEG rendering.
No benchmark-side recording flag; only view.settings, the backend status marker,
and optional checkpoints are expected on disk. Prints JSON without an archive.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import launch, benchmark, analysis_wire

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--grid',type=int)
    p.add_argument('--ticks',type=int,default=256)
    p.add_argument('--every',type=int,default=32)
    p.add_argument('--adapter',type=int,default=0)
    p.add_argument('--worlds',type=int,choices=(1,3),default=1)
    p.add_argument('--checkpoint-check',action='store_true')
    p.add_argument('--repeat',type=int,default=2)
    a=p.parse_args()
    if a.ticks<2 or not 1<=a.every<=a.ticks or not 1<=a.repeat<=20:p.error('Invalid timing')
    exe=a.engine.resolve(strict=True)
    found=launch.parse_adapters(subprocess.check_output([str(exe),'--list-adapters'],text=True))
    cfg=benchmark.resolve_config(argparse.Namespace(config=a.config,grid=a.grid if a.grid is not None else (None if a.config else 64),initial=None,capacity=None,seed=None,hidden_size=None,ticks=a.ticks,every=a.every,worlds=a.worlds),found,a.adapter)
    rows=[];reference=None;raw_reference=None
    modes=('periodic','on-demand','native-rgba','native-jpeg')
    for rep in range(a.repeat):
        order=modes if rep%2==0 else tuple(reversed(modes))
        for mode in order:
            with tempfile.TemporaryDirectory(prefix='flutter-policy-') as td:
                out=Path(td);(out/'view.settings').write_text('20 0',encoding='ascii')
                stream=launch.FrameStream();start=time.monotonic()
                try:
                    cmd=launch.engine_args(str(exe),cfg,[a.adapter]*a.worlds,out)+['--stream-port',str(stream.port),'--analysis-min-ms','0','--hash-genomes','--no-report-file']
                    if mode=='on-demand':cmd+=['--analysis-on-demand']
                    if mode.startswith('native-'):
                        cmd+=['--native-observation','--native-force','--native-width','160','--native-height','120',
                              '--native-fps','30','--native-format',mode.removeprefix('native-')]
                    if a.checkpoint_check:cmd+=['--checkpoint',str(out/'world.flcp')]
                    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=os.environ|{'FLUTTER_STREAM_TOKEN':stream.token},timeout=600)
                    if result.returncode:raise RuntimeError(result.stdout[-6000:].decode(errors='replace'))
                finally:stream.close()
                packet=stream.get(1)[1]
                if stream.error or not packet:raise ValueError(stream.error or 'Missing final detail')
                f=analysis_wire.decode(packet);world_rows=f['worlds']
                if f['tick']!=a.ticks or len(world_rows)!=a.worlds or not f.get('final_genome_hash'):
                    raise AssertionError((mode,'unexpected final frame',f.get('tick'),len(world_rows),bool(f.get('final_genome_hash'))))
                assert all(w.get('state_hash') for w in world_rows)
                if a.worlds==3:
                    assert f.get('control_matches_twin') is True and f.get('genomes_match_at_final') is True
                    assert len({w['state_hash'] for w in world_rows})==1
                signature=[[w[k] for k in ('state_hash','population','births','deaths','immigrants')] for w in world_rows]+[f['final_genome_hash']]
                if reference is None:reference=signature
                assert signature==reference,(mode,signature,reference)
                if a.checkpoint_check:
                    raw=benchmark.checkpoint_payload(out/'world.flcp',cfg)
                    if raw_reference is None:raw_reference=raw
                    assert raw==raw_reference,(mode,raw,raw_reference)
                stats=stream.stats()
                expected=(1 if mode.startswith('native-') else
                          2 if mode=='on-demand' and a.worlds==1 else
                          len(set([0,a.ticks,*range(0,a.ticks+1,a.every)])))
                assert stats['counts'][1]==expected,(mode,stats,expected)
                if mode.startswith('native-'):
                    assert stats['counts'][6]>0 and set(stream.native_frames)==set(range(a.worlds)),(mode,stats,stream.native_frames.keys())
                allowed={'view.settings','native.backend'}
                if a.checkpoint_check:allowed.add('world.flcp')
                assert {x.name for x in out.iterdir()}==allowed, list(out.iterdir())
                rows.append(dict(mode=mode,repeat=rep,tps=f['wall_ticks_per_second'],process_seconds=time.monotonic()-start,stream=stats,signature=signature,raw_checkpoint_equal=a.checkpoint_check))
    print(json.dumps(dict(config=cfg,results=rows,exact_final_match=True),indent=2))
if __name__=='__main__':main()
