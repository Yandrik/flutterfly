"""Reproducible throughput comparison; matched worlds on one adapter, no browser."""
import argparse, csv, json, statistics, subprocess, time
from datetime import datetime
from pathlib import Path
import launch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,default=launch.ROOT/'target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe')
    p.add_argument('--adapter',default='auto');p.add_argument('--ticks',type=int,default=4000)
    p.add_argument('--every',type=int,default=200);p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--grid',type=int,default=64);p.add_argument('--initial',type=int,default=1536);p.add_argument('--capacity',type=int,default=3072)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--hz',type=int,default=20);p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--worlds',type=int,choices=(1,3),default=3);p.add_argument('--output',type=Path);p.add_argument('--hidden-size',type=int,choices=(8,16,32,64),default=16)
    a=p.parse_args()
    if not (1<=a.repeat<=20 and 1<=a.hz<=30 and a.timeout>0 and a.every>0 and a.ticks>=a.every):p.error('Invalid repeat, Hz, timeout or sample interval.')
    engine=str(a.engine.resolve(strict=True))
    listing=subprocess.run([engine,'--list-adapters'],capture_output=True,text=True,check=True)
    found=launch.parse_adapters(listing.stdout+'\n'+listing.stderr)
    adapter=launch.choose_adapters(found,None if a.adapter=='auto' else ','.join([a.adapter]*3))[0]
    c=launch.TEMPLATE|dict(hidden_size=a.hidden_size,grid=a.grid,initial=a.initial,capacity=a.capacity,seed=a.seed,ticks=a.ticks,every=a.every,perturb='none',intervention_tick=0,slot=0,target_mode=0,adapters=f'{adapter},{adapter},{adapter}')
    c,_=launch.validate(c,found)
    root=(a.output or launch.ROOT/'benchmarks'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve();root.mkdir(parents=True)
    (root/'config.json').write_text(json.dumps(c,indent=2));(root/'adapter.txt').write_text(found[adapter][2])
    rows=[];modes=('headless','legacy-live','packed-live','packed-stream','ungrouped-live','legacy-submit') if a.worlds==3 else ('headless','legacy-live','packed-live','packed-stream')
    for repeat in range(a.repeat):
        # Rotate order to partially mitigate warmup/thermal drift.
        for mode in modes[repeat%len(modes):]+modes[:repeat%len(modes)]:
            folder=root/f'{repeat+1:02d}-{mode}';folder.mkdir();out=folder/'out';out.mkdir()
            if mode!='headless':(out/'view.settings').write_text(f'{a.hz} 0')
            args=launch.engine_args(engine,c,[adapter]*a.worlds,out)+['--hash-genomes']
            if mode=='legacy-live':args.append('--legacy-live-readback')
            if mode=='legacy-submit':args.append('--legacy-submit')
            if mode=='ungrouped-live':args.append('--ungrouped-live')
            row={'hidden_size':a.hidden_size,'neural_parameters':a.hidden_size*(51+a.hidden_size+1)+18*(a.hidden_size+1),'repeat':repeat+1,'mode':mode,'status':'failed','state_hash':'','genome_hash':'','tick_submissions':None,'live_readback_groups_per_sample':None,'frame_file_bytes':None,'stream_bytes':None,'analysis_mean_ms':None,'ticks_per_second':None,'wall_seconds':None,'live_samples':None,'live_seconds':None,'live_mean_ms':None,'error':''}
            start=time.monotonic();stream=None
            try:
                if mode in ('packed-stream','legacy-submit','ungrouped-live'):
                    stream=launch.FrameStream();args+=['--stream-port',str(stream.port)]
                with (folder/'simulation.log').open('wb') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=a.timeout,env=(launch.os.environ|{'FLUTTER_STREAM_TOKEN':stream.token}) if stream else None)
                if stream:stream.close()
                frame=json.loads(stream.get(1)[1] if stream else (out/'latest.json').read_bytes());perf=json.loads((out/'performance.json').read_text());assert frame['tick']==a.ticks;assert a.worlds==1 or (frame['control_matches_twin'] is True and frame['genomes_match_at_final'] is True);assert frame.get('final_genome_hash')
                samples=perf['counts'][2];live=perf['cpu_wall_stage_seconds']['live_pack_read_and_publish']
                row.update(status='complete',state_hash=frame['worlds'][0]['state_hash'],genome_hash=frame['final_genome_hash'],tick_submissions=perf['tick_submissions'],live_readback_groups_per_sample=perf.get('live_readback_groups_per_sample'),frame_file_bytes=perf['frame_file_bytes_attempted'],stream_bytes=perf['stream_bytes'],analysis_mean_ms=1000*(perf['cpu_wall_stage_seconds']['analytics_read_and_decode']+perf['analysis_encode_publish_seconds'])/max(1,perf['counts'][1]),ticks_per_second=a.ticks/perf['wall_seconds'],wall_seconds=perf['wall_seconds'],live_samples=samples,live_seconds=live,live_mean_ms=live*1000/samples if samples else None)
            except Exception as e:row['error']=str(e)
            finally:
                if stream:stream.close()
            row['process_wall_seconds']=time.monotonic()-start;rows.append(row)
            print(f'{mode}: {row["status"]} · {row["ticks_per_second"]} ticks/s',flush=True)
            with (root/'results.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
    complete=[r for r in rows if r['status']=='complete']; hashes={(r['state_hash'],r['genome_hash']) for r in complete}
    result={'all_complete':len(complete)==len(rows),'compared_state_hash_match':len(hashes)==1 and len(complete)==len(rows),'median_ticks_per_second':{mode:statistics.median([r['ticks_per_second'] for r in complete if r['mode']==mode]) if any(r['mode']==mode for r in complete) else None for mode in modes},'notes':'Same seed, adapter, parameters and analysis interval. Live arms use binary publication; legacy copies full records first; packed-stream uses memory instead of file publication. All use exact tick cadence. Headless comparison includes no browser. State hash covers cells and fields; final genome hash covers all A weights. Three-world mode also checks exact A/B/C genome equality and compares grouped vs per-world tick submissions and isolates grouped vs per-world packed live readback. Stage times are CPU wall intervals, not GPU timestamps.'}
    (root/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('Results:',root)
    if not result['all_complete'] or not result['compared_state_hash_match']:raise SystemExit(2)

if __name__=='__main__':main()
