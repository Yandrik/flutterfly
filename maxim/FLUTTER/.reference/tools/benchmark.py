"""Matched native GPU benchmarks. No physics changes, no automatic GPU selection beyond existing policy."""
import argparse, csv, hashlib, json, math, platform, statistics, subprocess, time
from datetime import datetime
from pathlib import Path
import launch
import analysis_wire
from config import PEER_DEVELOPMENT

MODES = {'headless': [], 'batch4':['--batch','4'], 'batch8':['--batch','8'], 'batch16':['--batch','16'], 'live': [], 'profile': ['--gpu-profile'],
         'full-layout': ['--full-cell-layout'], 'legacy-live': ['--legacy-live-readback'],
         'packed-stream': [], 'ungrouped-live': ['--ungrouped-live'], 'legacy-submit': ['--legacy-submit']}
LIVE = {'live','legacy-live','packed-stream','ungrouped-live','legacy-submit'}
STREAM = {'packed-stream','ungrouped-live','legacy-submit'}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def resolve_config(a,found,adapter):
    if a.config:
        raw=json.loads(a.config.read_text(encoding='utf-8-sig'))
        if not isinstance(raw,dict):raise ValueError('Expected JSON configuration object')
        if raw.get('format')=='flutter-setup':
            if raw.get('version')!=1: raise ValueError('Unsupported setup format')
            raw=raw['config']
        if not isinstance(raw,dict):raise ValueError('Expected JSON configuration object')
        raw={k:v for k,v in raw.items() if k!='resolved_adapters'}
        c=launch.DEFAULT|raw
    else: c=launch.DEFAULT|PEER_DEVELOPMENT
    # Geometry scale follows the existing setup density, not the legacy benchmark.
    if a.grid is not None:
        ratio=(a.grid/c['grid'])**2
        c.update(grid=a.grid,initial=max(1,round(c['initial']*ratio)),capacity=max(1,round(c['capacity']*ratio)))
    for k in ('initial','capacity','seed','hidden_size'):
        if getattr(a,k) is not None: c[k]=getattr(a,k)
    c.update(ticks=a.ticks,every=a.every,experiment_mode=1 if a.worlds==1 else 0,
             perturb='none',intervention_tick=0,slot=0,target_mode=0,record_snapshots=False,
             adapters=','.join([str(adapter)]*3))
    c,_=launch.validate(c,found)
    return c

def trace_from_log(path):
    trace=[]
    with path.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            if not line.startswith('{'): continue
            try:r=json.loads(line)
            except ValueError: continue
            if 'tick' in r and 'hashes' in r:
                trace.append({k:r.get(k) for k in ('tick','hashes','population','births','deaths','immigrants')})
    return trace

def verify(frame,perf,trace,c,worlds):
    if frame.get('tick')!=c['ticks'] or len(frame.get('worlds',[]))!=worlds: raise ValueError('Incorrect final tick/world count')
    if worlds==3 and (frame.get('control_matches_twin') is not True or frame.get('genomes_match_at_final') is not True): raise ValueError('A/C or genome equality failed')
    hashes=[w.get('state_hash') for w in frame['worlds']]
    if not all(hashes) or (worlds==3 and len(set(hashes))!=1) or not frame.get('final_genome_hash'): raise ValueError('Missing hashes or no-op B mismatch')
    expected=sorted(set([0,c['ticks'],*range(0,c['ticks']+1,c['every'])]))
    if [r['tick'] for r in trace]!=expected: raise ValueError('Missing or unexpected canonical sample ticks')
    if trace[-1]['hashes']!=hashes or any(len(r['hashes'])!=worlds or (worlds==3 and len(set(r['hashes']))!=1) for r in trace): raise ValueError('Sampled no-op mismatch')
    tps=perf['wall_ticks_per_second']; seconds=perf['wall_seconds']
    if not (math.isfinite(tps) and tps>0 and math.isfinite(seconds) and seconds>0): raise ValueError('Invalid native throughput report')
    return {'state_hashes':hashes,'genome_hash':frame['final_genome_hash'],'trace':trace}

def arm(engine,adapter,c,mode,folder,a,extra=()):
    folder.mkdir();out=folder/'out';out.mkdir();log=folder/'simulation.log'
    (out/'view.settings').write_text(f'{a.hz if mode in LIVE else 0} 0',encoding='ascii')
    ids=[adapter]*a.worlds
    args=launch.engine_args(str(engine),c,ids,out)+['--hash-genomes','--final-only-files']+MODES[mode]+list(extra)
    if mode=='profile' and getattr(a,'profile_start',16)!=16:args+=['--profile-start-tick',str(a.profile_start)]
    # Record canonical metrics at identical ticks even for the socket modes.
    stream=None; start=time.monotonic()
    try:
        if mode in STREAM:
            stream=launch.FrameStream();args+=['--stream-port',str(stream.port),'--record-snapshots']
        dump(folder/'command.json',args)
        with log.open('wb') as f:
            subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=a.timeout,
                env=(launch.os.environ|{'FLUTTER_STREAM_TOKEN':stream.token}) if stream else None)
        process_wall=time.monotonic()-start
        frame=json.loads((out/'latest.json').read_text(encoding='utf-8'))
        perf=json.loads((out/'performance.json').read_text(encoding='utf-8'))
        if stream:
            stream.close()
            packet=stream.get(1)[1]
            if stream.error or not packet:
                raise ValueError(stream.error or 'Missing streamed analysis')
            decoded=analysis_wire.decode(packet)
            if decoded['tick']!=frame['tick'] or [w['state_hash'] for w in decoded['worlds']] != [w['state_hash'] for w in frame['worlds']]:
                raise ValueError('Stream/file state mismatch')
            dump(folder/'wire.json',dict(tick=decoded['tick'],bytes=len(packet),sha256=hashlib.sha256(packet).hexdigest()))
            stream=None
        signature=verify(frame,perf,trace_from_log(log),c,a.worlds)
        dump(folder/'canonical_trace.json',signature)
        stage=perf['cpu_wall_stage_seconds'];samples=perf['counts'][2]
        # Profile arm is separate from throughput measurement; GPU timestamp support is explicit.
        if mode=='profile' and not any(p['profile']['enabled'] and p['profile']['passes'] for p in perf['gpu_profile']):
            profile_status='unavailable'
        else: profile_status='captured' if mode=='profile' else 'not requested'
        pass_ms={k:v['mean_ms'] for gpu in perf['gpu_profile'] for k,v in gpu['profile'].get('passes',{}).items()} if a.worlds==1 and mode=='profile' else {}
        row=dict(process_wall_seconds=process_wall,propose_mean_ms=pass_ms.get('propose'),kernel_mean_ms=sum(pass_ms.values()) if pass_ms else None,status='complete',error='',ticks_per_second=perf['wall_ticks_per_second'],wall_seconds=perf['wall_seconds'],
                 gpu_buffer_bytes=perf['gpu_buffer_bytes'],gpu_staging_bytes=perf['gpu_staging_bytes_allocated'],
                 cell_bytes=perf['gpu_cell_record_bytes_per_slot'],live_bytes_per_slot=perf['live_bytes_per_slot'],
                 live_samples=samples,live_ms_p50=perf['live_readback_latency_ms_p50_p95_p99'][0],
                 live_samples_per_second=samples/perf['wall_seconds'],
                 observation_report_version=perf.get('observation_report_version',1),
                 live_publish_age_p95=perf.get('live_publish_age_ms_p50_p95_p99',[None,None,None])[1],
                 live_skipped_busy=perf.get('live_skipped_busy'),analysis_stream_bytes=perf.get('analysis_stream_bytes'),live_stream_bytes=perf.get('live_stream_bytes'),
                 live_cpu_ms=1000*stage['live_map_pack_and_publish']/samples if samples else None,
                 analysis_cpu_ms=1000*(stage['analytics_read_and_decode']+perf['analysis_encode_publish_seconds'])/max(1,perf['counts'][1]),
                 queue_backpressure_seconds=stage['queue_backpressure'],tick_submissions=perf['tick_submissions'],
                 state_hash=signature['state_hashes'][0],genome_hash=signature['genome_hash'],profile_status=profile_status,
                 analysis_json_bytes=perf['analysis_json_bytes'],analysis_binary_bytes=perf.get('analysis_binary_bytes',0),analysis_wire_format=perf.get('analysis_wire_format','JSON'),stream_bytes=perf['stream_bytes'],file_bytes=perf['frame_file_bytes_attempted'])
    except Exception as e:
        row=dict(status='failed',error=f'{type(e).__name__}: {e}');signature=None
    finally:
        if stream:stream.close()
    row['arm_wall_seconds']=time.monotonic()-start
    return row,signature

def summarize(rows,signatures,planned=None):
    baseline=next((sig for row,sig in zip(rows,signatures) if row['engine']=='baseline' and row['mode']=='headless' and sig is not None),None)
    for row,sig in zip(rows,signatures):
        row['exact_sample_match']=bool(baseline is not None and sig==baseline)
        if baseline and sig:
            row['first_different_sample']=next((x['tick'] for x,y in zip(baseline.get('trace',[]),sig.get('trace',[])) if x!=y),None)
    groups={}
    for row in rows:
        k=f"{row['engine']}/{row['mode']}";groups.setdefault(k,[]).append(row)
    stats={}
    if planned:
        for k in planned:groups.setdefault(k,[])
    for k,rs in groups.items():
        valid=[r for r in rs if r['status']=='complete'];ts=[r['ticks_per_second'] for r in valid]
        stats[k]={'completed':len(valid),'planned':planned[k] if planned else len(rs),'exact_sample_match':bool(rs) and all(r['exact_sample_match'] for r in rs),
                  'median_ticks_per_second':statistics.median(ts) if ts else None,'min_ticks_per_second':min(ts) if ts else None,'max_ticks_per_second':max(ts) if ts else None,
                  'gpu_buffer_bytes':valid[0]['gpu_buffer_bytes'] if valid else None,'profile_status':[r['profile_status'] for r in valid]}
        for field in ('tick_submissions','live_samples_per_second','live_publish_age_p95','live_skipped_busy','analysis_stream_bytes','live_stream_bytes','propose_mean_ms','kernel_mean_ms'):
            vals=[r[field] for r in valid if r.get(field) is not None]
            stats[k]['median_'+field]=statistics.median(vals) if vals else None
        stats[k]['observation_report_versions']=sorted({r.get('observation_report_version',1) for r in valid})
    for k,s in stats.items():
        ref=stats.get('baseline/'+k.split('/')[1],{}).get('median_ticks_per_second')
        s['relative_to_same_mode_baseline']=s['median_ticks_per_second']/ref if ref and s['median_ticks_per_second'] else None
        unbatched=stats.get(k.split('/')[0]+'/headless',{}).get('median_ticks_per_second')
        s['relative_to_unbatched_headless']=s['median_ticks_per_second']/unbatched if unbatched and s['median_ticks_per_second'] and k.split('/')[1] in ('headless','batch4','batch8','batch16') else None
        s['eligible_for_further_validation']=s['exact_sample_match'] and s['completed']==s['planned']
    finished=bool(rows) and (planned is None or len(rows)==sum(planned.values()))
    return {'all_complete':finished and all(r['status']=='complete' for r in rows),'all_sample_hashes_match':finished and all(r['exact_sample_match'] for r in rows),'groups':stats,
            'notes':'Exact sampled canonical state hashes, lifecycle counts, final genome hash; not proof at every unsampled tick. Profile mode is diagnostic, not an unbiased speed comparison. Native timing includes analytical sampling and output; process wall includes startup. Separate warmup processes do not remove in-run warmup. No candidate is auto-promoted.'}

def checkpoint_payload(path,c):
    """Hash raw canonical cells, committed native fields and weights, ignoring build-specific header."""
    h=c['hidden_size'];p=h*(51+h+1)+18*(h+1)+(17*h+24*(h+1)+832 if c['developmental_controller'] else 0)
    g=c['grid'];fields=g*g+((g//2)**2+(g//8)**2 if c['native_fields'] else 0)
    entries=c['genome_groups'] if c['controller_mode']==1 and c['genome_groups'] else c['capacity']
    lengths={'cells':392*c['capacity'],'fields':64*fields,'genomes':4*(p+4)*entries}
    if c.get('food_particles') or c.get('predation'):lengths['feeding']=4*(g*g+2*c['capacity'])
    head=path.stat().st_size-sum(lengths.values())-8
    if not 10<head<1_000_000:raise ValueError('Invalid checkpoint length')
    result={}
    with path.open('rb') as f:
        raw=f.read(head)
        if raw[:6]!=b'FLCP01':raise ValueError('Invalid checkpoint magic')
        json.loads(raw[10:]);result['tick']=int.from_bytes(raw[6:10],'little')
        for k,size in lengths.items():
            digest=hashlib.sha256();left=size
            while left:
                part=f.read(min(1024*1024,left))
                if not part:raise ValueError('Truncated checkpoint payload')
                digest.update(part);left-=len(part)
            result[k]=digest.hexdigest()
    return result

def checkpoint_check(engine,adapter,c,root,a):
    """Separate untimed validation; never compare incompatible build-specific headers."""
    if c['ticks']<2:raise ValueError('Checkpoint verification needs at least 2 ticks')
    root.mkdir();end=c['ticks'];mid=end//2
    whole=root/'direct.flcp';middle=root/'middle.flcp';restored=root/'restored.flcp'
    # Resume starts at a nonzero tick, so its trace schedule differs from a fresh run.
    # Use raw byte equality of the final checkpoint and exact final state/genome hashes.
    def go(label,stop,extra):
        folder=root/label;folder.mkdir();out=folder/'out';out.mkdir();(out/'view.settings').write_text('0 0')
        cfg=c|{'ticks':stop,'every':max(1,stop)}
        args=launch.engine_args(str(engine),cfg,[adapter]*a.worlds,out)+['--hash-genomes','--final-only-files',*map(str,extra)]
        dump(folder/'command.json',args)
        with (folder/'simulation.log').open('wb') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=a.timeout)
        frame=json.loads((out/'latest.json').read_text(encoding='utf-8'))
        if frame.get('tick')!=stop or len(frame['worlds'])!=a.worlds:raise ValueError('Checkpoint run ended unexpectedly')
        if a.worlds==3 and (frame['control_matches_twin'] is not True or frame['genomes_match_at_final'] is not True):raise ValueError('Checkpoint A/C mismatch')
        return [w['state_hash'] for w in frame['worlds']],frame['final_genome_hash']
    direct=go('direct',end,['--checkpoint',whole]);go('middle',mid,['--checkpoint',middle]);resume=go('restored',end,['--resume',middle,'--checkpoint',restored]);payload=checkpoint_payload(whole,c)
    if direct!=resume or sha(whole)!=sha(restored) or payload['tick']!=end:raise ValueError('Exact same-build checkpoint continuation failed')
    files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in (whole,middle,restored)}
    dump(root/'verified.json',dict(files=files,payload=payload,direct=direct,resume=resume))
    if getattr(a,'compact_verified',False):
        # Only the three files created inside this exclusive, new trial.
        for path in (whole,middle,restored):path.unlink()
    return payload

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,default=launch.ROOT/'target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe')
    p.add_argument('--compact-verified',action='store_true',help='Retain hashes instead of newly generated same-build verified checkpoint files')
    p.add_argument('--candidate',action='append',type=Path,default=[],help='Optional independently built candidate executable (repeatable)')
    p.add_argument('--config',type=Path,help='Named setup or plain config JSON')
    p.add_argument('--checkpoint-check',action='store_true',help='Untimed direct/split/resume and cross-binary canonical payload verification')
    p.add_argument('--adapter',default='auto');p.add_argument('--ticks',type=int,default=2000);p.add_argument('--every',type=int,default=200)
    p.add_argument('--repeat',type=int,default=3);p.add_argument('--warmup',type=int,default=96,help='Untimed separate warmup ticks per binary; 0 disables')
    for k in ('grid','initial','capacity','seed','hidden-size'):p.add_argument('--'+k,type=int)
    p.add_argument('--hz',type=int,default=20);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--worlds',type=int,choices=(1,3),default=1)
    p.add_argument('--profile-start',type=int,default=16);p.add_argument('--modes',default='headless,packed-stream,full-layout,profile');p.add_argument('--output',type=Path)
    a=p.parse_args();modes=a.modes.split(',')
    if not (1<=a.repeat<=20 and 1<=a.hz<=30 and a.timeout>0 and 0<a.every<=a.ticks<=2147483647 and 0<=a.warmup<=100000):p.error('Invalid repeat, ticks, interval, warmup, Hz or timeout')
    if len(set(modes))!=len(modes) or set(modes)-MODES.keys() or 'headless' not in modes:p.error('Modes must be unique, known, and include headless')
    if 'profile' in modes and not 0<=a.profile_start<=a.ticks-32:p.error('Profile window must fit inside the run')
    engines={'baseline':a.engine.resolve(strict=True)}|{f'candidate-{i+1}':x.resolve(strict=True) for i,x in enumerate(a.candidate)}
    listing=subprocess.run([str(engines['baseline']),'--list-adapters'],capture_output=True,text=True,check=True,timeout=60)
    found=launch.parse_adapters(listing.stdout+'\n'+listing.stderr);adapter=launch.choose_adapters(found,None if a.adapter=='auto' else ','.join([a.adapter]*3))[0]
    c=resolve_config(a,found,adapter)
    root=(a.output or launch.ROOT/'benchmarks'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve();root.mkdir(parents=True)
    dump(root/'config.json',c);(root/'adapter.txt').write_text(listing.stdout+'\n'+listing.stderr,encoding='utf-8')
    manifest={}
    for name,e in engines.items():
        listing_e=subprocess.run([str(e),'--list-adapters'],capture_output=True,text=True,check=True,timeout=60)
        info=launch.parse_adapters(listing_e.stdout+'\n'+listing_e.stderr)
        if info.get(adapter)!=found[adapter]:raise ValueError(f'{name} adapter identity differs')
        manifest[name]={'path':str(e),'sha256':sha(e)}
    dump(root/'manifest.json',{'engines':manifest,'platform':platform.platform(),'adapter':found[adapter][2],'worlds':a.worlds,'modes':modes,'repeat':a.repeat,'warmup':a.warmup,'hz':a.hz,'profile_start':a.profile_start})
    if a.warmup:
        for name,e in engines.items():
            wc=c|{'ticks':a.warmup,'every':a.warmup};r,_=arm(e,adapter,wc,'headless',root/f'warmup-{name}',a)
            dump(root/f'warmup-{name}'/'result.json',r)
            if r['status']!='complete':raise SystemExit(f'Warmup failed: {r["error"]}; see {root}')
    rows=[];signatures=[];plan=[(n,m) for n in engines for m in modes];planned={f'{n}/{m}':a.repeat for n,m in plan}
    for repeat in range(a.repeat):
        order=plan[:]
        if repeat%2:order=order[::-1]
        for name,mode in order:
            row,sig=arm(engines[name],adapter,c,mode,root/f'{repeat+1:02d}-{name}-{mode}',a)
            row={'repeat':repeat+1,'engine':name,'mode':mode,**row};rows.append(row);signatures.append(sig)
            print(f'{name}/{mode}: {row["status"]} - {row.get("ticks_per_second","-")} ticks/s',flush=True)
            summary=summarize(rows,signatures,planned);dump(root/'results.json',rows);dump(root/'summary.json',summary)
            with (root/'results.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    if a.checkpoint_check:
        results={};ref=None
        for name,e in engines.items():
            try:
                sig=checkpoint_check(e,adapter,c,root/f'checkpoint-{name}',a)
                if name=='baseline':ref=sig
                results[name]={'status':'complete','payload':sig,'match_baseline':sig==ref}
            except Exception as exc:results[name]={'status':'failed','error':str(exc),'match_baseline':False}
        for key,group in summary['groups'].items():
            group['eligible_for_further_validation'] &= results[key.split('/')[0]]['match_baseline']
        summary['checkpoint_validation']=results;summary['checkpoint_match']=all(r['match_baseline'] for r in results.values());dump(root/'summary.json',summary)
    print(json.dumps(summary,indent=2));print('Results:',root)
    if not summary['all_complete'] or not summary['all_sample_hashes_match'] or summary.get('checkpoint_match') is False:raise SystemExit(2)

if __name__=='__main__':main()
