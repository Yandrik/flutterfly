"""Normalize native performance reports. No inference of hardware utilization from queue waits."""
import argparse, json, math
from pathlib import Path

def normalize(d):
    t=d['wall_seconds']; counts=d['counts']; v=d.get('observation_report_version',1)
    if not math.isfinite(t) or t<=0: raise ValueError('Invalid runtime')
    profiles=[]
    for gpu in d.get('gpu_profile',[]):
        p=gpu['profile']; passes={k:x['mean_ms'] for k,x in p.get('passes',{}).items()}; total=sum(passes.values())
        profiles.append({'adapter':p.get('adapter'),'start_tick':p.get('requested_start_tick',p.get('warmup_ticks')),'sample_ticks':p.get('sample_ticks'),'kernel_ms':total,'passes_ms':passes,'propose_fraction':passes.get('propose',0)/total if total else None})
    stream=d['stream_bytes']; json_bytes=d['analysis_json_bytes']; binary_bytes=d.get('analysis_binary_bytes',0); analysis=d.get('analysis_stream_bytes',json_bytes); live=d.get('live_stream_bytes')
    return {'version':v,'capacity':d['capacity'],'worlds':d['worlds'],'frozen_bank':d['frozen_bank'],'device_genome_entries':d['device_genome_entries'],'ticks':d['ticks'],'wall_seconds':t,'tps':d['wall_ticks_per_second'],'live_hz':counts[2]/t,'analysis_hz':counts[1]/t,'analysis_mb_per_sample':analysis/counts[1]/1e6 if counts[1] else None,'analysis_json_mb_s':json_bytes/t/1e6,'analysis_binary_mb_s':binary_bytes/t/1e6,'analysis_stream_mb_s':analysis/t/1e6,'stream_mb_s':stream/t/1e6,'live_stream_mb_s':live/t/1e6 if live is not None else None,'other_stream_mb_s':(stream-analysis)/t/1e6,'persistent_mb':d['gpu_buffer_bytes']/1e6,'staging_mb':d['gpu_staging_bytes_allocated']/1e6,'readback_ms_p50_p95_p99':d.get('live_readback_latency_ms_p50_p95_p99'),'publish_ms_p50_p95_p99':d.get('live_publish_age_ms_p50_p95_p99'),'profiles':profiles,'queue_wait_fraction':d['cpu_wall_stage_seconds']['queue_backpressure']/t}

def compare(a,b):
    a,b=normalize(a),normalize(b)
    keys=('tps','live_hz','analysis_hz','analysis_stream_mb_s','analysis_json_mb_s','stream_mb_s','persistent_mb','staging_mb')
    return {'baseline':a,'candidate':b,'relative_change_percent':{k:100*(b[k]/a[k]-1) if a[k] else None for k in keys},'same_reported_capacity_worlds_genome_mode':all(a[k]==b[k] for k in ('capacity','worlds','frozen_bank','device_genome_entries')),'latency_definition_matches':a['version']==b['version'],'notes':'Not a controlled experiment. Config, seed, clocks, and maturity may differ; queue wait overlaps GPU work. v1 retirement latency is not v2 map-callback latency. Stream counts are cumulative payload, not resident memory.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    r=compare(json.loads(a.baseline.read_text(encoding='utf-8-sig')),json.loads(a.candidate.read_text(encoding='utf-8-sig')));s=json.dumps(r,indent=2,allow_nan=False)
    if a.output:a.output.write_text(s+'\n',encoding='utf-8')
    print(s)
if __name__=='__main__':main()
