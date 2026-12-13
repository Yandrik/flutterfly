"""Collect benchmark directories without combining workload, engine or profile arms."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    config=load(folder/'config.json')
    manifest=load(folder/'manifest.json')
    summary=load(folder/'summary.json')
    result=dict(config_sha256=digest(folder/'config.json'),adapter=manifest['adapter'],
                parameters={k:config[k] for k in ('grid','capacity','initial','seed','hidden_size',
                    'controller_mode','genome_groups','ticks','every')},
                checkpoint_match=summary.get('checkpoint_match'),
                all_complete=summary['all_complete'],all_sample_hashes_match=summary['all_sample_hashes_match'],
                arms={})
    rows=load(folder/'results.json')
    for key,stats in summary['groups'].items():
        engine,mode=key.split('/')
        binary=manifest['engines'][engine]
        variant=binary['path'].replace('\\','/').split('/target/')[0].split('/')[-1]
        arm=result['arms'][key]=dict(variant=variant if engine!='baseline' else engine,
            engine_sha256=binary['sha256'],trials=[],statistics=stats)
        for row in rows:
            if (row['engine'],row['mode'])!=(engine,mode):
                continue
            trial=folder/f"{row['repeat']:02d}-{engine}-{mode}"
            record=dict(path=trial.name,status=row['status'],error=row.get('error'),
                        exact=row['exact_sample_match'],first_mismatch=row.get('first_different_sample'))
            arm['trials'].append(record)
            if row['status']!='complete':
                continue
            perf=load(trial/'out/performance.json')
            trace=load(trial/'canonical_trace.json')['trace']
            elapsed=perf['wall_seconds']
            record.update(tps=perf['wall_ticks_per_second'],seconds=elapsed,
                live_hz=perf['counts'][2]/elapsed,live_mb_s=perf.get('live_stream_bytes',0)/elapsed/1e6,
                analysis_mb_s=perf.get('analysis_stream_bytes',0)/elapsed/1e6,
                final=trace[-1],live_map_ms=perf.get('live_readback_latency_ms_p50_p95_p99'),
                live_publish_ms=perf.get('live_publish_age_ms_p50_p95_p99'),
                stage_seconds=perf['cpu_wall_stage_seconds'],persistent_bytes=perf['gpu_buffer_bytes'],
                staging_bytes=perf['gpu_staging_bytes_allocated'])
            if mode=='profile':
                record['profiles']=[g['profile'] for g in perf['gpu_profile']]
        values=[r['tps'] for r in arm['trials'] if 'tps' in r]
        if values:
            med=statistics.median(values)
            arm['mad_tps']=statistics.median(abs(x-med) for x in values)
            ref=stats.get('relative_to_same_mode_baseline')
            arm['delta_percent']=100*(ref-1) if ref else None
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    reports={}
    for file in sorted(args.root.rglob('summary.json')):
        folder=file.parent
        if not (folder/'results.json').exists():
            continue
        reports[folder.relative_to(args.root).as_posix()]=summarize(folder)
    if not reports:
        parser.error('No benchmark reports found')
    with args.output.open('x',encoding='utf8') as f:
        json.dump(reports,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
