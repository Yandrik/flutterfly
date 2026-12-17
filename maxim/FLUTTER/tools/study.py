"""One template, three matched arms. Run on one or more hardware adapters."""
import argparse, concurrent.futures, csv, html, json, threading, subprocess, zipfile
from datetime import datetime
from pathlib import Path
from engine_runtime import default_engine
import launch, discover
ROOT=launch.ROOT


def arms(seed,ticks,every,extended=False,scale=None,cohesion=False,peer=False,polar=False,structural=False,reference=False,unified=False,development=False,peer033=False,feeding038=False):
    if feeding038:
        from config import ENERGY_SELECTION,EVOLUTION_033
        base=ENERGY_SELECTION|dict(genome_groups=4,seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)|(scale or {})
        return [(name,base|dict(food_particles=f,predation=p)) for name,f,p in [('feeding off',0,0),('grazing',1,0),('predation',0,1),('grazing and predation',1,1)]]+[("mutable control",EVOLUTION_033|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0,food_particles=0,predation=0)|(scale or {})),("mutable feeding",EVOLUTION_033|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0,food_particles=1,predation=1)|(scale or {}))]
    if peer033:
        from config import PEER_DEVELOPMENT, DEVELOPMENT_TEMPLATE, COUPLED_TEMPLATE, ENERGY_SELECTION, EVOLUTION_033
        base=PEER_DEVELOPMENT
        variants=[("development 033",base),("development 032",DEVELOPMENT_TEMPLATE),("coupled 032",COUPLED_TEMPLATE),("weak weights",base|dict(initial_weight_percent=100)),("legacy nutrient stock",base|dict(initial_nutrient=-1)),("zero founder memory",base|dict(founder_memory_percent=0)),("no flow relaxation",base|dict(flow_relax_percent=0,medium_flow=1)),("legacy transport",base|dict(coarse_diffusion_divisor=0,nutrient_diffusion_divisor=16)),("legacy secretion",base|dict(emission_units=32,emission_cost_divisor=8)),("raw gradients",base|dict(relative_sensing=0)),("legacy costs",base|dict(effort_metabolism=0,age_cost=0)),("no quorum",base|dict(quorum_metabolism=0)),("energy-gated turnover",base|dict(energy_gated_turnover=1)),("energy selection",ENERGY_SELECTION),("private evolution",EVOLUTION_033)]
        return [(name,c|dict(seed=seed,ticks=ticks,every=every,perturb="none",intervention_tick=0,target_mode=0,slot=0)|(scale or {})) for name,c in variants]
    if development:
        from config import DEVELOPMENT_TEMPLATE
        base=DEVELOPMENT_TEMPLATE|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)
        if scale:base.update(scale)
        return [('enriched development',base),('identity off (same weights)',base|dict(identity_enabled=0)),('legacy lifecycle, uptake and sterics',base|dict(developmental_lifecycle=0)),('no turnover',base|dict(turnover_rate=0)),('no pressure',base|dict(pressure=0)),('legacy controller (different genome)',base|dict(developmental_controller=0))]
    if unified:
        from config import UNIFIED_TURNOVER
        base=UNIFIED_TURNOVER|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)
        if scale:base.update(scale)
        return [('unified development',base),('energy-limited lifecycle',base|dict(turnover_rate=0)),('bilinear sampling',base|dict(cubic_sampling=0)),('coupled steering',base|dict(independent_steering=0)),('softsign recurrence',base|dict(neural_tanh=0)),('no pressure',base|dict(pressure=0)),('no inherited memory',base|dict(daughter_noise=-1))]
    if reference:
        from config import REFERENCE_SINGLE
        base=REFERENCE_SINGLE|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)
        if scale:base.update(scale)
        return [('reference single genome',base),
                ('no preferred-density force',base|dict(niche_strength=0)),
                ('no pressure',base|dict(pressure=0)),
                ('no extra cohesion',base|dict(niche_strength=0,pressure=0,alignment_strength=0,affinity=0,chemotaxis=0)),
                ('direct alignment enabled',base|dict(alignment_strength=60)),
                ('no inherited daughter memory',base|dict(daughter_noise=-1))]
    base=launch.TEMPLATE|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)
    if scale:base.update(scale)
    if structural:return [('main ecology',base),('legacy transport',base|{'native_fields':0}),('no alignment response',base|{'alignment_strength':0}),('Cartesian motor',base|{'sensor_frame':2}),('non-decaying external energy',base|{'resource_decay':0}),('clonal founders',base|{'founder_mode':1})]
    # Historical protocols use the v0.12 template; explicitly preserve old defaults.
    base=launch.DEFAULT|launch.POLAR_BASELINE|dict(seed=seed,ticks=ticks,every=every,perturb='none',intervention_tick=0,target_mode=0,slot=0)
    if scale:base.update(scale)
    if polar:return [('polar template',base),('no direct alignment response',base|{'alignment_strength':0}),('scalar signals',base|{'polar_signals':0}),('scalar sampled baseline',base|{'polar_signals':0,'sensor_frame':1})]
    if peer:return [('template',base),('no density preference',base|{'niche_strength':0}),('no chemical metabolism',base|{'chemistry_strength':0}),('no age cost',base|{'age_cost':0}),('full controller',base|{'hidden_size':64,'mutation_rate':base['mutation_rate']*1394/8594})]
    if cohesion:return [('template',base),('directional secretion',base|{'directional_signals':1})]
    out=[('template',base),('local signals',base|{'morphogen_scale':0,'native_fields':0}),('frozen inheritance',base|{'controller_mode':1})]
    if extended:out.extend([('no immigration',base|{'immigration_period':0}),('no ambient energy',base|{'ambient':0}),('nearest bin',base|{'cic':0}),('dyadic transport',base|{'smooth_transport':0,'native_fields':0}),('directional secretion',base|{'directional_signals':1})])
    return out


def write_report(folder,rows):
    # Retain failures, including missing engine samples. No winner is inferred.
    fields=['seed','arm','status','population','generation','births','deaths','immigrants','immigration_energy','food_energy','kills','grazes','saturation','resource_gini','morph_samples','sample_interval_min','sample_interval_max','neighbor_retention','neighbor_intervals','neighbor_pair_survival','neighbor_retention_all','local_velocity_alignment','cavity_fraction','max_cavities','max_cavity_area','overlap_intervals','cavity_intervals','max_rim_track_span','rim_track_matches','rim_candidate_score','final_cavity_area','uniform_cavity_area_mean','background_coverage','dense_fraction','void_fraction_4','uniform_void_fraction_4','largest_dense_group','mixed_score','uniform_mixed_score_mean','mean_background_coverage','mean_dense_fraction','peak_largest_dense_group','mean_mixed_score','ticks_per_second','error','path']
    with (folder/'study.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lineage_fields=['trial','seed','arm','founder','cohort','initial_founder','observed','population','energy','mean_generation','mean_appetite','appetite_active','hunt_selections','hunter_kills','prey_losses','prey_energy_lost','energy_offered']
    with (folder/'lineages.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=lineage_fields);w.writeheader()
        for r in rows:
            for m in r.get('lineage_metrics',[]):
                w.writerow({'trial':r['id'],'seed':r['seed'],'arm':r['arm']}|m)
    (folder/'study.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    def fmt(v):return '—' if v is None else f'{v:.3f}' if isinstance(v,float) else html.escape(str(v))
    cards=[]
    for r in rows:
        path=html.escape(r['path']);cards.append(f'<article><h2>{fmt(r["arm"])} · seed {r["seed"]}</h2>{discover.thumbnail(folder,r)}<dl>'+''.join(f'<dt>{html.escape(k.replace("_"," "))}</dt><dd>{fmt(r.get(k))}</dd>' for k in fields[2:-1] if k!='path')+f'</dl><a href="{path}/config.json" download>Replay config</a> · <a href="{path}/result.json">Full metrics</a></article>')
    lineage_link=' · <a href="lineages.csv">Founder lineage outcomes</a>' if any(r.get('lineage_metrics') for r in rows) else ''
    (folder/'study.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Morphology study</title><style>body{font:14px system-ui;background:#0b1016;color:#dce6ea;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}article{border:1px solid #30404c;padding:14px;border-radius:8px}svg,.preview{width:100%;max-width:320px}dl{display:grid;grid-template-columns:1fr auto;gap:5px}dd{margin:0;font-variant-numeric:tabular-nums}a{color:#80ead1}h2{font-size:16px}</style><h1>Morphology study</h1><p>Matched seeds. Raw occupancy cavities and surviving-neighbor retention are screening proxies, not proof of membranes. Compare arms, inspect raw points and confirm across seeds.</p><p><a href="study.csv">CSV</a> · <a href="study.json">JSON</a>'+lineage_link+'</p><main>'+''.join(cards)+'</main>',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',type=Path,default=default_engine());p.add_argument('--adapters',default='auto');p.add_argument('--seeds',default='42');p.add_argument('--ticks',type=int,default=20000);p.add_argument('--every',type=int,default=200);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--output',type=Path);p.add_argument('--grid',type=int);p.add_argument('--initial',type=int);p.add_argument('--capacity',type=int);p.add_argument('--extended',action='store_true',help='Add five matched controls for immigration, ambient energy, coupling, transport and directional secretion');p.add_argument('--cohesion',action='store_true',help='Focused two-arm directional secretion comparison');p.add_argument('--peer',action='store_true',help='Matched ablations of new peer-inspired ecology and compact controller');p.add_argument('--polar',action='store_true',help='Matched directional field and gradient ablations');p.add_argument('--structural',action='store_true',help='Native three-grid solver versus legacy and no alignment');p.add_argument('--reference',action='store_true',help='Frozen single-genome reference; isolate preferred density, pressure, alignment and daughter memory');p.add_argument('--unified',action='store_true',help='Matched unified ecology mechanism ablations');p.add_argument('--development',action='store_true',help='Enriched controller, identity, lifecycle and pressure ablations');p.add_argument("--peer033",action="store_true",help="Matched v0.33 ecological regime and initialization ablations");p.add_argument("--feeding038",action="store_true",help="Matched grazing and predation ablations");p.add_argument('--lineage-metrics',action='store_true',help='Capture founder-level predation outcomes in the feeding038 study');a=p.parse_args()
    if a.lineage_metrics and not a.feeding038:p.error('--lineage-metrics requires --feeding038')
    seeds=list(dict.fromkeys(int(x) for x in a.seeds.split(',')))
    if not seeds or any(not 0<=s<=2147483647 for s in seeds) or a.every<1 or a.ticks//a.every<4 or a.timeout<1:p.error('Require valid seeds, positive timeout and at least four sample intervals.')
    engine=str(a.engine.resolve(strict=True));listing=subprocess.run([engine,'--list-adapters'],cwd=ROOT,capture_output=True,text=True,check=True);found=launch.parse_adapters(listing.stdout+'\n'+listing.stderr)
    ids=[launch.choose_adapters(found)[0]] if a.adapters=='auto' else list(dict.fromkeys(int(v) for v in a.adapters.split(',')))
    for i in ids:launch.choose_adapters(found,f'{i},{i},{i}')
    folder=(a.output or ROOT/'studies'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve();folder.mkdir(parents=True,exist_ok=False)
    scale={k:getattr(a,k) for k in ('grid','initial','capacity') if getattr(a,k) is not None}
    jobs=[]
    for seed_index,seed in enumerate(seeds):
        # Each matched seed stays on one physical adapter; never confound arm with adapter.
        adapter=ids[seed_index%len(ids)]
        for label,c in arms(seed,a.ticks,a.every,a.extended,scale,a.cohesion,a.peer,a.polar,a.structural,a.reference,a.unified,a.development,a.peer033,a.feeding038):
            launch.validate(c|{'adapters':f'{adapter},{adapter},{adapter}'},found);jobs.append((len(jobs),adapter,label,c))
    (folder/'protocol.json').write_text(json.dumps({'template':arms(seeds[0],a.ticks,a.every,a.extended,scale,a.cohesion,a.peer,a.polar,a.structural,a.reference,a.unified,a.development,a.peer033,a.feeding038)[0][1],'seeds':seeds,'ticks':a.ticks,'every':a.every,'adapters':ids,'arms':[n for n,c in arms(seeds[0],a.ticks,a.every,a.extended,scale,a.cohesion,a.peer,a.polar,a.structural,a.reference,a.unified,a.development,a.peer033,a.feeding038)],'lineage_metrics':a.lineage_metrics,'notes':'Same seed/adapter for each matched set. No intervention or cell fitness.'},indent=2),encoding='utf-8')
    cancel=threading.Event();rows=[]
    def worker(adapter):
        for i,_,label,c in (j for j in jobs if j[1]==adapter):
            if cancel.is_set():break
            extra_args=['--predation-lineage-diagnostics'] if a.lineage_metrics and c.get('predation') else ()
            row=discover.run_trial(engine,folder,i,adapter,c,None,a.timeout,cancel,extra_args=extra_args)|{'arm':label,'seed':c['seed']}
            (folder/row['path']/'result.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
            yield row
    def run_adapter(adapter):
        for row in worker(adapter):
            with lock:
                rows.append(row);write_report(folder,sorted(rows,key=lambda r:r['id']));print(f"Seed {row['seed']} / {row['arm']}: {row['status']}",flush=True)
    lock=threading.Lock();print('Study:',folder,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
        futures=[pool.submit(run_adapter,i) for i in ids]
        try:
            for f in futures:f.result()
        except KeyboardInterrupt:cancel.set();print('Stopping; completed trials retained.',flush=True)
    write_report(folder,sorted(rows,key=lambda r:r['id']))
    with zipfile.ZipFile(folder/'study-report.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in folder.rglob('*'):
            if f.is_file() and f.name!='study-report.zip' and f.name not in ('index.html','live.json','live.bin','view.settings'):
                z.write(f,f.relative_to(folder))
    print('Open:',folder/'study.html','\nShare:',folder/'study-report.zip',flush=True)

if __name__=='__main__':main()
