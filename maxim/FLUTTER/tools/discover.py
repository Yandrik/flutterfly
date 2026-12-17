"""Independent, headless world-configuration discovery. No cell fitness changes.
Stdlib only. One simulation world per adapter per trial; retain every attempt.
The descriptor archive is a lightweight binned quality-diversity search, NOT CLIP/OE.
"""
import argparse, concurrent.futures, csv, html, json, math, random, subprocess, sys, time, threading
from datetime import datetime
from pathlib import Path
from engine_runtime import default_engine
import launch
import morphology_study
ROOT=launch.ROOT


def gini(values):
    a=sorted(max(0,float(x)) for x in values);n=len(a);total=sum(a)
    return max(0,min(1,2*sum((i+1)*v for i,v in enumerate(a))/(n*total)-(n+1)/n)) if n and total else 0.0


def distribution_distance(a,b):
    sa,sb=sum(a),sum(b)
    if not sa or not sb:return float(bool(sa)!=bool(sb))
    return min(1.0,sum(abs(x/sa-y/sb) for x,y in zip(a,b))/2)


def score(config,frame,records):
    """Physical diagnostic proxies; thresholds are proposed, not Fraser's OE."""
    w=frame['worlds'][0]; pop=w['population']; cap=config['capacity']; ticks=frame['tick']
    history=[x for x in records if x.get('tick',0)>0 and x.get('population')]
    signatures=[r['density_signature'][0] for r in history if r.get('density_signature') and len(r['density_signature'][0])==64]
    changes=[distribution_distance(a,b) for a,b in zip(signatures,signatures[1:])]
    # Multiple lags; minimum mean discourages some short repeating patterns, not proof of open-endedness.
    lag_means=[]
    for lag in (2,4,8):
        pairs=[distribution_distance(signatures[i],signatures[i-lag]) for i in range(lag,len(signatures))]
        if pairs:lag_means.append(sum(pairs)/len(pairs))
    activity=sum(changes)/len(changes) if changes else 0
    lag=min(lag_means) if lag_means else 0
    turnover=(w['births']+w['deaths'])/(max(1,config['initial'],pop)*max(1,ticks))*1000
    density_gini=gini(w['density']);resource_gini=gini(w['resources'])
    saturation=sum(r['population'][0]>=cap*.98 for r in history)/max(1,len(history))
    living=pop>=max(8,config['initial']*.05)
    active=turnover>=.05 or activity>=.025
    valid=living and active and len(signatures)>=4 and ticks==config['ticks']
    quality=0.38*activity+0.36*lag+0.18*min(1,turnover/3)+0.08*min(1,w['lineages']/max(1,(min(config['genome_groups'],config['initial']) if config.get('genome_groups') else config['initial'])*.1))-0.20*saturation
    return dict(valid=valid,score=quality,activity=activity,lag=lag,turnover=turnover,density_gini=density_gini,resource_gini=resource_gini,saturation=saturation,population=pop,generation=w['generations'],births=w['births'],deaths=w['deaths'],immigrants=w.get('immigrants',0),immigration_energy=w.get('immigration_energy',0),food_energy=w.get('food_energy',0),kills=w.get('kills',0),grazes=w.get('grazes',0),lineages=w['lineages'],ticks=ticks,ticks_per_second=frame.get('wall_ticks_per_second',0),samples=len(signatures),descriptor=[min(7,int(density_gini*8)),min(7,int(min(turnover/4,1)*8))])


def iter_records(path):
    """Bound log parsing memory to one morphology sample."""
    with path.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            try:r=json.loads(line)
            except ValueError:continue
            if isinstance(r,dict) and 'tick' in r:yield r


def read_records(path):
    # Scoring only needs compact telemetry; morphology is measured in a second
    # streaming pass rather than retaining every position/velocity observation.
    return [{k:v for k,v in r.items() if k!='morphology_points'} for r in iter_records(path)]


def write_motion_preview(log_path,output_path,grid,max_frames=6,max_cells=700):
    """Write a bounded, founder-coloured SVG playback from committed samples."""
    sample_count=sum(1 for r in iter_records(log_path) if r.get('morphology_points') is not None)
    if sample_count<2:return False
    targets=sorted({round(i*(sample_count-1)/(max_frames-1)) for i in range(max_frames)}) if max_frames>1 else [sample_count-1]
    wanted=set(targets);frames=[];sample_index=0
    for record in iter_records(log_path):
        points=record.get('morphology_points')
        if points is None:continue
        if sample_index in wanted:
            stride=max(1,math.ceil(len(points)/max_cells))
            dots=[]
            for p in points:
                if p[0]%stride:continue
                founder=p[6] if len(p)>6 else p[0]
                x=(float(p[2])%grid)/grid*256;y=(float(p[3])%grid)/grid*256
                hue=(int(founder)*137.508)%360
                dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.35" fill="hsl({hue:.1f},68%,68%)"/>')
            frames.append((int(record.get('tick',0)),''.join(dots),len(dots)))
        sample_index+=1
    if len(frames)<2:return False
    duration=max(1.0,len(frames)*0.7);n=len(frames);parts=[]
    for i,(tick,dots,count) in enumerate(frames):
        eps=min(0.0001,1/(n*1000));start=max(eps,i/n);end=min(1-eps,(i+1)/n)
        key_times=';'.join(f'{v:.6f}' for v in (0,start,end,1))
        parts.append(f'<g opacity="0"><animate attributeName="opacity" calcMode="discrete" values="0;1;0;0" keyTimes="{key_times}" dur="{duration:.2f}s" repeatCount="indefinite"/>{dots}</g>')
    ticks=', '.join(str(tick) for tick,_,_ in frames)
    total=sum(count for _,_,count in frames)
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" role="img" aria-labelledby="title desc">'
         f'<title id="title">Founder-coloured motion preview</title><desc id="desc">Periodic positions sampled at ticks {html.escape(ticks)}; up to {max_cells} cells per frame, {total} rendered samples total. Colours identify founder lineage.</desc>'
         '<rect width="256" height="256" fill="#071016"/>'+'<g stroke="#20313a" stroke-width="0.6" fill="none"><rect x="0.3" y="0.3" width="255.4" height="255.4"/></g>'
         +''.join(parts)+'</svg>')
    output_path.write_text(svg,encoding='utf-8')
    return True


def mutate(base,rng):
    c=dict(base)
    choices={'niche_strength':[0,25,55,90,140], 'chemistry_strength':[0,25,45,65,85], 'age_cost':[0,30,60,100], 'division_cost':[0,64,128,256], 'trait_mutation':[.02,.06,.12], 'directional_signals':[0,1], 'ambient':[0,1,2,3,4,6], 'immigration_period':[0,8,12,24,48], 'smooth_transport':[0,1], 'cic':[1], 'supply':[35,50,65,75,90,110,140], 'basal':[6,8,10,12,15], 'crowd':[0,1,2,3,4], 'source_radius':[3,4,5,7,9], 'source_period':[500,1000,2000,3000,6000], 'pulse_period':[0,500,1200,2400], 'morphogen_scale':[0,1,2,3], 'signal_diff':[8,16,32], 'signal_decay':[8,16,32,64], 'reserve_diff':[16,32,64], 'reserve_decay':[64,128,256,512], 'donation':[0,1], 'pressure':[0,15,25,40,65], 'birth_density':[0,2,3,4,6], 'brain_period':[1,2,4], 'memory_percent':[25,50,100], 'sensor_frame':[0,1,2,3] if c.get('polar_signals') else [0,1,2], 'signal_cost':[0,1], 'mutation_budget':[.3,.6,.8364,1.5,3], 'alignment_strength':[0,20,60,100,150], 'polar_decay':[8,16,32,64,128], 'polar_turn':[5,15,35,60], 'mutation_step':[.06,.12,.2], 'resource_decay':[0,96,192,384,768]}
    if c.get('controller_mode')!=0:
        for key in ('mutation_budget','mutation_step','trait_mutation'):
            choices.pop(key,None)
        if c.get('controller_mode')==1 and not c.get('immigration_period'):
            choices.pop('immigration_period',None)
    if c.get('native_fields'):
        choices.pop('morphogen_scale',None);choices.pop('smooth_transport',None)
    # Ignore disabled axes and fixed choices. Every selected axis changes.
    if c.get('medium_flow'):
        choices.pop('sensor_frame',None)
    if not c.get('polar_signals'):
        for key in ('alignment_strength','polar_decay','polar_turn'):
            choices.pop(key,None)
    if c.get('independent_steering'):
        for k in ('directional_signals','sensor_frame','alignment_strength'):choices.pop(k,None)
        choices.update(medium_lifetime=[32,96,192],long_lifetime=[128,256,512])
    if c.get('turnover_rate'):choices.pop('immigration_period',None)
    if c.get('corpse_field'):
        for k in ('donation','reserve_diff','reserve_decay'):choices.pop(k,None)
    if c.get('quorum_metabolism'):choices.pop('chemistry_strength',None)
    if c.get('bilateral_sensing'):
        for k in ('sensor_frame','directional_signals'):choices.pop(k,None)
    choices = {k:[v for v in values if v != c.get(k)] for k,values in choices.items()}
    choices = {k:v for k,v in choices.items() if v}
    for k in rng.sample(list(choices),rng.randint(2,5)):
        c[k]=rng.choice(choices[k])
    # Preserve core field-only neural motion and endogenous evolution; ablations are separate.
    c.update(affinity=0,chemotaxis=0,perturb='none',intervention_tick=0,target_mode=0,slot=0)
    return c


# Coherent ecological proposals, not scripted patterns. Dimensions stay fixed.
REGIMES=(
 ('scarce oases',dict(supply=65,ambient=0,resource_decay=96,source_radius=4,birth_density=3,crowd=3)),
 ('rich patches',dict(supply=170,ambient=1,resource_decay=192,source_radius=8,birth_density=5,crowd=1)),
 ('fast niches',dict(supply=100,ambient=1,pulse_period=500,source_period=600,resource_decay=96)),
 ('persistent signals',dict(signal_decay=64,signal_diff=16,polar_decay=128,alignment_strength=35,reserve_decay=512)),
 ('strong selection',dict(supply=80,ambient=1,basal=13,age_cost=90,division_cost=256,mutation_budget=.3)),
 ('open chemistry',dict(chemistry_strength=85,niche_strength=130,trait_mutation=.12,donation=1,directional_signals=1)),
 ('quiet ecology',dict(ambient=3,immigration_period=0,mutation_budget=.25,alignment_strength=0,pressure=15)),
 ('rapid communication',dict(signal_decay=8,signal_diff=8,polar_decay=8,alignment_strength=120,brain_period=1)),
)

def candidate(base,index,archive,rng,seen,seed_policy='vary',exploration='wide'):
    """Generate unique reproducible candidates; independent simulation seed is optional.
    The base world is always trial zero. Broad regime coverage precedes local mutation.
    """
    if index==0:
        c=base.copy();parent=None;label='Baseline'
    elif exploration=='genome':
        c=base.copy()
        parent=None
        label='Genome only'
        c['genome_seed']=rng.randrange(2147483648)
    else:
        parent=None
        if exploration in ('wide','both') and (index<=len(REGIMES) or rng.random()<.65):
            label,delta=REGIMES[(index-1)%len(REGIMES)]
            c=base|delta
            if index<=len(REGIMES):
                # One stratum per regime with a coprime permutation for the
                # second axis. Neither axis is pinned by a regime.
                n=len(REGIMES)
                c['move_cost']=4+(index-1)
                c['memory_percent']=60+5*((3*(index-1))%n)+rng.randrange(5)
            else:
                c=mutate(c,rng)
        else:
            if archive and rng.random()<.7:parent=rng.choice(sorted(archive.values(),key=lambda r:r['id']))
            c=mutate(parent['config'] if parent else base,rng);label='Archive variation' if parent else 'Template variation'
        if exploration=='both':c['genome_seed']=rng.randrange(2147483648)
        elif seed_policy=='vary':c['seed']=rng.randrange(2147483648)
    # Keep explicit genome allocation and inheritance policy fixed across trials.
    c.update(genome_groups=base.get('genome_groups',0),founder_mode=base.get('founder_mode',0),controller_mode=base.get('controller_mode',0))
    if c['controller_mode']!=0:
        for name in ('mutation_budget','mutation_step','trait_mutation','mutation_rate'):
            c[name]=base[name]
    if c['controller_mode']==1 and not base.get('immigration_period'):
        c['immigration_period']=0
    if base.get('independent_steering'):
        c.update(sensor_frame=3,polar_signals=1,affinity=0,chemotaxis=0,alignment_strength=0,directional_signals=0)
    if base.get('turnover_rate'):c['immigration_period']=0
    if c.get('corpse_field'):c['donation']=0
    if c.get('bilateral_sensing'):c.update(sensor_frame=3,polar_signals=1,directional_signals=0)
    def key(c):
        ignore={'adapters','record_snapshots','seed'}
        if c.get('native_fields'):ignore.update(('smooth_transport','morphogen_scale'))
        if c.get('mutation_budget',-1)>=0:ignore.add('mutation_rate')
        if c.get('controller_mode')!=0:ignore.update(('mutation_budget','mutation_rate','mutation_step','trait_mutation'))
        if not c.get('polar_signals'):ignore.update(('alignment_strength','polar_turn','polar_decay'))
        if not c.get('donation'):ignore.update(('reserve_diff','reserve_decay'))
        if c.get('quorum_metabolism'):ignore.add('chemistry_strength')
        else:ignore.add('quorum_eta_percent')
        return tuple(sorted((k,tuple(v) if isinstance(v,list) else v) for k,v in c.items() if k not in ignore))
    # Guard against identical proposals, including fixed-seed searches.
    for _ in range(32):
        if key(c) not in seen:break
        if exploration=='genome':c['genome_seed']=rng.randrange(2147483648)
        else:c=mutate(c,rng)
    else:raise RuntimeError('Unable to generate a unique configuration')
    seen.add(key(c));return c,parent,label


def representative_rows(archive,limit=24):
    """Quality-gated farthest-point selection across measured feature vectors."""
    pool=sorted(archive.values(),key=lambda r:(-r['score'],r['id']))
    if len(pool)<=limit:return pool
    chosen=[pool.pop(0)]
    def dist(a,b):
        x=a.get('features',a['descriptor']);y=b.get('features',b['descriptor'])
        return math.sqrt(sum((u-v)**2 for u,v in zip(x,y))/max(1,len(x)))
    while pool and len(chosen)<limit:
        best=max(pool,key=lambda r:(min(dist(r,c) for c in chosen),r['score'],-r['id']))
        chosen.append(best);pool.remove(best)
    return chosen


def run_trial(engine,folder,index,adapter,config,parent,timeout,cancel=None,checkpoint=False,extra_args=()):
    trial=folder/f'trial-{index:04d}';trial.mkdir();out=trial/'out';out.mkdir();log=trial/'simulation.log'
    # Config is directly importable for the three-world UI. Trial itself uses one world.
    c=config|{'adapters':f'{adapter},{adapter},{adapter}'}
    (trial/'config.json').write_text(json.dumps(c,indent=2),encoding='utf-8')
    args=launch.engine_args(engine,c,[adapter],out)+["--final-only-files"]
    args.remove('--verify-weights')
    args.append('--hash-genomes')
    args.extend(extra_args)
    if checkpoint:args.extend(['--checkpoint',str(trial/'world.flcp')])
    row={'id':index,'parent':parent,'adapter':adapter,'path':trial.name,'config':c}
    try:
        with log.open('wb') as f:
            proc=subprocess.Popen(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+timeout
                while proc.poll() is None:
                    if cancel is not None and cancel.wait(.2):raise RuntimeError('cancelled')
                    if cancel is None:time.sleep(.2)
                    if time.monotonic()>=deadline:raise RuntimeError('trial timed out')
                code=proc.returncode
            finally:launch.stop_process(proc)
        frame=launch.read_frame(out)
        if code or not frame:raise RuntimeError(f'engine exit {code}; inspect simulation.log')
        row.update(state_hash=frame['worlds'][0]['state_hash'],genome_hash=frame.get('final_genome_hash'))
        if 'lineage_metrics' in frame['worlds'][0]:row['lineage_metrics']=frame['worlds'][0]['lineage_metrics']
        if checkpoint:row['checkpoint']='world.flcp'
        records=read_records(log)
        row.update(score(c,frame,records),status='complete')
        row.update(morphology_study.measure(iter_records(log),c['grid']))
        # Same-density random final-position null; geometry only, not a dynamic control.
        final=frame['worlds'][0]['points'];rng=random.Random(41)
        null=[];null_profiles=[]
        for _ in range(8):
            sample=[(i,0,rng.random()*c['grid'],rng.random()*c['grid']) for i in range(len(final))]
            null.append(sum(h['area'] for h in morphology_study.cavities(sample,c['grid'])))
            null_profiles.append(morphology_study.mixed_density_profile(sample,c['grid'])['mixed_score'])
        del sample
        pts=[(p['slot'],p['born'],p['x'],p['y']) for p in final]
        real=sum(h['area'] for h in morphology_study.cavities(pts,c['grid']))
        profile=morphology_study.mixed_density_profile(pts,c['grid'])
        null_mixed=sum(null_profiles)/len(null_profiles)
        row.update(profile,final_cavity_area=real,uniform_cavity_area_mean=sum(null)/len(null),uniform_mixed_score_mean=null_mixed)
        # Prioritize persistent spatial structure WITHOUT rewarding cells internally.
        # Null-adjusted contrast + observed neighbor retention supplement activity.
        excess=max(0.,profile['mixed_score']-null_mixed)
        retention=row.get('neighbor_retention') or 0.
        temporal=row.get('mean_mixed_score') or 0.
        row['ecology_score']=row['score']
        # A tracked rim contributes only with final cavity area above the uniform null.
        # This is a screening preference, not a cell-level reward or membrane proof.
        rim_span=row.get('max_rim_track_span',0)/max(1,c['ticks'])
        rim_area=max(0.,real-sum(null)/len(null))/max(1,c['grid']**2)
        row['rim_candidate_score']=min(1.,rim_span*5)*min(1.,rim_area*20)
        row['morphology_score']=.85*min(1.,2*excess+temporal)*(.35+.65*retention)+.15*row['rim_candidate_score']
        row['score']=.65*row['ecology_score']+.35*row['morphology_score']
        # Distinguish density, retention, movement and void structure, not
        # merely how many dense bins exist in a final still image.
        row['features']=[profile['background_coverage'],profile['dense_fraction'],
                         profile['void_fraction_4'],row.get('neighbor_retention_all') or 0.,
                         ((row.get('local_velocity_alignment') or 0.)+1)/2,
                         min(1.,row['activity']*4),min(1.,row['turnover']/4),
                         min(1.,rim_span),row['density_gini'],
                         profile['largest_dense_group']/max(1,len(final)),min(1.,row['lag']*4),
                         min(1.,row.get('mean_dense_fraction') or 0.)]
        row['descriptor']=[min(5,int(max(0,v)*6)) for v in (profile['dense_fraction'],profile['void_fraction_4'],row['features'][3],row['features'][5])]
        from preview import write_preview
        write_preview(trial/'preview.png',frame['worlds'][0]['points'],c['grid'])
        write_motion_preview(log,trial/'motion.svg',c['grid'])
    except Exception as e:
        row.update(valid=False,status='failed',error=str(e))
    (trial/'result.json').write_text(json.dumps(row,indent=2),encoding='utf-8');return row


NOVELTY_RADIUS=.055  # normalized RMS feature distance; experimental screening threshold

def feature_distance(a,b):
    x=a.get('features');y=b.get('features')
    if not x or not y or len(x)!=len(y):return None
    return math.sqrt(sum((u-v)**2 for u,v in zip(x,y))/len(x))


def archive_update(archive,row):
    if not row.get('valid'):
        row['archive_decision']='ineligible';return
    # Nearest-feature competition is independent of founder IDs/colours.
    # Distinct phenotypes may occupy the same coarse descriptive bin.
    if row.get('features'):
        near=[(feature_distance(row,r),k,r) for k,r in archive.items() if feature_distance(row,r) is not None]
        if near:
            distance,key,old=min(near,key=lambda x:(x[0],x[2]['id']))
            row['nearest_distance']=distance
            if distance<NOVELTY_RADIUS:
                if row['score']<=old['score']:
                    row['archive_decision']='similar phenotype';return
                row['archive_decision']='replaced similar phenotype';old['archive_decision']='retired';del archive[key]
            else:row['archive_decision']='novel phenotype'
        else:row['archive_decision']='first phenotype'
        archive[tuple(row['descriptor'])+(row['id'],)]=row;return
    # Legacy/mock rows without normalized features retain old bin semantics.
    key=tuple(row['descriptor']);old=archive.get(key)
    if old is None or row['score']>old['score']:archive[key]=row


def thumbnail(folder,row):
    if (folder/row['path']/'preview.png').is_file():
        name=html.escape(row['path']);return f'<img class="preview" src="{name}/preview.png" alt="Optical rendering of actual final cell positions">'
    try:
        f=launch.read_frame(folder/row['path']/'out');w=f['worlds'][0];n=f['grid'];pts=w['points'];step=max(1,math.ceil(len(pts)/2000))
        circles=''.join(f'<circle cx="{p["x"]/n*144:.2f}" cy="{p["y"]/n*144:.2f}" r="1" fill="hsl({p["founder"]*137.508%360:.1f},62%,66%)"/>' for p in pts[::step]);return '<svg viewBox="0 0 144 144" role="img" aria-label="Final cell positions (sampled)"><rect width="144" height="144" fill="#071016"/>'+circles+'</svg>'
    except (KeyError,TypeError,ValueError,ZeroDivisionError):return ''


def archive_links(folder,row):
    name=html.escape(row['path']);base=folder/row['path'];links=[f'<a href="{name}/config.json" download>Replay config</a>',f'<a href="{name}/result.json">Metrics</a>']
    if (base/'motion.svg').is_file():links.append(f'<a href="{name}/motion.svg">Motion preview</a>')
    if (base/'world.flcp').is_file():links.append(f'<a href="{name}/world.flcp" download>Exact checkpoint</a>')
    return ' · '.join(links)


def write_archive(folder,rows,archive):
    (folder/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    champs=representative_rows(archive,limit=24)
    (folder/'archive.json').write_text(json.dumps(sorted(archive.values(),key=lambda r:(-r['score'],r['id'])),indent=2),encoding='utf-8')
    fields=['id','parent','adapter','status','valid','score','activity','lag','turnover','density_gini','resource_gini','saturation','population','generation','births','deaths','immigrants','immigration_energy','food_energy','kills','grazes','lineages','ticks','ticks_per_second','samples','descriptor','features','nearest_distance','archive_decision','search_regime','morph_samples','sample_interval_min','sample_interval_max','neighbor_retention','neighbor_intervals','neighbor_pair_survival','neighbor_retention_all','local_velocity_alignment','cavity_fraction','max_cavities','max_cavity_area','overlap_intervals','cavity_intervals','max_rim_track_span','rim_track_matches','rim_candidate_score','final_cavity_area','uniform_cavity_area_mean','mean_background_coverage','mean_dense_fraction','peak_largest_dense_group','mean_mixed_score','background_coverage','dense_fraction','void_fraction_4','uniform_void_fraction_4','largest_dense_group','mixed_score','uniform_mixed_score_mean','ecology_score','morphology_score','arm','seed','path','error']
    with (folder/'results.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');wr.writeheader();wr.writerows(rows)
    cards=[]
    for row in champs:
        links=archive_links(folder,row);cards.append(f'<article>{thumbnail(folder,row)}<h2>#{row["id"]:04d} · {row["score"]:.3f}</h2><p>{row["population"]:,} cells · Gen {row["generation"]} · {row["ticks_per_second"]:.1f} t/s</p><p>Background {row.get("background_coverage",0):.1%} · dense groups {row.get("dense_fraction",0):.1%}</p><p>Seed {row["config"]["seed"]} · {html.escape(row.get("search_regime",""))} · bin {row["descriptor"]}</p>{links}</article>')
    page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>FLUTTER discovery archive</title><style>body{font:14px system-ui;background:#0b1016;color:#d7e4e8;margin:24px}h1{font-size:26px}h2{font-size:15px}p{color:#a7b7c1;margin:8px 0}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}article{background:#131e28;border:1px solid #2b404a;padding:12px;border-radius:8px}svg,.preview{width:100%;border-radius:4px;image-rendering:auto}a{color:#80ead1}</style><h1>FLUTTER · Discovery archive</h1>'+f'<p>{len(rows)} attempts · {len(archive)} retained phenotype niches · {len(champs)} shown · final snapshots only. Heuristic screening for mixed-density worlds and persistence; optical thumbnails are not membrane validation.</p><p>Import a replay config in the observatory, choose three adapter indices, set an intervention and start a matched experiment. Close the search first if using the same GPU.</p><p><a href="results.csv">All results (CSV)</a> · <a href="archive.json">Archive (JSON)</a> · <a href="search.json">Build and search manifest</a></p><main>'+(''.join(cards) if cards else '<p>No eligible candidates yet.</p>')+'</main>'
    attempts=''.join(f'<tr><td>#{r["id"]:04d}</td><td>{html.escape(r.get("search_regime",""))}</td><td>{r["config"]["seed"]}</td><td>{html.escape(r.get("archive_decision",r["status"]))}</td><td>{archive_links(folder,r)}</td></tr>' for r in rows)
    page+='<h2>All attempts</h2><table style="width:100%;text-align:left;border-spacing:12px 6px"><thead><tr><th>Trial</th><th>Regime</th><th>Seed</th><th>Disposition</th><th>Files</th></tr></thead><tbody>'+attempts+'</tbody></table>'
    (folder/'atlas.html').write_text(page,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',action='store_true',help='Keep exact world A per trial (large)')
    p.add_argument('--resume-search',type=Path,help='Extend a compatible completed search')
    p.add_argument('--engine',type=Path,default=default_engine());p.add_argument('--adapters',default='auto');p.add_argument('--trials',type=int,default=12);p.add_argument('--ticks',type=int,default=8000);p.add_argument('--every',type=int,default=250);p.add_argument('--seed',type=int,default=42);p.add_argument('--search-seed',type=int,default=701);p.add_argument('--seed-policy',choices=('vary','fixed'),default='vary');p.add_argument('--exploration',choices=('wide','focused','genome','both'),default='wide');p.add_argument('--timeout',type=int,default=1800);p.add_argument('--base',type=Path);p.add_argument('--output',type=Path);p.add_argument('--grid',type=int);p.add_argument('--initial',type=int);p.add_argument('--capacity',type=int);a=p.parse_args()
    if not 1<=a.trials<=10000 or a.timeout<1 or a.every<1 or a.ticks//a.every<4:p.error('Require 1..10000 trials, positive timeout and at least four analysis intervals.')
    engine=str(a.engine.resolve(strict=True));listing=subprocess.run([engine,'--list-adapters'],cwd=ROOT,capture_output=True,text=True,check=True);found=launch.parse_adapters(listing.stdout+'\n'+listing.stderr)
    ids=[launch.choose_adapters(found)[0]] if a.adapters=='auto' else list(dict.fromkeys(int(v) for v in a.adapters.split(',')))
    for i in ids:launch.choose_adapters(found,f'{i},{i},{i}')
    base=launch.REFERENCE_TEMPLATE.copy()
    if a.base:
        obj=json.loads(a.base.read_text(encoding='utf-8'));
        if isinstance(obj,dict) and obj.get('format')=='flutter-setup':
            if obj.get('version')!=1 or not isinstance(obj.get('config'),dict):raise SystemExit('Unsupported named setup format')
            obj=obj['config']
        base.update({k:v for k,v in obj.items() if k in launch.DEFAULT or k in ('genome_seed','spatial_seed','cohort_percent')})
    base.update({k:getattr(a,k) for k in ('grid','initial','capacity') if getattr(a,k) is not None});base.update(ticks=a.ticks,every=a.every,seed=a.seed,perturb='none',intervention_tick=0,target_mode=0,slot=0,affinity=0,chemotaxis=0,adapters=f'{ids[0]},{ids[0]},{ids[0]}');launch.validate(base,found)
    folder=(a.resume_search or a.output or ROOT/'discovery'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve();rng=random.Random(a.search_seed);archive={};rows=[];seen=set();cancel=threading.Event()
    import hashlib
    manifest=dict(base=base,search_seed=a.search_seed,adapters=ids,seed_policy=a.seed_policy,
                  exploration=a.exploration,checkpoints=a.checkpoints,novelty_radius=NOVELTY_RADIUS,
                  engine_sha256=hashlib.sha256(Path(engine).read_bytes()).hexdigest(),
                  search_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.resume_search:
        previous=json.loads((folder/'search.json').read_text(encoding='utf-8'))
        planned=previous.pop('trials')
        if a.trials<planned or any(int(t.name[6:])>=a.trials for t in folder.glob('trial-*') if t.name[6:].isdigit()):
            p.error('Resume requires at least the previous trial count')
        if previous!=manifest:p.error('Search parameters or build changed')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'search.json').write_text(json.dumps(manifest|dict(trials=a.trials),indent=2),encoding='utf-8')
    print('Discovery output:',folder,flush=True)
    # Synchronous rounds keep candidate selection independent of GPU completion order.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
        try:
            for offset in range(0,a.trials,len(ids)):
                jobs=[]
                for j,adapter in enumerate(ids[:a.trials-offset]):
                    i=offset+j;c,parent,label=candidate(base,i,archive,rng,seen,a.seed_policy,a.exploration)
                    trial=folder/f'trial-{i:04d}'
                    if a.resume_search and trial.exists():
                        if not (trial/'result.json').exists():
                            p.error(f'Incomplete trial {i}. Preserve its files outside the search folder before retrying.')
                        row=json.loads((trial/'result.json').read_text(encoding='utf-8'))
                        if row['config']!=c|{'adapters':f'{adapter},{adapter},{adapter}'}:
                            p.error(f'Replayed configuration differs at {i}')
                        row['search_regime']=label
                        jobs.append((label,row))
                    else:
                        jobs.append((label,pool.submit(run_trial,engine,folder,i,adapter,c,parent['id'] if parent else None,a.timeout,cancel,a.checkpoints)))
                for label,job in jobs:
                    if isinstance(job,dict):
                        rows.append(job)
                        archive_update(archive,job)
                        continue
                    row=job.result();row['search_regime']=label;rows.append(row);archive_update(archive,row);(folder/row['path']/'result.json').write_text(json.dumps(row,indent=2),encoding='utf-8');print(f"Trial {row['id']:04d}: {row['status']} score={row.get('score','n/a')} archive={len(archive)}",flush=True)
                if any(not isinstance(job,dict) for _,job in jobs) or offset+len(jobs)==a.trials:
                    write_archive(folder,rows,archive)
        except KeyboardInterrupt:
            cancel.set();print("Cancelling active trials; completed results retained.",flush=True)
    print('Open',folder/'atlas.html',flush=True)

if __name__=='__main__':main()
