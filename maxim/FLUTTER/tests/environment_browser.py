"""Real Chromium, mock manager; test actual entropy randomization and scoped undo."""
import os,sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
base=launch.REFERENCE_TEMPLATE
meta={'version':'0.25','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v,'primary':i<6} for i,(n,d,v) in enumerate(launch.PRESETS)],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
stub='<script>window.fetch=async(path,opt)=>({ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false}})</script>'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
 assert page.evaluate('form()')==base
 page.locator('#configurationFold').evaluate('e=>e.open=true');page.locator('#environmentSetup').evaluate('e=>e.open=true');page.locator('#bankOptions').evaluate('e=>e.open=true');page.fill('#genomeSeed','17');page.fill('#spatialSeed','29');page.select_option('#environmentProfile_genomes','4 genomes · 1/4 each');page.fill('#percentages','10,20,30,40');before=page.evaluate('form()');assert before['genome_groups']==4
 for name in ['environmentSeed','newEnvironmentSeed','restartShuffle','shuffleSequence','varyEnvironment']:assert page.locator('#'+name).count()==0
 protected=page.evaluate('FlutterEnvironments.protectedKeys.filter(k=>k!=="turnover_rate")');seen=set()
 for _ in range(12):
  page.click('#randomizeEnvironment');c=page.evaluate('form()');launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock GPU')});assert all(c.get(k)==before.get(k) for k in protected+['seed','grid','initial','capacity','experiment_mode']);seen.add(json.dumps(c,sort_keys=True));page.click('#undoEnvironment');assert page.evaluate('form()')==before
 assert len(seen)>=10
 page.click('#shuffle_energy');c=page.evaluate('form()');keys=next(k['keys'] for k in meta['environments']['categories'] if k['id']=='energy');assert all(c.get(k)==before.get(k) for k in before if k not in keys)
 if c!=before:page.click('#undoEnvironment')
 assert page.evaluate('form()')==before
 page.click('#shuffle_genomes');c=page.evaluate('form()');assert 'cohort_percent' not in c;page.click('#undoEnvironment');assert page.evaluate('form()')==before
 page.locator('#worldSetup').evaluate('e=>e.open=true');page.click('#shuffleWorld');c=page.evaluate('form()');assert c['capacity']<=20000 and c['seed']==before['seed'] and c['cohort_percent']==before['cohort_percent'];launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock GPU')});assert not errors,errors;b.close()
print('PASS: entropy UI, 12 fresh draws, custom frozen cohorts and independent seeds protected, scoped undo, explicit genome and local-world randomization.')
