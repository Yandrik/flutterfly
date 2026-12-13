"""Real browser seed controls + request/CLI verification (mock manager, no GPU)."""
import json, os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tools'))
import launch
base=launch.REFERENCE_TEMPLATE.copy()
meta={'version':'0.22.1','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|p} for n,d,p in launch.PRESETS],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    stub='<script>window.requests=[];window.fetch=async (path,options)=>{if(options?.body)window.requests.push([path,JSON.parse(options.body)]);return {ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false}}};</script>'
    page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded')
    page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
    assert page.locator('#c_seed').count()==1 and page.locator('#c_seed').is_visible()
    assert not page.locator('#worldSetup').evaluate('e=>e.open')
    assert page.evaluate('form()')==base
    page.fill('#c_seed','123456789');c=page.evaluate('form()');assert c==base|{'seed':123456789}
    assert 'genome 123456789' in page.locator('#seedSummary').text_content().lower();assert page.locator('#seedSummary').is_hidden()
    page.click('#random');new=page.evaluate('form()');assert new['seed']!=c['seed'] and 0<=new['seed']<=2147483647
    assert new==c|{'seed':new['seed']}
    page.locator('#configurationFold').evaluate('e=>e.open=true');page.locator('#environmentSetup').evaluate('e=>e.open=true')
    assert page.locator('#environmentSeed').count()==0
    page.click('#randomizeEnvironment');c=page.evaluate('form()');assert c['seed']==new['seed'];page.click('#undoEnvironment');assert page.evaluate('form()')==new
    page.locator('#bankOptions').evaluate('e=>e.open=true')
    page.fill('#genomeSeed','17');page.fill('#spatialSeed','29');assert page.evaluate('form()')==new|{'genome_seed':17,'spatial_seed':29}
    summary=page.locator('#seedSummary').inner_text().lower();assert 'genome 17' in summary and 'placement 29' in summary
    page.fill('#c_seed','555');assert page.evaluate('form()')['genome_seed']==17
    page.click('#start');page.wait_for_function("window.requests.some(r=>r[0]==='/api/start')")
    raw=page.evaluate("window.requests.find(r=>r[0]==='/api/start')[1]");
    for key in ('save_checkpoint','profile_start_tick','gpu_profile','analysis_policy','resume_checkpoint','view_mode'):raw.pop(key,None)
    c,ids=launch.validate(raw,{0:('DiscreteGpu','Vulkan','Mock GPU')});args=launch.engine_args('mock',c,ids,'out')
    for key,val in [('--seed','555'),('--genome-seed','17'),('--spatial-seed','29')]:assert args[args.index(key)+1]==val
    assert '--environment-seed' not in args
    assert not errors,errors
    browser.close()
print('PASS: visible editable world seed, non-repeating randomization, entropy randomization preserves simulation seed, explicit overrides, start payload and engine CLI forwarding.')
