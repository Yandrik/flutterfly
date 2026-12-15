"""Chromium mock-manager tests. No native GPU assertions."""
import os,sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
base=launch.REFERENCE_TEMPLATE
meta={'version':'0.34','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v,'primary':i<len(launch.ACTIVE_PRESETS)} for i,(n,d,v) in enumerate(launch.PRESETS)],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
stub='<script>window.requests=[];window.fetch=async(path,opt)=>{if(opt?.body)requests.push([path,JSON.parse(opt.body)]);return {ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false}}}</script>'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
 # Help is hidden on focus, appears only on explicit click, then closes on click/Escape.
 page.locator('#presetDesc summary').click();assert page.locator('#presetDesc p').first.is_visible();page.locator('#presetDesc summary').click();assert not page.locator('#presetDesc p').first.is_visible()
 help=page.locator('button[aria-label="Help: World width (field units)"]');help.evaluate("e=>{for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true}");help.focus();assert not page.locator('#helpPop').is_visible();help.click();assert page.locator('#helpPop').is_visible();help.click();assert not page.locator('#helpPop').is_visible();help.click();page.keyboard.press('Escape');assert not page.locator('#helpPop').is_visible()
 # Fixture contains 3 distinguishable worlds with actual signed field arrays.
 page.evaluate("""()=>{busy=true;run='test';currentStatus={config:form(),phase:'running'};const n=32;last={tick:64,grid:n,intervention:{status:'none'},worlds:['A','B','C'].map((name,i)=>({name,points:[],population:0,total_energy:0,field_energy:0,reserve_energy:0,births:0,deaths:0,mean_generation:0,density:new Uint32Array(n*n),resources:new Uint32Array(n*n),reserve:new Uint32Array(n*n),signals:Array.from({length:13},(_,c)=>Int32Array.from({length:n*n},(_,j)=>Math.round(900*Math.sin(j%n*.2+c+i)*Math.cos(Math.floor(j/n)*.18))))}))};setupPanels(last);$('empty').hidden=true;$('layout').value='compare';$('worlds').dataset.layout='compare';$('analysisNow').disabled=false;draw();}""")
 # Default no overlays; toggling only A does not alter B or pending physics.
 before=page.evaluate('form()');a=page.locator('article[data-world="0"] .canvas-signals');c=page.locator('article[data-world="1"] .canvas-signals');page.locator('article[data-world="0"] .canvas-view-dock>summary').click();page.locator('article[data-world="0"] [data-view-tab="1"]').click();a.locator('[data-signal="2"]').check();assert page.evaluate('signalSelection(0)')==[1];assert page.evaluate('signalSelection(1)')==[];assert page.evaluate('form()')==before
 assert '64' in a.locator('.note').inner_text();assert page.evaluate('panels[0].signalCache.size')==1
 assert page.evaluate('()=>{const p=panels[0].signalCache.get(1).path;draw();return p===panels[0].signalCache.get(1).path}')
 # Signal overlay respects legacy selection and supports independently disabling all.
 page.locator('article[data-world="0"] [data-view-tab="0"]').click();page.locator('article[data-world="0"] [data-mirror="field"]').select_option('contours');assert page.evaluate('signalSelection(1)')==[0,5,10];page.locator('article[data-world="1"] .canvas-view-dock>summary').click();page.locator('article[data-world="1"] [data-view-tab="1"]').click();c.locator('button',has_text='None').click();assert page.evaluate('signalSelection(1)')==[];assert page.evaluate('panels[1].signalCache.size')==0
 # The one-shot analysis button is explicitly opt-in; toggles never submit a new config.
 page.locator('article[data-world="0"] [data-view-tab="0"]').click();page.locator('article[data-world="0"] [data-mirror="analysisNow"]').click();page.wait_for_function("requests.some(([p,c])=>p==='/api/analysis'&&c.run==='test')")
 assert page.evaluate('makeSetup().signal_overlays')==[[1],[],None]
 page.evaluate("()=>{const s=makeSetup();s.signal_overlays=[[4,4,99,-1,'bad'],null,[2]];loadSetup(s);}");assert page.evaluate('signalMasks')==[[4],None,[2]]
 # Fullscreen remains usable, including panel and escape icon.
 page.locator('article[data-world="0"] .canvas-fullscreen').click();page.wait_for_function('document.fullscreenElement!==null');page.locator('article[data-world="0"] [data-view-tab="1"]').click();assert a.is_visible();assert a.locator('[data-signal="5"]').is_checked();page.locator('article[data-world="0"] .canvas-fullscreen').click();page.wait_for_function('document.fullscreenElement===null');assert not errors,errors;b.close()
print('PASS: independent signal overlays, cached geometry, legacy modes, on-demand sampling, setup import, fullscreen, click-only help.')
