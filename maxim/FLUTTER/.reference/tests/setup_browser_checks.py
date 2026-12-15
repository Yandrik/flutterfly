"""Named setups, roundtrip, persistence, legacy JSON and active export; mock manager."""
import json, os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
base=launch.REFERENCE_TEMPLATE.copy()
meta={'version':'0.23','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|p} for n,d,p in launch.PRESETS],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
active=base|{'seed':321}
stub='<script>window.requests=[];window.fetch=async (path,options)=>{if(options?.body)window.requests.push([path,JSON.parse(options.body)]);return {ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false,config:'+json.dumps(active)+'}}};</script>'
html=html_fixture(root).replace('<script>',stub+'<script>',1)
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 storage='<script>window.setupStorage={};Object.defineProperty(window,"localStorage",{value:{getItem:k=>setupStorage[k]??null,setItem:(k,v)=>{setupStorage[k]=v}}});</script>';page.set_content(html.replace('<script>',storage+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
 page.locator('#appearance').evaluate('e=>e.open=true');page.fill('#setupName','Colony / 42');page.fill('#c_seed','42');page.select_option('#renderStyle','peer');page.select_option('#color','neural');page.locator('#appearance').evaluate('e=>e.open=true');page.locator('#fluorescenceThreshold').evaluate("e=>{e.value='0.64';e.dispatchEvent(new Event('input'))}")
 page.locator('#configurationFold').evaluate('e=>e.open=true');page.locator('#environmentSetup').evaluate('e=>e.open=true');page.locator('#bankOptions').evaluate('e=>e.open=true');page.fill('#genomeSeed','17');page.fill('#spatialSeed','29');page.locator('#configurationFold').evaluate('e=>e.open=true');page.locator('#setupLibrary').evaluate('e=>e.open=true');expected=page.evaluate('form()');page.click('#storeSetup');assert page.locator('#savedSetup').input_value()=='Colony / 42'
 with page.expect_download() as dl:page.click('#saveConfig')
 setup=json.loads(dl.value.path().read_text());assert dl.value.suggested_filename=='Colony-42.flutter.json';assert 'profile_shuffle' not in setup and setup['config']==expected and setup['appearance']['fluorescenceThreshold']=='0.64';launch.validate(setup['config'],{0:('DiscreteGpu','Vulkan','Mock GPU')})
 with page.expect_download() as dl:page.click('#exportRaw')
 assert json.loads(dl.value.path().read_text())==expected
 with page.expect_download() as dl:page.click('#exportActive')
 assert json.loads(dl.value.path().read_text())['config']==active
 saved=page.evaluate('setupStorage');page.close();page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);page.set_default_timeout(5000);page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html.replace('<script>',storage.replace('setupStorage={}','setupStorage='+json.dumps(saved))+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled");page.locator('#configurationFold').evaluate('e=>e.open=true');page.locator('#setupLibrary').evaluate('e=>e.open=true');page.select_option('#savedSetup','Colony / 42');page.click('#loadSetup');assert page.evaluate('form()')==expected;assert page.locator('#renderStyle').input_value()=='peer' and page.locator('#color').input_value()=='neural';assert page.locator('#fluorescenceThreshold').input_value()=='0.64'
 page.locator('#configFile').set_input_files({'name':'test.flutter.json','mimeType':'application/json','buffer':json.dumps(setup|{'config':expected|{'seed':456},'profile_shuffle':{'seed':701,'vary':True}}).encode()});page.wait_for_function("document.querySelector('#c_seed').value==='456'");assert page.evaluate('form()')==expected|{'seed':456}
 page.locator('#configFile').set_input_files({'name':'legacy.json','mimeType':'application/json','buffer':json.dumps(base).encode()});page.wait_for_function("document.querySelector('#setupName').value==='legacy'");assert page.evaluate('form()')==base
 page.locator('#configFile').set_input_files({'name':'bad.json','mimeType':'application/json','buffer':json.dumps(setup|{'version':9}).encode()});page.wait_for_function("document.querySelector('#error').textContent.includes('Unsupported')");assert page.evaluate('form()')==base
 page.select_option('#savedSetup','Colony / 42');page.on('dialog',lambda dialog:dialog.accept());page.click('#deleteSetup');assert page.locator('#savedSetup option').count()==1
 assert not errors,errors;b.close()
print('PASS: named portable setup, raw config, running config, persisted library, import/restore, legacy JSON, version rejection, deletion.')
