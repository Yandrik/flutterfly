"""Exercise binary fetch/decode and actual fullscreen toggles in Chromium with mock HTTP."""
import os,sys,json,base64
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
from analysis_wire_checks import fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
base=launch.DEFAULT|launch.REFERENCE_TEMPLATE
meta={'version':'0.29','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v,'primary':i<6} for i,(n,d,v) in enumerate(launch.PRESETS)],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
packet,frame=fixture();raw=base64.b64encode(packet).decode()
stub='''<script>window.mockMeta=__META__;window.binary=Uint8Array.from(atob('__WIRE__'),s=>s.charCodeAt(0)).buffer;window.mockState={phase:'idle',message:'Ready',run:null,has_frame:false};window.fetch=async(path,opt)=>{if(path.startsWith('/api/frame')){window.binaryRequested=path.includes('format=binary');return {ok:true,status:200,headers:{get:k=>k==='Content-Type'?'application/octet-stream':k==='ETag'?'1':null},arrayBuffer:async()=>window.binary};}return {ok:true,json:async()=>path==='/api/meta'?mockMeta:path==='/api/checkpoints'||path==='/api/universe/searches'?[]:mockState};};</script>'''.replace('__META__',json.dumps(meta)).replace('__WIRE__',raw)
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':900});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
 page.evaluate("()=>{mockState={phase:'completed',message:'Ready',run:'binary',has_frame:true,frame_version:'1',config:form()};return poll();}")
 page.wait_for_function("last?.tick===23 && !!document.querySelector('.canvas-fullscreen')")
 assert page.evaluate('binaryRequested && last.worlds[0].points[0].hidden instanceof Int16Array && last.worlds[0].density instanceof Uint32Array')
 button=page.locator('article[data-world="0"] .canvas-fullscreen');assert button.get_attribute('aria-label')=='Enter fullscreen';button.click();page.wait_for_function("document.fullscreenElement?.classList.contains('canvas-stack')");page.wait_for_function("document.querySelector('article[data-world=\"0\"] .canvas-fullscreen').getAttribute('aria-label')==='Exit fullscreen'");r=page.evaluate("()=>{const r=document.fullscreenElement.getBoundingClientRect(),c=document.fullscreenElement.querySelector('canvas').getBoundingClientRect();return [r.width,r.height,innerWidth,innerHeight,c.width,c.height]}");assert abs(r[0]-r[2])<2 and abs(r[1]-r[3])<2 and abs(r[4]-r[5])<2 and r[4]>=r[2]-2 and r[5]>=r[3]-2,r
 button.click();page.wait_for_function('document.fullscreenElement===null');page.wait_for_function("document.querySelector('article[data-world=\"0\"] .canvas-fullscreen').getAttribute('aria-label')==='Enter fullscreen'");assert not errors,errors;b.close()
print('PASS: binary HTTP request/typed arrays; real fullscreen enter/exit; viewport coverage and square geometry.')
