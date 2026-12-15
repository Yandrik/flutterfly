"""Mock manager transport, real Chromium DOM/canvas: no analytical snapshot needed.
Does not require a native GPU or claim native shader validation.
"""
import json, os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch
from config import PEER_DEVELOPMENT
meta=dict(native_available=True,version='0.45',environments=launch.catalog(),schema={k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},presets=[dict(name=n,description=d,config=launch.DEFAULT|v,primary=i<len(launch.ACTIVE_PRESETS)) for i,(n,d,v) in enumerate(launch.PRESETS)],initial=PEER_DEVELOPMENT,defaults=launch.DEFAULT,adapters={'0':'Mock GPU'},token='mock')
html=html_fixture(ROOT)
for name in ('native-protocol.js','native-runtime.js'):
    html=html.replace(f'<script defer="" src="/{name}"></script>',f'<script>{(ROOT/"web"/name).read_text()}</script>')
assert 'const PAYLOAD = 46' in html and 'function pollWorld' in html
stub='''<script>
window.mock={status:{phase:'idle',message:'Ready',run:null,has_frame:false},ready:false,sequence:0,controls:[],starts:[],viewers:[],live:0,analysis:0};
const MOCK_META=__META__;
function mockJSON(x){return new Response(JSON.stringify(x),{headers:{'Content-Type':'application/json'}});}
window.fetch=async(path,options={})=>{
 const m=window.mock,u=new URL(path,'http://localhost'),p=u.pathname;
 if(options.signal?.aborted)throw new DOMException('Aborted','AbortError');
 if(p==='/api/meta')return mockJSON(MOCK_META);
 if(p==='/api/checkpoints'||p==='/api/universe/searches')return mockJSON([]);
 if(p==='/api/status')return mockJSON(m.status);
 if(p==='/api/start'){const body=JSON.parse(options.body);m.starts.push(body);const config={...body};delete config.native_presentation;m.sequence=0;m.status={phase:'running',message:'Running',run:'mock-'+m.starts.length,config,has_frame:false,native_observation:body.native_presentation.backend==='native',native_presentation:body.native_presentation,view_mode:'observe120'};return mockJSON(m.status);}
 if(p==='/api/native/viewer'){m.viewers.push(JSON.parse(options.body));return mockJSON({ok:true});}
 if(p==='/api/native/control'){if(options.method==='POST'){m.controls.push(JSON.parse(options.body));return mockJSON({sequence:m.controls.length});}return mockJSON({ok:true});}
 if(p==='/api/native'){await new Promise(r=>setTimeout(r,25));if(!m.ready||m.sequence>=2)return new Response(null,{status:204});const seq=++m.sequence,w=32,h=16;const bytes=new Uint8Array(46+w*h*4),v=new DataView(bytes.buffer);bytes.set([70,76,78,50]);v.setUint32(4,seq,true);v.setUint32(8,seq*5,true);v.setUint32(12,seq*5,true);v.setUint16(16,w,true);v.setUint16(18,h,true);v.setUint8(20,0);v.setUint8(21,95);v.setFloat32(22,NaN,true);v.setUint32(42,Number(u.searchParams.get('world')),true);for(let i=46;i<bytes.length;i+=4)bytes.set([23,140,210,255],i);return new Response(bytes,{headers:{'ETag':'"'+seq+'"','Content-Type':'application/octet-stream'}});}
 if(p==='/api/frame')m.analysis++;
 if(p==='/api/live')m.live++;
 return mockJSON({});
};</script>'''.replace('__META__',json.dumps(meta))
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':950});page.set_default_timeout(10000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(html.replace('<script>',stub+'<script>',1),wait_until='domcontentloaded')
    page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
    page.evaluate("()=>{apply({...form(),experiment_mode:1,perturb:'none',grid:128,initial:625,capacity:5000});$('rendererMode').value='native';$('start').click();}")
    page.wait_for_function("document.querySelector('.native-waiting .native-frame') && mock.viewers.some(x=>x.active)")
    assert page.evaluate("()=>last===null && $('empty').hidden && mock.analysis===0 && mock.live===0 && mock.starts.length===1")
    page.evaluate('mock.ready=true')
    page.wait_for_function("FlutterNative.frame(0)?.protocol.tick===10")
    assert page.evaluate("()=>[...panels[0].nativeCanvas.getContext('2d').getImageData(0,0,1,1).data].join(',')==='23,140,210,255' && !panels[0].c.parentElement.classList.contains('native-waiting') && last===null")
    page.evaluate("()=>{$('nativeOptics').value='peer';$('nativeOptics').dispatchEvent(new Event('change'));}")
    page.wait_for_function("mock.controls.some(x=>x.optical_style==='peer')")
    assert page.evaluate("()=>$('coreScale').disabled && !$('rendererMode').disabled")
    page.evaluate("()=>{$('nativeOptics').value='flutter';$('nativeOptics').dispatchEvent(new Event('change'));$('coreScale').value='1.25';$('coreScale').dispatchEvent(new Event('input'));$('rendererMode').value='legacy';$('rendererMode').dispatchEvent(new Event('change'));}")
    page.wait_for_function("mock.controls.some(x=>x.optical_style==='flutter'&&x.core_scale===1.25)")
    assert page.evaluate("()=>$('rendererMode').value==='legacy' && currentStatus.native_observation && ! $('coreScale').disabled && $('rendererHint').textContent.includes('Restart')")
    assert page.evaluate("()=>{const before=nativePresentationOptions(false).camera; $('c_grid').value='256';const after=nativePresentationOptions(false).camera;return before.join(',')===after.join(',');}")
    page.evaluate("()=>$('start').click()")
    page.wait_for_function("mock.starts.length===2 && currentStatus.native_observation===false")
    assert page.evaluate("()=>mock.starts[1].native_presentation.backend==='legacy' && !document.body.classList.contains('native-observation-active')")
    assert not errors,errors
    browser.close()
print('PASS: native canvas and viewer before snapshots, real RGBA presentation without pause, live optics controls, active camera config, deferred backend switch.')
