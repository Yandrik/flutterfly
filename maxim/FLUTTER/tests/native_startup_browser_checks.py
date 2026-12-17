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
meta=dict(native_available=True,version='0.50',environments=launch.catalog(),schema={k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},presets=[dict(name=n,description=d,config=launch.DEFAULT|v,primary=i<len(launch.ACTIVE_PRESETS)) for i,(n,d,v) in enumerate(launch.PRESETS)],initial=PEER_DEVELOPMENT,defaults=launch.DEFAULT,adapters={'0':'Mock GPU'},token='mock')
html=html_fixture(ROOT)
for name in ('native-protocol.js','native-runtime.js'):
    html=html.replace(f'<script defer="" src="/{name}"></script>',f'<script>{(ROOT/"web"/name).read_text()}</script>')
assert 'const PAYLOAD = 46' in html and 'function pollWorld' in html
stub='''<script>
window.mock={status:{phase:'idle',message:'Ready',run:null,has_frame:false},ready:false,sequence:0,limit:2,controls:[],starts:[],viewers:[],live:0,analysis:0};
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
 if(p==='/api/native'){await new Promise(r=>setTimeout(r,25));if(!m.ready||m.sequence>=m.limit)return new Response(null,{status:204});const seq=++m.sequence,w=32,h=16;const bytes=new Uint8Array(46+w*h*4),v=new DataView(bytes.buffer);bytes.set([70,76,78,50]);v.setUint32(4,seq,true);v.setUint32(8,seq*5,true);v.setUint32(12,seq*5,true);v.setUint16(16,w,true);v.setUint16(18,h,true);v.setUint8(20,0);v.setUint8(21,95);v.setFloat32(22,NaN,true);v.setUint32(42,Number(u.searchParams.get('world')),true);for(let i=46;i<bytes.length;i+=4)bytes.set([23,140,210,255],i);return new Response(bytes,{headers:{'ETag':'"'+seq+'"','Content-Type':'application/octet-stream'}});}
 if(p==='/api/frame')m.analysis++;
 if(p==='/api/live')m.live++;
 return mockJSON({});
};</script>'''.replace('__META__',json.dumps(meta))
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':950});page.set_default_timeout(10000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(html.replace('<script>',stub+'<script>',1),wait_until='domcontentloaded')
    page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
    # No blanket warning for a 512^2 world; actual adapter limits govern warnings.
    page.evaluate("""()=>{meta.auto_adapters=[0,0,0];meta.adapter_limits={0:{name:'Mock GPU',backend:'Vulkan',binding:2147483647,buffer:4294967296}};meta.video_hardware={ffmpeg:null,checks:{av1_nvenc:{status:'FFmpeg unavailable'}},selected:{}};FlutterNative.sync();}""")
    page.wait_for_function("$('streamFFmpeg').textContent==='Unavailable'")
    assert 'FFmpeg unavailable' in page.locator('#streamReason').text_content()
    assert 'Mock GPU' in page.locator('#streamGPU').text_content()
    result=page.evaluate("""()=>{const before=form();apply({...before,grid:512});const normal=$('warning').textContent;meta.adapter_limits[0].binding=1024;estimate();const limited=$('warning').textContent;meta.adapter_limits[0].binding=2147483647;apply(before);return [normal,limited]}""")
    assert not result[0] and 'Mock GPU' in result[1],result
    defaults=page.evaluate("()=>({color:$('color').value,edge:$('edgeMode').value,fps:$('nativeFps').value})")
    assert defaults=={'color':'identity','edge':'lineage','fps':'60'},defaults
    # Balanced is the default. The estimate reacts to manual inputs without
    # correcting or changing those inputs, and global randomization is undoable.
    gauge=page.evaluate("""()=>{const before=form();apply({...before,supply:0,ambient:0});const harsh=$('survivalValue').textContent,low=Number($('survivalMeter').getAttribute('aria-valuenow'));apply({...form(),ambient:12});const high=Number($('survivalMeter').getAttribute('aria-valuenow'));apply(before);const c=form();$('randomizeEnvironment').click();const b=form();$('undoEnvironment').click();return {mode:$('randomizationMode').value,harsh,low,high,unchanged:JSON.stringify(c)===JSON.stringify(form()),sameLifecycle:Boolean(c.turnover_rate)===Boolean(b.turnover_rate),sameController:c.controller_mode===b.controller_mode,note:$('survivalNote').textContent}}""")
    assert gauge['mode']=='balanced' and gauge['harsh'].startswith('Harsh') and gauge['low']==0 and gauge['high']>gauge['low'] and gauge['unchanged'] and gauge['sameLifecycle'] and gauge['sameController'] and 'Not a survival probability' in gauge['note'],gauge
    page.evaluate("()=>{apply({...form(),experiment_mode:1,perturb:'none',grid:128,initial:625,capacity:5000});$('rendererMode').value='native';$('start').click();}")
    page.wait_for_function("document.querySelector('.native-waiting .native-frame') && mock.viewers.some(x=>x.active)")
    assert page.evaluate("()=>last===null && $('empty').hidden && mock.analysis===0 && mock.live===0 && mock.starts.length===1")
    # Stable server state must not rewrite select values or option attributes.
    writes=page.evaluate("""()=>{
      const targets=new Set(['color','edgeMode','field','nativeFps','streamPreference','nativeSize','nativeOptics','rendererMode','viewMode','layout']);
      const records=[],restore=[];
      for(const [proto,keys] of [[HTMLSelectElement.prototype,['value','disabled']],[HTMLOptionElement.prototype,['disabled','textContent']]])for(const key of keys){
        const d=Object.getOwnPropertyDescriptor(proto,key);if(!d?.set)continue;
        Object.defineProperty(proto,key,{...d,set(v){const id=this.tagName==='SELECT'?this.id:this.closest('select')?.id;if(targets.has(id))records.push([id,key,v]);return d.set.call(this,v);}});restore.push(()=>Object.defineProperty(proto,key,d));
      }
      try{for(let i=0;i<10;i++)acceptStatus(mock.status);}finally{restore.forEach(f=>f());}return records;
    }""")
    assert writes==[],writes
    page.evaluate('mock.ready=true')
    page.wait_for_function("FlutterNative.frame(0)?.protocol.tick===10")
    assert page.evaluate("()=>[...panels[0].nativeCanvas.getContext('2d').getImageData(0,0,1,1).data].join(',')==='23,140,210,255' && !panels[0].c.parentElement.classList.contains('native-waiting') && last===null")
    page.wait_for_function("$('renderRows').textContent.includes('FPS / cap') && $('renderRows').textContent.includes('32 × 16')")
    diag=page.evaluate("""()=>{const dl=$('renderRows'),panel=$('renderDiagnostics'),rail=$('readoutRail'),rows=Object.fromEntries([...dl.querySelectorAll('dt')].map((el,i)=>[el.textContent,dl.children[2*i+1].textContent]));return {rows,atBottom:rail.lastElementChild===panel,below:panel.getBoundingClientRect().top>=$('metrics').getBoundingClientRect().bottom,old:!!document.querySelector('.view-controls #nativeStats'),status:$('nativeStats').textContent}}""")
    assert diag['atBottom'] and not diag['old'] and diag['rows']['FPS / cap'].endswith('/ 60') and diag['rows']['GPU render']=='—' and diag['rows']['Codec']=='RGBA' and diag['rows']['Image tick']=='10',diag
    page.wait_for_function("[...$('renderRows').querySelectorAll('dd')].some(e=>e.textContent.startsWith('0.0 /'))",timeout=5000)
    # Bounds are a transparent overlay over the real native image, not an opaque canvas.
    page.evaluate("()=>{$('worldBoundary').checked=true;$('worldBoundary').dispatchEvent(new Event('change'));}")
    assert page.evaluate("()=>{const b=panels[0].nativeBoundary;return !b.hidden&&getComputedStyle(b).backgroundColor==='rgba(0, 0, 0, 0)'&&[...b.getContext('2d').getImageData(1,1,1,1).data][3]===0}")
    assert page.locator('#followCell,#analysisNow,[data-mirror=followCell],[data-mirror=analysisNow]').count()==0
    page.evaluate("()=>{$('worldBoundary').checked=false;$('worldBoundary').dispatchEvent(new Event('change'));mock.status.telemetry={tick:100,active_seconds:2};acceptStatus(mock.status);}")
    page.wait_for_timeout(350)
    page.evaluate("()=>{mock.status.telemetry={tick:220,active_seconds:3};acceptStatus(mock.status);}")
    page.wait_for_function("()=>{const d=$('renderRows');return [...d.querySelectorAll('dt')].some(e=>e.textContent==='Sim TPS'&&e.nextElementSibling.textContent==='120.0')}")
    # A fixed camera and reference density must retain core geometry through population collapse.
    optical=page.evaluate("""()=>{const point={slot:0,born:0,x:64,y:64,vx:.02,vy:0,energy:2048,founder:1,hidden:[0,0,0,0,0,0,0,0]},f={tick:10,grid:128,alpha:1,worlds:[[point,...Array.from({length:99},(_,i)=>({...point,slot:i+1,x:10+i%10,y:10+Math.floor(i/10)}))]]},style=readStyle(),config={initial:625};const cam={x:.5,y:.5,z:4};function core(rows){const p=buildInstances({...f,worlds:[rows]},0,cam,style,640,640,{config});for(let i=0;i<p.settings.coreData.length;i+=8){const a=p.settings.coreData;if(a[i]===.5&&a[i+1]===.5&&a[i+7]===0)return a[i+6];}return null;}return {many:core(f.worlds[0]),few:core([point])};}""")
    assert optical['many'] is not None and optical['many']==optical['few'],optical
    assert page.evaluate("()=>{const old={...view};view.z=1e6;bound();const result=view.z===250&&nativePresentationOptions(false).camera[2]===250;view=old;return result;}")
    page.evaluate("()=>{$('maxBorderRadius').value='1.7';$('maxBorderRadius').dispatchEvent(new Event('input'));}")
    page.wait_for_function("mock.controls.some(x=>x.max_border_radius===1.7)")
    assert page.evaluate("()=>$('maxBorderValue').textContent==='1.7 u'")
    # A widescreen packet cannot dictate the viewport. The sidebars anchor to
    # the page edges and the native image covers the centre without stretching.
    def geometry():
        return page.evaluate("""()=>{const s=panels[0].c.parentElement,r=s.getBoundingClientRect(),c=panels[0].nativeCanvas.getBoundingClientRect(),a=$('appearance').getBoundingClientRect(),m=$('readoutRail').getBoundingClientRect(),stage=$('observatoryStage').getBoundingClientRect(),world=$('worlds').getBoundingClientRect();return {w:r.width,h:r.height,l:r.left,right:r.right,leftRail:a.left,leftEnd:a.right,rightRail:m.left,rightEnd:m.right,stageEnd:stage.right,worldEnd:world.right,imageW:c.width,imageH:c.height,vw:innerWidth,vh:innerHeight}}""")
    before_telemetry=geometry()
    page.evaluate("()=>{$('metrics').replaceChildren(Object.assign(document.createElement('div'),{className:'stat',textContent:'Mock telemetry'}))}")
    after_telemetry=geometry()
    assert page.evaluate("()=>$('renderDiagnostics').getBoundingClientRect().top >= $('metrics').getBoundingClientRect().bottom")
    assert abs(before_telemetry['w']-after_telemetry['w'])<1,(before_telemetry,after_telemetry)
    page.wait_for_function("()=>{const r=panels[0].c.parentElement.getBoundingClientRect(),c=panels[0].nativeCanvas.getBoundingClientRect();return c.width>=r.width-1&&c.height>=r.height-1&&Math.abs(c.width/c.height-2)<.01}")
    dims=geometry()
    assert dims['leftRail']<25 and dims['rightEnd']>dims['vw']-25 and abs(dims['h']-dims['vh'])<2 and dims['l']>=dims['leftEnd'] and dims['right']<=dims['rightRail'],dims
    assert dims['w']>dims['h'] and abs(dims['imageW']/dims['imageH']-2)<.01,dims
    page.wait_for_function("()=>{const r=panels[0].c.parentElement.getBoundingClientRect(),p=mock.controls.at(-1);return p&&Math.abs(p.width/p.height-r.width/r.height)<.005}")
    assert page.evaluate("()=>!$('displayVisual').hidden && $('displayStream').hidden && $('nativeSize').value==='1080x1080' && Math.min(...nativeStreamSize())===1080")
    # On a wide display the center consumes the extra width, rather than staying square.
    page.set_viewport_size({'width':2560,'height':1440})
    page.wait_for_function("()=>{const r=panels[0].c.parentElement.getBoundingClientRect(),p=mock.controls.at(-1);return p&&Math.abs(p.width/p.height-r.width/r.height)<.005&&r.width>r.height*1.3}")
    tall=geometry(); assert tall['w']>2000 and abs(tall['h']-1440)<2 and tall['rightEnd']>2535,tall
    page.set_viewport_size({'width':1500,'height':950})
    page.wait_for_function("()=>{const r=panels[0].c.parentElement.getBoundingClientRect(),p=mock.controls.at(-1);return p&&Math.abs(p.width/p.height-r.width/r.height)<.005}")
    page.locator('#displayStreamTab').click()
    assert page.locator('#nativeSize').is_visible() and not page.locator('#edgeOpacity').is_visible()
    page.locator('#displayStreamTab').press('ArrowLeft')
    assert page.locator('#edgeOpacity').is_visible() and not page.locator('#nativeSize').is_visible()
    # Real fullscreen user gesture (or fixed overlay fallback on restricted browser).
    page.locator('.canvas-fullscreen').first.click()
    page.wait_for_function("document.fullscreenElement===panels[0].c.parentElement || panels[0].c.parentElement.classList.contains('viewport-expanded')")
    page.wait_for_function("mock.controls.some(x=>x.width!==x.height && x.height===1080)")
    full=page.evaluate("""()=>{const s=panels[0].c.parentElement,r=s.getBoundingClientRect(),c=panels[0].nativeCanvas.getBoundingClientRect();return {w:r.width,h:r.height,vw:innerWidth,vh:innerHeight,ratio:c.width/c.height,covered:c.width>=r.width-1&&c.height>=r.height-1}}""")
    assert abs(full['w']-full['vw'])<2 and abs(full['h']-full['vh'])<2 and abs(full['ratio']-2)<.01 and full['covered'],full
    page.locator('.canvas-fullscreen').first.click()
    page.wait_for_function("!document.fullscreenElement && !document.querySelector('.viewport-expanded')")
    page.wait_for_function("()=>{const r=panels[0].c.parentElement.getBoundingClientRect(),p=mock.controls.at(-1);return p&&Math.abs(p.width/p.height-r.width/r.height)<.005}")
    # Restricted fullscreen API still gets a viewport-sized, keyboard-dismissable canvas.
    page.evaluate("()=>{panels[0].c.parentElement.requestFullscreen=()=>Promise.reject(new Error('disabled'));}")
    page.locator('.canvas-fullscreen').first.click()
    page.wait_for_function("panels[0].c.parentElement.classList.contains('viewport-expanded')")
    assert page.evaluate("()=>Math.abs(panels[0].c.parentElement.getBoundingClientRect().height-innerHeight)<2")
    page.keyboard.press('Escape')
    page.wait_for_function("!document.querySelector('.viewport-expanded')")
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
    # Pixel-level regression for the portable Canvas fallback: the alpha peak is
    # bounded by the opacity setting and decreases smoothly away from the bisector.
    pixel=browser.new_page(viewport={'width':320,'height':320})
    pixel.set_content('<canvas id="optics" width="320" height="320"></canvas>')
    pixel.add_script_tag(content=(ROOT/'web'/'optics.js').read_text())
    fades=pixel.evaluate("""()=>{
      const c=document.querySelector('canvas'),get=c.getContext.bind(c);
      c.getContext=(type,...args)=>type==='webgl2'?null:get(type,...args);
      const layer=createParticleLayer(c);
      const data=new Float32Array([.35,.5,1,.1,.2,0,11,-1,.65,.5,.1,1,.7,0,22,-2]);
      const settings={edgeMode:'lineage',edgeFade:.6,edgeOpacity:.55};
      layer.paint(data,3,settings);
      const ctx=c.getContext('2d'),alpha=x=>ctx.getImageData(x,160,1,1).data[3];
      const distinct=[159,150,140,125,110].map(alpha);
      data[14]=11;layer.paint(data,3,settings);
      return {distinct,related:alpha(159)};
    }""")
    assert 100<=fades['distinct'][0]<=141 and all(a>=b for a,b in zip(fades['distinct'],fades['distinct'][1:])) and fades['distinct'][-1]<=1 and fades['related']<=6,fades
    browser.close()
print('PASS: native canvas and viewer before snapshots, real RGBA presentation without pause, live optics controls, edge-bound full-width viewport, fullscreen entry/exit and restricted-API fallback, display tabs, active camera config, deferred backend switch.')
