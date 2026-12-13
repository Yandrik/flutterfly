"""Real browser -> manager -> ffmpeg recording with synthetic tick producer."""
import os,tempfile,time,base64
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from pathlib import Path
from browser_fixture import html_fixture
from playwright.sync_api import sync_playwright
from video_checks import setup_manager,probe
with tempfile.TemporaryDirectory() as tmp:
 m,server,thread=setup_manager(tmp)
 try:
  with sync_playwright() as pw:
   b=pw.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));
   # Chromium in the build environment prohibits localhost navigation. Bridge
   # fetch through actual HTTP requests, preserving status, headers and bytes.
   def fetch(path,method,headers,body):
    data=base64.b64decode(body) if body is not None else None
    try:r=urlopen(Request(f'http://127.0.0.1:{server.server_port}'+path,data=data,headers=headers,method=method),timeout=15)
    except HTTPError as e:r=e
    with r:return {'status':r.status,'headers':dict(r.headers),'body':base64.b64encode(r.read()).decode()}
   page.expose_function('httpBridge',fetch)
   stub="""<script>window.fetch=async(path,opt={})=>{let body=null;if(opt.body!=null){const a=typeof opt.body==='string'?new TextEncoder().encode(opt.body):new Uint8Array(opt.body.buffer,opt.body.byteOffset,opt.body.byteLength);let s='';for(let i=0;i<a.length;i+=16384)s+=String.fromCharCode(...a.subarray(i,i+16384));body=btoa(s);}const r=await httpBridge(path,opt.method||'GET',opt.headers||{},body);return new Response([204,205,304].includes(r.status)?null:Uint8Array.from(atob(r.body),c=>c.charCodeAt(0)),{status:r.status,headers:r.headers});};</script>"""
   page.set_content(html_fixture(Path(__file__).resolve().parents[1]).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && currentStatus?.run==='test'")
   page.evaluate('''()=>{const n=32;last={tick:100,grid:n,intervention:{status:'none'},worlds:[{name:'A',points:[],population:24,births:12,deaths:3,total_energy:108000,mean_age:10,mean_generation:0,density:new Uint32Array(n*n),resources:new Uint32Array(n*n),reserve:new Uint32Array(n*n),signals:Array.from({length:13},()=>new Int32Array(n*n))}]};setupPanels(last);$('empty').hidden=true;draw();$('glyph').value='dots';$('renderStyle').value='flutter';$('field').value='resource';$('clusters').checked=false;$('neighborLinks').checked=false;$('color').value='identity';signalMasks[0]=[0];}''')
   page.add_script_tag(content=(Path(__file__).parent/'fixtures/paint_live_v036.js').read_text())
   page.evaluate("$('flutterIntensity').value='1'") # legacy intensity for exact v0.36 differential fixture
   # Compare both production paths against the same immutable sample and camera.
   result=page.evaluate('''()=>{const packet={tick:100,grid:32,alpha:1,worlds:[[{slot:1,born:0,x:1.6,y:16,vx:.1,vy:.02,energy:3800,founder:0,identityChroma:[.3,.2]},{slot:2,born:0,x:30,y:31,vx:0,vy:0,energy:3200,founder:1,identityChroma:[-.2,.3]}]]};const original=displayFrame;displayFrame=()=>packet;const pnl=panels[0],paint=pnl.renderer.paint;let a,b,matches=0;try{for(const render of ['flutter','peer'])for(const glyph of ['dots','bio','bioSeams'])for(const z of [.6,1,3]){$('renderStyle').value=render;$('glyph').value=glyph;view={x:.5,y:.5,z};pnl.renderer.paint=(...v)=>{a=JSON.stringify(v);paint(...v);};paintLiveV036(performance.now(),true);const old=pnl.layer.toDataURL();pnl.renderer.paint=(...v)=>{b=JSON.stringify(v);paint(...v);};paintLive(performance.now(),true);if(a!==b||old!==pnl.layer.toDataURL())return {matches,render,glyph,z};matches++;}const p={...packet,worlds:[[packet.worlds[0][0]]]};$('renderStyle').value='flutter';$('glyph').value='dots';const style=readStyle(),w=640*16/9;const twice=buildInstances(p,0,{x:.5,y:.5,z:1},style,1138,640,{},w).data.length/8,once=buildInstances(p,0,{x:.05,y:.5,z:2},style,1138,640,{},w).data.length/8;const camera={x:.99,y:.5,z:2};for(let k=0;k<40;k++)FlutterVideos.followOrganism([{x:.4,y:16},{x:.5,y:16},{x:31.9,y:16}],32,camera);return {matches,twice,once,centroid:camera.x};}finally{displayFrame=original;pnl.renderer.paint=paint;view={x:.5,y:.5,z:1};$('renderStyle').value='flutter';$('glyph').value='dots';}}''')
   assert result['matches']==18 and result['twice']==2 and result['once']==1 and min(result['centroid'],1-result['centroid'])<.03,result
   print('Shared geometry and square pixels:',result)
   page.evaluate('''()=>{const panel=$('videoPanel');panel.open=true;for(const [id,v] of [['videoSize','256'],['videoFps','10']]){$(id).append(new Option(v,v));$(id).value=v;} $('videoSeconds').value='1';$('videoSource').value='start';$('videoTpf').value='4';$('videoQuality').value='master';FlutterVideos.updateForm();}''')
   page.wait_for_function("!$('videoStart').disabled");page.click('#videoStart');end=time.monotonic()+70
   while time.monotonic()<end:
    page.wait_for_timeout(200);s=m.videos.status()
    if s['videos']:break
    if any(j['state']=='failed' for j in s['jobs']):raise AssertionError(s)
   assert s['videos'],(s,page.locator('#videoMessage').inner_text(),errors)
   v=s['videos'][0];p=m.videos.path(v['name']);s=probe(p);assert int(s['nb_read_frames'])==10,s;assert v['info']['end_tick']==36;assert v['info']['field_mask']==5,v['info'];assert s['color_space']=='bt709' and s['color_primaries']=='bt709';assert not errors,errors
   assert page.evaluate('''()=>{const a=new Uint8Array([0,0,0,255,255,255,255,255,255,255,255,255,0,0,0,255]);return FlutterVideos.downsampleCPU(a,1,1)[0]}''')==188
   print('PASS: real browser recording, 10 encoded frames, exact tick span, field mask 5, linear-light downsample.');b.close()
 finally:m.close();server.shutdown();server.server_close();thread.join()
