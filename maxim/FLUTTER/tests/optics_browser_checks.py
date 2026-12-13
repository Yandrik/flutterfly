"""Optional isolated optical renderer and UI smoke using Playwright.
Synthetic fixture positions are not simulation outcomes. Can run without WebGL2.
"""
from pathlib import Path
import os,sys,json
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
from browser_fixture import html_fixture
html=html_fixture(root);renderer=(root/'web/optics.js').read_text()
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM') or None,headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']);page=b.new_page(viewport={'width':1000,'height':850});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('console',lambda m:print('Browser console:',m.text) if m.type in ('warning','error') else None)
    # Force a deterministic CPU fallback fixture first; then exercise the available renderer.
    fixture='''<canvas id="c" width="320" height="320"></canvas><script>'''+renderer+'''
    const original=HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext=function(k,...args){if(k==='webgl2')return null;return original.call(this,k,...args)};
    window.r=createParticleLayer(document.getElementById('c'));HTMLCanvasElement.prototype.getContext=original;
    window.data=[.4,.5,1,.1,.2,1,144,0,.6,.5,.1,1,.7,1,144,0];r.paint(data,1);
    </script>'''
    page.set_content(fixture,wait_until='domcontentloaded',timeout=5000)
    result=page.evaluate('''()=>{let c=document.getElementById('c'),ctx=c.getContext('2d'),px=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);return {kind:r.kind,left:px(128,160),right:px(192,160),seam:px(159,160),empty:px(5,5)}}''')
    print('CPU optical fixture:',result,flush=True);assert result['left'][0]>180 and result['right'][1]>180;assert result['seam'][0]<result['left'][0]*.5;assert result['empty'][3]==0
    page.evaluate('r.paint(data,3)')
    quiet=page.evaluate('''()=>{let c=document.getElementById('c'),ctx=c.getContext('2d'),px=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);return {point:px(128,160),gap:px(140,160),seam:px(159,160),empty:px(5,5)}}''')
    print('Faint seams fixture:',quiet,flush=True);assert quiet['point'][3]>100 and quiet['gap'][3]==0 and 0<quiet['seam'][3]<65 and quiet['empty'][3]==0
    page.evaluate("r.paint(data,3,{coreData:[.4,.5,1,.1,.2,.18,40,2,.4,.5,1,.1,.2,1,4,0,.6,.5,.1,1,.7,.18,40,2,.6,.5,.1,1,.7,1,10,0]})")
    bio=page.evaluate('''()=>{let c=document.getElementById('c'),ctx=c.getContext('2d'),px=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);return {small:px(131,160),large:px(195,160),halo:px(138,160),seam:px(159,160),empty:px(5,5)}}''')
    print('Biological fixture:',bio,flush=True);assert bio['large'][3]>bio['small'][3] and 0<bio['halo'][3]<65 and bio['empty'][3]==0 and bio['seam']==quiet['seam']
    page.evaluate('''()=>{let c=document.createElement('canvas');c.width=c.height=320;document.body.append(c);window.available=createParticleLayer(c);available.paint(data,2)}''');print('Available renderer:',page.evaluate('available.kind'),flush=True)
    if page.evaluate('available.kind').startswith('WebGL2'):
        assert page.evaluate('''()=>{let c=document.querySelector('canvas:last-of-type'),g=c.getContext('webgl2');available.paint(data,1);let a=new Uint8Array(4),m=new Uint8Array(4);g.readPixels(128,160,1,1,g.RGBA,g.UNSIGNED_BYTE,a);g.readPixels(159,160,1,1,g.RGBA,g.UNSIGNED_BYTE,m);return g.getError()===g.NO_ERROR&&a[0]>180&&m[0]<a[0]*.5}''')
    assert not errors;print('Optical geometry passed.',flush=True)
    # Keep UI test bounded and independent of active animation/readback.
    meta={'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v} for n,d,v in launch.PRESETS],'initial':launch.REFERENCE_TEMPLATE,'defaults':launch.DEFAULT,'environments':launch.catalog(),'architecture':{'parameters':2584,'hidden':16,'supported_hidden':[8,16,32,64],'inputs':51,'outputs':18,'channels':16,'ecological_genes':4},'adapters':{'0':'Mock GPU'},'token':'mock'}
    stub='''<script>window.fetch=async(path,opt)=>({ok:true,json:async()=>path==='/api/meta'?__META__:{phase:'idle',message:'Ready',run:null,has_frame:false}});</script>'''.replace('__META__',json.dumps(meta));page.set_content(html.replace('<script>',stub+'<script>',1),wait_until='domcontentloaded',timeout=8000)
    page.wait_for_function("document.querySelector('#c_cic')?.value==='1'&&document.querySelector('#c_ambient')?.value==='6'",timeout=5000)
    assert page.locator('#glyph').input_value()=='bioSeams';assert page.locator('#layout').input_value()=='0';assert page.locator('#c_initial').input_value()==str(launch.REFERENCE_TEMPLATE['initial'])
    assert page.locator('#c_polar_signals').input_value()=='1';assert page.locator('#c_sensor_frame').input_value()=='3';assert page.locator('#c_mutation_rate').is_disabled();assert page.locator('#c_smooth_transport').input_value()=='1';assert page.locator('#c_native_fields').input_value()=='1';page.check('#archivePresets');page.select_option('#preset',str(next(i for i,p in enumerate(meta['presets']) if p['name'].startswith('Sparse morphology'))));assert page.locator('#c_cic').input_value()=='0';assert page.locator('#c_initial').input_value()=='256'
    page.select_option('#preset','0');assert page.locator('#c_immigration_period').input_value()=='0';assert not errors;print('Configuration UI smoke passed.',flush=True);b.close()
