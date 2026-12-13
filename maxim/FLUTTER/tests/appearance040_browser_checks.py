"""Actual DOM, global form coverage, and rendered brightness with no simulation changes."""
import json, os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch
from config import PEER_DEVELOPMENT,ENERGY_SELECTION
meta=dict(version='0.40',environments=launch.catalog(),schema={k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},presets=[dict(name=n,description=d,config=launch.DEFAULT|v,primary=i<len(launch.ACTIVE_PRESETS)) for i,(n,d,v) in enumerate(launch.PRESETS)],initial=PEER_DEVELOPMENT,defaults=launch.DEFAULT,adapters={'0':'Mock GPU'},token='mock')
stub='<script>window.fetch=async(path,opt)=>({ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false}})</script>'
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']+(['--use-angle=swiftshader','--enable-unsafe-swiftshader'] if os.getenv('FLUTTER_TEST_WEBGL')=='1' else ['--disable-gpu']));page=browser.new_page(viewport={'width':1695,'height':1000});page.set_default_timeout(6000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(html_fixture(ROOT).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
    page.evaluate("()=>{for(const id of ['configurationFold','worldSetup','environmentSetup','appearance'])$(id).open=true;for(const d of document.querySelectorAll('.environment-exact'))d.open=true;}")
    for width in (1695,1000,700):
        page.set_viewport_size({'width':width,'height':1000})
        geom=page.evaluate('''()=>{let errors=[],count=0;for(const b of document.querySelectorAll('.help-button,.inline-help>summary')){const r=b.getBoundingClientRect();if(!r.width||!r.height)continue;count++;if(Math.abs(r.width-18)>.1||Math.abs(r.height-18)>.1)errors.push([b.getAttribute('aria-label'),r.width,r.height]);}for(const g of document.querySelectorAll('.action-help')){const [a,b]=g.children,ra=a.getBoundingClientRect(),rb=b.getBoundingClientRect();if(ra.width&&ra.height&&rb.width&&rb.height&&Math.abs((ra.top+ra.bottom-rb.top-rb.bottom)/2)>1)errors.push(['alignment',a.id]);}const r=$('archivePresets').getBoundingClientRect(),label=$('archivePresets').closest('label').getBoundingClientRect();if(r.width!==14||r.height!==14||r.left-label.left>2)errors.push(['archive checkbox',r.width,r.height,r.left-label.left]);return {errors,count};}''')
        assert geom['count']>50 and not geom['errors'],(width,geom)
    page.set_viewport_size({'width':1695,'height':1000});page.locator('#category_population button[aria-label="Help: Profile"]').click();assert page.locator('#helpPop').is_visible();page.keyboard.press('Escape');assert not page.locator('#helpPop').is_visible()
    result=page.evaluate('''()=>{apply({...form(),controller_mode:1,immigration_period:0,genome_groups:4,cohort_percent:[10,20,30,40],genome_seed:17,spatial_seed:29});const initial=form(),rows=[],changed=new Set(),modes=new Set();for(let i=0;i<80;i++){const a=form();$('randomizeEnvironment').click();const b=form();for(const k of Object.keys(b))if(JSON.stringify(a[k])!==JSON.stringify(b[k]))changed.add(k);modes.add(Boolean(b.turnover_rate));rows.push(b);}const before=form();$('randomizeEnvironment').click();$('undoEnvironment').click();return {initial,rows,changed:[...changed],modes:[...modes],undo:JSON.stringify(before)===JSON.stringify(form())};}''')
    assert result['undo'] and set(result['modes'])=={True,False},result['modes']
    for c in result['rows']:
        for k in ('controller_mode','genome_groups','cohort_percent','genome_seed','spatial_seed','mutation_rate','mutation_budget','mutation_step','trait_mutation','daughter_noise','seed','grid','initial','capacity','hidden_size'):
            assert c[k]==result['initial'][k],k
        launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock GPU')})
    for k in ('turnover_rate','turnover_target','birth_density','energy_gated_turnover','population_pi','resource_thermostat','corpse_field','quorum_metabolism','medium_flow','relative_sensing','source_radius','source_period','food_energy','predation_ratio_percent'):
        assert k in result['changed'],k
    # Render same synthetic low-energy neural population at three gain levels, without changing geometry.
    brightness=page.evaluate('''()=>{const f={tick:100,grid:512,alpha:1,worlds:[Array.from({length:100},(_,i)=>({slot:i,born:0,x:32+(i%10)*45,y:32+Math.floor(i/10)*45,vx:.01,vy:0,energy:64,founder:0,hidden:[0,0,0,0,0,0,0,0],chroma:[.01,.015]}))]},cam={x:.5,y:.5,z:1};const style={...readStyle(),color:'neural',glyph:'bioSeams',renderStyle:'flutter'},canvas=document.createElement('canvas');canvas.width=canvas.height=640;document.body.append(canvas);const renderer=createParticleLayer(canvas,{recording:true}),pixel=document.createElement('canvas');pixel.width=pixel.height=640;const ctx=pixel.getContext('2d');const measures=[];let geom=null;for(const gain of [1,1.8,4]){const p=buildInstances(f,0,cam,{...style,flutterIntensity:gain},640,640);const signature=JSON.stringify([p.data,p.settings.coreData].map(a=>a.filter((v,i)=>[0,1,6,7].includes(i%8))));if(geom!==null&&signature!==geom)throw Error('Geometry changed');geom=signature;renderer.paint(p.data,p.micro,p.settings);ctx.clearRect(0,0,640,640);ctx.drawImage(renderer.canvas||canvas,0,0);const rgba=ctx.getImageData(0,0,640,640).data;let light=0;for(let i=0;i<rgba.length;i+=4)light+=(rgba[i]+rgba[i+1]+rgba[i+2])*rgba[i+3]/255;measures.push(light);}const a=buildInstances(f,0,cam,{...style,renderStyle:'peer',flutterIntensity:1},640,640),b=buildInstances(f,0,cam,{...style,renderStyle:'peer',flutterIntensity:4},640,640);return {measures,peer:JSON.stringify(a)===JSON.stringify(b),kind:renderer.kind};}''')
    assert brightness['measures'][0]<brightness['measures'][1]<brightness['measures'][2] and brightness['peer'],brightness
    # New appearance survives setup round trip; legacy named setups retain gain 1.
    assert page.evaluate('''()=>{$('flutterIntensity').value='2.75';const s=makeSetup();$('flutterIntensity').value='1';loadSetup(s);if($('flutterIntensity').value!=='2.75')return false;delete s.appearance.flutterIntensity;loadSetup(s);return $('flutterIntensity').value==='1';}''')
    assert not errors,errors
    browser.close()
print('PASS: horizontal 18px help at three widths, actual global controls, genome/seed preservation, lifecycle switching, undo, intensity geometry and legacy setup. Global varied:',len(result['changed']),'rendered brightness:',brightness)
