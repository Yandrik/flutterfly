"""Bounded Playwright mock-UI checks for the new release; not a simulation test."""
from pathlib import Path
import sys, os, json
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
meta={'environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|p} for n,d,p in launch.PRESETS],'initial':launch.TEMPLATE|dict(ticks=0),'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM') or None,headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    stub='<script>window.fetch=async path=>({ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':{phase:"idle",message:"Ready",run:null,has_frame:false}});</script>'
    page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded',timeout=8000)
    page.wait_for_function("document.querySelector('#c_native_fields')?.value==='1'")
    assert page.locator('#archivePresets').is_checked() and not page.locator('#preset optgroup').evaluate('(e)=>e.disabled||e.hidden')
    assert page.locator('#c_ticks').input_value()=='0' and page.locator('#c_ticks').is_disabled()
    page.locator('#worldSetup > summary').click();page.select_option('#gridPreset','96');assert page.locator('#c_grid').input_value()=='96' and page.locator('#c_initial').input_value()=='3456' and page.locator('#c_capacity').input_value()=='6912'
    page.locator('#limitDuration').evaluate('e=>e.closest("details").open=true');page.check('#limitDuration');assert page.locator('#c_ticks').input_value()=='20000';page.uncheck('#limitDuration');assert page.locator('#c_ticks').input_value()=='0'
    page.select_option('#preset',str(next(i for i,p in enumerate(launch.PRESETS) if p[0].startswith('Structural fields'))));assert page.locator('#c_native_fields').input_value()=='1';assert page.locator('#c_sensor_frame').input_value()=='2';assert page.locator('#c_resource_decay').input_value()=='0'
    page.select_option('#preset',str(next(i for i,p in enumerate(launch.PRESETS) if p[0]=='Morphology lab')));assert page.locator('#c_native_fields').input_value()=='1';assert page.locator('#c_smooth_transport').is_disabled()
    page.check('#archivePresets');assert not page.locator('#preset optgroup').evaluate('(e)=>e.disabled');page.uncheck('#archivePresets')
    page.locator('#appearance summary').click();assert page.locator('#bioGlow').is_visible()
    page.check('#worldBoundary');page.check('#followCell');page.click('#reset');assert not page.locator('#followCell').is_checked()
    page.locator('#worldSetup').evaluate('(e)=>e.open=true');page.select_option('#gridPreset','128');assert page.locator('#c_grid').input_value()=='128' and page.locator('#c_initial').input_value()=='6144' and page.locator('#c_capacity').input_value()=='12288';assert page.locator('#c_immigration_period').input_value()=='12'
    page.select_option('#gridPreset','192');assert page.locator('#c_capacity').input_value()=='27648'
    page.select_option('#gridPreset','256');assert page.locator('#c_capacity').input_value()=='49152';assert 'limited to' not in page.locator('#error').text_content()
    page.select_option('#capacityPreset','0.25');assert page.locator('#c_capacity').input_value()=='16384'
    page.select_option('#initialPreset','0.25');assert page.locator('#c_initial').input_value()=='4096'
    page.locator('#worldSetup').evaluate('(e)=>e.open=false');assert page.locator('#c_seed').is_visible();page.fill('#c_seed','123456789');assert page.evaluate('form().seed')==123456789;page.click('#random');assert 0<=int(page.locator('#c_seed').input_value())<=2147483647 and page.evaluate('form().seed')!=123456789;page.locator('#worldSetup').evaluate('(e)=>e.open=true')
    page.select_option('#ticksPreset','50000');assert page.locator('#c_ticks').input_value()=='50000';page.select_option('#everyPreset','500');assert page.locator('#c_every').input_value()=='500'
    page.select_option('#preset','0');page.select_option('#renderStyle','flutter');page.select_option('#color','lineage')
    # Test actual view data production, independent of available WebGL and GPU simulation.
    result=page.evaluate("""()=>{const c=document.createElement('canvas'),layer=document.createElement('canvas'),links=document.createElement('canvas');for(const x of [c,layer,links]){x.width=x.height=320;x.style.width=x.style.height='320px';document.body.append(x)};let captured;
      const p={slot:0,born:0,founder:8,x:8,y:8,energy:4096,vx:.1,vy:0,age:10,generation:1},q={...p,slot:1,x:8.8};last={tick:200,grid:16,worlds:[{points:[p,q]}],intervention:{status:'none'}};panels=[{c,layer,links,renderer:{kind:'mock',paint(data,mode,settings){captured={data,mode,settings}}}}];view={x:.5,y:.5,z:1};$('glyph').value='bioSeams';$('color').value='lineage';paintLive(100,true);const low=captured.settings.coreData.filter((_,i)=>i%8===6)[2];const expected=rgbHue(hueFor(p,'lineage'));const tint=captured.settings.coreData.slice(2,5);view.z=10;paintLive(200,true);const high=captured.settings.coreData.filter((_,i)=>i%8===6).at(-1);view.z=1;
      $('neighborLinks').checked=true;neighborHistory=[];retainedLinks=[];updateNeighborLinks({...last,tick:100});updateNeighborLinks(last);paintLive(300,true);const ctx=links.getContext('2d'),mid=ctx.getImageData(168,160,1,1).data[3],side=ctx.getImageData(168,163,1,1).data[3];const count=retainedLinks[0].length;
      $('neighborLinks').checked=false;view.z=.5;$('glyph').value='dots';paintLive(400,true);const copies=captured.data.length/8;last=null;panels=[];view={x:.5,y:.5,z:1};for(const x of [c,layer,links])x.remove();return {low,high,expected,tint,mid,side,count,copies};}""")
    assert result['high']>result['low']*5,result
    assert result['expected']==result['tint'],result
    assert result['count']==1 and result['mid']>result['side'],result
    assert result['copies']>=8,result
    print('PASS: physical core magnification, palette-consistent halo, retained-neighbor fade, tiled zoom-out and density resize.',result)
    assert not errors,errors
    print('PASS: compact UI, archived presets, 96² scaling, optional duration, legacy solver, appearance and debug controls.')
    b.close()
