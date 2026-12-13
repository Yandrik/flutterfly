"""Synthetic HDR/LOD fixture. Set FLUTTER_REQUIRE_HDR=1 to fail if WebGL2 HDR is unavailable."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
src=(Path(__file__).resolve().parents[1]/'web/optics.js').read_text()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM'),headless=True,args=['--no-sandbox','--enable-unsafe-swiftshader']);page=b.new_page();page.set_content('<canvas id="c" width="256" height="256"></canvas><script>'+src+'</script>');
 result=page.evaluate('''()=>{const c=document.querySelector('canvas'),gl=c.getContext('webgl2');if(!gl)return {skip:'No WebGL2 context'};const r=createParticleLayer(c);const data=[.4,.5,1,.1,.2,1,32,0,.6,.5,.1,1,.7,1,32,0];const cfg={pixelsPerWorld:40,grid:128,capacity:5000,zoom:8,radius:1.25,bloom:0};const px=(x,y)=>{const a=new Uint8Array(4);gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,a);return [...a]};r.paint(data,4,cfg);if(!r.kind.includes('HDR'))return {skip:r.kind};const close={left:px(102,128),right:px(154,128),empty:px(5,5),seam:px(127,128),error:gl.getError()};r.paint(data,4,{...cfg,zoom:1,pixelsPerWorld:2});const overview={left:px(102,128),empty:px(5,5),error:gl.getError()};r.paint(data,4,{...cfg,zoom:4.5,bloom:.24});const transition={left:px(102,128),error:gl.getError()};r.paint(data,0);r.paint(data,4,cfg);const switching={left:px(102,128),error:gl.getError()};return {kind:r.kind,close,overview,transition,switching};}''');print(result)
 if 'skip' in result:
  if os.environ.get('FLUTTER_REQUIRE_HDR')=='1':raise RuntimeError(result['skip'])
  print('SKIP: HDR pipeline execution not verified in this environment')
 else:
  c=result['close'];assert all(result[k]['error']==0 for k in ['close','overview','transition','switching']);assert c['left'][0]>c['left'][1] and c['right'][1]>c['right'][0] and c['empty'][3]==255;assert result['switching']['left']==c['left'];assert result['overview']['left']!=c['left'];print('PASS: HDR pixel, overview, transition, mode switching')
 b.close()
