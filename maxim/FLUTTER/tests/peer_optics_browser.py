"""Isolated optics smoke test on Chromium. No hardware GPU or sim required."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    for fallback in (False,True):
        page=browser.new_page()
        page.set_content('<canvas id="c" width="128" height="128"></canvas>')
        if fallback:page.evaluate("""()=>{const f=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(type,...args){return type==='webgl2'?null:f.call(this,type,...args)}}""")
        page.add_script_tag(content=(ROOT/'web/optics.js').read_text())
        result=page.evaluate('''()=>{const canvas=document.querySelector('#c'),r=createParticleLayer(canvas);const data=[.35,.5,.85,.35,.2,1,64,0,.65,.5,.2,.75,.85,1,64,0];r.paint(data,4);const c=r.canvas||canvas;let gl=r.kind.startsWith('WebGL')?c.getContext('webgl2'):null;function pixel(x,y){if(gl){const b=new Uint8Array(4);gl.readPixels(x,127-y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,b);return Array.from(b)}return Array.from(c.getContext('2d').getImageData(x,y,1,1).data)}return {kind:r.kind,center:pixel(44,64),other:pixel(83,64),void:pixel(2,2),seam:pixel(63,64)}}''')
        print(result)
        assert result['center'][0]>result['center'][2] and result['other'][2]>result['other'][0]
        assert max(result['void'][:3])<16 and result['center'][3]>0  # HDR composite uses an opaque dark background
        assert sum(result['seam'][:3])<sum(result['center'][:3])
        page.close()
    browser.close()
print('PASS: peer optical mode, finite support, selected chroma, dark seam (browser software GPU or Canvas).')
