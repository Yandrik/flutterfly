"""Real Chromium JPEG decode with delayed mock delivery. No simulation/GPU claim."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'), headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page(viewport={'width':640,'height':480})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content('<div class="canvas-stack" style="width:320px;height:240px"><canvas id="base"></canvas></div><span id="nativeStats"></span><dl id="renderRows"></dl>')
    page.evaluate('''()=>{
      const p={c:document.querySelector('#base')};
      window.counters={active:0,maxActive:0,overlap:0,fetched:0,decoded:0,maxOutstanding:0};
      const tmp=document.createElement('canvas');tmp.width=16;tmp.height=16;
      const c=tmp.getContext('2d');c.fillStyle='#13a9dc';c.fillRect(0,0,16,16);
      const jpeg=Uint8Array.from(atob(tmp.toDataURL('image/jpeg',.92).split(',')[1]),x=>x.charCodeAt(0));
      window.state={phase:'running',native_observation:true,view_mode:'observe120',config:{experiment_mode:1,grid:128},native_presentation:{fps:60,width:16,height:16}};
      window.flutterNativeContext=()=>({run:'decode-test',currentStatus:state,view:{x:.5,y:.5,z:1},panels:[p],meta:{token:'mock'}});
      const decode=window.createImageBitmap.bind(window);
      window.createImageBitmap=async(...args)=>{
        const q=counters;q.active++;q.maxActive=Math.max(q.maxActive,q.active);
        try {await new Promise(r=>setTimeout(r,45));return await decode(...args);}
        finally {q.active--;q.decoded++;}
      };
      window.fetch=async(path,opts={})=>{
        if(!path.startsWith('/api/native?'))return new Response('{}');
        const q=counters;if(q.active)q.overlap++;
        await new Promise(r=>setTimeout(r,8));
        if(opts.signal?.aborted)throw new DOMException('aborted','AbortError');
        if(q.fetched>=12){state.phase='completed';return new Response(null,{status:204});}
        const seq=++q.fetched;q.maxOutstanding=Math.max(q.maxOutstanding,q.fetched-q.decoded);
        const buf=new Uint8Array(46+jpeg.length),v=new DataView(buf.buffer);
        buf.set([70,76,78,50]);v.setUint32(4,seq,true);v.setUint32(8,seq,true);v.setUint32(12,seq,true);
        v.setUint16(16,16,true);v.setUint16(18,16,true);buf[20]=1;buf[21]=92;
        v.setFloat32(22,2.75,true);buf.set(jpeg,46);
        return new Response(buf,{headers:{ETag:String(seq)}});
      };
    }''')
    for name in ('native-protocol.js','native-runtime.js'):
        page.add_script_tag(content=(ROOT/'web'/name).read_text())
    page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===12',timeout=10000)
    result=page.evaluate('''()=>({ ...counters, tick:FlutterNative.frame(0).protocol.tick, gpu:FlutterNative.frame(0).protocol.render, pixel:[...document.querySelector('.native-frame').getContext('2d').getImageData(8,8,1,1).data] })''')
    assert result['maxActive']==1 and result['overlap']>0 and result['maxOutstanding']<=2,result
    assert result['fetched']==result['decoded']==12 and result['tick']==12 and result['gpu']==2.75,result
    assert result['pixel'][1]>130 and result['pixel'][2]>180,result
    assert not errors,errors
    print('PASS bounded JPEG pipeline:',result)
    browser.close()
