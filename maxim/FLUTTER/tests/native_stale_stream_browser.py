"""A stale compressed chain is abandoned only at a random-access boundary."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=b.new_page(viewport={'width':640,'height':480});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content('<div style="width:320px;height:240px"><canvas id="base"></canvas></div><span id="nativeStats"></span><dl id="renderRows"></dl>')
    page.evaluate('''()=>{
      const p={c:document.querySelector('#base')},state={phase:'running',native_observation:true,view_mode:'observe120',config:{experiment_mode:1,grid:128},native_presentation:{format:'h264',fps:60,width:16,height:16}};
      window.q={opens:0,cancels:0,decoded:[],badCursor:false};
      window.flutterNativeContext=()=>({run:'stale',currentStatus:state,view:{x:.5,y:.5,z:1},panels:[p],meta:{native_stream_version:1,native_video:{h264:'h264_nvenc'}}});
      window.VideoDecoder=class extends EventTarget {
        static async isConfigSupported(config){return {supported:true,config};}
        constructor(cb){super();this.cb=cb;this.state='unconfigured';this.decodeQueueSize=0;}
        configure(){this.state='configured';}
        decode(chunk){q.decoded.push(chunk.timestamp);this.decodeQueueSize++;const c=document.createElement('canvas');c.width=c.height=16;
          createImageBitmap(c).then(img=>{this.decodeQueueSize--;this.dispatchEvent(new Event('dequeue'));Object.defineProperty(img,'timestamp',{value:chunk.timestamp});if(this.state==='closed')img.close();else this.cb.output(img);});}
        flush(){return Promise.resolve();}close(){this.state='closed';}
      };
      function record(seq,index,key,age,epoch){
        const a=new Uint8Array(96),d=new DataView(a.buffer),o=8;d.setUint32(0,88,true);d.setFloat32(4,age,true);a.set([70,76,78,52],o);
        d.setUint32(o+4,seq,true);d.setUint32(o+8,seq,true);d.setUint32(o+12,seq,true);d.setUint16(o+16,16,true);d.setUint16(o+18,16,true);a[o+20]=3;a[o+21]=95;
        d.setFloat32(o+22,1,true);d.setFloat32(o+26,.5,true);d.setFloat32(o+30,3,true);d.setFloat32(o+34,4,true);d.setFloat32(o+46,64,true);d.setFloat32(o+50,64,true);d.setFloat32(o+54,1,true);
        a[o+58]=key?1:0;d.setUint32(o+59,epoch,true);d.setUint32(o+63,index,true);a.set(new TextEncoder().encode('avc1.640029'),o+67);a[o+87]=1;return a;
      }
      window.fetch=async(path,opts={})=>{
        if(!path.startsWith('/api/native/stream?'))return new Response('{}');
        const number=++q.opens;if(number>2)throw Error('Unexpected reconnect');
        if(number===2 && new URL(path,'http://test').searchParams.get('after'))q.badCursor=true;
        let timer;const body=new ReadableStream({start(c){
          if(number===1){c.enqueue(record(1,1,true,0,1));timer=setTimeout(()=>c.enqueue(record(2,2,false,1489,1)),180);}
          else {c.enqueue(record(10,10,true,5,1));timer=setTimeout(()=>{state.phase='completed';const term=new Uint8Array(8);new DataView(term.buffer).setUint32(0,0xffffffff,true);c.enqueue(term);c.close();},120);}
        },cancel(){clearTimeout(timer);q.cancels++;}});return new Response(body);
      };
    }''')
    for name in ('native-protocol.js','native-runtime.js'):page.add_script_tag(content=(ROOT/'web'/name).read_text())
    page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===10',timeout=10000)
    page.wait_for_function("[...document.querySelectorAll('#renderRows dt')].some(el=>el.textContent==='Stream resyncs' && el.nextElementSibling.textContent==='1')")
    result=page.evaluate('q');assert result['opens']==2 and result['decoded']==[1,10] and not result['badCursor'],result
    assert not errors,errors
    print('PASS stale stream reset, fresh keyframe, no stale delta decode:',result);b.close()
