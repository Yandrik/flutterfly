"""Synthetic FLN4 input, slow decoder double: bounded admission and timing ranges.
No claim about hardware decoder throughput."""
from pathlib import Path
import os
import sys
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
fallback='--worker-fallback' in sys.argv
transport_retry='--transport-retry' in sys.argv
encoder_retry='--encoder-retry' in sys.argv
use_worker='--worker' in sys.argv or fallback or transport_retry or encoder_retry
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page(viewport={'width':640,'height':480})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content('<div style="width:320px;height:240px"><canvas id="base"></canvas></div><span id="nativeStats"></span><dl id="renderRows"></dl>')
    page.evaluate('''()=>{
      const p={c:document.querySelector('#base')},state={phase:'running',native_observation:true,view_mode:'observe120',config:{experiment_mode:1,grid:128},native_presentation:{format:'h264',fps:60,width:16,height:16}};
      window.q={sent:0,completed:0,maxOutstanding:0,poll4:0,transportErrors:0,encoderErrors:0,recoverRequested:false};
      const timeout=window.setTimeout.bind(window);window.setTimeout=(f,ms,...args)=>{if(ms===4)q.poll4++;return timeout(f,ms,...args);};
      window.flutterNativeContext=()=>({run:'video-backpressure',currentStatus:state,view:{x:.5,y:.5,z:1},panels:[p],meta:{native_video:{h264:'h264_nvenc'}}});
      window.VideoDecoder=class extends EventTarget {
        static async isConfigSupported(config){return {supported:true,config};}
        constructor(cb){super();this.cb=cb;this.state='unconfigured';this.decodeQueueSize=0;this.chain=Promise.resolve();}
        configure(c){this.state='configured';}
        decode(chunk){this.decodeQueueSize++;this.chain=this.chain.then(async()=>{
          await new Promise(r=>setTimeout(r,40));const c=document.createElement('canvas');c.width=c.height=16;
          const img=await createImageBitmap(c);Object.defineProperty(img,'timestamp',{value:chunk.timestamp});
          this.decodeQueueSize--;q.completed++;this.dispatchEvent(new Event('dequeue'));
          if(this.state==='closed')img.close();else this.cb.output(img);
        });}
        flush(){return this.chain;}close(){this.state='closed';}
      };
      window.fetch=async(path,opts={})=>{
        if(!path.startsWith('/api/native?'))return new Response('{}');
        if(window.transportRetry && q.sent===4 && !q.transportErrors){q.transportErrors++;throw Error('test transport disconnect');}
        if(window.encoderRetry && q.sent===4 && !q.encoderErrors){q.encoderErrors++;return new Response(JSON.stringify({stage:'encoder',error:'test encoder exit'}),{status:409});}
        if(new URL(path,'http://localhost').searchParams.get('recover')==='1')q.recoverRequested=true;
        if(q.sent===12){state.phase='completed';return new Response(null,{status:204});}
        const seq=++q.sent;const restart=!new URL(path,'http://localhost').searchParams.get('after');if(restart&&seq>1)q.fallbackKey=seq;q.maxOutstanding=Math.max(q.maxOutstanding,q.sent-q.completed);
        const a=new Uint8Array(88),d=new DataView(a.buffer);a.set([70,76,78,52]);
        d.setUint32(4,seq,true);d.setUint32(8,seq,true);d.setUint32(12,seq,true);d.setUint16(16,16,true);d.setUint16(18,16,true);a[20]=3;a[21]=95;
        d.setFloat32(22,1,true);d.setFloat32(26,.5,true);d.setFloat32(30,3,true);d.setFloat32(34,seq,true);d.setFloat32(46,64,true);d.setFloat32(50,64,true);d.setFloat32(54,1,true);
        a[58]=restart?1:0;d.setUint32(59,1,true);d.setUint32(63,seq,true);a.set(new TextEncoder().encode('avc1.640029'),67);a[87]=1;
        return new Response(a,{headers:{ETag:`v1:${seq}`}});
      };
    }''')
    page.evaluate('([t,e])=>{window.transportRetry=t;window.encoderRetry=e;}',[transport_retry,encoder_retry])
    if use_worker:
        prelude="""self.EncodedVideoChunk=class{constructor(c){Object.assign(this,c)}};
        self.VideoDecoder=class{constructor(cb){this.cb=cb;this.chain=Promise.resolve();this.state='unconfigured'}
          configure(){this.state='configured'} decode(c){this.chain=this.chain.then(async()=>{
            await new Promise(r=>setTimeout(r,40));this.cb.output(new VideoFrame(new Uint8Array(16*16*4),{format:'RGBA',codedWidth:16,codedHeight:16,timestamp:c.timestamp}));
          })}flush(){return this.chain}};"""
        if fallback: prelude+="self.VideoDecoder.prototype.configure=function(){throw Error('test worker startup failure')};"
        source=prelude+(ROOT/'web/native-decode-worker.js').read_text()
        page.evaluate("""source=>{
          const original=window.flutterNativeContext;window.flutterNativeContext=()=>{const c=original();c.meta.native_decode_worker=1;return c;};
          const NativeWorker=window.Worker;const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
          window.Worker=class extends NativeWorker{constructor(){super(url);this.addEventListener('message',e=>{if(e.data.kind==='frame')q.completed++;});}};
        }""",source)
        page.add_script_tag(content=(ROOT/'web/native-presenter.js').read_text())
    for name in ('native-protocol.js','native-runtime.js'):page.add_script_tag(content=(ROOT/'web'/name).read_text())
    page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===12',timeout=10000)
    page.wait_for_function("[...document.querySelectorAll('#renderRows dt')].some(el=>el.textContent==='Encode' && el.nextElementSibling.textContent==='12.0 (1.0–12.0)')")
    result=page.evaluate("()=>({...q, rows:Object.fromEntries([...document.querySelectorAll('#renderRows dt')].map(el=>[el.textContent,el.nextElementSibling.textContent]))})")
    if fallback:
        assert result['sent']==12 and result['fallbackKey']>1 and result['completed']==13-result['fallbackKey'],result
    elif transport_retry or encoder_retry:
        assert result['sent']==12 and result['fallbackKey']==5 and result['completed']>=8,result
        assert result['transportErrors']==int(transport_retry) and result['encoderErrors']==int(encoder_retry),result
        assert result['recoverRequested']==encoder_retry,result
        assert page.evaluate('FlutterNative.preferredFormat()')=='h264',result
    else: assert result['sent']==result['completed']==12 and result['maxOutstanding']<=4 and result['poll4']==0,result
    assert '–' in result['rows']['Decode'] and '–' in result['rows']['Ready wait'],result
    if use_worker and not fallback: assert 'Decode handoff' in result['rows'],result
    if fallback: assert 'Decode handoff' not in result['rows'],result
    assert not errors,errors
    print('PASS event-driven video backpressure, stage timing ranges and terminal frame:',result)
    browser.close()
