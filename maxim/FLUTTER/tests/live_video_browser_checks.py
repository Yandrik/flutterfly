"""Chromium DOM/canvas + real FFmpeg + real manager HTTP, decoder lifecycle double.
Actual VideoDecoder needs a secure browser origin, which the sandbox blocks.
Software encoder substitution and the decoder double are test-only.
"""
import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from playwright.sync_api import sync_playwright
from live_video_checks import frame,wait_for,ROOT
import launch
import live_video as v


def run_test(browser,mode,encoder,persistent=False):
    with tempfile.TemporaryDirectory() as td, patch.object(v,'capabilities',return_value={mode:encoder}),patch.object(launch,'video_capabilities',return_value={mode:encoder}),patch.dict(launch.NATIVE,{'enabled':True}):
        folder=Path(td);m=launch.Manager('unused',{},launch.DEFAULT,folder);m.out=folder
        stream=m.stream=launch.FrameStream();stream.video.configure(mode,60)
        m.state.update(phase='running',run='test',native_observation=True,view_mode='observe120',config=launch.DEFAULT|{'experiment_mode':1,'grid':128},native_presentation=launch.default_native_presentation(128,1)|{'format':mode,'width':128,'height':96},native_control_sequence=1)
        server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);server.manager=m
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        conn=socket.create_connection(('127.0.0.1',stream.native_port));conn.sendall(stream.token.encode())
        page=browser.new_page(viewport={'width':640,'height':480});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        def send(seq,w=128,h=96,jpeg=False):
            p=frame(seq,w,h)
            if jpeg:
                compressed=subprocess.run([v.ffmpeg_path(),'-v','error','-f','rawvideo','-pixel_format','rgba','-video_size',f'{w}x{h}','-i','pipe:0','-frames:v','1','-filter_threads','1','-threads','1','-pix_fmt','yuvj444p','-q:v','2','-f','mjpeg','pipe:1'],input=bytes(p[58:]),capture_output=True,check=True,timeout=5).stdout
                p=p[:58]+compressed;p[20]=1
            conn.sendall(struct.pack('<BI',6,len(p))+p)
        def fetch(path,method,body,headers):
            # Real manager response via Python loopback; Chromium sandbox disallows navigation.
            req=Request(f'http://127.0.0.1:{server.server_port}'+path,data=body.encode() if body else None,headers=headers,method=method)
            try:r=urlopen(req,timeout=4)
            except HTTPError as e:r=e
            with r:return {'status':r.status,'headers':dict(r.headers.items()),'bytes':base64.b64encode(r.read()).decode()}
        streams={};stream_id=0
        def open_stream(path):
            nonlocal stream_id
            req=Request(f'http://127.0.0.1:{server.server_port}'+path)
            try:r=urlopen(req,timeout=5)
            except HTTPError as e:r=e
            stream_id+=1;sid=stream_id;streams[sid]=r
            return {'id':sid,'status':r.status,'headers':dict(r.headers.items())}
        def read_stream(sid):
            r=streams.get(sid)
            if not r:return None
            raw=r.read(8)
            if not raw:return None
            n=struct.unpack_from('<I',raw)[0]
            if n==0xfffffffe:
                size=r.read(4);raw+=size+r.read(struct.unpack('<I',size)[0])
            elif n not in (0,0xffffffff):raw+=r.read(n)
            return base64.b64encode(raw).decode()
        def close_stream(sid):
            r=streams.pop(sid,None)
            if r:r.close()
        try:
            page.expose_function('bridgeFetch',fetch)
            page.expose_function('bridgeOpenStream',open_stream)
            page.expose_function('bridgeReadStream',read_stream)
            page.expose_function('bridgeCloseStream',close_stream)
            page.set_content('''<style>.canvas-stack{position:relative;width:320px;height:240px;overflow:hidden}.native-frame,.native-boundary{position:absolute;left:50%;top:50%;width:var(--native-fit-w);height:var(--native-fit-h);transform:translate(-50%,-50%)}</style><div class="canvas-stack"><canvas id="base"></canvas></div><select id="streamPreference"><option value="auto">Auto</option><option value="jpeg">JPEG</option></select><span id="nativeStats"></span><dl id="renderRows"></dl>''')
            page.evaluate('''({state,meta})=>{
              const panel={c:document.querySelector('#base')},view={x:.5,y:.5,z:1};window.v=view;
              window.flutterNativeContext=()=>({run:'test',currentStatus:state,view,panels:[panel],meta,nativeSettings:()=>({backend:'native',format:FlutterNative.preferredFormat(),camera:[view.x*128,view.y*128,view.z]})});
              window.fetch=async(path,opts={})=>{
                if(path.startsWith('/api/native/stream?')){
                  const r=await bridgeOpenStream(path);
                  if(opts.signal?.aborted){await bridgeCloseStream(r.id);throw new DOMException('Aborted','AbortError');}
                  if(r.status!==200){await bridgeCloseStream(r.id);return new Response(null,{status:r.status,headers:r.headers});}
                  let rest=null,closed=false;
                  const close=()=>{if(!closed){closed=true;void bridgeCloseStream(r.id);}};
                  opts.signal?.addEventListener('abort',close,{once:true});
                  const body=new ReadableStream({async pull(c){
                    if(closed){c.close();return;}
                    if(rest){c.enqueue(rest);rest=null;return;}
                    const data=await bridgeReadStream(r.id);
                    if(closed||data===null){close();c.close();return;}
                    const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
                    c.enqueue(bytes.subarray(0,3));rest=bytes.subarray(3);
                  },cancel:close});
                  return new Response(body,{status:r.status,headers:r.headers});
                }
                const r=await bridgeFetch(path,opts.method||'GET',opts.body||'',opts.headers||{});if(opts.signal?.aborted)throw new DOMException('Aborted','AbortError');return new Response(r.status===204?null:Uint8Array.from(atob(r.bytes),c=>c.charCodeAt(0)),{status:r.status,headers:r.headers});};
              const timer=setInterval(async()=>{state=await(await fetch('/api/status')).json()},120);
              window.testStop=()=>{clearInterval(timer);state.native_observation=false;state.phase='idle';window.fetch=async()=>new Response(null,{status:204});FlutterNative.sync();};
              window.decoderEvents=[];window.closedFrames=0;
              window.VideoDecoder=class {
                static async isConfigSupported(config){return {supported:true,config};}
                constructor(callbacks){this.cb=callbacks;this.state='unconfigured';this.decodeQueueSize=0;this.chain=Promise.resolve();}
                configure(config){this.state='configured';this.config=config;this.keyNeeded=true;decoderEvents.push(['configure',config.codec,config.codedWidth]);}
                decode(chunk){if(this.state!=='configured'||(this.keyNeeded&&chunk.type!=='key'))throw Error('Key required');this.keyNeeded=false;this.decodeQueueSize++;decoderEvents.push(['decode',chunk.type,chunk.timestamp,chunk.byteLength]);
                  this.chain=this.chain.then(async()=>{const canvas=document.createElement('canvas');canvas.width=this.config.codedWidth;canvas.height=this.config.codedHeight;const c=canvas.getContext('2d');c.fillStyle='#34aaff';c.fillRect(0,0,canvas.width,canvas.height);const img=await createImageBitmap(canvas);this.decodeQueueSize--;Object.defineProperty(img,'timestamp',{value:chunk.timestamp});const close=img.close.bind(img);img.close=()=>{closedFrames++;close();};if(this.state==='closed')img.close();else this.cb.output(img);});}
                close(){this.state='closed';decoderEvents.push(['close']);}
                flush(){return this.chain;}
              };
            }''',{'state':m.status(),'meta':{'token':m.token,'native_video':{mode:encoder},'native_stream_version':1 if persistent else 0}})
            for name in ('native-protocol.js','native-runtime.js'):page.add_script_tag(content=(ROOT/'web'/name).read_text())
            page.wait_for_function('FlutterNative.preferredFormat()=== '+json.dumps(mode))
            send(1);page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===1',timeout=8000)
            assert page.evaluate('FlutterNative.frame(0).protocol.video.key')
            if persistent:assert stream_id>0
            for seq in range(2,12):send(seq);time.sleep(.035)
            page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===11',timeout=8000)
            send(12,160,96);page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===12 && FlutterNative.frame(0).protocol.w===160',timeout=8000)
            assert page.evaluate('FlutterNative.frame(0).protocol.video.key')
            page.evaluate('()=>{v.x=.6;v.z=2;FlutterNative.cameraFrame()}')
            assert page.evaluate("document.querySelector('.native-frame').style.transform.includes('scale(2)')")
            # Manual full-chroma reference, followed by a fresh video epoch.
            page.select_option('#streamPreference','jpeg')
            page.wait_for_function("FlutterNative.preferredFormat()==='jpeg'")
            page.wait_for_function("async()=> (await (await fetch('/api/status')).json()).native_presentation.format==='jpeg'")
            send(13,160,96,jpeg=True);page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===13 && FlutterNative.frame(0)?.protocol.format===1',timeout=8000)
            page.select_option('#streamPreference','auto')
            page.wait_for_function("async mode=> (await (await fetch('/api/status')).json()).native_presentation.format===mode",arg=mode)
            send(14,160,96);page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===14 && FlutterNative.frame(0)?.protocol.video?.key',timeout=8000)
            stream.video.worlds[0].session.proc.kill()
            page.wait_for_function("FlutterNative.preferredFormat()==='jpeg'",timeout=8000)
            page.wait_for_function("async()=> (await (await fetch('/api/status')).json()).native_presentation.format==='jpeg'")
            send(15,160,96,jpeg=True);page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===15',timeout=8000)
            assert page.evaluate('decoderEvents.filter(e=>e[0]==="configure").length===3 && closedFrames>=2')
            assert not errors,errors
            print('PASS browser lifecycle double '+mode+(' persistent' if persistent else ' long poll')+': real packets, resize, camera, manual JPEG switch, automatic fallback')
        finally:
            try:page.evaluate("window.testStop?.()");page.wait_for_timeout(400)
            finally:page.close()
            for sid in list(streams):close_stream(sid)
            conn.close();stream.close();server.shutdown();server.server_close();th.join(2)

if __name__=='__main__':
    ff=v.ffmpeg_path()
    if not ff:raise SystemExit('FFmpeg required')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
        for mode,encoder in [('av1','libaom-av1'),('h264','libx264')]:
            if v.probe(ff,encoder):
                run_test(browser,mode,encoder)
                run_test(browser,mode,encoder,persistent=True)
        browser.close()
