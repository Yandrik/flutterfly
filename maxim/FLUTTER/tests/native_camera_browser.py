"""Mock FLN3 delivery: camera response is independent of server frames and ACKs."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page(viewport={'width':640,'height':480})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content('''<style>.canvas-stack{position:relative;width:320px;height:240px;overflow:hidden}.native-frame,.native-boundary{position:absolute;left:50%;top:50%;width:var(--native-fit-w);height:var(--native-fit-h);transform:translate(-50%,-50%)}</style><div class="canvas-stack"><canvas id="base"></canvas></div><span id="nativeStats"></span>''')
    page.evaluate('''()=>{
      const p={c:document.querySelector('#base')},view={x:.5,y:.5,z:1};
      window.v=view;window.posts=[];window.ackCount=0;let sent=false;
      window.flutterNativeContext=()=>({run:'camera-test',currentStatus:{phase:'running',native_observation:true,view_mode:'observe120',config:{experiment_mode:1,grid:100},native_presentation:{fps:30,width:16,height:16}},view,panels:[p],meta:{token:'mock'},nativeSettings:()=>({backend:'native',camera:[view.x*100,view.y*100,view.z]})});
      window.fetch=async(path,opts={})=>{
        if(path.startsWith('/api/native/control')){
          if(opts.method==='POST'){posts.push(JSON.parse(opts.body).camera);return new Response(JSON.stringify({sequence:posts.length}));}
          ackCount++;return new Response(null,{status:204});
        }
        if(!path.startsWith('/api/native?'))return new Response('{}');
        if(sent){await new Promise(r=>setTimeout(r,100));return new Response(null,{status:204});}
        sent=true;
        const a=new Uint8Array(58+16*16*4),d=new DataView(a.buffer);a.set([70,76,78,51]);d.setUint32(4,1,true);d.setUint16(16,16,true);d.setUint16(18,16,true);a[21]=95;d.setFloat32(46,50,true);d.setFloat32(50,50,true);d.setFloat32(54,1,true);a.fill(255,58);return new Response(a,{headers:{ETag:'1'}});
      };
    }''')
    for name in ('native-protocol.js','native-runtime.js'):
        page.add_script_tag(content=(ROOT/'web'/name).read_text())
    page.wait_for_function('FlutterNative.frame(0)?.protocol.seq===1 && posts.length===1')
    page.evaluate('()=>{v.x=.55;FlutterNative.cameraFrame();FlutterNative.sync()}')
    page.wait_for_function('posts.length>=2')
    page.evaluate('()=>{v.x=.60;v.z=2;FlutterNative.cameraFrame();FlutterNative.sync()}')
    page.wait_for_function('posts.length>=3 && ackCount>0')
    result=page.evaluate('''()=>{const c=document.querySelector('.native-frame'),r=FlutterNative.inputRect(c),b=c.getBoundingClientRect();return {seq:FlutterNative.frame(0).protocol.seq,nominal:r.width,actual:b.width,dx:(b.left+b.width/2)-(r.left+r.width/2),last:posts.at(-1),acks:ackCount}}''')
    assert result['seq']==1 and abs(result['actual']/result['nominal']-2)<.01,result
    assert abs(result['dx']+64)<.1 and result['last']==[60,50,2],result
    assert not errors,errors
    print('PASS independent camera reprojection and control:',result)
    browser.close()
