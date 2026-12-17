"""Real worker message/VideoFrame transfer, decoder double, WebGPU API double.
No claim of hardware decode, GPU rendering or internal zero-copy behavior."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
worker=(ROOT/'web/native-decode-worker.js').read_text()
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    page=browser.new_page();page.set_default_timeout(10000)
    page.set_content('<canvas id="test" width="16" height="16"></canvas>')
    page.add_script_tag(content=(ROOT/'web/native-presenter.js').read_text())
    result=page.evaluate('''async source=>{
      const prelude=`self.EncodedVideoChunk=class{constructor(c){Object.assign(this,c)}};
        self.VideoDecoder=class{constructor(cb){this.cb=cb;this.chain=Promise.resolve();this.state='unconfigured'}
          configure(){this.state='configured'} decode(c){this.chain=this.chain.then(async()=>{
            await new Promise(r=>setTimeout(r,8));
            const data=new Uint8Array(16*16*4);for(let i=0;i<data.length;i+=4)data.set([255,0,0,255],i);
            this.cb.output(new VideoFrame(data,{format:'RGBA',codedWidth:16,codedHeight:16,timestamp:c.timestamp}));
          })}flush(){return this.chain}};`;
      const url=URL.createObjectURL(new Blob([prelude,source],{type:'text/javascript'}));
      const WorkerFactory=class{constructor(){return new Worker(url)}};
      const frames=[],errors=[],ctx=document.querySelector('#test').getContext('2d');
      const decoder=new FlutterPresenter.WorkerDecoder({output:(f,t)=>{ctx.drawImage(f,0,0);frames.push([f.timestamp,Number.isFinite(t)]);f.close();},error:e=>errors.push(e.message)},WorkerFactory);
      decoder.configure({codec:'avc1.640029'});const shared=new Uint8Array([0,1,2,3]);
      for(let i=1;i<=3;i++)decoder.decodeBytes(i===1,i,shared.subarray(1,3));
      const outstanding=decoder.decodeQueueSize;await decoder.flush();const remaining=decoder.decodeQueueSize;
      decoder.close();URL.revokeObjectURL(url);
      return {frames,errors,outstanding,remaining,source:Array.from(shared),pixel:Array.from(ctx.getImageData(0,0,1,1).data)};
    }''',worker)
    assert result=={'frames':[[1,True],[2,True],[3,True]],'errors':[],'outstanding':3,'remaining':0,'source':[0,1,2,3],'pixel':[255,0,0,255]},result
    print('PASS actual worker transfer, bounded outstanding count, compressed-buffer ownership, flush and pixels')
    # API double checks that a qualified WebGPU path imports the original frame,
    # submits a draw, caps queued GPU submissions and disables on device loss.
    result=page.evaluate('''async()=>{
      let imports=0,draws=0,configures=0,unconfigures=0,release=[],resolveLost;
      const never=new Promise(r=>resolveLost=r);
      const context={configure(){configures++},unconfigure(){unconfigures++},getCurrentTexture(){return {createView(){return {}}}}};
      const old=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(type,...a){return type==='webgpu'?context:old.call(this,type,...a)};
      const device={lost:never,addEventListener(){},pushErrorScope(){},async popErrorScope(){return null},createShaderModule(){return {}},async createRenderPipelineAsync(){return {getBindGroupLayout(){return {}}}},createSampler(){return {}},importExternalTexture({source}){if(!(source instanceof VideoFrame))throw Error('wrong source');imports++;return {}},createBindGroup(){return {}},createCommandEncoder(){return {beginRenderPass(){return {setPipeline(){},setBindGroup(){},draw(n){if(n!==3)throw Error('wrong draw');draws++},end(){}}},finish(){return {}}}},queue:{submit(){},onSubmittedWorkDone(){return imports===1?Promise.resolve():new Promise(r=>release.push(r))}}};
      Object.defineProperty(navigator,'gpu',{configurable:true,value:{async requestAdapter(){return {async requestDevice(){return device}}},getPreferredCanvasFormat(){return 'bgra8unorm'}}});
      const ready=await FlutterPresenter.prepareGPU(),frame=new VideoFrame(new Uint8Array(16*16*4),{format:'RGBA',codedWidth:16,codedHeight:16,timestamp:0}),canvas=document.createElement('canvas');
      const drawn=[0,1,2].map(()=>FlutterPresenter.draw(canvas,frame));const busy=FlutterPresenter.busy();release.forEach(r=>r());await Promise.resolve();const idle=!FlutterPresenter.busy();resolveLost({reason:'destroyed'});await Promise.resolve();const disabled=!FlutterPresenter.available(frame);frame.close();return {ready,drawn,busy,idle,disabled,imports,draws,configures,unconfigures};
    }''')
    assert result=={'ready':True,'drawn':[True,True,True],'busy':True,'idle':True,'disabled':True,'imports':4,'draws':4,'configures':2,'unconfigures':1},result
    print('PASS WebGPU external-texture submission, queue bound, device-loss fallback (API double)')
    browser.close()
