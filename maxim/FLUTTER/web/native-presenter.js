/* Browser-side native video presentation. Actual zero-copy is implementation dependent. */
(() => {
  class WorkerDecoder {
    constructor(cb, WorkerClass=Worker) {
      this.cb=cb;this.state='unconfigured';this.decodeQueueSize=0;this.flushId=0;this.waiters=new Map();
      this.worker=new WorkerClass('/native-decode-worker.js');
      this.worker.onmessage=({data:m})=>{
        if(this.state==='closed'){m.frame?.close();return;}
        if(m.kind==='frame'){
          this.decodeQueueSize=Math.max(0,this.decodeQueueSize-1);cb.output(m.frame,m.readyAt);
        }else if(m.kind==='flushed'){
          const waiter=this.waiters.get(m.id);this.waiters.delete(m.id);waiter?.resolve();
        }else if(m.kind==='error')this.fail(Error(m.message));
      };
      this.worker.onerror=e=>{e.preventDefault?.();this.fail(Error(e.message||'Decoder worker failed'));};
      this.worker.onmessageerror=()=>this.fail(Error('Decoder worker message failed'));
    }
    fail(error){if(this.state==='closed')return;for(const w of this.waiters.values())w.reject(error);this.waiters.clear();this.cb.error(error);}
    configure(config){this.worker.postMessage({kind:'configure',config});this.state='configured';}
    decodeBytes(key,timestamp,bytes){
      if(this.state!=='configured')throw Error('Decoder worker not configured');
      // Packet slices may share the persistent fetch reader's backing store.
      // Copy only compressed data; transfer ownership of that small allocation.
      const owned=bytes.slice();this.worker.postMessage({kind:'decode',key,timestamp,bytes:owned},[owned.buffer]);this.decodeQueueSize++;
    }
    flush(){return new Promise((resolve,reject)=>{
      const id=++this.flushId;this.waiters.set(id,{resolve,reject});
      try{this.worker.postMessage({kind:'flush',id});}catch(e){this.waiters.delete(id);reject(e);}
    });}
    close(){if(this.state==='closed')return;this.state='closed';this.worker.terminate();for(const w of this.waiters.values())w.reject(Error('Decoder closed'));this.waiters.clear();}
  }
  // Single device/pipeline shared across visible worlds. Direct VideoFrame import
  // avoids explicit readback/upload; a browser may still copy internally.
  const shader=`
    struct Out { @builtin(position) pos:vec4f, @location(0) uv:vec2f, }
    @vertex fn vs(@builtin(vertex_index) i:u32)->Out {
      let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
      var o:Out; o.pos=vec4f(uv.x*2.0-1.0,1.0-uv.y*2.0,0.0,1.0);o.uv=uv;return o;
    }
    @group(0) @binding(0) var tex:texture_external;
    @group(0) @binding(1) var smp:sampler;
    @fragment fn fs(o:Out)->@location(0) vec4f {
      return vec4f(textureSampleBaseClampToEdge(tex,smp,o.uv).rgb,1.0);
    }`;
  let gpu=null,attempt=null,failed=false,detail="Not initialized";
  function disable(reason){failed=true;gpu=null;detail=String(reason?.error?.message||reason?.message||reason?.reason||reason||"Disabled");}
  async function prepareGPU(){
    if(attempt)return attempt;
    attempt=(async()=>{
      if(!navigator.gpu || !window.VideoFrame){disable('WebGPU or VideoFrame API unavailable');return false;}
      detail='Qualifying external textures';
      const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});if(!adapter){disable('No browser WebGPU adapter');return false;}
      const device=await adapter.requestDevice();
      device.lost.then(disable);device.addEventListener('uncapturederror',disable);
      device.pushErrorScope('validation');
      const format=navigator.gpu.getPreferredCanvasFormat();
      const module=device.createShaderModule({code:shader});
      const pipeline=await device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:'fs',targets:[{format}]},primitive:{topology:'triangle-list'}});
      const sampler=device.createSampler({magFilter:'linear',minFilter:'linear'});
      // Test the import and draw before touching any visible canvas.
      const canvas=document.createElement('canvas');canvas.width=canvas.height=2;
      const context=canvas.getContext('webgpu');if(!context)throw Error('WebGPU canvas unavailable');
      context.configure({device,format,alphaMode:'opaque',colorSpace:'srgb'});
      const candidate={device,format,pipeline,sampler,inflight:0};
      const frame=new VideoFrame(new Uint8Array(16),{format:'RGBA',codedWidth:2,codedHeight:2,timestamp:0});
      try{submit(candidate,context,frame);await device.queue.onSubmittedWorkDone();}finally{frame.close();context.unconfigure();}
      const error=await device.popErrorScope();if(error)throw error;
      if(failed)return false;gpu=candidate;detail='Qualified';return true;
    })().catch(e=>{disable(e);return false;});return attempt;
  }
  function submit(g,context,frame){
    const {device,pipeline,sampler}=g;
    const external=device.importExternalTexture({source:frame,colorSpace:'srgb'});
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:external},{binding:1,resource:sampler}]});
    const enc=device.createCommandEncoder();const pass=enc.beginRenderPass({colorAttachments:[{view:context.getCurrentTexture().createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}]});
    pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.draw(3);pass.end();device.queue.submit([enc.finish()]);
  }
  function available(frame){return !!gpu && !failed && frame instanceof VideoFrame;}
  function draw(canvas,frame){
    if(!available(frame))return false;
    const g=gpu, context=canvas.getContext('webgpu');if(!context){disable('WebGPU canvas context unavailable');return false;}
    try {
      if(canvas._flutterDevice!==g.device){context.configure({device:g.device,format:g.format,alphaMode:'opaque',colorSpace:'srgb'});canvas._flutterDevice=g.device;}
      submit(g,context,frame);g.inflight++;
      g.device.queue.onSubmittedWorkDone().then(()=>g.inflight--,e=>{g.inflight--;disable(e);});return true;
    }catch(e){disable(e);return false;}
  }
  window.FlutterPresenter={WorkerDecoder,prepareGPU,available,draw,busy:()=>!!gpu&&gpu.inflight>=3,disable,status:()=>detail};
})();
