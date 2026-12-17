// Node 18+. Real fetch and production parser/runtime, fake DOM, canvas and decoder.
const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const protocol=require('../web/native-protocol.js');
const [base,mode]=process.argv.slice(2);
const noop=()=>{};
const stack={style:{setProperty:noop,getPropertyValue:noop,removeProperty:noop},dataset:{},classList:{toggle:noop,remove:noop},append:noop};
const panel={c:{parentElement:stack,getClientRects:()=>[1]}};
const canvas=()=>({style:{},parentElement:stack,setAttribute:noop,offsetWidth:128,offsetHeight:96,getContext:()=>({drawImage:noop})});
const doc={getElementById:()=>null,querySelector:()=>null,addEventListener:noop,createElement:canvas,body:stack};
const state={native_observation:true,phase:'running',view_mode:'observe120',config:{experiment_mode:1,grid:128},native_presentation:{format:mode,fps:60}};
const runtime={run:'test',currentStatus:state,view:{x:.5,y:.5,z:1},panels:[panel],meta:{native_stream_version:1,native_stream_timing:2,native_video:{[mode]:'fixture'}}};
let decoded=0,served=0;
class Decoder {
  static async isConfigSupported(){return {supported:true};}
  constructor(cb){this.cb=cb;}
  configure(){this.state='configured';this.first=true;}
  decode({timestamp,type,data}){
    if(this.first)assert.equal(type,'key');
    this.first=false;assert.ok(data.byteLength>0);decoded++;
    queueMicrotask(()=>this.cb.output({timestamp,close:noop}));
  }
  flush(){return Promise.resolve();}
  close(){this.state='closed';}
}
const ctx={document:doc,crypto:require('node:crypto').webcrypto,location:{search:''},performance,URLSearchParams,AbortController,
  TextDecoder,VideoDecoder:Decoder,EncodedVideoChunk:class{constructor(c){Object.assign(this,c)}},
  addEventListener:noop,requestAnimationFrame:cb=>setTimeout(cb,4),cancelAnimationFrame:clearTimeout,
  setTimeout,clearTimeout,setInterval:noop,NativeProtocol:protocol,flutterNativeContext:()=>runtime,
  fetch:(path,opts)=>{assert.ok(path.includes('timing=2'));served++;return fetch(base+path,opts);}};
ctx.window=ctx;
const source=fs.readFileSync(require('node:path').join(__dirname,'../web/native-runtime.js'),'utf8');
vm.runInNewContext(source.replace('  setInterval(sync, 50);','  window.motionSettings=motionSettings;'),ctx);
async function test(){
  const s={width:128,height:96,camera:[10,10,2]};
  assert.equal(ctx.motionSettings(s,1),s);
  s.camera[0]=11;
  assert.equal(ctx.motionSettings(s,10).camera[2],2/1.1);
  assert.equal(ctx.motionSettings(s,171),s);
  const bytes=Buffer.alloc(17+88);bytes.writeUInt32LE(88);bytes.writeFloatLE(52518,4);
  bytes.writeDoubleLE(Date.now(),8);bytes[16]=1;
  const read=b=>new protocol.VideoStreamReader(new ReadableStream({start(controller){
    for(const n of b)controller.enqueue(Uint8Array.of(n));controller.close();
  }}),true).next();
  assert.equal((await read(bytes)).cached,true);
  await assert.rejects(read(bytes.subarray(0,18)),/Truncated/);
  bytes[16]=3;await assert.rejects(read(bytes),/timing/);
  await ctx.FlutterNative.prepareVideo(runtime.meta);
  for(let i=0;i<300 && ctx.FlutterNative.frame(0)?.protocol.seq!==8;i++)await new Promise(r=>setTimeout(r,10));
  await new Promise(r=>setTimeout(r,50));
  const d=ctx.FlutterNative.diagnostics().worlds[0];
  assert.equal(d?.tick,16);assert.equal(decoded,8);assert.equal(served,1);
  assert.equal(d.resyncs,0);assert.equal(d.ms.wire.samples,8);
  assert.equal(d.ms.age.samples,6);assert.equal(d.ms.cache.samples,2);
  assert.ok(d.ms.cache.min>=52000);
  console.log('PASS',mode,'replay, live timing, terminal frame, no reconnect');
}
test().then(()=>process.exit(0)).catch(e=>{console.error(e);process.exit(1)});
