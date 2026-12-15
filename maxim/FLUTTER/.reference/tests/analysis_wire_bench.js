'use strict';
const fs=require('fs'),{performance}=require('perf_hooks'),assert=require('assert');require('../web/analysis-wire.js');
const b=fs.readFileSync(process.argv[2]),buf=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),text=fs.readFileSync(process.argv[3],'utf8');
const old=()=>JSON.parse(text),next=()=>FlutterAnalysisWire.decode(buf);let a=old(),c=next();assert.deepStrictEqual(JSON.parse(JSON.stringify(c,(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v)),a);a=c=null;
const times={json:[],binary:[]};let sink=0;for(let i=0;i<3;i++){sink+=old().worlds[0].population+next().worlds[0].population;}
for(let i=0;i<9;i++){for(const key of i%2?['binary','json']:['json','binary']){if(global.gc)global.gc();let t=performance.now();const f=(key==='json'?old:next)();times[key].push(performance.now()-t);sink+=f.worlds[0].points.length;}}
const median=a=>[...a].sort((a,b)=>a-b)[Math.floor(a.length/2)];console.log(JSON.stringify({workload:'synthetic random fields and analytical FP32 cell state; decode only; JSON uses exact binary32 decimal values, not Rust shortest float strings',grid:next().grid,population:next().worlds[0].population,json_bytes:Buffer.byteLength(text),binary_bytes:buf.byteLength,times_ms:times,median_ms:{json:median(times.json),binary:median(times.binary)},sink},null,2));
