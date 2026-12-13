// CPU-only partition benchmark, exact instance equality; no rendering/GPU timing.
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root=path.resolve(__dirname,'..'),src=fs.readFileSync(path.join(root,'web/optics.js'),'utf8');
const fn=src.slice(src.indexOf('function splitFluorescenceInstances('),src.indexOf('function createParticleLayer('));
const fast=vm.runInThisContext(fn+'\nsplitFluorescenceInstances');
function old(data){const cells=[],rings=[];for(let j=0;j<data.length;j+=8){const dst=data[j+7]?rings:cells;for(let k=0;k<8;k++)dst.push(data[j+k]);}return {cells,rings};}
function make(n,every){const a=[];for(let j=0;j<n;j++)a.push(j/Math.max(1,n),((j*37)%997)/997,.32,.6,.81,1,3,every&&j%every===0?1:0);return a;}
for(const n of [0,1,32,1000])for(const every of [0,1,3,100]){const a=make(n,every),b=fast(a);assert.deepStrictEqual(b,old(a));const t=Float32Array.from(a),f=fast(t),o=old(t);assert.deepStrictEqual(Array.from(f.cells),o.cells);assert.deepStrictEqual(Array.from(f.rings),o.rings);}
let sink=0;function timing(fn,a){const t=performance.now();const r=fn(a);sink+=r.cells.length+r.rings.length;return performance.now()-t;}
const median=a=>[...a].sort((a,b)=>a-b)[Math.floor(a.length/2)];const rows=[];
for(const [n,every] of [[15000,0],[100000,0],[100000,1000],[100000,1]]){const a=make(n,every);assert.deepStrictEqual(fast(a),old(a));for(let i=0;i<4;i++){timing(old,a);timing(fast,a);}const b=[],f=[];for(let i=0;i<9;i++){if(global.gc)global.gc();if(i%2){f.push(timing(fast,a));b.push(timing(old,a));}else{b.push(timing(old,a));f.push(timing(fast,a));}}rows.push({cells:n,ring_every:every,baseline_ms:b,candidate_ms:f,baseline_median_ms:median(b),candidate_median_ms:median(f),exact:true});}
console.log(JSON.stringify({workload:'instance partition only, JS CPU; no GPU or FPS',node:process.version,rows,sink},null,2));
