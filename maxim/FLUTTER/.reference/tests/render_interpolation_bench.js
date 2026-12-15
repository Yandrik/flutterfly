// Actual current render helper vs original object-spread path, synthetic CPU workload.
const assert=require('assert'),fs=require('fs'),{performance}=require('perf_hooks');
const src=fs.readFileSync(require('path').join(__dirname,'../web/app.js'),'utf8');
const get=name=>src.split('function '+name+'(')[1].split('\n')[0];
const {posFor,renderPosition}=new Function('const identity=p=>p.slot+":"+p.born+":"+p.founder;const wrap=(v,n)=>((v%n)+n)%n;function wrappedDelta(a,b,n){return wrap(b-a+n/2,n)-n/2;}function posFor('+get('posFor')+'\nfunction renderPosition('+get('renderPosition')+'\nreturn {posFor,renderPosition};')();
const points=Array.from({length:100000},(_,i)=>({slot:i,born:0,founder:0,x:(i*.731)%128,y:(i*.934)%128,chroma:[i%23/23,i%13/13],identityChroma:[.2,.3],energy:123,vx:.2,vy:.1,hidden:[1,2,3]}));
const key=p=>p.slot+':'+p.born+':'+p.founder;const f={alpha:.37,grid:128,maps:[new Map(points.map(p=>[key(p),{...p,x:(p.x+127.9)%128,y:(p.y+.2)%128,chroma:[.5,.4]}]))]};
const sample={},color=[0,0];for(const p of points){const a=posFor(p,0,f),b=renderPosition(p,f.maps[0].get(key(p)),f,sample,color);for(const k of Object.keys(b))assert.deepStrictEqual(b[k],a[k]);}
function run(mode){let sum=0;for(const p of points){const v=mode==='before'?posFor(p,0,f):renderPosition(p,f.maps[0].get(key(p)),f,sample,color);sum+=v.x+v.y+v.chroma[0]+v.chroma[1]+v.energy;}return sum;}
for(let i=0;i<4;i++){run('before');run('after');}const ms={before:[],after:[]};let checksum=run('before');for(let i=0;i<12;i++)for(const mode of (i%2?['after','before']:['before','after'])){if(global.gc)global.gc();let t=performance.now(),v=run(mode);ms[mode].push(performance.now()-t);assert.strictEqual(v,checksum);}const median=a=>{let b=[...a].sort((a,b)=>a-b);return(b[5]+b[6])/2;};console.log(JSON.stringify({fixture:'100000 paired synthetic rows; CPU position and chroma interpolation only',node:process.version,checksum,ms,median_ms:{before:median(ms.before),after:median(ms.after)}},null,2));
