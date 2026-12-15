/* CPU color path only; changing samples, paired cold + repeated redraws. */
const assert=require('node:assert/strict'),fs=require('node:fs'),{performance}=require('node:perf_hooks');
const src=fs.readFileSync(require('node:path').join(__dirname,'../web/app.js'),'utf8');
const extract=n=>'function '+n+'('+src.split('function '+n+'(')[1].split('\n')[0];
const {identityColor,identityColorInto}=new Function('const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));let currentStatus=null;'+extract('identityColor')+'\n'+extract('identityColorInto')+'\nreturn {identityColor,identityColorInto};')();
const points=Array.from({length:100000},(_,i)=>({identityChroma:[Math.sin(i*.012),Math.cos(i*.019)],energy:i%5121}));
function original(p,peer){const c=identityColor(p);if(!peer)return c;const gain=Math.pow(.8+.35*Math.max(0,Math.min(1,p.energy/8192)),1/2.2);return c.map(v=>v*gain);}
const out=[0,0,0];for(const p of points)for(const peer of [false,true])assert.deepEqual(original(p,peer),identityColorInto(p,out,peer));
function trial(mode,rows,redraws){let sum=0;for(let pass=0;pass<redraws;pass++)for(const p of rows){const c=mode==='before'?original(p,true):identityColorInto(p,out,true);sum+=c[0]+c[1]+c[2];}return sum;}
for(let i=0;i<3;i++){trial('before',points,3);trial('after',points,3);}
const result={fixture:'100000 cells, new row objects each paired trial, identity + fluorescence color only',node:process.version,results:{}};
for(const redraws of [1,3,6]){let ms={before:[],after:[]};for(let i=0;i<8;i++){const rows=points.map(p=>({...p}));let check;for(const mode of i%2?['after','before']:['before','after']){if(global.gc)global.gc();let t=performance.now(),v=trial(mode,rows,redraws);ms[mode].push(performance.now()-t);if(check!==undefined)assert.equal(v,check);check=v;}}const median=a=>{let b=[...a].sort((a,b)=>a-b);return(b[3]+b[4])/2;};result.results[redraws]={ms,median_ms:{before:median(ms.before),after:median(ms.after)}};}
console.log(JSON.stringify(result,null,2));
