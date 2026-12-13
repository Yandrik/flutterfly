// Actual render/interpolation and packet-ingest helpers from old and new app.js.
// This measures CPU work only; no WebGL, transport, or physics.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),{performance}=require('node:perf_hooks');
const current=fs.readFileSync(path.join(__dirname,'../web/app.js'),'utf8');
const baseline=fs.readFileSync(process.argv[2]||path.join(__dirname,'../docs/evidence/v030/before-app.js'),'utf8');
function between(s){return s.slice(s.indexOf('let pairedA='),s.indexOf('async function pollLive('));}
function one(s,n){const p=s.indexOf('function '+n+'(');return s.slice(p,s.indexOf('\n',p));}
function make(s){
 const helpers=`const identity=p=>p.slot+':'+p.born+':'+p.founder;const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));const wrap=(v,n)=>((v%n)+n)%n;function wrappedDelta(a,b,n){return wrap(b-a+n/2,n)-n/2;}`;
 return new Function(helpers+'\n'+between(s)+'\n'+one(s,'renderPosition')+'\nreturn {frameBetween,renderPosition};')();
}
function ingest(s){
 const body=s.slice(s.indexOf('function ingestLive('),s.indexOf('// A monotonic simulation-time cursor'));
 return new Function('performance',`const identity=p=>p.slot+':'+p.born+':'+p.founder;const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));const $=()=>({value:6.63});let liveSample=null,last=null,previousSample=null,playRate=0,liveArrival=0,liveBuffer=[],sampleCount=0,renderDirty=false;${one(s,'neuralChroma')}\n${body}\nreturn (a,b)=>{liveSample=a;liveArrival=0;liveBuffer=[];playRate=0;ingestLive(b,50);return b;};`)(performance);
}
const old=make(baseline),next=make(current),ingOld=ingest(baseline),ingNew=ingest(current);
const key=p=>`${p.slot}:${p.born}:${p.founder}`;
const grid=256,view={x:.49,y:.31,z:1.75};const wrap=(v,n)=>((v%n)+n)%n;const delta=(a,b,n)=>wrap(b-a+n/2,n)-n/2;
function fixture(n){
 const rows=Array.from({length:n},(_,i)=>({slot:i,born:i%37,founder:i%4,x:(i*.731)%grid,y:(i*.934)%grid,chroma:[i%23/23,i%13/13],identityChroma:[.2,.3],energy:123,vx:.2,vy:.1,hidden:[1,2,3,4,5,6,7,8]}));
 const after=rows.filter((p,i)=>i%17!==0).map(p=>({...p,x:wrap(p.x+.27,grid),y:wrap(p.y-.34,grid),chroma:[.5,.4]}));
 for(let i=0;i<n;i+=17)after.push({...rows[i],born:40,x:0,y:0,chroma:[.2,.1]});
 const f=(tick,points)=>({tick,grid,worlds:[points],maps:[new Map(points.map(p=>[key(p),p]))]});
 return [f(40,rows),f(55,after)];
}
function sample(impl,optimized,f,output){
 const scratch={},chroma=[0,0],rows=f.worlds[0],map=f.maps[0],origins=f.origins?.[0];
 for(let i=0;i<rows.length;i++){
  const p=rows[i],q=optimized?origins[i]:map.get(key(p)),v=impl.renderPosition(p,q,f,scratch,chroma);
  if(optimized){output[i*4]=delta(view.x*grid,v.x,grid)/grid*view.z*640+320;output[i*4+1]=delta(view.y*grid,v.y,grid)/grid*view.z*640+320;}
  else{const [x,y]=[delta(view.x*grid,v.x,grid)/grid*view.z*640+640/2,delta(view.y*grid,v.y,grid)/grid*view.z*640+640/2];output[i*4]=x;output[i*4+1]=y;}
  output[i*4+2]=v.chroma[0];output[i*4+3]=v.chroma[1];
 }
}
function median(a){const b=[...a].sort((a,b)=>a-b);return(b[5]+b[6])/2;}
function benchmark(n){
 const [a,b]=fixture(n),fa=old.frameBetween(a,b,47),fb=next.frameBetween(a,b,47),r1=new Float64Array(n*4),r2=new Float64Array(n*4);
 assert.deepEqual(fa.worlds,fb.worlds);
 for(let i=0;i<n;i++)assert.equal(fa.maps[0].get(key(fa.worlds[0][i])),fb.origins[0][i]);
 sample(old,false,fa,r1);sample(next,true,fb,r2);assert.deepEqual(r1,r2);
 const clone=f=>({...f,worlds:f.worlds.map(rows=>rows.map(p=>({...p})))});
 const x=ingOld(a,clone(b)),y=ingNew(a,clone(b));assert.deepEqual(x,y);
 const timings={redraw:{before:[],after:[]},ingest:{before:[],after:[]}};
 for(let i=-5;i<12;i++)for(const mode of (i%2?['before','after']:['after','before'])){
  const op=mode==='before'?()=>sample(old,false,fa,r1):()=>sample(next,true,fb,r2);
  const start=performance.now();op();if(i>=0)timings.redraw[mode].push(performance.now()-start);
  const packet=clone(b),t=performance.now();(mode==='before'?ingOld:ingNew)(a,packet);if(i>=0)timings.ingest[mode].push(performance.now()-t);
 }
 assert.deepEqual(r1,r2);
 return {cells:n,timings,median_ms:Object.fromEntries(Object.entries(timings).map(([k,v])=>[k,{before:median(v.before),after:median(v.after)}])),exact:true};
}
console.log(JSON.stringify({fixture:'CPU interpolation lookup/coordinates and observation ingest; slot reuse and toroidal motion',node:process.version,results:[benchmark(18000),benchmark(60000)]},null,2));
