const assert=require('node:assert/strict'),M=require('../web/morphology.js');
function point(slot,x,y,founder=0,vx=.1,vy=0,born=0,generation=1){return {slot,x,y,founder,vx,vy,born,generation};}
let pts=[];for(let i=0;i<16;i++)pts.push(point(i,i<8?.1:15.9,4.1,3)); // wrapped adjacent bins
let a=M.analyze(pts,16,null,0);assert.equal(a.groups.length,1);assert.equal(a.groups[0].mass,16);assert.equal(a.groups[0].polarization,1);assert.equal(a.groups[0].dominance,1);assert.equal(a.fraction,1);
let b=M.analyze(pts,16,a,100);assert.equal(b.groups[0].id,a.groups[0].id);assert.equal(b.groups[0].duration,100);assert.equal(b.groups[0].observations,2);
let c=M.analyze(pts.map(p=>({...p,born:100})),16,b,200);assert.notEqual(c.groups[0].id,b.groups[0].id);assert.equal(c.groups[0].duration,0);
let uniform=[];for(let y=0;y<8;y++)for(let x=0;x<8;x++)uniform.push(point(y*8+x,x*2+.1,y*2+.1));assert.equal(M.analyze(uniform,16).groups.length,0);
assert.equal(M.analyze([],16).fraction,0);assert.equal(M.lineageDistance([[1,10]],[[2,10]]),1);assert.equal(M.lineageDistance([[1,10]],[[1,5]]),0);assert.equal(M.lineageDistance([],[]),0);
let s=M.smoothDensity([1,0,0,0,0,0,0,0,0],3);assert(Math.abs(s.reduce((a,b)=>a+b,0)-1)<1e-6);assert.equal(s[0],.25);assert.equal(s[8],.0625);
console.log('PASS: periodic clustering, membership persistence, slot reuse, aligned velocity, uniform/empty controls, lineage distance, smoothing');
// Observational neighbors: toroidal proximity and slot reuse must not fabricate links.
const p0=point(100,.2,8,5),p1=point(101,15.8,8,6),p2=point(102,8,8,7);
let pairs=M.nearPairs([p0,p1,p2],16);assert.equal(pairs.size,1);const reused=M.nearPairs([p0,{...p1,born:99},p2],16);assert.equal([...reused.keys()].filter(k=>pairs.has(k)).length,0);
assert.equal(M.analyze([p0],16).voidFraction,15/16);assert.equal(M.analyze([],16).voidNull,1);
console.log('PASS: sampled periodic neighbor identity and raw void coverage');
const aligned=Array.from({length:24},(_,i)=>point(i,2+i%4*.1,2+Math.floor(i/4)*.1,0,.1,0));const opposed=aligned.map((p,i)=>({...p,vx:i%2?.1:-.1}));const colorKey='0:0:0';assert(M.cohesion(aligned,16).get(colorKey)[0]>M.cohesion(opposed,16).get(colorKey)[0]);assert.deepEqual(M.cohesion([aligned[0]],16).get(colorKey),[.32,.39,.44]);console.log('PASS: motion coherence colors distinguish aligned, opposed and sparse cells');
