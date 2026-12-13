const assert=require('node:assert/strict'),{identityStats}=require('../web/morphology.js');
const p=(x,z)=>({x,y:0,hidden:[...Array(16).fill(0),...Array(16).fill(z*1000)]});
let a=identityStats([p(0,0),p(1,0)],8,16);assert.equal(a.rms,0);assert.equal(a.spread,0);assert.equal(a.ratio,null);assert.equal(a.localPairs,1);
a=identityStats([p(0,1),p(1,1),p(4,-1),p(5,-1)],8,16);assert.equal(a.rms,1);assert.equal(a.spread,1);assert.equal(a.localDistance,0);assert.equal(a.ratio,0);assert.equal(a.localPairs,2);assert(Math.abs(a.globalDistance-Math.sqrt(16/6))<1e-12);
a=identityStats([p(0,1),p(1,-1),p(4,1),p(5,-1)],8,16);assert(a.ratio>1);assert.equal(a.localDistance,2);assert.equal(a.active,1);
assert.equal(identityStats([{x:0,y:0,hidden:[0]}],8,16),null);
a=identityStats([p(0,1)],8,16);assert.equal(a.globalDistance,null);assert.equal(a.ratio,null);
console.log('PASS: identical, spatially segregated, mixed, single-cell and unavailable identity states; analytic pair distances.');
