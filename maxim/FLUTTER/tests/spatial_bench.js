const assert=require('node:assert/strict'),{performance}=require('node:perf_hooks'),old=require('./near_pairs_reference.js'),now=require('../web/morphology.js').nearPairs;
let rng=12345;function rand(){rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;return (rng>>>0)/4294967296;}
function pts(n,g,cluster=false){return Array.from({length:n},(_,i)=>({slot:i,born:i%11,founder:i%4,x:cluster?(g/2+(rand()-.5)*g*.2):rand()*g,y:cluster?(g/2+(rand()-.5)*g*.2):rand()*g}));}
for(const g of [4,8,24,128,512,1024])for(const r of [.5,1.4,2.7]){const p=pts(300,g,true);p.push({slot:300,born:0,founder:0,x:0,y:0},{slot:301,born:0,founder:0,x:g-r,y:0},{slot:302,born:0,founder:0,x:r,y:0});assert.deepEqual([...now(p,g,r)],[...old(p,g,r)]);}
assert.deepEqual([...now([],128)],[]);
const sparse=pts(1000,1024);assert.deepEqual([...now(sparse,1024,.05)],[...old(sparse,1024,.05)]);
const rows=[];for(const [n,g,cluster] of [[10000,128,false],[60000,512,false],[15000,128,true]]){const p=pts(n,g,cluster);assert.deepEqual([...now(p,g)],[...old(p,g)]);old(p,g);now(p,g);const times={before:[],after:[]};for(let i=0;i<5;i++){for(const [k,f] of i%2?[['after',now],['before',old]]:[['before',old],['after',now]]){let t=performance.now();f(p,g);times[k].push(performance.now()-t);}}const med=a=>[...a].sort((a,b)=>a-b)[Math.floor(a.length/2)];rows.push({n,g,cluster,times,median_before_ms:med(times.before),median_after_ms:med(times.after)});}
console.log(JSON.stringify({exact_map_order_and_values:true,rows,note:'Node CPU observation benchmark; not GPU simulation or rendering throughput'},null,2));
