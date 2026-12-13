const assert=require('node:assert/strict'),{decode}=require('../web/field-view.js');
for(const n of [24,96,128])for(const mask of [1,4,0x4444,65535,65536,131071])for(const worlds of [1,3]){
 const count=Array.from({length:17},(_,i)=>i).filter(i=>mask&(1<<i)),buf=new ArrayBuffer(24+n*n*count.length*worlds*4),d=new DataView(buf);
 [0x31464c46,42,512,n,worlds,mask].forEach((v,i)=>d.setUint32(i*4,v,true));let k=24;
 for(let w=0;w<worlds;w++)for(const c of count){new Float32Array(buf,k,n*n).fill((w+1)*(c+1)*-0.5);k+=n*n*4;}
 const f=decode(buf);assert.equal(f.tick,42);assert.equal(f.worlds.length,worlds);for(let w=0;w<worlds;w++)for(const c of count){assert.equal(f.worlds[w].planes[c][n*n-1],(w+1)*(c+1)*-0.5);assert.equal(f.worlds[w].planes[c].buffer,buf);}
 assert.throws(()=>decode(buf.slice(0,-4)));
}console.log('PASS: 36 FLF1 typed-view fixtures and malformed-length rejection');
const {planeStats,levelsFor,signedLevels}=require('../web/field-view.js');
for(const a of [[90,95,100],[-100,-95,-90],[100,-100],[0,.00001,.0001],[100,100],[0,0],[NaN,1]]){
 const s=planeStats(a),l=levelsFor(s);if(s.invalid||s.peak===s.absMin)assert.equal(l.length,0);else{assert.equal(l.length,8);assert(l.every(v=>v>s.absMin&&v<s.peak));}
}
assert.equal(signedLevels(planeStats([100,-100])).length,16);
assert.equal(signedLevels(planeStats([90,95,100])).length,8);
assert.equal(signedLevels(planeStats([90,95,100]),true).length,0);
console.log('PASS: range-aware levels, nonzero uniform fields, signed plateaus, weak fields and invalid data');
