// Run the exact production timing implementation in a minimal browser shell.
const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const source=fs.readFileSync(require('node:path').join(__dirname,'../web/native-runtime.js'),'utf8');
const context={window:{addEventListener(){}},document:{addEventListener(){},getElementById(){return null}},location:{search:''},crypto:require('node:crypto').webcrypto,URLSearchParams,setInterval(){},performance:{now:()=>0}};
vm.createContext(context);
vm.runInContext(source.replace('  setInterval(sync, 50);','  window.testTiming={TimingRing,recordArrival,timingText,timingState};'),context);
const {TimingRing,recordArrival,timingText,timingState}=context.window.testTiming;
const r=new TimingRing();
r.add(0,2);r.add(100,10);r.add(200,5);r.add(300,NaN);r.add(400,-1);r.add(500,null);
assert.deepEqual(Array.from(r.range(500)),[5,2,10]);
assert.deepEqual(Array.from(r.range(5150)),[5,5,5]);assert.equal(r.range(5201),null);
for(let i=0;i<800;i++)r.add(600+i,i);
assert.equal(r.count,512);assert.deepEqual(Array.from(r.range(1400)),[799,288,799]);
const f={world:0,format:3,w:1526,h:1080,quality:95,render:null,hostSubmit:.5,readback:4,encode:8};
const state=recordArrival(f,100,12,1);recordArrival({...f,encode:2},200,20,0);
assert.equal(timingText(state,'encode',200),'2.0 (2.0–8.0)');assert.equal(timingText(state,'render',200),'—');
assert.notEqual(timingState({...f,format:1}),state);assert.notEqual(timingState({...f,world:1}),state);
console.log('PASS bounded timing history, invalid samples, expiry, wrap, format/world isolation');
