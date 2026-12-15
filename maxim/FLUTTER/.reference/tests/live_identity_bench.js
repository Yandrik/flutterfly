// Ordered FLV3 identity decoding on 18k living cells. No GPU or network.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {performance}=require('node:perf_hooks');
function decoder(path){
  const s=fs.readFileSync(path,'utf8');
  const body=s.slice(s.indexOf('function decodeBinaryLive('),s.indexOf('function decodeLive('));
  const projection=s.match(/function identityProjection\(z\).*?\}/)[0];
  return new Function('clamp',body+'\n'+projection+'\nreturn decodeBinaryLive')((x,a,b)=>Math.max(a,Math.min(b,x)));
}
const after=decoder('web/app.js'),before=decoder(process.argv[2]||'web/app.js');
function fixture(n,count){
  const data=new ArrayBuffer(16+count*(4+n*96)), v=new DataView(data);
  v.setUint32(0,0x464c5633);v.setUint32(4,120,true);v.setUint32(8,256,true);v.setUint32(12,count,true);
  let at=16;
  for(let w=0;w<count;w++){
    v.setUint32(at,n,true);at+=4;
    for(let i=0;i<n;i++,at+=96){
      for(let j=0;j<20;j++)v.setFloat32(at+4*j,Math.sin(i+j),true);
      v.setUint32(at+44,i,true);
      for(let j=0;j<16;j++)v.setUint8(at+80+j,((w+i)*31+j*113)&255);
    }
  }
  return data;
}
for(const count of [1,3]){
  const buf=fixture(1024,count);
  assert.deepEqual(after(buf),before(buf));
  assert.throws(()=>after(buf.slice(0,-1)));
}
const buf=fixture(18000,1),ms={before:[],after:[]};
for(let i=-6;i<30;i++)for(const key of (i%2?['before','after']:['after','before'])){
  global.gc?.();
  const t=performance.now(), rows=({before,after}[key])(buf);
  if(i>=0)ms[key].push(performance.now()-t);
  assert.equal(rows.worlds[0].length,18000);
}
function median(times){const t=times.slice().sort((x,y)=>x-y);return (t[14]+t[15])/2;}
console.log(JSON.stringify({version:process.version,n:18000,ms,median:[median(ms.before),median(ms.after)]},null,2));
