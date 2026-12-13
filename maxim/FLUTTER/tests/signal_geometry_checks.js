/* Exact marching-square topology against the previous allocation-heavy construction.
   Path2D capture is a portable stand-in; actual canvas is tested in Chromium. */
const assert=require('node:assert/strict'),fs=require('node:fs');
const src=fs.readFileSync(require('node:path').join(__dirname,'../web/app.js'),'utf8');
class Path2D {constructor(){this.xy=[]}moveTo(x,y){this.xy.push(x,y)}lineTo(x,y){this.xy.push(x,y)}}
const build=new Function('Path2D',src.slice(src.indexOf('function signalGeometry('),src.indexOf('let signalPeakFrame'))+';return signalGeometry;')(Path2D);
function original(a,n,levels){let xy=[];for(const level of levels)for(let y=0;y<n;y++)for(let x=0;x<n;x++){
 const p=[[x,y],[x+1,y],[x+1,y+1],[x,y+1]],v=[a[y*n+x],a[y*n+(x+1)%n],a[((y+1)%n)*n+(x+1)%n],a[((y+1)%n)*n+x]].map(Math.abs),hits=[];
 for(let k=0;k<4;k++){let j=(k+1)%4;if((v[k]>=level)===(v[j]>=level))continue;let t=(level-v[k])/(v[j]-v[k]);hits.push([p[k][0]+t*(p[j][0]-p[k][0]),p[k][1]+t*(p[j][1]-p[k][1])]);}
 for(let k=0;k+1<hits.length;k+=2)xy.push(...hits[k],...hits[k+1]);
 }return xy;}
let state=643,checked=0;const rand=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
for(const n of [1,2,7,24,64,128])for(let i=0;i<5;i++){const a=Int32Array.from({length:n*n},()=>Math.round(rand()*2048)-1024),levels=[8,32,128,512];const x=original(a,n,levels),y=build(a,n,levels).xy;assert.equal(x.length,y.length);for(let j=0;j<x.length;j++){assert(Math.abs(x[j]-y[j])<=1e-12);checked++;}}
console.log(`PASS: ${checked} segment coordinates agree (tolerance 1e-12), including toroidal edges and ambiguous squares.`);
