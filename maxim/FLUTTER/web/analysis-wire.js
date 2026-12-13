'use strict';
// FLA1: small JSON metadata, packed 220-byte cell records and 16 32-bit field planes.
// This is an observation format only. Never use these quantized observations as checkpoint state.
(function(root){
const LE=new Uint8Array(new Uint16Array([1]).buffer)[0]===1;
function decode(buffer){
 const d=new DataView(buffer),n=d.byteLength;
 if(n<8||d.getUint32(0,false)!==0x464c4131)throw Error('Invalid FLA1 magic');
 const m=d.getUint32(4,true),end=8+m;let at=Math.ceil(end/4)*4;
 if(m>1048576||at>n)throw Error('Invalid FLA1 metadata size');
 const f=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(buffer,8,m)));
 if(!Number.isInteger(f.grid)||f.grid<1||f.grid>1024||!Array.isArray(f.worlds)||![1,3].includes(f.worlds.length))throw Error('Invalid FLA1 geometry');
 const size=f.grid*f.grid;
 let expected=at;
 for(const w of f.worlds){if(!Number.isInteger(w.population)||w.population<0||w.population>1000000)throw Error('Invalid FLA1 population');expected+=w.population*220+size*64;}
 if(expected!==n)throw Error('Invalid FLA1 packet length');
 const plane=(Type,count)=>{const a=LE?new Type(buffer,at,count):Type.from({length:count},(_,i)=>Type===Int32Array?d.getInt32(at+i*4,true):d.getUint32(at+i*4,true));at+=count*4;return a;};
 const shorts=(offset,count)=>LE?new Int16Array(buffer,offset,count):Int16Array.from({length:count},(_,i)=>d.getInt16(offset+i*2,true));
 for(const w of f.worlds){
  const points=new Array(w.population);
  for(let i=0;i<points.length;i++,at+=220){
   const u=o=>d.getUint32(at+o,true),v=o=>d.getFloat32(at+o,true),cohort=u(24);
   points[i]={x:v(0),y:v(4),vx:v(8),vy:v(12),energy:u(16),founder:u(20),cohort:cohort===0xffffffff?null:cohort,genome_index:u(28),slot:u(32),born:u(36),age:u(40),generation:u(44),polarity:[v(48),v(52)],actions:shorts(at+56,18),hidden:shorts(at+92,64)};
  }
  w.points=points;w.density=plane(Uint32Array,size);w.resources=plane(Uint32Array,size);w.reserve=plane(Uint32Array,size);w.signals=Array.from({length:13},()=>plane(Int32Array,size));
 }
 return f;
}
root.FlutterAnalysisWire={decode};
})(typeof globalThis==='undefined'?window:globalThis);
