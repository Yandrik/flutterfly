// Pure parser for FLUTTER kind-6 native presentation frames. The manager strips the generic
// 5-byte [kind, u32 length] header, so an HTTP body starts at byte 0 with "FLN3" (legacy FLN2 accepted).
(function (root) {
  const HEADER = 0;
  const PAYLOAD = 46;
  function parse(data) {
    if (!data || data.length < HEADER + PAYLOAD) return null;
    if (data[HEADER] !== 0x46 || data[HEADER + 1] !== 0x4c
        || data[HEADER + 2] !== 0x4e || ![0x32, 0x33, 0x34].includes(data[HEADER + 3])) return null;
    const dv = new DataView(data.buffer, data.byteOffset + HEADER, data.byteLength - HEADER);
    let p = 4;
    const seq = dv.getUint32(p, true); p += 4;
    const tick = dv.getUint32(p, true); p += 4;
    const committed = dv.getUint32(p, true); p += 4;
    const w = dv.getUint16(p, true); p += 2;
    const h = dv.getUint16(p, true); p += 2;
    const format = dv.getUint8(p++);
    const quality = dv.getUint8(p++);
    const render = dv.getFloat32(p, true); p += 4;
    const hostSubmit = dv.getFloat32(p, true); p += 4;
    const readback = dv.getFloat32(p, true); p += 4;
    const encode = dv.getFloat32(p, true); p += 4;
    const dropped = dv.getUint32(p, true); p += 4;
    const world = dv.getUint32(p, true); p += 4;
    let camera = null;
    if (data[HEADER + 3] >= 0x33) {
      if (data.length < HEADER + PAYLOAD + 12) return null;
      camera = [dv.getFloat32(p,true), dv.getFloat32(p+4,true), dv.getFloat32(p+8,true)]; p += 12;
      if (!camera.every(Number.isFinite) || camera[2] < .5 || camera[2] > 250) return null;
    }
    let video = null;
    if (data[HEADER + 3] === 0x34) {
      if (data.length < p+29 || ![2,3].includes(format)) return null;
      const key = dv.getUint8(p++), epoch = dv.getUint32(p,true); p+=4;
      const index = dv.getUint32(p,true); p+=4;
      const codec = String.fromCharCode(...data.subarray(p,p+16)).replace(/\0+$/,''); p+=16;
      const drops = dv.getUint32(p,true); p+=4;
      if (key>1 || !index || !(format===2 ? /^av01\.0\.\d{2}[MH]\.08$/ : /^avc1\.[0-9A-Fa-f]{6}$/).test(codec)) return null;
      video = {key:!!key,epoch,index,codec,drops};
    }
    const bytes = data.subarray(HEADER + p);
    if (!w || !h || w > 4096 || h > 4096 || format > (video ? 3 : 1) || quality < 1 || quality > 100) return null;
    if (format === 0 && bytes.length !== w * h * 4) return null;
    if (format === 1 && (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8
        || bytes[bytes.length - 2] !== 0xff || bytes[bytes.length - 1] !== 0xd9)) return null;
    if (video && (!bytes.length || bytes.length > 16*1024*1024 || w%2 || h%2)) return null;
    if (![hostSubmit, readback, encode].every(Number.isFinite)) return null;
    return { seq, tick, committed, w, h, format, quality,
             render: Number.isFinite(render) ? render : null,
             hostSubmit, readback, encode, dropped, world, camera, video, bytes };
  }
  // Exact affine reprojection of planar world coordinates; not cell interpolation.
  // Camera deltas use the nearest toroidal image. The caller clips uncovered regions.
  function reproject(camera, target, grid, shortAxis) {
    if (!camera || !target || !(grid > 0) || !(shortAxis > 0)) return null;
    const delta = d => ((d / grid + .5) % 1 + 1) % 1 - .5;
    const scale = target[2] / camera[2];
    return { scale, x: delta(camera[0]-target[0])*shortAxis*target[2], y: delta(camera[1]-target[1])*shortAxis*target[2] };
  }
  // Bounded pull parser. Fetch chunks need not align to frame boundaries.
  class VideoStreamReader {
    constructor(body,timed=false) { this.timed=timed; this.reader=body.getReader(); this.chunk=null; this.offset=0; }
    async exact(n,allowEOF=false) {
      let out=null, at=0;
      while(at<n) {
        if(!this.chunk || this.offset===this.chunk.length) {
          const {done,value}=await this.reader.read();
          if(done) { if(allowEOF && at===0)return null; throw Error('Truncated video stream'); }
          this.chunk=value;this.offset=0;
        }
        const count=Math.min(n-at,this.chunk.length-this.offset);
        if(count===n && at===0) { const result=this.chunk.subarray(this.offset,this.offset+n);this.offset+=n;return result; }
        if(!out)out=new Uint8Array(n);
        out.set(this.chunk.subarray(this.offset,this.offset+count),at);at+=count;this.offset+=count;
      }
      return out;
    }
    async next() {
      const head=await this.exact(8,true);
      if(!head)return {eof:true};
      const dv=new DataView(head.buffer,head.byteOffset,8),n=dv.getUint32(0,true),queueAge=dv.getFloat32(4,true);
      if(n===0)return {idle:true};
      if(n===0xffffffff)return {terminal:true};
      if(n===0xfffffffe) {
        const size=await this.exact(4),len=new DataView(size.buffer,size.byteOffset,4).getUint32(0,true);
        if(!len || len>4096)throw Error('Invalid stream error length');
        return {error:new TextDecoder().decode(await this.exact(len))};
      }
      if(n<88 || n>16*1024*1024+87 || !Number.isFinite(queueAge) || queueAge<0)throw Error('Invalid video stream header');
      if(!this.timed)return {data:await this.exact(n),queueAge};
      const extra=await this.exact(9);
      const sentMs=new DataView(extra.buffer,extra.byteOffset,9).getFloat64(0,true);
      if(!Number.isFinite(sentMs)||sentMs<=0||extra[8]>1)throw Error('Invalid stream timing');
      return {data:await this.exact(n),queueAge,sentMs,cached:extra[8]===1};
    }
    close() { this.reader.cancel().catch(()=>{}); }
  }
  const api = { HEADER, PAYLOAD, parse, reproject, VideoStreamReader };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NativeProtocol = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
