// Pure parser for FLUTTER kind-6 native presentation frames. The manager strips the generic
// 5-byte [kind, u32 length] header, so an HTTP body starts at byte 0 with "FLN2".
(function (root) {
  const HEADER = 0;
  const PAYLOAD = 46;
  function parse(data) {
    if (!data || data.length < HEADER + PAYLOAD) return null;
    if (data[HEADER] !== 0x46 || data[HEADER + 1] !== 0x4c
        || data[HEADER + 2] !== 0x4e || data[HEADER + 3] !== 0x32) return null;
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
    const bytes = data.subarray(HEADER + PAYLOAD);
    if (!w || !h || w > 4096 || h > 4096 || format > 1 || quality < 1 || quality > 100) return null;
    if (format === 0 && bytes.length !== w * h * 4) return null;
    if (format === 1 && (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8
        || bytes[bytes.length - 2] !== 0xff || bytes[bytes.length - 1] !== 0xd9)) return null;
    if (![hostSubmit, readback, encode].every(Number.isFinite)) return null;
    return { seq, tick, committed, w, h, format, quality,
             render: Number.isFinite(render) ? render : null,
             hostSubmit, readback, encode, dropped, world, bytes };
  }
  const api = { HEADER, PAYLOAD, parse };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NativeProtocol = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
