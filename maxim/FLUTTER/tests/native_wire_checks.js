// Regression test for the kind-6 presentation wire format shared by Rust, Python and JS.
// Run: node tests/native_wire_checks.js
const assert = require('assert');
const { parse, HEADER, PAYLOAD } = require('../web/native-protocol.js');

function frame(seq, tick, committed, w, h, format, quality, render, hostSubmit, readback, encode, dropped, world, payload) {
  const out = Buffer.alloc(PAYLOAD + payload.length);
  out.write('FLN2', HEADER, 'ascii');
  let p = HEADER + 4;
  out.writeUInt32LE(seq, p); p += 4;
  out.writeUInt32LE(tick, p); p += 4;
  out.writeUInt32LE(committed, p); p += 4;
  out.writeUInt16LE(w, p); p += 2;
  out.writeUInt16LE(h, p); p += 2;
  out.writeUInt8(format, p++);
  out.writeUInt8(quality, p++);
  out.writeFloatLE(render, p); p += 4;
  out.writeFloatLE(hostSubmit, p); p += 4;
  out.writeFloatLE(readback, p); p += 4;
  out.writeFloatLE(encode, p); p += 4;
  out.writeUInt32LE(dropped, p); p += 4;
  out.writeUInt32LE(world, p); p += 4;
  assert.strictEqual(p, HEADER + PAYLOAD);
  payload.copy(out, p);
  return out;
}

const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xd9]);
const packet = frame(7, 42, 40, 1280, 720, 1, 85, Number.NaN, 1.25, 2.5, 3.75, 4, 2, jpeg);
const parsed = parse(packet);
assert.ok(parsed, 'valid packet must parse from byte 0');
assert.strictEqual(parsed.seq, 7);
assert.strictEqual(parsed.tick, 42);
assert.strictEqual(parsed.committed, 40);
assert.strictEqual(parsed.w, 1280);
assert.strictEqual(parsed.h, 720);
assert.strictEqual(parsed.format, 1);
assert.strictEqual(parsed.dropped, 4);
assert.strictEqual(parsed.world, 2);
assert.strictEqual(parsed.render, null, 'unavailable GPU timestamps stay unavailable');
assert.strictEqual(parsed.quality, 85);
assert.ok(Math.abs(parsed.hostSubmit - 1.25) < 1e-6);
assert.ok(Math.abs(parsed.readback - 2.5) < 1e-6);
assert.ok(Math.abs(parsed.encode - 3.75) < 1e-6);
assert.deepStrictEqual(Buffer.from(parsed.bytes), jpeg);

const rgba = frame(8, 43, 42, 2, 1, 0, 90, 0.5, 0.25, 0.1, 0, 0, 0, Buffer.alloc(8));
assert.strictEqual(parse(rgba).bytes.length, 8, 'RGBA payload must match dimensions');
const shortRgba = frame(9, 44, 44, 2, 1, 0, 90, 0.5, 0.25, 0.1, 0, 0, 0, Buffer.alloc(7));
assert.strictEqual(parse(shortRgba), null, 'short RGBA payload must be rejected');

const bad = Buffer.from(packet);
bad[0] = 0x58;
assert.strictEqual(parse(bad), null, 'bad magic must be rejected');
assert.strictEqual(parse(Buffer.alloc(10)), null, 'short packet must be rejected');
console.log('native wire checks OK');
