'use strict';
const fs=require('fs'),assert=require('assert');require('../web/analysis-wire.js');const FlutterMorphology=require('../web/morphology.js');
const bytes=fs.readFileSync(process.argv[2]),buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),expected=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const actual=FlutterAnalysisWire.decode(buffer);const normalized=JSON.parse(JSON.stringify(actual,(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v));assert.deepStrictEqual(normalized,expected);
for(let i=0;i<actual.worlds.length;i++){assert.deepStrictEqual(FlutterMorphology.identityStats(actual.worlds[i].points,actual.grid,16),FlutterMorphology.identityStats(expected.worlds[i].points,expected.grid,16));}
assert.throws(()=>FlutterAnalysisWire.decode(buffer.slice(0,-1)));console.log('PASS: FLA1 numeric values, typed arrays, identity metrics and truncated packet rejection');
