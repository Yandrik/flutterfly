/* FLF1: display-only packed float planes. No full analytical snapshot, per-cell objects or JSON arrays. */
(function(root){'use strict';
// Range data and display levels are observational only. A peak alone does not
// imply that any of the old four thresholds actually intersects the field.
function planeStats(a){let min=Infinity,max=-Infinity,absMin=Infinity,peak=0,nonzero=0,invalid=0;for(let j=0;j<a.length;j++){const v=a[j];if(!Number.isFinite(v)){invalid++;continue;}const m=Math.abs(v);if(v<min)min=v;if(v>max)max=v;if(m<absMin)absMin=m;if(m>peak)peak=m;if(v!==0)nonzero++;}if(min===Infinity)return {min:null,max:null,absMin:null,peak:0,nonzero,invalid};return {min,max,absMin:min<0&&max>0?0:absMin,peak,nonzero,invalid};}
const LEVEL_COUNT=8;
function levelsFor(stats,fixed=false){if(!stats||stats.invalid||!stats.peak)return [];if(fixed)return [8,32,128,512];const hi=stats.peak,lo=stats.absMin;if(!(hi>lo))return [];const floor=Math.max(lo,hi*.001);const start=Math.min(floor,hi);const l0=Math.log(start),l1=Math.log(hi);return Array.from({length:LEVEL_COUNT},(_,i)=>Math.exp(l0+(l1-l0)*(i+.5)/LEVEL_COUNT)).filter(v=>v>lo&&v<hi);}
// Signed crossings are evaluated after interpolation, not abs() at grid vertices.
// This also catches opposite-sign plateaus (e.g. -100 to +100).
function signedLevels(stats,fixed=false){return levelsFor(stats,fixed).flatMap(v=>[-v,v]).filter(v=>v>stats.min&&v<stats.max);}
function decode(buffer){
 const d=new DataView(buffer);if(d.byteLength<24||d.getUint32(0,true)!==0x31464c46)throw Error('Invalid FLF1 header');
 const tick=d.getUint32(4,true),grid=d.getUint32(8,true),n=d.getUint32(12,true),count=d.getUint32(16,true),mask=d.getUint32(20,true);
 if(!n||n>128||n>grid||!count||count>3||!mask||mask>131071)throw Error('Invalid FLF1 dimensions');
 const channels=[];for(let c=0;c<17;c++)if(mask&(1<<c))channels.push(c);
 const plane=n*n;if(buffer.byteLength!==24+count*channels.length*plane*4)throw Error('Invalid FLF1 length');
 let off=24;const worlds=[];for(let i=0;i<count;i++){const planes=new Array(17).fill(null),peaks=new Float32Array(17),stats=new Array(17).fill(null);for(const c of channels){const a=new Float32Array(buffer,off,plane);off+=plane*4;planes[c]=a;if(c>=2&&c<=14){stats[c]=planeStats(a);peaks[c]=stats[c].peak;}}worlds.push({planes,peaks,stats,signals:planes.slice(2,15),density:planes[1],resources:planes[0],reserve:planes[15],food:planes[16]});}
 return {tick,grid,n,mask,worlds};
}
const VS=`#version 300 es
void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.0-1.0,0.0,1.0);}`;
const FS=`#version 300 es
precision highp float;precision highp int;precision highp sampler2DArray;
uniform sampler2DArray fields;uniform int width,mask,fixedLevels;uniform vec2 camera;uniform float zoom;uniform vec2 viewport;uniform float peaks[13];uniform vec2 logRanges[13];uniform vec3 palette[13];out vec4 color;
vec3 samplePlane(vec2 q,int layer){vec2 p=fract(q)*float(width);ivec2 base=ivec2(floor(p))%width,next=(base+ivec2(1))%width;vec2 f=fract(p);float a=texelFetch(fields,ivec3(base,layer),0).r,b=texelFetch(fields,ivec3(next.x,base.y,layer),0).r,d=texelFetch(fields,ivec3(base.x,next.y,layer),0).r,e=texelFetch(fields,ivec3(next,layer),0).r;return vec3(mix(mix(a,b,f.x),mix(d,e,f.x),f.y),mix(b-a,e-d,f.y),mix(d-a,e-b,f.x));}
void main(){vec2 q=camera+vec2((gl_FragCoord.x-viewport.x*.5)/viewport.y,.5-gl_FragCoord.y/viewport.y)/zoom;vec4 outc=vec4(0.0);float texelsPerPixel=float(width)/(viewport.y*zoom);
for(int c=0;c<13;c++){if((mask&(1<<c))==0||peaks[c]<=0.0)continue;vec3 s=samplePlane(q,c);float v=abs(s.x);float slope=length(s.yz)*texelsPerPixel;float span=max(slope,1e-12);float coverage=0.0;if(slope<=max(peaks[c]*1e-9,1e-12))continue;
if(fixedLevels==1){for(int j=0;j<4;j++){float level=j==0?8.0:j==1?32.0:j==2?128.0:512.0;coverage=max(coverage,1.0-smoothstep(span*.22,span*1.1,abs(v-level)));}}
else{vec2 r=logRanges[c];if(r.y<=0.0)continue;float k=clamp(floor((log(max(v,1e-30))-r.x)/r.y),0.0,7.0);float level=exp(r.x+(k+.5)*r.y);coverage=1.0-smoothstep(span*.22,span*1.1,abs(v-level));}
float a=.75*coverage;outc=vec4(palette[c]*a+outc.rgb*(1.0-a),a+outc.a*(1.0-a));}color=outc;}`;
function compile(gl,type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const e=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error(e);}return s;}
function renderer(canvas,palette){
 const gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,antialias:false,preserveDrawingBuffer:true});if(!gl)throw Error('WebGL2 unavailable');
 const vs=compile(gl,gl.VERTEX_SHADER,VS),fs=compile(gl,gl.FRAGMENT_SHADER,FS),prog=gl.createProgram();gl.attachShader(prog,vs);gl.attachShader(prog,fs);gl.linkProgram(prog);gl.deleteShader(vs);gl.deleteShader(fs);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
 const vao=gl.createVertexArray();gl.bindVertexArray(vao);gl.useProgram(prog);const loc={};for(const k of ['fields','width','mask','fixedLevels','camera','zoom','viewport','peaks[0]','logRanges[0]','palette[0]'])loc[k]=gl.getUniformLocation(prog,k);
 gl.uniform1i(loc.fields,0);gl.uniform3fv(loc['palette[0]'],new Float32Array(palette.flatMap(c=>c.match(/[a-f0-9]{2}/gi).map(x=>parseInt(x,16)/255))));
 let texture=null,dim=0,lastPaint=null;const uploaded=new Array(13).fill(null),peaks=new Float32Array(13),ranges=new Float32Array(26);let checkedMask=-1,verifiedMask=-1;
 function paint(frame,i,channels,camera,fixed,dimensions=null){if(gl.isContextLost())return false;const world=frame.worlds[i];if(!world||!channels.length)return false;let mask=0;for(const c of channels)if(world.planes[c+2])mask|=1<<c;if(!mask)return false;
 const r=canvas.getBoundingClientRect(),size=Math.max(1,Math.min(1024,Math.round(r.width*Math.min(1.5,devicePixelRatio||1)))),w=dimensions?.[0]??size,h=dimensions?.[1]??size;if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;lastPaint=null;checkedMask=-1;verifiedMask=-1;}const key=[frame,i,mask,camera.x,camera.y,camera.z,!!fixed,w,h];if(lastPaint&&key.every((v,k)=>v===lastPaint[k]))return true;lastPaint=key;gl.viewport(0,0,w,h);gl.useProgram(prog);gl.bindVertexArray(vao);
 if(dim!==frame.n){if(texture)gl.deleteTexture(texture);texture=gl.createTexture();dim=frame.n;gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.R32F,dim,dim,13);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.NEAREST);uploaded.fill(null);checkedMask=-1;verifiedMask=-1;}
 gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);for(let c=0;c<13;c++)if(!(mask&(1<<c)))uploaded[c]=null;for(const c of channels){const a=world.planes[c+2];if(a&&uploaded[c]!==a){gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,c,dim,dim,1,gl.RED,gl.FLOAT,a);uploaded[c]=a;}const st=world.stats?.[c+2]??planeStats(a);peaks[c]=st.invalid?0:st.peak;const lo=Math.max(st.absMin??0,st.peak*.001);ranges[c*2]=lo>0?Math.log(lo):0;ranges[c*2+1]=st.peak>lo&&lo>0?(Math.log(st.peak)-Math.log(lo))/LEVEL_COUNT:0;}
 gl.uniform1i(loc.width,dim);gl.uniform1i(loc.mask,mask);gl.uniform1i(loc.fixedLevels,fixed?1:0);gl.uniform2f(loc.camera,camera.x,camera.y);gl.uniform1f(loc.zoom,camera.z);gl.uniform2f(loc.viewport,w,h);gl.uniform1fv(loc['peaks[0]'],peaks);gl.uniform2fv(loc['logRanges[0]'],ranges);gl.drawArrays(gl.TRIANGLES,0,3);if(checkedMask!==mask){const err=gl.getError();if(err!==gl.NO_ERROR){lastPaint=null;throw Error('Contour WebGL error 0x'+err.toString(16));}checkedMask=mask;}
 // One-time live full-world sanity check per selection/resize, only once a
 // real crossing exists. No extra readback on ordinary subsequent packets.
 // A zoomed-in field can legitimately have no lines; fixed levels can too.
 if(!dimensions&&!fixed&&camera.z<=1&&verifiedMask!==mask&&channels.some(c=>{const st=world.stats?.[c+2];return st&&!st.invalid&&st.peak>st.absMin;})){
  const rgba=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,rgba);const err=gl.getError();if(err!==gl.NO_ERROR){lastPaint=null;throw Error('Contour verification WebGL error 0x'+err.toString(16));}let visible=false;for(let k=3;k<rgba.length;k+=4)if(rgba[k]>5){visible=true;break;}if(!visible){lastPaint=null;throw Error('Contour GPU output transparent despite varying fields; using CPU contours');}verifiedMask=mask;
 }return true;
 }
 return {paint,dispose(){if(texture)gl.deleteTexture(texture);gl.deleteVertexArray(vao);gl.deleteProgram(prog);uploaded.fill(null);},gl};
}
const api={decode,renderer,planeStats,levelsFor,signedLevels,VS,FS};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.FlutterFieldView=api;
})(typeof globalThis!=='undefined'?globalThis:this);
