/* FLF1: display-only packed float planes. No full analytical snapshot, per-cell objects or JSON arrays. */
(function(root){'use strict';
function decode(buffer){
 const d=new DataView(buffer);if(d.byteLength<24||d.getUint32(0,true)!==0x31464c46)throw Error('Invalid FLF1 header');
 const tick=d.getUint32(4,true),grid=d.getUint32(8,true),n=d.getUint32(12,true),count=d.getUint32(16,true),mask=d.getUint32(20,true);
 if(!n||n>128||n>grid||!count||count>3||!mask||mask>65535)throw Error('Invalid FLF1 dimensions');
 const channels=[];for(let c=0;c<16;c++)if(mask&(1<<c))channels.push(c);
 const plane=n*n;if(buffer.byteLength!==24+count*channels.length*plane*4)throw Error('Invalid FLF1 length');
 let off=24;const worlds=[];for(let i=0;i<count;i++){const planes=new Array(16).fill(null),peaks=new Float32Array(16);for(const c of channels){const a=new Float32Array(buffer,off,plane);off+=plane*4;planes[c]=a;if(c>=2&&c<=14){let max=0;for(let j=0;j<a.length;j++)max=Math.max(max,Math.abs(a[j]));peaks[c]=max;}}worlds.push({planes,peaks,signals:planes.slice(2,15),density:planes[1],resources:planes[0],reserve:planes[15]});}
 return {tick,grid,n,mask,worlds};
}
const VS=`#version 300 es
void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.0-1.0,0.0,1.0);}`;
const FS=`#version 300 es
precision highp float;precision highp int;precision highp sampler2DArray;
uniform sampler2DArray fields;uniform int width,mask,fixedLevels;uniform vec2 camera;uniform float zoom;uniform vec2 viewport;uniform float peaks[13];uniform vec3 palette[13];out vec4 color;
float samplePlane(vec2 q,int layer){vec2 p=fract(q)*float(width);ivec2 base=ivec2(floor(p)),next=(base+ivec2(1))%width;vec2 f=fract(p);return mix(mix(texelFetch(fields,ivec3(base,layer),0).r,texelFetch(fields,ivec3(next.x,base.y,layer),0).r,f.x),mix(texelFetch(fields,ivec3(base.x,next.y,layer),0).r,texelFetch(fields,ivec3(next,layer),0).r,f.x),f.y);}
void main(){vec2 q=camera+vec2((gl_FragCoord.x-viewport.x*.5)/viewport.y,.5-gl_FragCoord.y/viewport.y)/zoom;vec4 outc=vec4(0.0);
for(int c=0;c<13;c++){if((mask&(1<<c))==0||peaks[c]<=0.0)continue;float v=abs(samplePlane(q,c));float slope=fwidth(v);float span=max(slope,max(peaks[c]*1e-6,1e-8));float coverage=0.0;for(int j=0;j<4;j++){float level=fixedLevels==1?(j==0?8.0:j==1?32.0:j==2?128.0:512.0):peaks[c]*(j==0?.12:j==1?.25:j==2?.5:.75);coverage=max(coverage,(1.0-smoothstep(span*.22,span*1.1,abs(v-level)))*step(max(peaks[c]*1e-7,1e-9),slope));}float a=.68*coverage;outc=vec4(palette[c]*a+outc.rgb*(1.0-a),a+outc.a*(1.0-a));}color=outc;}`;
function compile(gl,type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const e=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error(e);}return s;}
function renderer(canvas,palette){
 const gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,antialias:false,preserveDrawingBuffer:true});if(!gl)throw Error('WebGL2 unavailable');
 const vs=compile(gl,gl.VERTEX_SHADER,VS),fs=compile(gl,gl.FRAGMENT_SHADER,FS),prog=gl.createProgram();gl.attachShader(prog,vs);gl.attachShader(prog,fs);gl.linkProgram(prog);gl.deleteShader(vs);gl.deleteShader(fs);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
 const vao=gl.createVertexArray();gl.bindVertexArray(vao);gl.useProgram(prog);const loc={};for(const k of ['fields','width','mask','fixedLevels','camera','zoom','viewport','peaks[0]','palette[0]'])loc[k]=gl.getUniformLocation(prog,k);
 gl.uniform1i(loc.fields,0);gl.uniform3fv(loc['palette[0]'],new Float32Array(palette.flatMap(c=>c.match(/[a-f0-9]{2}/gi).map(x=>parseInt(x,16)/255))));
 let texture=null,dim=0,lastPaint=null;const uploaded=new Array(13).fill(null),peaks=new Float32Array(13);
 function paint(frame,i,channels,camera,fixed,dimensions=null){if(gl.isContextLost())return false;const world=frame.worlds[i];if(!world||!channels.length)return false;let mask=0;for(const c of channels)if(world.planes[c+2])mask|=1<<c;if(!mask)return false;
 const r=canvas.getBoundingClientRect(),size=Math.max(1,Math.min(1024,Math.round(r.width*Math.min(1.5,devicePixelRatio||1)))),w=dimensions?.[0]??size,h=dimensions?.[1]??size;if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;lastPaint=null;}const key=[frame,i,mask,camera.x,camera.y,camera.z,!!fixed,w,h];if(lastPaint&&key.every((v,k)=>v===lastPaint[k]))return true;lastPaint=key;gl.viewport(0,0,w,h);gl.useProgram(prog);gl.bindVertexArray(vao);
 if(dim!==frame.n){if(texture)gl.deleteTexture(texture);texture=gl.createTexture();dim=frame.n;gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.R32F,dim,dim,13);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.NEAREST);uploaded.fill(null);}
 gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);for(let c=0;c<13;c++)if(!(mask&(1<<c)))uploaded[c]=null;for(const c of channels){const a=world.planes[c+2];if(a&&uploaded[c]!==a){gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,c,dim,dim,1,gl.RED,gl.FLOAT,a);uploaded[c]=a;}peaks[c]=world.peaks[c+2];}
 gl.uniform1i(loc.width,dim);gl.uniform1i(loc.mask,mask);gl.uniform1i(loc.fixedLevels,fixed?1:0);gl.uniform2f(loc.camera,camera.x,camera.y);gl.uniform1f(loc.zoom,camera.z);gl.uniform2f(loc.viewport,w,h);gl.uniform1fv(loc['peaks[0]'],peaks);gl.drawArrays(gl.TRIANGLES,0,3);return true;
 }
 return {paint,dispose(){if(texture)gl.deleteTexture(texture);gl.deleteVertexArray(vao);gl.deleteProgram(prog);uploaded.fill(null);},gl};
}
const api={decode,renderer,VS,FS};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.FlutterFieldView=api;
})(typeof globalThis!=='undefined'?globalThis:this);
