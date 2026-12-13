// Source-derived WebGL2 adaptation of peer macro_lod, voronoi_splat/shade, bloom and composite.
// Independent of simulation state. Float targets preserve linear radiance through tone mapping.
function createFluorescencePipeline(gl,canvas,program){
 if(!gl.getExtension('EXT_color_buffer_float'))return null;
 const vs=`#version 300 es
 in vec2 xy;in vec4 rgba;in float size;in float ring;
 uniform vec2 viewport;uniform float radius;uniform float amplitude;uniform int macro;
 out vec2 uv;flat out vec3 col;flat out uint id;
 void main(){vec2 q=vec2(float(gl_VertexID&1)*2.-1.,float((gl_VertexID>>1)&1)*2.-1.);float extent=macro==1?1.6:1.;uv=q*extent;gl_Position=vec4(xy.x*2.-1.,1.-xy.y*2.,0.,1.);gl_Position.xy+=2.*uv*radius/viewport;col=pow(max(rgba.rgb,vec3(0.)),vec3(2.2));id=uint(gl_InstanceID)+1u;}`;
 const splat=program(vs,`#version 300 es
 precision highp float;precision highp int;in vec2 uv;flat in vec3 col;flat in uint id;layout(location=0)out vec4 color;layout(location=1)out vec4 owner;
 void main(){float r=length(uv);if(r>=1.)discard;gl_FragDepth=r;color=vec4(col,r);owner=vec4(float(id&255u),float((id>>8u)&255u),float((id>>16u)&255u),255.)/255.;}`);
 const macro=program(vs,`#version 300 es
 precision highp float;in vec2 uv;flat in vec3 col;uniform float amplitude;out vec4 color;void main(){color=vec4(col,1.)*amplitude*exp(-2.*dot(uv,uv));}`);
 const full=`#version 300 es
 void main(){vec2 q=vec2(float(gl_VertexID&1),float((gl_VertexID>>1)&1));gl_Position=vec4(q*2.-1.,0.,1.);}`;
 const scene=program(full,`#version 300 es
 precision highp float;uniform sampler2D gColor;uniform sampler2D gId;uniform sampler2D macroTex;uniform ivec2 resolution;uniform float blendVoronoi;uniform float gamma;uniform float seams;uniform float reach;uniform float pxScale;out vec4 pixel;
 bool different(ivec2 p,vec4 center){vec4 n=texelFetch(gId,clamp(p,ivec2(0),resolution-1),0);return n.a>.5&&any(greaterThan(abs(n.rgb-center.rgb),vec3(.002)));}
 float rim(ivec2 p,vec4 id){float hits=0.;for(int i=0;i<8;i++){float angle=float(i)*.785398163;vec2 dir=vec2(cos(angle),sin(angle));for(int ring=1;ring<=3;ring++)if(different(p+ivec2(round(dir*reach*float(ring)/3.)),id))hits+=1.;}return clamp(hits/12.,0.,1.);}
 void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec3 lit=vec3(0);float coverage=0.;if(blendVoronoi<.999){vec4 m=texelFetch(macroTex,p,0);float cov=(1.-exp(-1.6*m.a))*(1.+.10*log(1.+m.a));lit+=m.rgb*cov/max(m.a,1e-4)*(1.-blendVoronoi);coverage+=clamp(cov,0.,1.)*(1.-blendVoronoi);}if(blendVoronoi>.001){vec4 id=texelFetch(gId,p,0);if(id.a>.5){vec4 c=texelFetch(gColor,p,0);float fall=pow(clamp(1.-c.a,0.,1.),gamma);int o=int(max(round(pxScale),1.));bool seam=different(p+ivec2(o,0),id)||different(p-ivec2(0,o),id);lit+=c.rgb*fall*(1.+.30*rim(p,id))*(seam?1.-seams:1.)*blendVoronoi;coverage+=blendVoronoi;}}pixel=vec4(lit,coverage);}`);
 const bright=program(full,`#version 300 es
 precision highp float;uniform sampler2D source;uniform vec2 sourceSize;uniform float threshold;out vec4 pixel;
 void main(){vec2 center=gl_FragCoord.xy*2.;vec3 c=vec3(0);for(int i=0;i<4;i++){vec2 o=vec2(float(i&1),float(i>>1))*2.-1.;c+=texture(source,(center+o)/sourceSize).rgb;}c*=.25;float level=max(c.r,max(c.g,c.b)),knee=max(.5*threshold,1e-4),soft=clamp(level-threshold+knee,0.,2.*knee);pixel=vec4(c*max(max(level-threshold,soft*soft/(4.*knee)),0.)/max(level,1e-4),1.);}`);
 const blur=program(full,`#version 300 es
 precision highp float;uniform sampler2D source;uniform vec2 sourceSize;uniform vec2 direction;uniform float sigma;out vec4 pixel;
 void main(){vec2 uv=gl_FragCoord.xy/sourceSize;vec3 sum=texture(source,uv).rgb;float total=1.;int pairs=int(ceil(sigma*1.25));for(int i=0;i<18;i++){if(i>=pairs)break;float a=float(2*i+1),b=a+1.,wa=exp(-.5*a*a/(sigma*sigma)),wb=exp(-.5*b*b/(sigma*sigma)),w=wa+wb;vec2 o=direction*(a+wb/max(w,1e-8))/sourceSize;sum+=w*(texture(source,uv+o).rgb+texture(source,uv-o).rgb);total+=2.*w;}pixel=vec4(sum/total,1.);}`);
 const final=program(full,`#version 300 es
 precision highp float;uniform sampler2D sceneTex;uniform sampler2D bloomTex;uniform vec2 resolution;uniform float exposure;uniform float bloom;uniform bool overlay;out vec4 pixel;
 vec3 aces(vec3 x){return clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);}vec3 srgb(vec3 x){return mix(1.055*pow(max(x,vec3(.0031308)),vec3(1./2.4))-.055,x*12.92,lessThanEqual(x,vec3(.0031308)));}
 void main(){vec4 c=texelFetch(sceneTex,ivec2(gl_FragCoord.xy),0);vec3 b=bloom>.001?texture(bloomTex,gl_FragCoord.xy/resolution).rgb*bloom:vec3(0.);vec3 hdr=c.rgb+b;vec3 bg=vec3(.003,.0042,.0068);if(!overlay){pixel=vec4(srgb(aces((bg+hdr)*exposure)),1.);return;}float alpha=clamp(max(c.a,max(b.r,max(b.g,b.b))),0.,1.);pixel=vec4(srgb(aces((bg+hdr/max(alpha,1e-4))*exposure))*alpha,alpha);}`);
 const quad=gl.createVertexArray(),buf=gl.createBuffer(),vaos=new Map(),locations=new Map();let upload=new Float32Array(0);
 for(const p of [splat,macro]){const vao=gl.createVertexArray();vaos.set(p,vao);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);for(const [k,n,o] of [['xy',2,0],['rgba',4,8]]){const a=gl.getAttribLocation(p,k);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,n,gl.FLOAT,false,32,o);gl.vertexAttribDivisor(a,1);}}
 function loc(p,k){if(!locations.has(p))locations.set(p,new Map());const m=locations.get(p);if(!m.has(k))m.set(k,gl.getUniformLocation(p,k));return m.get(k);}
 const f=(p,k,v)=>gl.uniform1f(loc(p,k),v),i=(p,k,v)=>gl.uniform1i(loc(p,k),v),v2=(p,k,x,y)=>gl.uniform2f(loc(p,k),x,y);
 function texture(p,k,t,unit){gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t);i(p,k,unit);}
 let targets=null;
 function release(){if(!targets)return;for(const t of Object.values(targets)){if(t?.tex){gl.deleteTexture(t.tex);gl.deleteFramebuffer(t.fbo);}else if(t?.depth)gl.deleteRenderbuffer(t.depth);}targets=null;}
 function target(w,h,linear=false,byte=false){const tex=gl.createTexture(),fbo=gl.createFramebuffer();gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,linear?gl.LINEAR:gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,linear?gl.LINEAR:gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,byte?gl.RGBA8:gl.RGBA16F,w,h,0,gl.RGBA,byte?gl.UNSIGNED_BYTE:gl.HALF_FLOAT,null);gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('HDR framebuffer incomplete');return {tex,fbo,w,h};}
 function resize(w,h){if(targets?.scene.w===w&&targets.scene.h===h)return;release();const bw=Math.max(1,Math.floor(w/2)),bh=Math.max(1,Math.floor(h/2));targets={};for(const [k,x,y,linear,byte] of [['g',w,h,false,false],['id',w,h,false,true],['macro',w,h,false,false],['scene',w,h,true,false],['b0',bw,bh,true,false],['b1',bw,bh,true,false]])targets[k]=target(x,y,linear,byte);const depth=gl.createRenderbuffer();targets.depth={depth};gl.bindFramebuffer(gl.FRAMEBUFFER,targets.g.fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT1,gl.TEXTURE_2D,targets.id.tex,0);gl.bindRenderbuffer(gl.RENDERBUFFER,depth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('HDR G-buffer incomplete');}
 function begin(t,p){gl.bindFramebuffer(gl.FRAMEBUFFER,t?.fbo||null);gl.viewport(0,0,t?.w||canvas.width,t?.h||canvas.height);gl.disable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.useProgram(p);gl.bindVertexArray(quad);}
 function draw(){gl.drawArrays(gl.TRIANGLE_STRIP,0,4);}
 function cells(p,w,h,r,amp,count,isMacro){gl.useProgram(p);gl.bindVertexArray(vaos.get(p));v2(p,'viewport',w,h);f(p,'radius',r);f(p,'amplitude',amp);i(p,'macro',isMacro?1:0);gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);}
 return {paint(data,s){const w=canvas.width,h=canvas.height;resize(w,h);const t=targets,zoom=s.zoom??8,ppw=s.pixelsPerWorld??(s.diameterPx??8)/2/(s.radius??1.25),pxScale=Math.max(1,w/Math.max(1,canvas.clientWidth||w)),v=Math.max(0,Math.min(1,(zoom-3)/3)),blendV=v*v*(3-2*v),radius=(s.radius??1.25)*ppw,mr=Math.max(1.35*pxScale,.8*ppw),density=.8*(s.capacity??Math.max(1,data.length/8))/Math.pow(s.grid??128,2),amp=.62*(s.macroGain??1.05)*ppw*ppw/(Math.max(density,1e-8)*Math.PI*.5*mr*mr);
 gl.bindBuffer(gl.ARRAY_BUFFER,buf);if(upload.length<data.length){upload=new Float32Array(2**Math.ceil(Math.log2(Math.max(256,data.length))));gl.bufferData(gl.ARRAY_BUFFER,upload.byteLength,gl.DYNAMIC_DRAW);}if(data.length){upload.set(data);gl.bufferSubData(gl.ARRAY_BUFFER,0,upload,0,data.length);}
 if(blendV>.001){begin(t.g,splat);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);gl.clearColor(0,0,0,0);gl.clearDepth(1);gl.depthMask(true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);cells(splat,w,h,radius,1,data.length/8,false);}
 if(blendV<.999){begin(t.macro,macro);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);cells(macro,w,h,mr,amp,data.length/8,true);}
 begin(t.scene,scene);texture(scene,'gColor',t.g.tex,0);texture(scene,'gId',t.id.tex,1);texture(scene,'macroTex',t.macro.tex,2);gl.uniform2i(loc(scene,'resolution'),w,h);f(scene,'blendVoronoi',blendV);f(scene,'gamma',s.gamma??1.45);f(scene,'seams',s.fluorescenceSeams??.9);f(scene,'reach',Math.max(1.5*pxScale,Math.min(10*pxScale,.14*ppw)));f(scene,'pxScale',pxScale);draw();
 const strength=s.bloom??.24;if(strength>.001){begin(t.b0,bright);texture(bright,'source',t.scene.tex,0);v2(bright,'sourceSize',w,h);f(bright,'threshold',s.threshold??.78);draw();const sigma=Math.max(1,Math.min(14,Math.min(w,h)/1080*4.5));for(const [src,dst,x,y] of [[t.b0,t.b1,1,0],[t.b1,t.b0,0,1]]){begin(dst,blur);texture(blur,'source',src.tex,0);v2(blur,'sourceSize',src.w,src.h);v2(blur,'direction',x,y);f(blur,'sigma',sigma);draw();}}
 begin(null,final);texture(final,'sceneTex',t.scene.tex,0);texture(final,'bloomTex',t.b0.tex,1);v2(final,'resolution',w,h);f(final,'exposure',s.exposure??1.15);f(final,'bloom',strength);i(final,'overlay',s.overlay?1:0);draw();},dispose(){release();gl.deleteBuffer(buf);gl.deleteVertexArray(quad);for(const vao of vaos.values())gl.deleteVertexArray(vao);for(const p of [splat,macro,scene,bright,blur,final])gl.deleteProgram(p);}};
}

// HDR only: ordinary frames contain no overlay rings. Borrow the original array
// instead of building a second per-cell JS array. Mixed frames retain exact order.
function splitFluorescenceInstances(data){
 let first=7;while(first<data.length&&!data[first])first+=8;
 if(first>=data.length)return {cells:data,rings:[]};
 const cells=Array.isArray(data)?data.slice(0,first-7):Array.from(data.subarray(0,first-7)),rings=[];
 for(let j=first-7;j<data.length;j+=8){const dst=data[j+7]?rings:cells;for(let k=0;k<8;k++)dst.push(data[j+k]);}
 return {cells,rings};
}
function createParticleLayer(canvas,options={}){
 let gl=null;try{gl=canvas.getContext('webgl2',{alpha:true,antialias:false,premultipliedAlpha:true,depth:true,preserveDrawingBuffer:!!options.recording})}catch(e){}
 if(gl){try{
  function compile(type,src){const sh=gl.createShader(type);gl.shaderSource(sh,src);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh;}
  function program(v,f){const vs=compile(gl.VERTEX_SHADER,v),fs=compile(gl.FRAGMENT_SHADER,f),p=gl.createProgram();gl.attachShader(p,vs);gl.attachShader(p,fs);gl.linkProgram(p);gl.deleteShader(vs);gl.deleteShader(fs);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));return p;}
  // Instanced quads avoid implementation-defined gl_PointSize limits. In optical
  // modes every cell has one equal world-space radius; distance sets depth.
  const body=program(`#version 300 es
  in vec2 xy;in vec4 rgba;in float size;in float ring;
  uniform vec2 viewport;out vec2 uv;out vec4 col;flat out float outline;flat out uint cellId;flat out vec2 site;
  void main(){vec2 q=vec2(float(gl_VertexID&1)*2.-1.,float((gl_VertexID>>1)&1)*2.-1.);
  gl_Position=vec4(xy.x*2.-1.,1.-xy.y*2.,0.,1.);gl_Position.xy+=q*size/viewport;
  site=xy;uv=q;col=rgba;outline=ring;cellId=uint(gl_InstanceID)+1u;}`,`#version 300 es
  precision highp float;precision highp int;in vec2 uv;in vec4 col;flat in float outline;flat in uint cellId;flat in vec2 site;
  uniform int optical;uniform float siteSpan;uniform float fluorescenceGamma;layout(location=0) out vec4 pixel;layout(location=1) out vec4 idPixel;
  void main(){float d=length(uv);if(d>=1.)discard;float aa=max(.004,fwidth(d));float edge=1.-smoothstep(1.-aa*1.5,1.,d);
  if(outline>1.5){float a=exp(-3.7*d*d)*pow(max(0.,1.-d),1.25)*edge;pixel=vec4(col.rgb,col.a*a);gl_FragDepth=.5;idPixel=vec4(0.);return;}
  if(outline>.5){float a=edge*smoothstep(.75-aa,.75+aa,d);pixel=vec4(col.rgb,col.a*a);gl_FragDepth=.5;idPixel=vec4(0.);return;}
  if(optical==0){pixel=vec4(col.rgb,col.a*edge);gl_FragDepth=.5;idPixel=vec4(0.);return;}
  gl_FragDepth=.005+.99*d;
  // Wide radius, natural radial falloff: sparse particles are dim halos;
  // closely packed cells expose bright centers and exact nearest-site bisectors.
  float fall=exp(-4.3*d*d)*edge;vec3 rgb=col.rgb;
  if(optical==2){float z=sqrt(max(0.,1.-d*d));vec3 n=normalize(vec3(uv,z));
    float light=max(0.,dot(n,normalize(vec3(-.55,.70,1.4))));float shine=pow(max(0.,dot(n,normalize(vec3(-.28,.32,1.)))),20.);
    rgb=mix(col.rgb*.28,col.rgb*.85+.15,light)+vec3(.28)*shine;
  }else if(optical==4){fall=pow(max(0.,1.-d),fluorescenceGamma)*edge;rgb=pow(clamp(col.rgb,0.,1.),vec3(2.2));}else{rgb=rgb*(.60+.40*exp(-2.5*d*d));}
  // Encode nearest-site position in RGBA8 for analytic subpixel bisectors.
  uvec2 packedSite=uvec2(round(clamp((site+vec2(siteSpan))/(1.+2.*siteSpan),0.,1.)*65535.));
  pixel=optical==3?vec4(float(packedSite.x&255u),float(packedSite.x>>8u),float(packedSite.y&255u),float(packedSite.y>>8u))/255.:vec4(clamp(rgb,0.,1.),col.a*fall);
  uint v=cellId;idPixel=vec4(float(v&255u),float((v>>8u)&255u),float((v>>16u)&255u),255.)/255.;}`);
  const composite=program(`#version 300 es
  void main(){vec2 q=vec2(float(gl_VertexID&1),float((gl_VertexID>>1)&1));gl_Position=vec4(q*2.-1.,0.,1.);}`,`#version 300 es
  precision highp float;uniform sampler2D opticalColor;uniform sampler2D opticalId;uniform ivec2 resolution;uniform float seam;uniform int seamOnly;uniform vec3 seamTint;uniform float seamWidth;uniform float siteSpan;uniform float fluorescenceExposure;uniform float fluorescenceBloom;uniform float fluorescenceSeams;uniform float fluorescenceRim;out vec4 pixel;
  bool different(ivec2 p,vec4 center){vec4 n=texelFetch(opticalId,clamp(p,ivec2(0),resolution-1),0);return n.a>.5 && any(greaterThan(abs(n.rgb-center.rgb),vec3(.002)));}
  vec2 siteAt(ivec2 p){vec4 v=round(texelFetch(opticalColor,p,0)*255.);vec2 s=vec2(v.x+256.*v.y,v.z+256.*v.w)/65535.*(1.+2.*siteSpan)-siteSpan;return vec2(s.x,1.-s.y)*vec2(resolution);}
  float bisector(ivec2 p,ivec2 q,vec4 id,vec2 a){q=clamp(q,ivec2(0),resolution-1);if(!different(q,id))return 1e6;vec2 b=siteAt(q),delta=b-a;float d=length(delta);if(d<.01)return 1e6;return abs(dot(gl_FragCoord.xy-(a+b)*.5,delta/d));}
  vec3 aces(vec3 x){return clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);}
  vec3 srgb(vec3 x){return mix(1.055*pow(max(x,vec3(.0031308)),vec3(1./2.4))-.055,x*12.92,lessThanEqual(x,vec3(.0031308)));}
  vec3 radiance(ivec2 p){vec4 c=texelFetch(opticalColor,clamp(p,ivec2(0),resolution-1),0);return c.rgb*c.a;}
  vec3 bright(vec3 c){float level=max(c.r,max(c.g,c.b)),threshold=.2,knee=.1;float soft=clamp(level-threshold+knee,0.,2.*knee);return c*max(max(level-threshold,soft*soft/(4.*knee)),0.)/max(level,1e-4);}
  vec3 bloomAt(ivec2 p){vec3 sum=vec3(0.);float total=0.;int stepPx=max(1,int(round(float(min(resolution.x,resolution.y))/240.)));for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){float w=exp(-.5*float(x*x+y*y));sum+=w*bright(radiance(p+ivec2(x,y)*stepPx));total+=w;}return sum/total;}
  float rim(ivec2 p,vec4 id){float hits=0.;for(int i=0;i<8;i++){float angle=float(i)*.785398163;vec2 dir=vec2(cos(angle),sin(angle));for(int ring=1;ring<=3;ring++){ivec2 q=p+ivec2(round(dir*fluorescenceRim*float(ring)/3.));if(different(q,id))hits+=1.;}}return clamp(hits/12.,0.,1.);}
  void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec4 c=texelFetch(opticalColor,p,0);vec4 id=texelFetch(opticalId,p,0);if(id.a<.5){if(seamOnly==2&&fluorescenceBloom>0.){vec3 b=bloomAt(p)*fluorescenceBloom;float a=clamp(max(b.r,max(b.g,b.b))*4.,0.,1.);pixel=vec4(srgb(aces(b*fluorescenceExposure)),a);}else pixel=vec4(0.);return;}
  bool boundary=different(p+ivec2(1,0),id)||different(p-ivec2(1,0),id)||different(p+ivec2(0,1),id)||different(p-ivec2(0,1),id);
  // Only adjoining real sites generate a seam. Outer edges keep the optical falloff.
  if(seamOnly==2){bool one=different(p+ivec2(1,0),id)||different(p-ivec2(0,1),id);vec3 lit=c.rgb*c.a*(1.+.30*rim(p,id))*(one?1.-fluorescenceSeams:1.);vec3 bg=vec3(.003,.0042,.0068);vec3 hdr=bg+lit+(fluorescenceBloom>0.?bloomAt(p)*fluorescenceBloom:vec3(0.));pixel=vec4(srgb(aces(hdr*fluorescenceExposure)),1.);return;}if(seamOnly==1){if(!boundary){pixel=vec4(0.);return;}vec2 a=siteAt(p);float d=min(min(bisector(p,p+ivec2(1,0),id,a),bisector(p,p-ivec2(1,0),id,a)),min(bisector(p,p+ivec2(0,1),id,a),bisector(p,p-ivec2(0,1),id,a)));float coverage=clamp(seamWidth+.5-d,0.,1.);float alpha=seam*coverage;pixel=vec4(seamTint*alpha,alpha);return;}if(boundary){c.rgb*=1.-seam;c.a=max(c.a,.20*seam);}pixel=vec4(c.rgb*c.a,c.a);}`);
  const vao=gl.createVertexArray(),quad=gl.createVertexArray(),buf=gl.createBuffer();gl.useProgram(body);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  for(const [key,n,offset] of [['xy',2,0],['rgba',4,8],['size',1,24],['ring',1,28]]){const a=gl.getAttribLocation(body,key);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,n,gl.FLOAT,false,32,offset);gl.vertexAttribDivisor(a,1);}
  const fbo=gl.createFramebuffer(),color=gl.createTexture(),ids=gl.createTexture(),depth=gl.createRenderbuffer();let fw=0,fh=0;
  let fluorescenceGamma=1.45;const bGamma=gl.getUniformLocation(body,'fluorescenceGamma'),cExposure=gl.getUniformLocation(composite,'fluorescenceExposure'),cBloom=gl.getUniformLocation(composite,'fluorescenceBloom'),cFluorSeams=gl.getUniformLocation(composite,'fluorescenceSeams'),cRim=gl.getUniformLocation(composite,'fluorescenceRim');
  const bView=gl.getUniformLocation(body,'viewport'),bMode=gl.getUniformLocation(body,'optical'),bSpan=gl.getUniformLocation(body,'siteSpan'),cSpan=gl.getUniformLocation(composite,'siteSpan'),cRes=gl.getUniformLocation(composite,'resolution'),cSeam=gl.getUniformLocation(composite,'seam'),cSeamOnly=gl.getUniformLocation(composite,'seamOnly'),cTint=gl.getUniformLocation(composite,'seamTint'),cWidth=gl.getUniformLocation(composite,'seamWidth');
  gl.useProgram(composite);gl.uniform1i(gl.getUniformLocation(composite,'opticalColor'),0);gl.uniform1i(gl.getUniformLocation(composite,'opticalId'),1);
  function resize(w,h){if(w===fw&&h===fh)return;fw=w;fh=h;gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);for(const [tex,attachment] of [[color,gl.COLOR_ATTACHMENT0],[ids,gl.COLOR_ATTACHMENT1]]){
    gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.framebufferTexture2D(gl.FRAMEBUFFER,attachment,gl.TEXTURE_2D,tex,0);
  }gl.bindRenderbuffer(gl.RENDERBUFFER,depth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Optical framebuffer incomplete');gl.bindFramebuffer(gl.FRAMEBUFFER,null);}
  let upload=new Float32Array(0),siteSpan=2;function instances(data,mode,w,h){if(!data.length)return;gl.useProgram(body);gl.uniform2f(bView,w,h);gl.uniform1i(bMode,mode);gl.uniform1f(bGamma,fluorescenceGamma);gl.uniform1f(bSpan,siteSpan);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);if(upload.length<data.length){upload=new Float32Array(2**Math.ceil(Math.log2(Math.max(256,data.length))));gl.bufferData(gl.ARRAY_BUFFER,upload.byteLength,gl.DYNAMIC_DRAW);}upload.set(data,0);gl.bufferSubData(gl.ARRAY_BUFFER,0,upload,0,data.length);gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,data.length/8);}
  function clear(){gl.clearColor(0,0,0,0);gl.clearDepth(1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);}
  function blend(){gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);}
  let hdr=null,hdrAttempted=false;return {kind:'WebGL2 · optical',paint(data,mode=0,settings={}){if(gl.isContextLost())return;fluorescenceGamma=settings.gamma??1.45;const w=canvas.width,h=canvas.height;gl.viewport(0,0,w,h);gl.bindFramebuffer(gl.FRAMEBUFFER,null);clear();
   if(mode===4){if(!hdrAttempted){hdrAttempted=true;try{hdr=createFluorescencePipeline(gl,canvas,program);}catch(e){console.warn('HDR fluorescence unavailable',e);}}if(hdr){const {cells,rings}=splitFluorescenceInstances(data);try{hdr.paint(cells,settings);blend();instances(rings,0,w,h);this.kind='WebGL2 · HDR fluorescence';return;}catch(e){console.warn('HDR fluorescence fallback',e);hdr.dispose();hdr=null;}}this.kind='WebGL2 · SDR fluorescence fallback';}else this.kind='WebGL2 · optical';
   if(mode){resize(w,h);let cells=[],rings=[];siteSpan=2;for(let i=0;i<data.length;i+=8){let dst=data[i+7]?rings:cells;for(let j=0;j<8;j++)dst.push(data[i+j]);if(!data[i+7])siteSpan=Math.max(siteSpan,Math.abs(data[i]),Math.abs(data[i+1]),data[i+6]/Math.max(1,Math.min(w,h)));}
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.depthMask(true);clear();instances(cells,mode,w,h);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);gl.useProgram(composite);gl.bindVertexArray(quad);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,color);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,ids);gl.uniform2i(cRes,w,h);gl.uniform1f(cSeam,mode===3?(settings.alpha??.12):mode===2?.82:.68);gl.uniform3fv(cTint,settings.tint||[.51,.70,.73]);gl.uniform1f(cWidth,.25*Math.max(1,w/Math.max(1,canvas.clientWidth||w)));gl.uniform1i(cSeamOnly,mode===3?1:mode===4?2:0);gl.uniform1f(cSpan,siteSpan);gl.uniform1f(cExposure,settings.exposure??1.15);gl.uniform1f(cBloom,settings.bloom??.24);gl.uniform1f(cFluorSeams,settings.fluorescenceSeams??.9);gl.uniform1f(cRim,Math.min(10,Math.max(1.5,.14*(settings.diameterPx??8))));gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    blend();if(mode===3){if(settings.coreData)instances(settings.coreData,0,w,h);else{for(let i=0;i<cells.length;i+=8)cells[i+6]=Math.max(2,2.6*w/640);instances(cells,0,w,h);}}instances(rings,0,w,h);
   }else{blend();instances(data,0,w,h);}
  },dispose(){hdr?.dispose();gl.deleteBuffer(buf);gl.deleteVertexArray(vao);gl.deleteVertexArray(quad);gl.deleteProgram(body);gl.deleteProgram(composite);gl.deleteFramebuffer(fbo);gl.deleteTexture(color);gl.deleteTexture(ids);gl.deleteRenderbuffer(depth);gl.getExtension('WEBGL_lose_context')?.loseContext();}};
 }catch(e){console.warn('WebGL2 renderer failed; falling back to 2D',e);gl.getExtension('WEBGL_lose_context')?.loseContext();}}
 // Software optical fallback: exact nearest-site raster at bounded resolution.
 // Used only without WebGL2. The same geometry, no invented membranes.
 if(gl){const replacement=canvas.cloneNode(false);canvas.replaceWith(replacement);canvas=replacement;}
 const ctx=canvas.getContext('2d'),surface=document.createElement('canvas'),sc=surface.getContext('2d');
 function raw(data,onlyRings=false,pointOnly=false){for(let i=0;i<data.length;i+=8){if(onlyRings&&!data[i+7])continue;let x=data[i]*canvas.width,y=data[i+1]*canvas.height,r=pointOnly&&!data[i+7]?Math.max(1,1.3*canvas.width/640):data[i+6]/2;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);let rgb=data.slice(i+2,i+5).map(v=>Math.round(v*255)).join(','),color=`rgba(${rgb},${data[i+5]})`;if(data[i+7]===2){const g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,color);g.addColorStop(.35,`rgba(${rgb},${data[i+5]*.34})`);g.addColorStop(.72,`rgba(${rgb},${data[i+5]*.025})`);g.addColorStop(1,`rgba(${rgb},0)`);ctx.fillStyle=g;ctx.fill();}else if(data[i+7]){ctx.strokeStyle=color;ctx.lineWidth=Math.max(1,r*.12);ctx.stroke();}else{ctx.fillStyle=color;ctx.fill();}}}
 let dist=null,owners=null,image=null;
 function software(data,mode,settings={}){
   const w=Math.max(1,Math.min(512,canvas.width)),h=Math.max(1,Math.round(canvas.height*w/canvas.width));
   if(surface.width!==w||surface.height!==h||!dist){surface.width=w;surface.height=h;dist=new Float32Array(w*h);owners=new Uint32Array(w*h);image=sc.createImageData(w,h);}
   dist.fill(1);owners.fill(0);const px=image.data;px.fill(0);
   for(let i=0;i<data.length;i+=8){if(data[i+7])continue;const x=data[i]*w,y=data[i+1]*h,r=data[i+6]*w/canvas.width/2;if(r<=0)continue;const inv=1/(r*r),lx=Math.max(0,Math.floor(x-r)),rx=Math.min(w-1,Math.ceil(x+r)),ly=Math.max(0,Math.floor(y-r)),ry=Math.min(h-1,Math.ceil(y+r));
    for(let yy=ly;yy<=ry;yy++){const dy=(yy+.5-y)**2;for(let xx=lx;xx<=rx;xx++){const d=((xx+.5-x)**2+dy)*inv,j=yy*w+xx;if(d<dist[j]){dist[j]=d;owners[j]=i+1;}}}}
   for(let j=0;j<owners.length;j++){if(!owners[j])continue;const i=owners[j]-1,d2=dist[j],d=Math.sqrt(d2),x=j%w,y=Math.floor(j/w),r=data[i+6]*w/canvas.width/2;
     const different=k=>owners[k]>0&&owners[k]!==owners[j];const seam=(x>0&&different(j-1))||(x<w-1&&different(j+1))||(y>0&&different(j-w))||(y<h-1&&different(j+w));
     if(mode===4){const one=(x<w-1&&different(j+1))||(y<h-1&&different(j+w)),fall=Math.pow(Math.max(0,1-d),settings.gamma??1.45),bg=[.003,.0042,.0068];for(let k=0;k<3;k++){const x=(bg[k]+Math.pow(data[i+2+k],2.2)*fall*(one?1-(settings.fluorescenceSeams??.9):1))*(settings.exposure??1.15),v=Math.min(1,Math.max(0,x*(2.51*x+.03)/(x*(2.43*x+.59)+.14)));px[4*j+k]=255*(v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055);}px[4*j+3]=255;continue;}if(mode===3){if(seam){let d=Infinity;const ax=data[i]*w,ay=data[i+1]*h;for(const q of [x>0?j-1:j,x<w-1?j+1:j,y>0?j-w:j,y<h-1?j+w:j]){if(!different(q))continue;const b=owners[q]-1,bx=data[b]*w,by=data[b+1]*h,dx=bx-ax,dy=by-ay,L=Math.hypot(dx,dy);if(L>0)d=Math.min(d,Math.abs(((x+.5-(ax+bx)/2)*dx+(y+.5-(ay+by)/2)*dy)/L));}const tint=settings.tint||[.51,.70,.73],coverage=Math.max(0,Math.min(1,.75-d));for(let k=0;k<3;k++)px[4*j+k]=255*tint[k];px[4*j+3]=255*(settings.alpha??.12)*coverage;}continue;}
     const edge=Math.max(0,Math.min(1,(1-d)*r)),alpha=data[i+5]*Math.exp(-4.3*d2)*edge;let lum=.60+.40*Math.exp(-2.5*d2),shine=0;
     if(mode===2){const z=Math.sqrt(Math.max(0,1-d2)),nx=(x+.5-data[i]*w)/r,ny=(data[i+1]*h-y-.5)/r;lum=.28+.72*Math.max(0,(-.55*nx+.70*ny+1.4*z)/1.66);shine=.2*Math.pow(Math.max(0,(-.28*nx+.32*ny+z)/1.09),20);}
     const dark=seam?(mode===2?.18:.32):1;for(let k=0;k<3;k++)px[4*j+k]=255*dark*Math.min(1,data[i+2+k]*lum+shine);px[4*j+3]=255*(seam?Math.max(alpha,.14):alpha);
   }
   sc.putImageData(image,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(surface,0,0,canvas.width,canvas.height);if(mode===3){if(settings.coreData){raw(settings.coreData);raw(data,true);}else raw(data,false,true);}else raw(data,true);
 }
 return {kind:'Canvas · optical fallback',canvas,paint(data,mode=0,settings={}){ctx.clearRect(0,0,canvas.width,canvas.height);if(mode)software(data,mode,settings);else raw(data);},dispose(){}};
}
