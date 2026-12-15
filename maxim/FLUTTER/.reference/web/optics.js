function createParticleLayer(canvas,options={}){
 let gl=null;try{gl=canvas.getContext('webgl2',{alpha:true,antialias:false,premultipliedAlpha:true,preserveDrawingBuffer:!!options.recording})}catch(e){}
 if(gl){try{
  function compile(type,src){const sh=gl.createShader(type);gl.shaderSource(sh,src);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh;}
  function program(v,f){const vs=compile(gl.VERTEX_SHADER,v),fs=compile(gl.FRAGMENT_SHADER,f),p=gl.createProgram();gl.attachShader(p,vs);gl.attachShader(p,fs);gl.linkProgram(p);gl.deleteShader(vs);gl.deleteShader(fs);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));return p;}
  const body=program(`#version 300 es
  in vec2 xy;in vec4 rgba;in float size;in float ring;uniform vec2 viewport;uniform int optical;
  out vec2 uv;out vec4 col;flat out float outline;flat out uint cellId;
  void main(){vec2 q=vec2(float(gl_VertexID&1)*2.-1.,float((gl_VertexID>>1)&1)*2.-1.);
   vec2 center=optical==3?clamp(xy,vec2(.5)/viewport,vec2(1.)-vec2(.5)/viewport):xy;
   gl_Position=vec4(center.x*2.-1.,1.-center.y*2.,0.,1.);gl_Position.xy+=q*(optical==3?1.5:size)/viewport;
   uv=q;col=rgba;outline=ring;cellId=uint(gl_InstanceID)+1u;
  }`,`#version 300 es
  precision highp float;precision highp int;in vec2 uv;in vec4 col;flat in float outline;flat in uint cellId;
  uniform int optical;uniform float pointOpacity;
  layout(location=0) out vec4 pixel;layout(location=1) out vec4 idPixel;layout(location=2) out vec4 cellPixel;
  void main(){
   if(optical==3){uint v=cellId;pixel=vec4(float(v&255u),float((v>>8u)&255u),float((v>>16u)&255u),255.)/255.;idPixel=vec4(0.);cellPixel=vec4(0.);return;}
   float d=length(uv);if(d>=1.)discard;float aa=max(.004,fwidth(d));float edge=1.-smoothstep(1.-aa*1.5,1.,d);
   if(outline>1.5){float a=exp(-3.7*d*d)*pow(max(0.,1.-d),1.25)*edge;pixel=vec4(col.rgb,col.a*a);idPixel=vec4(0.);cellPixel=vec4(0.);return;}
   if(outline>.5){float a=edge*smoothstep(.75-aa,.75+aa,d);pixel=vec4(col.rgb,col.a*a);idPixel=vec4(0.);cellPixel=vec4(0.);return;}
   pixel=vec4(col.rgb,col.a*edge*pointOpacity);idPixel=vec4(0.);cellPixel=vec4(0.);
  }`);
  const fullscreen=program(`#version 300 es
  void main(){vec2 q=vec2(float(gl_VertexID&1),float((gl_VertexID>>1)&1));gl_Position=vec4(q*2.-1.,0.,1.);}`,`#version 300 es
  precision highp float;precision highp int;
  uniform sampler2D nearestInput;uniform sampler2D secondInput;uniform sampler2D sitePositions;
  uniform ivec2 resolution;uniform int lookupWidth;uniform int jumpStep;
  layout(location=0) out vec4 nearestOutput;layout(location=1) out vec4 secondOutput;
  uint decodeId(vec4 v){uvec3 b=uvec3(round(v.rgb*255.));return b.r|(b.g<<8u)|(b.b<<16u);}
  vec4 encodeId(uint id){return vec4(float(id&255u),float((id>>8u)&255u),float((id>>16u)&255u),id==0u?0.:255.)/255.;}
  vec4 siteDataAt(uint id){uint i=id-1u;return texelFetch(sitePositions,ivec2(int(i%uint(lookupWidth)),int(i/uint(lookupWidth))),0);}
  void main(){
   ivec2 p=ivec2(gl_FragCoord.xy);vec2 at=vec2(p)+vec2(.5);uint best=0u,next=0u,bestSource=0u,nextSource=0u;float bestD=1e30,nextD=1e30;
   for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    ivec2 q=p+ivec2(x,y)*jumpStep;if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,resolution)))continue;
    uint a=decodeId(texelFetch(nearestInput,q,0)),b=decodeId(texelFetch(secondInput,q,0));
    for(int c=0;c<2;c++){uint id=c==0?a:b;if(id==0u||id==best||id==next)continue;vec4 site=siteDataAt(id);uint source=uint(round(site.b));vec2 delta=at-site.rg;float d=dot(delta,delta);if(source==bestSource){if(d<bestD){best=id;bestD=d;}continue;}if(source==nextSource){if(d<nextD){next=id;nextD=d;}continue;}
     if(d<bestD){next=best;nextD=bestD;nextSource=bestSource;best=id;bestD=d;bestSource=source;}else if(d<nextD){next=id;nextD=d;nextSource=source;}
    }
   }
   nearestOutput=encodeId(best);secondOutput=encodeId(next);
  }`);
  const composite=program(`#version 300 es
  void main(){vec2 q=vec2(float(gl_VertexID&1),float((gl_VertexID>>1)&1));gl_Position=vec4(q*2.-1.,0.,1.);}`,`#version 300 es
  precision highp float;precision highp int;
  uniform sampler2D nearestField;uniform sampler2D secondField;uniform sampler2D sitePositions;uniform sampler2D siteColors;
  uniform ivec2 outputResolution;uniform ivec2 fieldResolution;uniform int lookupWidth;uniform int edgeMode;uniform float edgeFade;uniform float edgeOpacity;out vec4 pixel;
  uint decodeId(vec4 v){uvec3 b=uvec3(round(v.rgb*255.));return b.r|(b.g<<8u)|(b.b<<16u);}
  ivec2 lookupAt(uint id){uint i=id-1u;return ivec2(int(i%uint(lookupWidth)),int(i/uint(lookupWidth)));}
  vec4 siteDataAt(uint id){return texelFetch(sitePositions,lookupAt(id),0);}
  vec4 colorDataAt(uint id){return texelFetch(siteColors,lookupAt(id),0);}
  void main(){
   vec2 scale=vec2(fieldResolution)/vec2(outputResolution);vec2 at=gl_FragCoord.xy*scale;ivec2 p=clamp(ivec2(at),ivec2(0),fieldResolution-1);
   uint ownId=decodeId(texelFetch(nearestField,p,0)),otherId=decodeId(texelFetch(secondField,p,0));if(ownId==0u||otherId==0u){pixel=vec4(0.);return;}
   vec4 ownSite=siteDataAt(ownId),otherSite=siteDataAt(otherId);if(abs(ownSite.b-otherSite.b)<.5){pixel=vec4(0.);return;}
   vec2 a=ownSite.rg,b=otherSite.rg,delta=b-a;float separation=length(delta);if(separation<.01){pixel=vec4(0.);return;}
   vec4 ownData=colorDataAt(ownId),otherData=colorDataAt(otherId);vec3 own=ownData.rgb,other=otherData.rgb;float response=1.;if(edgeMode==1)response=abs(ownSite.a-otherSite.a)<.5?.04:1.25;else if(edgeMode==2){float contrast=abs(ownData.a-otherData.a);response=.04+1.16*smoothstep(.06,.5,contrast);}else if(edgeMode==3){float contrast=length(own-other)*.5773503;response=.04+1.16*smoothstep(.12,.58,contrast);}
   // Derivatives soften the band at the internal field pixel scale without extra samples or supersampling.
   float edgeDistance=abs(dot(at-(a+b)*.5,delta/separation)),fadeEnd=max(1.,separation*.5*edgeFade*response),aa=max(fwidth(edgeDistance),.45),fade=smoothstep(max(0.,fadeEnd-aa),fadeEnd+aa,edgeDistance),alpha=clamp(edgeOpacity*response,0.,1.)*(1.-fade);
   vec3 border=mix(own,other,.5),rgb=mix(border,own,fade);float light=max(0.,dot(delta/separation,vec2(-.47885213,-.8778956))),light2=light*light,light4=light2*light2,facing=light4*light4,rimWidth=max(1.,fadeEnd*.24),rim=max(0.,1.-edgeDistance/rimWidth);rim*=rim;rgb=min(vec3(1.),rgb+vec3(facing*rim*response*.12));pixel=vec4(rgb*alpha,alpha);
  }`);
  const vao=gl.createVertexArray(),quad=gl.createVertexArray(),buf=gl.createBuffer();gl.useProgram(body);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  for(const [key,n,offset] of [['xy',2,0],['rgba',4,8],['size',1,24],['ring',1,28]]){const a=gl.getAttribLocation(body,key);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,n,gl.FLOAT,false,32,offset);gl.vertexAttribDivisor(a,1);}
  const seedFbo=gl.createFramebuffer(),fieldFbos=[gl.createFramebuffer(),gl.createFramebuffer()],seedTextures=[gl.createTexture(),gl.createTexture()],fieldTextures=[[gl.createTexture(),gl.createTexture()],[gl.createTexture(),gl.createTexture()]],sitePositionTexture=gl.createTexture(),siteColorTexture=gl.createTexture();
  let fw=0,fh=0,lookupWidth=0,lookupHeight=0,lookupCapacity=0,sitePositionData=new Float32Array(0),siteColorData=new Uint8Array(0),upload=new Float32Array(0),uploadSource=null,uploadSize=0,cellScratch=[],ringScratch=[];
  const bView=gl.getUniformLocation(body,'viewport'),bMode=gl.getUniformLocation(body,'optical'),bPointOpacity=gl.getUniformLocation(body,'pointOpacity');
  const fNearest=gl.getUniformLocation(fullscreen,'nearestInput'),fSecond=gl.getUniformLocation(fullscreen,'secondInput'),fPositions=gl.getUniformLocation(fullscreen,'sitePositions'),fResolution=gl.getUniformLocation(fullscreen,'resolution'),fLookupWidth=gl.getUniformLocation(fullscreen,'lookupWidth'),fJump=gl.getUniformLocation(fullscreen,'jumpStep');
  const cNearest=gl.getUniformLocation(composite,'nearestField'),cSecond=gl.getUniformLocation(composite,'secondField'),cPositions=gl.getUniformLocation(composite,'sitePositions'),cColors=gl.getUniformLocation(composite,'siteColors'),cOutputResolution=gl.getUniformLocation(composite,'outputResolution'),cFieldResolution=gl.getUniformLocation(composite,'fieldResolution'),cLookupWidth=gl.getUniformLocation(composite,'lookupWidth'),cEdgeMode=gl.getUniformLocation(composite,'edgeMode'),cEdgeFade=gl.getUniformLocation(composite,'edgeFade'),cEdgeOpacity=gl.getUniformLocation(composite,'edgeOpacity');
  gl.useProgram(fullscreen);gl.uniform1i(fNearest,0);gl.uniform1i(fSecond,1);gl.uniform1i(fPositions,2);
  gl.useProgram(composite);gl.uniform1i(cNearest,0);gl.uniform1i(cSecond,1);gl.uniform1i(cPositions,2);gl.uniform1i(cColors,3);
  function textureParams(tex){gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);}
  function allocateRgba8(tex,w,h){textureParams(tex);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);}
  function attachPair(fbo,pair){gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,pair[0],0);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT1,gl.TEXTURE_2D,pair[1],0);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Voronoi framebuffer incomplete');}
  function resize(w,h){if(w===fw&&h===fh)return;fw=w;fh=h;for(const t of [...seedTextures,...fieldTextures[0],...fieldTextures[1]])allocateRgba8(t,w,h);attachPair(seedFbo,seedTextures);attachPair(fieldFbos[0],fieldTextures[0]);attachPair(fieldFbos[1],fieldTextures[1]);gl.bindFramebuffer(gl.FRAMEBUFFER,null);}
  function ensureLookup(count){
   const maxSize=gl.getParameter(gl.MAX_TEXTURE_SIZE)||4096;if(count>maxSize*maxSize||count>16777215)throw Error('Voronoi site limit exceeded');
   if(count<=lookupCapacity)return;lookupWidth=Math.min(maxSize,2**Math.ceil(Math.log2(Math.max(1,count))));lookupHeight=Math.ceil(count/lookupWidth);lookupCapacity=lookupWidth*lookupHeight;sitePositionData=new Float32Array(lookupCapacity*4);siteColorData=new Uint8Array(lookupCapacity*4);
   textureParams(sitePositionTexture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,lookupWidth,lookupHeight,0,gl.RGBA,gl.FLOAT,sitePositionData);
   textureParams(siteColorTexture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,lookupWidth,lookupHeight,0,gl.RGBA,gl.UNSIGNED_BYTE,siteColorData);
  }
  function uploadLookups(data,w,h){
   const count=data.length/8;ensureLookup(count);
   for(let i=0;i<count;i++){const j=i*8,k=i*4,c=i*4;sitePositionData[k]=data[j]*w;sitePositionData[k+1]=(1-data[j+1])*h;sitePositionData[k+2]=-data[j+7];sitePositionData[k+3]=data[j+6];siteColorData[c]=Math.round(Math.max(0,Math.min(1,data[j+2]))*255);siteColorData[c+1]=Math.round(Math.max(0,Math.min(1,data[j+3]))*255);siteColorData[c+2]=Math.round(Math.max(0,Math.min(1,data[j+4]))*255);siteColorData[c+3]=Math.round(Math.max(0,Math.min(1,data[j+5]))*255);}
   gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,sitePositionTexture);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,lookupWidth,lookupHeight,gl.RGBA,gl.FLOAT,sitePositionData);
   gl.activeTexture(gl.TEXTURE3);gl.bindTexture(gl.TEXTURE_2D,siteColorTexture);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,lookupWidth,lookupHeight,gl.RGBA,gl.UNSIGNED_BYTE,siteColorData);
  }
  function instances(data,mode,w,h,opacity=1){if(!data.length)return;gl.useProgram(body);gl.uniform2f(bView,w,h);gl.uniform1i(bMode,mode);gl.uniform1f(bPointOpacity,opacity);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);if(upload.length<data.length){upload=new Float32Array(2**Math.ceil(Math.log2(Math.max(256,data.length))));gl.bufferData(gl.ARRAY_BUFFER,upload.byteLength,gl.DYNAMIC_DRAW);uploadSource=null;}if(uploadSource!==data||uploadSize!==data.length){upload.set(data,0);gl.bufferSubData(gl.ARRAY_BUFFER,0,upload,0,data.length);uploadSource=data;uploadSize=data.length;}gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,data.length/8);}
  function blend(){gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);}
  function paintCells(cells,w,h,settings={}){
   const edgeMode=settings.edgeMode==='lineage'?1:settings.edgeMode==='neural'?2:settings.edgeMode==='color'?3:0,edgeFade=Number.isFinite(Number(settings.edgeFade))?Math.max(0,Math.min(1,Number(settings.edgeFade))):.18,edgeOpacity=Number.isFinite(Number(settings.edgeOpacity))?Math.max(0,Math.min(1,Number(settings.edgeOpacity))):.68;
   const scale=Math.min(1,(options.recording?1536:1024)/Math.max(w,h)),fw=Math.max(1,Math.round(w*scale)),fh=Math.max(1,Math.round(h*scale));resize(fw,fh);uploadLookups(cells,fw,fh);
   gl.bindFramebuffer(gl.FRAMEBUFFER,seedFbo);gl.viewport(0,0,fw,fh);gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);instances(cells,3,fw,fh);
   let source=seedTextures,target=0,step=2**Math.ceil(Math.log2(Math.max(fw,fh)));
   gl.useProgram(fullscreen);gl.bindVertexArray(quad);gl.uniform2i(fResolution,fw,fh);gl.uniform1i(fLookupWidth,lookupWidth);
   for(;step>=1;step=Math.floor(step/2)){const dest=fieldTextures[target];gl.bindFramebuffer(gl.FRAMEBUFFER,fieldFbos[target]);gl.viewport(0,0,fw,fh);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,source[0]);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,source[1]);gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,sitePositionTexture);gl.useProgram(fullscreen);gl.uniform1i(fJump,step);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);source=dest;target=1-target;}
   gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.ONE,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.useProgram(composite);gl.bindVertexArray(quad);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,source[0]);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,source[1]);gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,sitePositionTexture);gl.activeTexture(gl.TEXTURE3);gl.bindTexture(gl.TEXTURE_2D,siteColorTexture);gl.uniform2i(cOutputResolution,w,h);gl.uniform2i(cFieldResolution,fw,fh);gl.uniform1i(cLookupWidth,lookupWidth);gl.uniform1i(cEdgeMode,edgeMode);gl.uniform1f(cEdgeFade,edgeFade);gl.uniform1f(cEdgeOpacity,edgeOpacity);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
  }
  function clear(){gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);}
  function drawDetails(settings,rings,w,h){blend();if(settings.coreData)instances(settings.coreData,0,w,h);instances(rings,0,w,h);}
  return {kind:'WebGL2 - Voronoi cells',paint(data,mode=0,settings={}){if(gl.isContextLost())return;const w=canvas.width,h=canvas.height;gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);clear();uploadSource=null;if(mode!==3){blend();instances(data,0,w,h);return;}
   let cells=data,rings=ringScratch; rings.length=0;let hasRings=false;
   for(let i=0;i<data.length;i+=8)if(data[i+7]>0){hasRings=true;for(let j=0;j<8;j++)rings.push(data[i+j]);}
   if(hasRings){cells=cellScratch;cells.length=0;for(let i=0;i<data.length;i+=8)if(data[i+7]<=0)for(let j=0;j<8;j++)cells.push(data[i+j]);}
   this.kind='WebGL2 - Voronoi cells';if(cells.length)paintCells(cells,w,h,settings);drawDetails(settings,rings,w,h);
  },dispose(){gl.deleteBuffer(buf);gl.deleteVertexArray(vao);gl.deleteVertexArray(quad);gl.deleteProgram(body);gl.deleteProgram(fullscreen);gl.deleteProgram(composite);gl.deleteFramebuffer(seedFbo);for(const f of fieldFbos)gl.deleteFramebuffer(f);for(const t of [...seedTextures,...fieldTextures[0],...fieldTextures[1],sitePositionTexture,siteColorTexture])gl.deleteTexture(t);gl.getExtension('WEBGL_lose_context')?.loseContext();}};
 }catch(e){console.warn('WebGL2 Voronoi renderer failed; falling back to Canvas',e);gl.getExtension('WEBGL_lose_context')?.loseContext();}}
 if(gl){const replacement=canvas.cloneNode(false);canvas.replaceWith(replacement);canvas=replacement;}
 const ctx=canvas.getContext('2d'),surface=document.createElement('canvas'),sc=surface.getContext('2d');let ownerA=null,ownerB=null,nextA=null,nextB=null,siteX=new Float32Array(0),siteY=new Float32Array(0),siteSource=new Uint32Array(0),image=null,sw=0,sh=0;
 function raw(data,onlyRings=false,pointOnly=false){for(let i=0;i<data.length;i+=8){const ring=data[i+7],marker=ring>0;if(onlyRings&&!marker||pointOnly&&marker)continue;const x=data[i]*canvas.width,y=data[i+1]*canvas.height,r=pointOnly?Math.max(1,1.3*canvas.width/640):data[i+6]/2;if(r<=0)continue;const rgb=[0,1,2].map(k=>Math.round(data[i+2+k]*255)).join(','),color='rgba('+rgb+','+data[i+5]+')';ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);if(ring===2){const g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,color);g.addColorStop(.35,'rgba('+rgb+','+(data[i+5]*.34)+')');g.addColorStop(.72,'rgba('+rgb+','+(data[i+5]*.025)+')');g.addColorStop(1,'rgba('+rgb+',0)');ctx.fillStyle=g;ctx.fill();}else if(marker){ctx.strokeStyle=color;ctx.lineWidth=Math.max(1,r*.12);ctx.stroke();}else{ctx.fillStyle=color;ctx.fill();}}}
 function allocate(w,h,count){if(w!==sw||h!==sh){surface.width=sw=w;surface.height=sh=h;image=sc.createImageData(w,h);ownerA=new Uint32Array(w*h);ownerB=new Uint32Array(w*h);nextA=new Uint32Array(w*h);nextB=new Uint32Array(w*h);}if(siteX.length<count+1){const n=2**Math.ceil(Math.log2(Math.max(16,count+1)));siteX=new Float32Array(n);siteY=new Float32Array(n);siteSource=new Uint32Array(n);}}
 function software(data,settings={}){
  const w=Math.max(1,Math.min(256,canvas.width)),h=Math.max(1,Math.round(canvas.height*w/canvas.width)),edgeMode=settings.edgeMode==='lineage'?1:settings.edgeMode==='neural'?2:settings.edgeMode==='color'?3:0,edgeFade=Number.isFinite(Number(settings.edgeFade))?Math.max(0,Math.min(1,Number(settings.edgeFade))):.18,edgeOpacity=Number.isFinite(Number(settings.edgeOpacity))?Math.max(0,Math.min(1,Number(settings.edgeOpacity))):.68;let count=0;for(let i=0;i<data.length;i+=8)if(data[i+7]<=0)count++;allocate(w,h,count);
  ownerA.fill(0);ownerB.fill(0);const px=image.data;px.fill(0);let id=0;
  for(let i=0;i<data.length;i+=8){if(data[i+7]>0)continue;id++;const x=data[i]*w,y=data[i+1]*h;siteX[id]=x;siteY[id]=y;siteSource[id]=i;const sx=Math.max(0,Math.min(w-1,Math.floor(x))),sy=Math.max(0,Math.min(h-1,Math.floor(y))),j=sy*w+sx;if(!ownerA[j])ownerA[j]=id;else if(ownerA[j]!==id&&!ownerB[j])ownerB[j]=id;}
  let step=2**Math.ceil(Math.log2(Math.max(w,h)));
  for(;step>=1;step=Math.floor(step/2)){nextA.fill(0);nextB.fill(0);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const j=y*w+x,pxc=x+.5,pyc=y+.5;let best=0,second=0,bestD=Infinity,secondD=Infinity;
    for(let oy=-1;oy<=1;oy++)for(let ox=-1;ox<=1;ox++){const qx=x+ox*step,qy=y+oy*step;if(qx<0||qx>=w||qy<0||qy>=h)continue;const q=qy*w+qx;
     for(let c=0;c<2;c++){const candidate=c===0?ownerA[q]:ownerB[q];if(!candidate||candidate===best||candidate===second)continue;const source=siteSource[candidate],sourceKey=data[source+7],dx=pxc-siteX[candidate],dy=pyc-siteY[candidate],d=dx*dx+dy*dy;if(best&&sourceKey===data[siteSource[best]+7]){if(d<bestD){best=candidate;bestD=d;}continue;}if(second&&sourceKey===data[siteSource[second]+7]){if(d<secondD){second=candidate;secondD=d;}continue;}if(d<bestD){second=best;secondD=bestD;best=candidate;bestD=d;}else if(d<secondD){second=candidate;secondD=d;}}
    }nextA[j]=best;nextB[j]=second;
   }const a=ownerA;ownerA=nextA;nextA=a;const b=ownerB;ownerB=nextB;nextB=b;}
  for(let j=0;j<ownerA.length;j++){const a=ownerA[j],b=ownerB[j];if(!a||!b)continue;const ai=siteSource[a],bi=siteSource[b];if(data[ai+7]===data[bi+7])continue;const dx=siteX[b]-siteX[a],dy=siteY[b]-siteY[a],len=Math.hypot(dx,dy);if(len<.01)continue;const x=j%w+.5,y=Math.floor(j/w)+.5,edge=Math.abs(((x-(siteX[a]+siteX[b])*.5)*dx+(y-(siteY[a]+siteY[b])*.5)*dy)/len);let response=1;if(edgeMode==='lineage')response=data[ai+6]===data[bi+6]?.04:1.25;else if(edgeMode==='neural'){const v=Math.max(0,Math.min(1,(Math.abs(data[ai+5]-data[bi+5])-.06)/.44));response=.04+1.16*v*v*(3-2*v);}else if(edgeMode==='color'){const contrast=Math.hypot(data[ai+2]-data[bi+2],data[ai+3]-data[bi+3],data[ai+4]-data[bi+4])/Math.sqrt(3),v=Math.max(0,Math.min(1,(contrast-.12)/.58));response=.04+1.16*v*v*(3-2*v);}const end=Math.max(1,len*.5*edgeFade*response),aa=1,v=Math.max(0,Math.min(1,(edge-(end-aa))/(2*aa))),fade=v*v*(3-2*v),alpha=Math.max(0,Math.min(1,edgeOpacity*response))*(1-fade);for(let k=0;k<3;k++){const own=data[ai+2+k],other=data[bi+2+k],border=(own+other)*.5;let rgb=border+(own-border)*fade;const light=Math.max(0,((dx/len)*-.48+(dy/len)*-.88)/Math.hypot(.48,.88)),light2=light*light,light4=light2*light2,facing=light4*light4,rimWidth=Math.max(1,end*.24),rim=Math.max(0,1-edge/rimWidth);rgb=Math.min(1,rgb+facing*rim*rim*response*.12);px[4*j+k]=255*rgb;}px[4*j+3]=255*alpha;}
  sc.putImageData(image,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(surface,0,0,canvas.width,canvas.height);if(settings.coreData)raw(settings.coreData);raw(data,true);
 }
 return {kind:'Canvas - Voronoi fallback',canvas,paint(data,mode=0,settings={}){ctx.clearRect(0,0,canvas.width,canvas.height);if(mode===3)software(data,settings);else raw(data);},dispose(){}};
}
