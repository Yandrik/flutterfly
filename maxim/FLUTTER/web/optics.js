function createParticleLayer(canvas){
 let gl=null;try{gl=canvas.getContext('webgl2',{alpha:true,antialias:false,premultipliedAlpha:true,depth:true,preserveDrawingBuffer:false})}catch(e){}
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
  uniform int optical;uniform float siteSpan;layout(location=0) out vec4 pixel;layout(location=1) out vec4 idPixel;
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
  }else if(optical==4){fall=pow(max(0.,1.-d),1.45)*edge;rgb=pow(clamp(col.rgb,0.,1.),vec3(2.2));}else{rgb=rgb*(.60+.40*exp(-2.5*d*d));}
  // Encode nearest-site position in RGBA8 for analytic subpixel bisectors.
  uvec2 packedSite=uvec2(round(clamp((site+vec2(siteSpan))/(1.+2.*siteSpan),0.,1.)*65535.));
  pixel=optical==3?vec4(float(packedSite.x&255u),float(packedSite.x>>8u),float(packedSite.y&255u),float(packedSite.y>>8u))/255.:vec4(clamp(rgb,0.,1.),col.a*fall);
  uint v=cellId;idPixel=vec4(float(v&255u),float((v>>8u)&255u),float((v>>16u)&255u),255.)/255.;}`);
  const composite=program(`#version 300 es
  void main(){vec2 q=vec2(float(gl_VertexID&1),float((gl_VertexID>>1)&1));gl_Position=vec4(q*2.-1.,0.,1.);}`,`#version 300 es
  precision highp float;uniform sampler2D opticalColor;uniform sampler2D opticalId;uniform ivec2 resolution;uniform float seam;uniform int seamOnly;uniform vec3 seamTint;uniform float seamWidth;uniform float siteSpan;out vec4 pixel;
  bool different(ivec2 p,vec4 center){vec4 n=texelFetch(opticalId,clamp(p,ivec2(0),resolution-1),0);return n.a>.5 && any(greaterThan(abs(n.rgb-center.rgb),vec3(.002)));}
  vec2 siteAt(ivec2 p){vec4 v=round(texelFetch(opticalColor,p,0)*255.);vec2 s=vec2(v.x+256.*v.y,v.z+256.*v.w)/65535.*(1.+2.*siteSpan)-siteSpan;return vec2(s.x,1.-s.y)*vec2(resolution);}
  float bisector(ivec2 p,ivec2 q,vec4 id,vec2 a){q=clamp(q,ivec2(0),resolution-1);if(!different(q,id))return 1e6;vec2 b=siteAt(q),delta=b-a;float d=length(delta);if(d<.01)return 1e6;return abs(dot(gl_FragCoord.xy-(a+b)*.5,delta/d));}
  void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec4 c=texelFetch(opticalColor,p,0);vec4 id=texelFetch(opticalId,p,0);if(id.a<.5){pixel=vec4(0.);return;}
  bool boundary=different(p+ivec2(1,0),id)||different(p-ivec2(1,0),id)||different(p+ivec2(0,1),id)||different(p-ivec2(0,1),id);
  // Only adjoining real sites generate a seam. Outer edges keep the optical falloff.
  if(seamOnly==2){bool one=different(p+ivec2(1,0),id)||different(p-ivec2(0,1),id);vec3 lit=c.rgb*c.a*(one?.10:1.);vec3 bg=vec3(.003,.0042,.0068);pixel=vec4(pow(clamp((bg+lit)*1.15,0.,1.),vec3(1./2.2)),1.);return;}if(seamOnly==1){if(!boundary){pixel=vec4(0.);return;}vec2 a=siteAt(p);float d=min(min(bisector(p,p+ivec2(1,0),id,a),bisector(p,p-ivec2(1,0),id,a)),min(bisector(p,p+ivec2(0,1),id,a),bisector(p,p-ivec2(0,1),id,a)));float coverage=clamp(seamWidth+.5-d,0.,1.);float alpha=seam*coverage;pixel=vec4(seamTint*alpha,alpha);return;}if(boundary){c.rgb*=1.-seam;c.a=max(c.a,.20*seam);}pixel=vec4(c.rgb*c.a,c.a);}`);
  const vao=gl.createVertexArray(),quad=gl.createVertexArray(),buf=gl.createBuffer();gl.useProgram(body);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  for(const [key,n,offset] of [['xy',2,0],['rgba',4,8],['size',1,24],['ring',1,28]]){const a=gl.getAttribLocation(body,key);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,n,gl.FLOAT,false,32,offset);gl.vertexAttribDivisor(a,1);}
  const fbo=gl.createFramebuffer(),color=gl.createTexture(),ids=gl.createTexture(),depth=gl.createRenderbuffer();let fw=0,fh=0;
  const bView=gl.getUniformLocation(body,'viewport'),bMode=gl.getUniformLocation(body,'optical'),bSpan=gl.getUniformLocation(body,'siteSpan'),cSpan=gl.getUniformLocation(composite,'siteSpan'),cRes=gl.getUniformLocation(composite,'resolution'),cSeam=gl.getUniformLocation(composite,'seam'),cSeamOnly=gl.getUniformLocation(composite,'seamOnly'),cTint=gl.getUniformLocation(composite,'seamTint'),cWidth=gl.getUniformLocation(composite,'seamWidth');
  gl.useProgram(composite);gl.uniform1i(gl.getUniformLocation(composite,'opticalColor'),0);gl.uniform1i(gl.getUniformLocation(composite,'opticalId'),1);
  function resize(w,h){if(w===fw&&h===fh)return;fw=w;fh=h;gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);for(const [tex,attachment] of [[color,gl.COLOR_ATTACHMENT0],[ids,gl.COLOR_ATTACHMENT1]]){
    gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.framebufferTexture2D(gl.FRAMEBUFFER,attachment,gl.TEXTURE_2D,tex,0);
  }gl.bindRenderbuffer(gl.RENDERBUFFER,depth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Optical framebuffer incomplete');gl.bindFramebuffer(gl.FRAMEBUFFER,null);}
  let upload=new Float32Array(0),siteSpan=2;function instances(data,mode,w,h){if(!data.length)return;gl.useProgram(body);gl.uniform2f(bView,w,h);gl.uniform1i(bMode,mode);gl.uniform1f(bSpan,siteSpan);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buf);if(upload.length<data.length){upload=new Float32Array(2**Math.ceil(Math.log2(Math.max(256,data.length))));gl.bufferData(gl.ARRAY_BUFFER,upload.byteLength,gl.DYNAMIC_DRAW);}upload.set(data,0);gl.bufferSubData(gl.ARRAY_BUFFER,0,upload,0,data.length);gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,data.length/8);}
  function clear(){gl.clearColor(0,0,0,0);gl.clearDepth(1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);}
  function blend(){gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);}
  return {kind:'WebGL2 · optical',paint(data,mode=0,settings={}){if(gl.isContextLost())return;const w=canvas.width,h=canvas.height;gl.viewport(0,0,w,h);gl.bindFramebuffer(gl.FRAMEBUFFER,null);clear();
   if(mode){resize(w,h);let cells=[],rings=[];siteSpan=2;for(let i=0;i<data.length;i+=8){let dst=data[i+7]?rings:cells;for(let j=0;j<8;j++)dst.push(data[i+j]);if(!data[i+7])siteSpan=Math.max(siteSpan,Math.abs(data[i]),Math.abs(data[i+1]),data[i+6]/Math.max(1,Math.min(w,h)));}
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.depthMask(true);clear();instances(cells,mode,w,h);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);gl.useProgram(composite);gl.bindVertexArray(quad);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,color);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,ids);gl.uniform2i(cRes,w,h);gl.uniform1f(cSeam,mode===3?(settings.alpha??.12):mode===2?.82:.68);gl.uniform3fv(cTint,settings.tint||[.51,.70,.73]);gl.uniform1f(cWidth,.25*Math.max(1,w/Math.max(1,canvas.clientWidth||w)));gl.uniform1i(cSeamOnly,mode===3?1:mode===4?2:0);gl.uniform1f(cSpan,siteSpan);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    blend();if(mode===3){if(settings.coreData)instances(settings.coreData,0,w,h);else{for(let i=0;i<cells.length;i+=8)cells[i+6]=Math.max(2,2.6*w/640);instances(cells,0,w,h);}}instances(rings,0,w,h);
   }else{blend();instances(data,0,w,h);}
  },dispose(){gl.deleteBuffer(buf);gl.deleteVertexArray(vao);gl.deleteVertexArray(quad);gl.deleteProgram(body);gl.deleteProgram(composite);gl.deleteFramebuffer(fbo);gl.deleteTexture(color);gl.deleteTexture(ids);gl.deleteRenderbuffer(depth);gl.getExtension('WEBGL_lose_context')?.loseContext();}};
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
     if(mode===4){const one=(x<w-1&&different(j+1))||(y<h-1&&different(j+w)),fall=Math.pow(Math.max(0,1-d),1.45),bg=[.003,.0042,.0068];for(let k=0;k<3;k++)px[4*j+k]=255*Math.pow(Math.min(1,(bg[k]+Math.pow(data[i+2+k],2.2)*fall*(one?.10:1))*1.15),1/2.2);px[4*j+3]=255;continue;}if(mode===3){if(seam){let d=Infinity;const ax=data[i]*w,ay=data[i+1]*h;for(const q of [x>0?j-1:j,x<w-1?j+1:j,y>0?j-w:j,y<h-1?j+w:j]){if(!different(q))continue;const b=owners[q]-1,bx=data[b]*w,by=data[b+1]*h,dx=bx-ax,dy=by-ay,L=Math.hypot(dx,dy);if(L>0)d=Math.min(d,Math.abs(((x+.5-(ax+bx)/2)*dx+(y+.5-(ay+by)/2)*dy)/L));}const tint=settings.tint||[.51,.70,.73],coverage=Math.max(0,Math.min(1,.75-d));for(let k=0;k<3;k++)px[4*j+k]=255*tint[k];px[4*j+3]=255*(settings.alpha??.12)*coverage;}continue;}
     const edge=Math.max(0,Math.min(1,(1-d)*r)),alpha=data[i+5]*Math.exp(-4.3*d2)*edge;let lum=.60+.40*Math.exp(-2.5*d2),shine=0;
     if(mode===2){const z=Math.sqrt(Math.max(0,1-d2)),nx=(x+.5-data[i]*w)/r,ny=(data[i+1]*h-y-.5)/r;lum=.28+.72*Math.max(0,(-.55*nx+.70*ny+1.4*z)/1.66);shine=.2*Math.pow(Math.max(0,(-.28*nx+.32*ny+z)/1.09),20);}
     const dark=seam?(mode===2?.18:.32):1;for(let k=0;k<3;k++)px[4*j+k]=255*dark*Math.min(1,data[i+2+k]*lum+shine);px[4*j+3]=255*(seam?Math.max(alpha,.14):alpha);
   }
   sc.putImageData(image,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(surface,0,0,canvas.width,canvas.height);if(mode===3){if(settings.coreData){raw(settings.coreData);raw(data,true);}else raw(data,false,true);}else raw(data,true);
 }
 return {kind:'Canvas · optical fallback',canvas,paint(data,mode=0,settings={}){ctx.clearRect(0,0,canvas.width,canvas.height);if(mode)software(data,mode,settings);else raw(data);},dispose(){}};
}
