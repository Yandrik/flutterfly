"""Optional Linux/Mesa EGL software GLSL compile/link test; not a WebGL or hardware GPU test."""
import ctypes as C, os, re, sys
from pathlib import Path
os.environ.setdefault('EGL_PLATFORM','surfaceless')
P=C.c_void_p; I=C.c_int; U=C.c_uint; S=C.c_char_p
E=C.CDLL('libEGL.so.1')
def egl(name,ret,*args):
 f=getattr(E,name);f.restype=ret;f.argtypes=args;return f
getdisplay=egl('eglGetDisplay',P,P);init=egl('eglInitialize',U,P,C.POINTER(I),C.POINTER(I));bind=egl('eglBindAPI',U,U);choose=egl('eglChooseConfig',U,P,C.POINTER(I),C.POINTER(P),I,C.POINTER(I));context=egl('eglCreateContext',P,P,P,P,C.POINTER(I));current=egl('eglMakeCurrent',U,P,P,P,P);proc=egl('eglGetProcAddress',P,S)
d=getdisplay(None);a=I();b=I();assert init(d,C.byref(a),C.byref(b));assert bind(0x30A0)
attrs=(I*5)(0x3040,0x0040,0x3033,1,0x3038);cfg=P();num=I();assert choose(d,attrs,C.byref(cfg),1,C.byref(num)) and num.value
ctx=context(d,cfg,None,(I*3)(0x3098,3,0x3038));assert ctx and current(d,None,None,ctx)
def gl(name,ret,*args):
 addr=proc(name.encode());assert addr,name;return C.CFUNCTYPE(ret,*args)(addr)
getstr=gl('glGetString',S,U);print('EGL software renderer:',getstr(0x1F01).decode(),getstr(0x1F02).decode())
create=gl('glCreateShader',U,U);source=gl('glShaderSource',None,U,I,C.POINTER(S),C.POINTER(I));compile_=gl('glCompileShader',None,U);get=gl('glGetShaderiv',None,U,U,C.POINTER(I));log=gl('glGetShaderInfoLog',None,U,I,C.POINTER(I),P);new=gl('glCreateProgram',U);attach=gl('glAttachShader',None,U,U);link=gl('glLinkProgram',None,U);pg=gl('glGetProgramiv',None,U,U,C.POINTER(I));pl=gl('glGetProgramInfoLog',None,U,I,C.POINTER(I),P)
text=(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'web/field-view.js').read_text();legacy='logRanges' not in text
vertices={'vs':re.search(r'const VS=`([^`]+)`;',text).group(1)}
pairs=[('field contours','vs',re.search(r'const FS=`([^`]+)`;',text).group(1))]
for name,v,f in pairs:
 p=new()
 for kind,src in [(0x8B31,vertices[v]),(0x8B30,f)]:
  sh=create(kind);ss=S(src.encode());source(sh,1,C.byref(ss),None);compile_(sh);ok=I();get(sh,0x8B81,C.byref(ok));msg=C.create_string_buffer(8192);log(sh,8192,None,msg);assert ok.value,(name,msg.value.decode());attach(p,sh)
 link(p);ok=I();pg(p,0x8B82,C.byref(ok));msg=C.create_string_buffer(8192);pl(p,8192,None,msg);assert ok.value,(name,msg.value.decode());print('PASS:',name)
# Execute the actual contour shader against a weak nonzero field in a software GLES FBO.
# This tests pixel output, not merely successful shader compilation.
import math
F=C.c_float
use=gl('glUseProgram',None,U);loc=gl('glGetUniformLocation',I,U,S);u1i=gl('glUniform1i',None,I,I);u1f=gl('glUniform1f',None,I,F);u2f=gl('glUniform2f',None,I,F,F);u1fv=gl('glUniform1fv',None,I,I,C.POINTER(F));u2fv=gl('glUniform2fv',None,I,I,C.POINTER(F));u3fv=gl('glUniform3fv',None,I,I,C.POINTER(F))
gentex=gl('glGenTextures',None,I,C.POINTER(U));bindtex=gl('glBindTexture',None,U,U);tex3=gl('glTexStorage3D',None,U,I,U,I,I,I);sub3=gl('glTexSubImage3D',None,U,I,I,I,I,I,I,I,U,U,P);param=gl('glTexParameteri',None,U,U,I);tex2=gl('glTexStorage2D',None,U,I,U,I,I);active=gl('glActiveTexture',None,U)
genf=gl('glGenFramebuffers',None,I,C.POINTER(U));bindf=gl('glBindFramebuffer',None,U,U);attachtex=gl('glFramebufferTexture2D',None,U,U,U,U,I);checkf=gl('glCheckFramebufferStatus',U,U);viewport=gl('glViewport',None,I,I,I,I);draw=gl('glDrawArrays',None,U,I,I);read=gl('glReadPixels',None,I,I,I,I,U,U,P);err=gl('glGetError',U);genvao=gl('glGenVertexArrays',None,I,C.POINTER(U));bindvao=gl('glBindVertexArray',None,U)
n=32;size=128;tex=U();target=U();fb=U();vao=U();gentex(1,C.byref(tex));gentex(1,C.byref(target));genf(1,C.byref(fb));genvao(1,C.byref(vao));bindvao(vao)
bindtex(0x0DE1,target);tex2(0x0DE1,1,0x8058,size,size);bindf(0x8D40,fb);attachtex(0x8D40,0x8CE0,0x0DE1,target,0);assert checkf(0x8D40)==0x8CD5
active(0x84C0);bindtex(0x8C1A,tex);tex3(0x8C1A,1,0x822E,n,n,13);param(0x8C1A,0x2801,0x2600);param(0x8C1A,0x2800,0x2600)
vals=(F*(n*n))(*(math.sin(x*.35)*math.cos(y*.2)*.2 for y in range(n) for x in range(n)));sub3(0x8C1A,0,0,0,0,n,n,1,0x1903,0x1406,vals)
use(p);Uloc=lambda name:loc(p,name.encode());u1i(Uloc('fields'),0);u1i(Uloc('width'),n);u1i(Uloc('fixedLevels'),0);u2f(Uloc('camera'),.5,.5);u1f(Uloc('zoom'),1);u2f(Uloc('viewport'),size,size);u1fv(Uloc('peaks[0]'),13,(F*13)(.2,*([0]*12)));u3fv(Uloc('palette[0]'),13,(F*39)(*([.7,.3,.9]*13)));viewport(0,0,size,size)
def pixels(mask):
 u1i(Uloc('mask'),mask);draw(0x0004,0,3);buf=(C.c_ubyte*(size*size*4))();read(0,0,size,size,0x1908,0x1401,buf);assert err()==0;return sum(1 for i in range(3,len(buf),4) if buf[i]>5)
def update(values):
 arr=(F*(n*n))(*values);sub3(0x8C1A,0,0,0,0,n,n,1,0x1903,0x1406,arr)
 lo=min(values);hi=max(values);peak=max(abs(lo),abs(hi));amin=0 if lo<0<hi else min(abs(v) for v in values)
 u1fv(Uloc('peaks[0]'),13,(F*13)(peak,*([0]*12)))
 if not legacy:
  low=max(amin,peak*.001)
  u2fv(Uloc('logRanges[0]'),13,(F*26)(math.log(low) if low>0 else 0,(math.log(peak)-math.log(low))/8 if peak>low>0 else 0,*([0]*24)))
 return pixels(1)
weak=update([math.sin(x*.35)*math.cos(y*.2)*.2 for y in range(n) for x in range(n)]);assert weak>100,weak
plateau=update([95+5*math.sin(x*.35)*math.cos(y*.2) for y in range(n) for x in range(n)])
print('weak field alpha pixels:',weak,'90..100 plateau alpha pixels:',plateau)
if legacy:
 assert plateau==0,plateau
 print('REPRODUCED: old peak thresholds exclude the entire varying field')
else:
 assert plateau>100,plateau
 signed=update([100 if x<n//2 else -100 for y in range(n) for x in range(n)]);assert signed>100,signed
 uniform=update([100]*(n*n));assert uniform==0,uniform
 zero=update([0]*(n*n));assert zero==0,zero
 assert pixels(0)==0
 print('PASS: weak, biased, signed plateaus, uniform, zero and disabled; signed alpha pixels:',signed)
