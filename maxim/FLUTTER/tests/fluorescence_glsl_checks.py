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
text=(Path(__file__).resolve().parents[1]/'web/optics.js').read_text();text=text.split('function createParticleLayer')[0]
vertices=dict(re.findall(r'const (vs|full)=`([^`]+)`;',text));pairs=re.findall(r'const (\w+)=program\((vs|full),`([^`]+)`\);',text);assert len(pairs)==6
for name,v,f in pairs:
 p=new()
 for kind,src in [(0x8B31,vertices[v]),(0x8B30,f)]:
  sh=create(kind);ss=S(src.encode());source(sh,1,C.byref(ss),None);compile_(sh);ok=I();get(sh,0x8B81,C.byref(ok));msg=C.create_string_buffer(8192);log(sh,8192,None,msg);assert ok.value,(name,msg.value.decode());attach(p,sh)
 link(p);ok=I();pg(p,0x8B82,C.byref(ok));msg=C.create_string_buffer(8192);pl(p,8192,None,msg);assert ok.value,(name,msg.value.decode());print('PASS:',name)
