import ctypes as C, numpy as np, sys, os, json, time
from ctypes import c_uint as U,c_int as I,c_float as F,c_void_p as P,c_char_p as S
from pathlib import Path
w,h=map(int,sys.argv[1:3]); params=json.load(open(sys.argv[3])); start=int(sys.argv[4]); end=int(sys.argv[5])
root=Path(sys.argv[6]);root.mkdir(parents=True,exist_ok=True)
egl=C.CDLL('libEGL.so.1'); gl=C.CDLL('libGLESv2.so.2')
def bind(lib,fn,res,*args):
 x=getattr(lib,fn); x.argtypes=args;x.restype=res;return x
def eg(fn,res,*args):return bind(egl,'egl'+fn,res,*args)
def g(fn,res,*args):return bind(gl,'gl'+fn,res,*args)
d=eg('GetPlatformDisplay',P,U,P,P)(0x31DD,None,None)
assert eg('Initialize',U,P,P,P)(d,None,None)
eg('BindAPI',U,U)(0x30A0)
attrs=(I*13)(0x3033,1,0x3040,0x44,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3038)
cfg=P();n=I();assert eg('ChooseConfig',U,P,P,P,I,P)(d,attrs,C.byref(cfg),1,C.byref(n)) and n.value
s=eg('CreatePbufferSurface',P,P,P,P)(d,cfg,(I*5)(0x3057,w,0x3056,h,0x3038)); assert s
ctx=eg('CreateContext',P,P,P,P,P)(d,cfg,None,(I*3)(0x3098,3,0x3038));assert ctx
assert eg('MakeCurrent',U,P,P,P,P)(d,s,s,ctx)
def shader(kind,src):
 sh=g('CreateShader',U,U)(kind)
 g('ShaderSource',None,U,I,P,P)(sh,1,C.byref(S(src)),None)
 g('CompileShader',None,U)(sh)
 success=I();g('GetShaderiv',None,U,U,P)(sh,0x8B81,C.byref(success))
 if not success.value:
  b=C.create_string_buffer(16384);g('GetShaderInfoLog',None,U,I,P,P)(sh,16384,None,b);raise RuntimeError(b.value)
 return sh
v=shader(0x8B31,b'#version 300 es\nout vec2 vUv; void main(){ vUv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); gl_Position=vec4(vUv*2.-1.,0.,1.);}')
f=shader(0x8B30,open(Path(__file__).with_name('external.frag'),'rb').read()); pg=g('CreateProgram',U)()
for sh in (v,f):g('AttachShader',None,U,U)(pg,sh)
g('LinkProgram',None,U)(pg);g('UseProgram',None,U)(pg)
print(g('GetString',S,U)(0x1F01), file=sys.stderr)
g('Viewport',None,I,I,I,I)(0,0,w,h);g('Disable',None,U)(0x0BD0)
loc=lambda k:g('GetUniformLocation',I,U,S)(pg,k.encode())
draw=g('DrawArrays',None,U,I,I); read=g('ReadPixels',None,I,I,I,I,U,U,P)
u1=g('Uniform1f',None,I,F); u4=g('Uniform4f',None,I,F,F,F,F); mat=g('UniformMatrix3fv',None,I,I,U,P)
buf=np.empty((h,w,4),dtype=np.uint8)

texId=U();reId=U();fbId=U()
g('GenTextures',None,I,P)(1,C.byref(texId));g('GenTextures',None,I,P)(1,C.byref(reId));g('GenFramebuffers',None,I,P)(1,C.byref(fbId))
g('BindTexture',None,U,U)(0x0DE1,reId);im=g('TexImage2D',None,U,I,I,I,I,I,U,U,P)
im(0x0de1,0,0x8814,w,h,0,0x1908,0x1406,None)
g('BindFramebuffer',None,U,U)(0x8d40,fbId)
g('FramebufferTexture2D',None,U,U,U,U,I)(0x8d40,0x8ce0,0x0de1,reId,0)
assert g('CheckFramebufferStatus',U,U)(0x8d40)==0x8cd5
g('BindTexture',None,U,U)(0x0de1,texId)
t=np.ones((3501,4),np.float32);t[:,:3]=np.array(params['lut'],np.float32)
im(0x0de1,0,0x8814,3501,1,0,0x1908,0x1406,t.ctypes.data)
for key in (0x2800,0x2801):g('TexParameteri',None,U,U,I)(0xde1,key,0x2600)
for key,value in [('w',w),('h',h),('lut',0)]:g('Uniform1i',None,I,I)(loc(key),value)
config=json.load(open('engines/kerr/examples/observation_window.json'))
for k,v in [('tint',config['skyTint']),('bandNormal',config['skyBand']['normal']),('radiance',config['skyBand']['radiance'])]:
 g('Uniform3f',None,I,F,F,F)(loc(k),*v)
u1(loc('bandWidth'),config['skyBand']['width'])
buf=np.empty((h,w,4),np.float32)
for f in params['frames'][start:end]:
 i=f['index'];p=f['planes'][0]
 g('Uniform1fv',None,I,I,P)(loc('P'),32,(F*32)(*p['p']))
 draw(4,0,3);read(0,0,w,h,0x1908,0x1406,buf.ctypes.data)
 if not np.isfinite(buf).all() or buf[:,:,3].min()<0:raise RuntimeError((i,int(np.sum(buf[:,:,3]<0))))
 folder=root/f'{i:04}';folder.mkdir(exist_ok=True)
 np.ascontiguousarray(buf[::-1,:,:3]).tofile(folder/'bg.rgb')
 (folder/'meta.json').write_text(json.dumps(dict(i=i,width=w,height=h,op={k:p[k] for k in ('wxyz','lensMM')},stats={'error':0,'disk':0,'samples':4*w*h},backend='RCR null rays / EGL FP32 prototype')))
 if i%12==0:print('egl',i,flush=True)
