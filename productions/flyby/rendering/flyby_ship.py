import bpy, math, sys, argparse, os
from mathutils import Vector
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'pipelines/blender'))
from cycles_device import configure_cycles

cli=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
ap=argparse.ArgumentParser(description="Build and render the transparent survey-craft plate")
ap.add_argument('output',nargs='?',default=Path.cwd(),type=Path)
ap.add_argument('mode',nargs='?',choices=('build','still','render'),default='build')
ap.add_argument('--width',type=int,default=480)
ap.add_argument('--height',type=int,default=270)
ap.add_argument('--samples',type=int,default=8)
ap.add_argument('--first',type=int,default=0)
ap.add_argument('--last',type=int,default=167)
ap.add_argument('--asset',type=Path,help='Render the tracked ship scene instead of building it')
cfg=ap.parse_args(cli)
if cfg.width<1 or cfg.height<1 or cfg.samples<1 or cfg.first<0 or cfg.last>167 or cfg.last<cfg.first:
 ap.error('invalid dimensions, sample count or frame range')
if cfg.asset and cfg.mode != 'render':
 ap.error('--asset is available only in render mode')
out=cfg.output.resolve()
mode=cfg.mode
out.mkdir(parents=True,exist_ok=True)
def configure(scene):
 scene.render.engine='CYCLES'
 configure_cycles(scene)
 scene.cycles.samples=cfg.samples
 scene.cycles.use_denoising=False
 scene.cycles.max_bounces=3
 scene.render.resolution_x=cfg.width;scene.render.resolution_y=cfg.height;scene.render.resolution_percentage=100
 scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.image_settings.color_depth='8'
 scene.render.film_transparent=True;scene.render.fps=24;scene.frame_start=cfg.first;scene.frame_end=cfg.last
 scene.render.use_persistent_data=True
 scene.view_settings.view_transform='Standard'
 scene.view_settings.look='None'

def render_frames(scene):
 (out/'frames').mkdir(exist_ok=True)
 scene.render.filepath=str(out/'frames'/'####')
 bpy.ops.render.render(animation=True)

if cfg.asset:
 bpy.ops.wm.open_mainfile(filepath=str(cfg.asset.resolve(strict=True)),load_ui=False,use_scripts=False)
 scene=bpy.context.scene
 if not scene.camera:
  raise ValueError('Ship scene is missing its camera')
 configure(scene)
 render_frames(scene)
 sys.exit(0)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
world=bpy.data.worlds.new('Dark orbital space'); scene.world=world; world.use_nodes=True
bg=world.node_tree.nodes.get('Background'); bg.inputs['Color'].default_value=(.10,.15,.25,1); bg.inputs['Strength'].default_value=.055
configure(scene)
COL=bpy.data.collections.new('Survey craft');scene.collection.children.link(COL)
RIG=bpy.data.objects.new('Survey craft flight rig',None);COL.objects.link(RIG)
def mat(n,c,metal=.55,rough=.34,emit=0):
 M=bpy.data.materials.new(n);M.use_nodes=True;M.diffuse_color=(*c,1)
 s=M.node_tree.nodes.get('Principled BSDF');s.inputs['Base Color'].default_value=(*c,1)
 s.inputs['Roughness'].default_value=rough;s.inputs['Metallic'].default_value=metal
 if emit:s.inputs['Emission Color'].default_value=(*c,1);s.inputs['Emission Strength'].default_value=emit
 return M
hull=mat('Graphite ceramic composite',(.090,.104,.117),.44,.41)
pan=mat('Graphite relief panel',(.036,.045,.057),.58,.37)
rail=mat('Scuffed titanium / structural',(.17,.181,.191),.65,.28)
white=mat('Matte grey radiator ceramic',(.152,.158,.161),.26,.53)
black=mat('Superalloy shadow seams',(.014,.017,.024),.62,.4)
glass=mat('Darkened quartz',(.023,.041,.066),.57,.16)
gold=mat('Muted amber diagnostic',(.56,.16,.025),.0,.44,2.8)
core=mat('Rough graphite nozzle throat',(.011,.015,.018),.4,.39)
def own(o,n,M):
 for c in list(o.users_collection):c.objects.unlink(o)
 COL.objects.link(o)
 o.name=n;o.parent=RIG
 if M:o.data.materials.append(M)
 return o
def bevel(o,w=.022,seg=3):
 m=o.modifiers.new('Machined edge radii','BEVEL');m.width=w;m.segments=seg
 return o
def box(n,p,s,M,w=.022):
 bpy.ops.mesh.primitive_cube_add(size=1,location=p)
 o=bpy.context.object;o.dimensions=s;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 return bevel(own(o,n,M),w)
def cyl(n,p,r,d,M,axis='X',verts=32,w=.013):
 rot=(0,math.pi/2,0) if axis=='X' else ((math.pi/2,0,0) if axis=='Y' else (0,0,0))
 bpy.ops.mesh.primitive_cylinder_add(vertices=verts,radius=r,depth=d,location=p,rotation=rot)
 o=own(bpy.context.object,n,M)
 for f in o.data.polygons:
  if len(f.vertices)==4:f.use_smooth=True
 return bevel(o,w)
def loft(n,rings,M,off=(0,0),k=24):
 # x, width radius, height radius, center z; superellipse section avoids a perfect cylinder.
 v=[]
 for x,w,h,z in rings:
  for j in range(k):
   a=math.tau*j/k;c=math.cos(a);s=math.sin(a)
   v.append((x,off[0]+math.copysign(abs(c)**.68,c)*w,off[1]+z+math.copysign(abs(s)**.72,s)*h))
 faces=[];faces.append(tuple(reversed(range(k))))
 for i in range(len(rings)-1):
  for j in range(k):faces.append((i*k+j,i*k+(j+1)%k,(i+1)*k+(j+1)%k,(i+1)*k+j))
 faces.append(tuple(range((len(rings)-1)*k,len(rings)*k)))
 mesh=bpy.data.meshes.new(n);mesh.from_pydata(v,[],faces);mesh.update()
 import bmesh
 bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free()
 o=bpy.data.objects.new(n,mesh);COL.objects.link(o);o.parent=RIG;o.data.materials.append(M)
 for f in mesh.polygons:
  if len(f.vertices)==4:f.use_smooth=True
 return o
# Mission pressure spine and moulded forward control pod.
box('Long utility spine',(-.37,0,-.055),(2.75,.57,.42),pan,.07)
loft('Forward pressure pod',[(-.79,.27,.19,.04),(-.62,.385,.26,.05),(-.27,.46,.295,.07),(.68,.45,.285,.078),(1.08,.37,.225,.072),(1.35,.20,.15,.05),(1.51,.085,.077,.018),(1.53,.045,.039,.018)],hull)
loft('Forward quartz cap',[(.72,.307,.111,.163),(.85,.339,.145,.161),(1.053,.284,.126,.141),(1.232,.178,.086,.120),(1.284,.125,.061,.098)],glass)
box('Recessed backbone cover',(-.34,0,.362),(1.05,.46,.048),pan,.02)
box('Aft service saddle',(-1.17,0,.155),(.61,.56,.47),hull,.070)
for sign in (-1,1):
 y=sign*.56
 box('Propulsion mount arm',(-.935,sign*.463,-.018),(.68,.49,.175),rail,.033)
 loft('Turbopump housing',[(-1.65,.182,.151,-.022),(-1.43,.251,.208,-.022),(-.82,.244,.2,-.022),(-.60,.190,.152,-.022),(-.54,.15,.11,-.022)],hull,(y,0))
 cyl('Bell outer collar',(-1.671,y,-.022),.175,.14,rail)
 cyl('Inset bell throat',(-1.749,y,-.022),.139,.064,core)
 for x in (-1.408,-1.175,-.942):
  box('Housing ceramic cover',(x,y,.188),(.19,.24,.038),white,.014)
 # short swept thermal panels, no ornamental wings
 rr=box('Short graphite radiator',(-.31,sign*.619,-.074),(.83,.50,.068),pan,.029)
 rr.rotation_euler.z=sign*.19
 for j in range(5):
  xx=-.588+j*.12
  b=box('Protected thermal cell',(xx,sign*(.617+j*.021),-.03),(.082,.365,.025),white,.006)
  b.rotation_euler.z=sign*.19
 for x in (-.33,.18,.60):
  box('Pressure pod seam panel',(x,sign*.413,.024),(.32,.055,.135),pan,.025)
 for x in (-.20,.54):
  box('Amber marker socket',(x,sign*.451,.085),(.10,.035,.040),black,.008)
  box('Low-power amber status',(x,sign*.469,.085),(.045,.009,.013),gold,.001)
cyl('Dorsal docking gasket',(-.93,0,.403),.103,.045,black,'Z')
cyl('Dorsal docking flange',(-.93,0,.429),.131,.020,rail,'Z')
cyl('Dock aperture',(-.93,0,.441),.083,.012,black,'Z')
for x in (-1.13,-.93,-.73):
 box('Dorsal locking cleat',(x,-.22,.38),(.069,.052,.053),rail,.010)
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
camdata=bpy.data.cameras.new('Flyby long lens'); cam=bpy.data.objects.new('Flyby long lens',camdata);scene.collection.objects.link(cam)
cam.location=(.0,-18,5.7);aim(cam,(0,0,0));scene.camera=cam
camdata.type='ORTHO';camdata.ortho_scale=18.1;camdata.lens=49
bpy.context.view_layer.update()
right=cam.matrix_world.to_quaternion()@Vector((1,0,0));up=cam.matrix_world.to_quaternion()@Vector((0,1,0))
for f,ux,uy,phi,bank,sc in [(0,.064,.470,-.128,.15,.93),(49,.242,.516,-.063,.085,1.005),(106,.468,.567,.026,.013,1.04),(167,.692,.628,.084,-.054,1.00)]:
 RIG.location=right*((ux-.5)*camdata.ortho_scale)+up*((.5-uy)*camdata.ortho_scale*cfg.height/cfg.width)
 RIG.rotation_euler=(bank,-.12,phi);RIG.scale=(sc,)*3
 for prop in ('location','rotation_euler','scale'):RIG.keyframe_insert(data_path=prop,frame=f)
action=RIG.animation_data.action
curves=getattr(action,'fcurves',None)
if curves is None:
 slot=RIG.animation_data.action_slot
 curves=action.layers[0].strips[0].channelbag(slot).fcurves
for fcu in curves:
 for kp in fcu.keyframe_points:kp.interpolation='LINEAR'
def sun(n,source,M,e,ang):
 d=bpy.data.lights.new(n,'SUN');d.energy=e;d.color=M;d.angle=ang
 o=bpy.data.objects.new(n,d);scene.collection.objects.link(o);o.location=source;aim(o,(0,0,0))
sun('Cold lensed sky broad side key',(2,3,5),(.29,.52,1.0),3.5,.32)
sun('Faint neutral reflected fill',(-4,-4,2),(.87,.91,1.0),1.84,.48)
sun('Neutral radiator separation',(-6,1,-3),(.7,.77,.9),.24,.36)
scene.frame_set(0)
scene.render.filepath=str(out/'frames')+os.sep
(out/'frames').mkdir(exist_ok=True)
if mode=='still':
 for i in [0,84,167]:
  scene.frame_set(i);scene.render.filepath=str(out/f'check_{i:04}.png');bpy.ops.render.render(write_still=True)
else:
 bpy.ops.wm.save_as_mainfile(filepath=str(out/'flyby_ship.blend'),compress=True)
 if mode=='render':
  render_frames(scene)
