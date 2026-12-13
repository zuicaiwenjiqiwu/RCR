"""Build the RCR_Foreground asset. Blender coordinates: X right, Y forward, Z up (metres)."""
import math, sys, os
from pathlib import Path
import bpy,bmesh
from mathutils import Vector

out=Path(sys.argv[-1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
col=bpy.data.collections.new("RCR_Foreground")
scene.collection.children.link(col)
def link(obj):
    for c in list(obj.users_collection): c.objects.unlink(obj)
    col.objects.link(obj)
    return obj
rig=bpy.data.objects.new("Observation pressure cell",None)
col.objects.link(rig)
rig.rotation_euler.z=-.198
rig.location.z=-.028
def solid(name,c,metal,rough,grain=0):
    mat=bpy.data.materials.new(name);mat.diffuse_color=(*c,1);mat.use_nodes=True
    n=mat.node_tree.nodes;l=mat.node_tree.links
    b=n.get("Principled BSDF")
    b.inputs["Base Color"].default_value=(*c,1)
    b.inputs["Metallic"].default_value=metal
    b.inputs["Roughness"].default_value=rough
    if grain:
        tc=n.new("ShaderNodeTexCoord")
        scale=n.new("ShaderNodeVectorMath");scale.operation="MULTIPLY"
        scale.inputs[1].default_value=(5,175,180)
        l.new(tc.outputs["Object"],scale.inputs[0])
        noise=n.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=1.0
        noise.inputs["Detail"].default_value=2.0;l.new(scale.outputs[0],noise.inputs["Vector"])
        rng=n.new("ShaderNodeMapRange");rng.inputs["To Min"].default_value=rough-.06;rng.inputs["To Max"].default_value=rough+.065
        l.new(noise.outputs["Fac"],rng.inputs["Value"]);l.new(rng.outputs[0],b.inputs["Roughness"])
        bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=grain;bump.inputs["Distance"].default_value=.00042
        l.new(noise.outputs["Fac"],bump.inputs["Height"]);l.new(bump.outputs[0],b.inputs["Normal"])
    return mat
def emitter(name,c,p):
    mat=solid(name,c,.0,.38)
    bs=mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Emission Color"].default_value=(*c,1);bs.inputs["Emission Strength"].default_value=p
    return mat
hull=solid("Graphite ceramic bulkhead",(.050,.056,.063),.22,.51,.022)
well=solid("Brushed titanium / pressure well",(.32,.35,.375),.47,.31,.10)
ret=solid("Bead-blasted titanium retainer",(.23,.246,.258),.43,.33,.08)
rubber=solid("Black gasket",(.008,.009,.010),0,.57)
bolts=solid("Dark oxidised fasteners",(.048,.052,.057),.75,.31)
flo=solid("Ceramic floor service panel",(.046,.053,.061),.3,.55,.03)
amber=emitter("Low-power amber status",(.65,.20,.033),2.7)
def finish(obj,mat,bevel=0,parent=True):
    if parent:obj.parent=rig
    obj.data.materials.append(mat)
    if bevel:
        m=obj.modifiers.new("Tool radius","BEVEL");m.width=bevel;m.segments=3
    return obj
def box(name,p,size,mat,b=.008):
    bpy.ops.mesh.primitive_cube_add(size=1,location=p)
    o=link(bpy.context.object);o.name=name;o.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    return finish(o,mat,b)

# Profile is (depth from observer, lower width, upper width, bottom Z, top Z, corner cut).
def loop(profile):
    y,wb,wt,zb,zt,k=profile
    corners=[(-wb/2,zb),(wb/2,zb),(wt/2,zt),(-wt/2,zt)]
    res=[]
    for j,P0 in enumerate(corners):
        P=Vector(P0);a=P+(Vector(corners[j-1])-P).normalized()*k
        b=P+(Vector(corners[(j+1)%4])-P).normalized()*k
        for i in range(13):
            t=i/12
            q=(1-t)**2*a+2*(1-t)*t*P+t*t*b
            res.append((q.x,y,q.y))
    return res
def shell(name,profiles,mat):
    rings=[loop(p) for p in profiles]
    n=len(rings[0]); L=len(rings)
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(sum(rings,[]),[],[(k*n+j,k*n+(j+1)%n,((k+1)%L)*n+(j+1)%n,((k+1)%L)*n+j)
        for k in range(L) for j in range(n)])
    bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free()
    mesh.update()
    o=bpy.data.objects.new(name,mesh);col.objects.link(o)
    return finish(o,mat,0)
# One continuous pressure-well surface, stepped only at the seal and retainer.
shell("01 · Deep rounded trapezoid pressure well",[
    (1.018,1.27,1.04,-.288,.274,.116),
    (1.019,1.238,1.018,-.278,.263,.112),
    (1.027,1.212,.997,-.271,.255,.109),
    (1.100,1.127,.944,-.239,.229,.102),
    (1.168,1.047,.892,-.207,.201,.090),
    (1.185,1.030,.875,-.200,.195,.087),
    (1.226,1.031,.876,-.201,.196,.087),
    (1.249,1.31,1.10,-.301,.288,.116)],well)
shell("02 · Single glazing retaining ring",[
    (1.174,1.061,.906,-.214,.211,.096),
    (1.176,1.053,.898,-.210,.206,.093),
    (1.182,1.025,.868,-.196,.192,.087),
    (1.190,.997,.842,-.184,.181,.078),
    (1.211,.997,.842,-.184,.181,.078),
    (1.212,1.065,.911,-.216,.213,.096)],ret)
shell("03 · Compression gasket",[
    (1.197,1.005,.850,-.189,.187,.079),
    (1.202,.988,.833,-.179,.177,.075),
    (1.225,.988,.833,-.179,.177,.075),
    (1.230,1.007,.852,-.190,.188,.079)],rubber)
shell("00 · Bulkhead around window",[
    (.995,3.95,3.95,-1.34,1.32,.08),
    (.996,1.300,1.063,-.300,.286,.121),
    (1.003,1.270,1.040,-.288,.274,.116),
    (1.026,1.265,1.035,-.286,.272,.115),
    (1.310,1.264,1.034,-.285,.270,.114),
    (1.311,3.95,3.95,-1.34,1.32,.08)],hull)
# Offscreen walls ensure incident World illumination enters through the viewport.
for n,p,s in [
    ("Port baffle",(-1.24,.16,0),(.09,2.56,2.60)),
    ("Starboard baffle",(1.24,.16,0),(.09,2.56,2.60)),
    ("Overhead",(0,.16,1.23),(2.47,2.56,.10)),
    ("Closed deck",(0,.16,-.64),(2.47,2.56,.10)),
    ("Rear baffle",(0,-1.10,0),(2.55,.10,2.64))]:
    box(n,p,s,hull,0)
# Compact foreground sill and one left-side reference surface, not rows of displays.
box("Foreground ledge",(0,.80,-.274),(1.32,.28,.067),flo,.013)
box("Port structural rib",(-.60,.72,-.055),(.041,.14,.54),hull,.011)
box("Right inset status panel",(.453,.995,-.247),(.162,.025,.049),rubber,.010)
box("Inset blank switch",(.493,.978,-.248),(.056,.015,.024),ret,.004)
def disc(name,p,r,depth,mat,verts=24):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts,radius=r,depth=depth,location=p,rotation=(math.pi/2,0,0))
    o=link(bpy.context.object);o.name=name
    return finish(o,mat,.00065)
for x in (.397,.414):
    disc("Recessed amber status",(x,.977,-.247),.0029,.006,amber)
for x,z in [(-.29,.198),(0,.199),(.29,.198),(-.34,-.197),(.01,-.197),(.34,-.197),(-.476,-.092),(.475,-.092)]:
    disc("Retainer fastener",(x,1.175,z),.0055,.005,bolts)
    disc("Inset driver socket",(x,1.1717,z),.0021,.002,rubber,6)
# Single thin pane. Fresnel-only gloss is intentionally weak; transmission
# is straight-through for a predictable premultiplied plate in RCR.
gin=bpy.data.materials.new("Optical pane / weak Fresnel only");gin.use_nodes=True
nd=gin.node_tree.nodes;nd.clear(); lk=gin.node_tree.links
t=nd.new("ShaderNodeBsdfTransparent");g=nd.new("ShaderNodeBsdfGlossy");g.inputs['Roughness'].default_value=.075
f=nd.new("ShaderNodeFresnel");f.inputs['IOR'].default_value=1.35
m=nd.new("ShaderNodeMath");m.operation="MULTIPLY";m.inputs[1].default_value=.21
mix=nd.new("ShaderNodeMixShader");z=nd.new("ShaderNodeOutputMaterial")
lk.new(f.outputs[0],m.inputs[0]);lk.new(m.outputs[0],mix.inputs[0]);lk.new(t.outputs[0],mix.inputs[1]);lk.new(g.outputs[0],mix.inputs[2]);lk.new(mix.outputs[0],z.inputs["Surface"])
profile=loop((1.229,.994,.839,-.182,.180,.078))
mesh=bpy.data.meshes.new("Flat pressure glass");mesh.from_pydata(profile,[],[tuple(range(len(profile)))]);mesh.update()
pane=bpy.data.objects.new("04 · Optical coating",mesh);col.objects.link(pane);finish(pane,gin)
# Include a viewport-only preview camera in the standalone file. It's
# intentionally not in the RCR_Foreground collection that the adapter loads.
bpy.ops.object.camera_add(location=(0,0,0))
cam=bpy.context.object;cam.name="Standalone review camera (not imported)"
from mathutils import Quaternion
cam.rotation_mode="QUATERNION"
cam.rotation_quaternion=Quaternion((0,0,1),-.205) @ Quaternion((1,0,0),math.pi/2)
cam.data.sensor_fit='VERTICAL';cam.data.sensor_height=24
cam.data.lens=12/math.tan(math.radians(31.3)/2)
scene.camera=cam
scene.render.resolution_x=1600;scene.render.resolution_y=900;scene.render.resolution_percentage=100
scene.unit_settings.system='METRIC'
col["asset_purpose"]="RCR optical-center foreground; X right, +Y forward, Z up"
col["design"]="Pressure well, single retaining ring, compression gasket, dim amber status, rear/side light shielding"
out.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
print("ASSET",out,len(col.objects))
