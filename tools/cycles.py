"""Run inside Blender 4.5. Local rig coordinates: X right, Y forward, Z up."""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent / "short"))
from cycles_device import configure_cycles

batch=json.loads(Path(sys.argv[-1]).read_text(encoding="utf8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine="CYCLES"
configure_cycles(scene)
scene.cycles.samples=batch["settings"]["samples"]
scene.cycles.max_bounces=3
scene.cycles.use_denoising=batch["settings"].get("denoise",True) and not batch.get("probe",False)
scene.cycles.use_adaptive_sampling=False
scene.render.film_transparent=True
scene.render.resolution_percentage=100
scene.render.image_settings.file_format="OPEN_EXR"
scene.render.image_settings.color_mode="RGBA"
scene.render.image_settings.color_depth="32"
scene.render.use_persistent_data=True
world=scene.world=bpy.data.worlds.new("RCR incident sky")
world.use_nodes=True
tree=world.node_tree
env=tree.nodes.new("ShaderNodeTexEnvironment")
env.location=(-540,200)
tree.links.new(env.outputs["Color"],tree.nodes.get("Background").inputs["Color"])
bpy.ops.object.camera_add()
camera=scene.camera=bpy.context.object
camera.name="RCR optical centre"
camera.data.sensor_fit="VERTICAL"
camera.data.sensor_height=24
camera.data.clip_start=.02
camera.rotation_mode="QUATERNION"

def material(name,color,metal=0,rough=.36,power=0):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    node=mat.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value=(*color,1)
    node.inputs["Metallic"].default_value=metal
    node.inputs["Roughness"].default_value=rough
    if power:
        mat.cycles.emission_sampling="NONE"
        node.inputs["Emission Color"].default_value=(*color,1)
        node.inputs["Emission Strength"].default_value=power
    return mat

steel=material("Brushed titanium",(.31,.36,.41),.84,.22)
carbon=material("Ceramic cladding",(.06,.085,.11),.42)
seal=material("Glazing gasket",(.012,.018,.023))
teal=material("Guide lights",(.1,.66,.91),power=2.5)
orange=material("Amber indicator",(1,.26,.035),power=2.2)
rig=bpy.data.objects.new("Observation module",None)
scene.collection.objects.link(rig)
rig.rotation_mode="QUATERNION"
rig.rotation_quaternion=Quaternion((.9941,-.012,0,-.107)).normalized()

def finish(obj,name,mat,bevel):
    obj.parent=rig
    obj.name=name
    obj.data.materials.append(mat)
    if bevel:
        mod=obj.modifiers.new("Machined edges","BEVEL")
        mod.width=bevel
        mod.segments=3

def box(name,location,size,mat,bevel=.001):
    bpy.ops.mesh.primitive_cube_add(size=1,location=location)
    obj=bpy.context.object
    obj.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    finish(obj,name,mat,bevel)
    return obj

def rim(y,scale,width,depth,mat,bevel):
    points=[(-.31,.231),(.31,.231),(.415,.13),(.415,-.105),(.303,-.19),
            (-.303,-.19),(-.415,-.105),(-.415,.13)]
    verts=[(x*k,d,z*k) for d in (y,y+depth) for k in (scale,scale+width) for x,z in points]
    faces=[]
    for i in range(8):
        j=(i+1)%8
        for a,b in [(0,8),(8,24),(24,16),(16,0)]:
            faces.append((i+a,j+a,j+b,i+b))
    mesh=bpy.data.meshes.new("Pressure frame")
    mesh.from_pydata(verts,[],faces)
    obj=bpy.data.objects.new("Rim",mesh)
    scene.collection.objects.link(obj)
    finish(obj,"Viewport / "+mat.name,mat,bevel)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)

if batch["settings"].get("asset"):
    with bpy.data.libraries.load(batch["settings"]["asset"],link=False) as (source,dest):
        if "RCR_Foreground" not in source.collections:
            raise ValueError("missing RCR_Foreground collection")
        dest.collections=["RCR_Foreground"]
    scene.collection.children.link(dest.collections[0])
elif not batch.get("probe"):
    rim(.995,1,.05,.032,steel,.002)
    rim(.959,1.016,.12,.037,seal,.003)
    rim(.93,1.035,.7,.045,carbon,.005)
    rim(.923,1.059,.026,.008,steel,.001)
    rim(.922,1.115,.009,.01,teal,.0007)
    box("Sill",(0,.86,-.239),(1.3,.18,.13),carbon,.012)
    box("Upper lip",(0,.812,-.181),(.91,.024,.008),steel,.002)
    for sign in (-1,1):
        box("Port",(sign*.34,.825,-.19),(.125,.055,.065),steel,.007)
        box("Grip",(sign*.34,.79,-.193),(.105,.025,.059),seal,.004)
        for j in range(6):
            box("Vent",(sign*(.3+j*.015),.775,-.19),(.005,.01,.043),carbon)
        for j in range(3):
            box("Beacon",(sign*.388,.91,.045-j*.022),(.008,.011,.014),orange if j==0 else teal)
    for k in range(-1,2):
        x=.173*k
        box("Instrument cowl",(x,.75,-.193),(.164,.096,.084),carbon,.009)
        box("Display bevel",(x,.697,-.186),(.15,.018,.061),steel,.003)
        box("Display",(x,.686,-.184),(.144,.007,.052),seal,.002)
        for j in range(20):
            h=.004+.01*(1+math.sin(.66*j+k*2))*.5
            box("Telemetry",(x+(j-9.5)*.0065,.681,-.177+h/2),(.003,.002,h),
                orange if j in (3,4,17) else teal,.0002)
        box("Scale",(x,.681,-.182),(.128,.002,.001),teal,0)

for job in batch["jobs"]:
    folder=Path(job["folder"])
    meta=json.loads((folder/"plates.json").read_text())
    for j,p in enumerate(meta["planes"]):
        if "time" in p:
            scene.render.fps=round(meta["fps"])
            scene.render.fps_base=scene.render.fps/meta["fps"]
            scene.frame_set(1+math.floor(p["time"]),subframe=p["time"]%1)
        scene.render.resolution_x=p["width"]
        scene.render.resolution_y=p["height"]
        camera.data.lens=p["lensMM"]
        camera.rotation_quaternion=Quaternion(p["wxyz"]).normalized() @ Quaternion((1,0,0),math.pi/2)
        old=env.image
        env.image=bpy.data.images.load(str(folder/f"env{j}.exr"))
        env.image.colorspace_settings.name="Non-Color"
        if old: bpy.data.images.remove(old)
        scene.render.film_transparent=not batch.get("probe",False)
        scene.render.filepath=str(folder/f"fg{j}.exr")
        bpy.ops.render.render(write_still=True)
        if job.get("save") and j==0:
            env.image.pack()
            bpy.ops.wm.save_as_mainfile(filepath=str(folder/"observation.blend"),copy=True)
