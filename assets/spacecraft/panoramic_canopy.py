"""Continuous wraparound optical panel with machined upper and lower rails.

blender -b --factory-startup --python-exit-code 1 -P assets/spacecraft/panoramic_canopy.py \
  -- --output output/panorama-cell --width 2048 --samples 4 --save-blend
All dimensions are in metres. +Y is straight ahead; +X right, +Z up.
"""
import argparse
import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines" / "blender"))
from cycles_device import configure_cycles

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--width", type=int, default=2048)
parser.add_argument("--samples", type=int, default=4)
parser.add_argument("--save-blend", action="store_true")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.render.engine = 'CYCLES'
configure_cycles(scene)
scene.cycles.samples = args.samples
scene.cycles.max_bounces = 2
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = False
scene.cycles.seed = 91
scene.render.use_persistent_data = True
scene.render.film_transparent = True
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "16"
scene.render.image_settings.color_mode = "RGBA"
scene.render.resolution_x = args.width
scene.render.resolution_y = args.width // 4
scene.world = bpy.data.worlds.new("Canopy / transfer black")
scene.world.color = (0,0,0)


def finish(name, color, metal, rough, glow=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color,1.)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color,1.)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    if glow:
        bs.inputs["Emission Color"].default_value = (*color,1.)
        bs.inputs["Emission Strength"].default_value = glow
        mat.cycles.emission_sampling = "NONE"
    return mat


shell = finish("Satin graphite / shell", (.013,.018,.028), .37, .48)
seal = finish("Dark silicone / optical edge", (.004,.005,.009), .04,.49)
titanium = finish("Brushed titanium / polished radius", (.31,.36,.43), .77,.27)
lip = finish("Fine nickel rim", (.44,.51,.62), .65,.21)
amber = finish("Dim amber pulse pair", (1.,.31,.04), 0.,.41, 3.2)


def group(name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def object_in(collection, data, name):
    ob = bpy.data.objects.new(name,data)
    collection.objects.link(ob)
    return ob


def opening(angle, side):
    # A single elliptic harmonic around the whole pressure ring. At the side
    # the tangent goes smoothly to zero; there is no front/side splice whose
    # high curvature would project as a pinched waist during a head turn.
    lateral = math.sin(angle) ** 2
    # Open the side shoulders without shifting the fore/aft apex or adding
    # another splice. The same C-infinity lift moves the upper and lower rails apart.
    shoulder_lift = .055 * lateral**2
    return (.649 - .223*lateral if side > 0 else .633 - .197*lateral) + shoulder_lift


def xyz(a, side, depth, offset):
    radius = 1.93 + .12*math.cos(2*a) + depth
    return radius*math.sin(a), radius*math.cos(a), side*(radius*opening(a,side)+offset)


def sweep(collection, name, side, profile, mat, start=-math.pi, end=math.pi, count=360):
    # Sweep real cross-sections about the pilot; even the light guides follow the extrusion.
    n = len(profile)
    closed = end-start >= 2*math.pi-1e-8
    rings = count if closed else count+1
    coords = [xyz(start+(end-start)*i/count,side,r,h)
              for i in range(rings) for r,h in profile]
    faces = [(i*n+j, i*n+(j+1)%n, ((i+1)%rings)*n+(j+1)%n, ((i+1)%rings)*n+j)
             for i in range(count) for j in range(n)]
    if not closed:
        faces.extend([tuple(range(n)),tuple(range(count*n,count*n+n))])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords,[],faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    # Smooth along the arc only, not across the edges of the machining profile.
    for edge in mesh.edges:
        edge.use_edge_sharp = abs(edge.vertices[0]-edge.vertices[1]) % n == 0
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(mat)
    return object_in(collection,mesh,name)


for side, label in [(1,"Overhead"),(-1,"Lower")]:
    col = group(label+" / pressure ring")
    sweep(col,"Composite skin",side,
          [(-.084,.076),(-.1,.099),(-.14,1.45),(.16,1.45),(.14,.069)],shell)
    sweep(col,"Titanium threshold",side,
          [(-.068,.034),(-.080,.040),(-.087,.055),(-.083,.076),
           (-.062,.087),(-.011,.092),(.04,.054),(.01,.034)],titanium)
    sweep(col,"Recessed black expansion joint",side,
          [(-.071,.013),(-.075,.037),(-.064,.046),(.009,.039),(.055,.016),(.042,.002)],seal)
    sweep(col,"Polished glass capture bead",side,
          [(-.068,.005),(-.078,.011),(-.078,.018),(-.055,.022),(.045,.008),(.047,0)],lip)

col = group("Single pane / continuous silhouette")
# Straight-through AR glazing: no lensing a second time. The weak diffuse
# coating is a separable linear optical pass in film.py, not baked here.
glass = bpy.data.materials.new("Continuous antireflective pane")
glass.use_nodes = True
nodes = glass.node_tree.nodes
nodes.clear()
transparent = nodes.new("ShaderNodeBsdfTransparent")
output = nodes.new("ShaderNodeOutputMaterial")
glass.node_tree.links.new(transparent.outputs[0], output.inputs[0])
mesh = bpy.data.meshes.new("Polar edge glass")
segments = 360
vertices = [xyz(2*math.pi*i/segments,side,.027,.007)
            for i in range(segments) for side in (-1,1)]
mesh.from_pydata(vertices,[],[(2*i,2*i+1,(2*i+3)%(2*segments),(2*i+2)%(2*segments))
                              for i in range(segments)])
mesh.update()
mesh.materials.append(glass)
pane = object_in(col,mesh,"Pressure glazing / unbroken")
solidify = pane.modifiers.new("Laminated optical stack",'SOLIDIFY')
solidify.thickness = .012
for sign in [-1,1]:
    angle = math.radians(sign*52.)
    for h in [.039,.067]:
        sweep(col, "Recessed amber guide", -1,
              [(-.097,h),(-.097,h+.011),(-.091,h+.011),(-.091,h)],
              amber,angle-.009,angle+.009,6)

col = group("Off-axis practicals / transfer sources")


def area(name, location, target, width, power, color=(1.,1.,1.)):
    light = bpy.data.lights.new(name,"AREA")
    light.size,light.energy,light.color = width,power,color
    ob = object_in(col,light,name)
    ob.location = location
    ob.rotation_euler=(Vector(target)-Vector(location)).to_track_quat('-Z','Y').to_euler()
    return light


area("Panel wash",(0,-.48,.06),(0,2,0),1.2,21,(.53,.66,.907))
area("Crown practical",(-.02,-.63,.04),(0,1.92,.45),.31,9,(.74,.8,1.))
portals = {}
for name, yaw in [("front",0),("left",-76),("right",76)]:
    a=math.radians(yaw)
    portals[name]=area("Transfer / "+name,(2.87*math.sin(a),2.87*math.cos(a),.11),
                       (0.,0.,0.),2.26,0.)

bpy.ops.object.camera_add(location=(0,0,0), rotation=(math.pi/2,0,0))
cam = scene.camera = bpy.context.object
cam.name = "Pilot / fixed optical centre"
cam.data.clip_start = .03
cam.data.type = 'PANO'
cam.data.panorama_type = 'EQUIRECTANGULAR'
cam.data.latitude_min = -math.pi/4
cam.data.latitude_max = math.pi/4
if args.save_blend:
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"panoramic_canopy.blend"), compress=True)
for key in ("base","front","left","right"):
    for side,light in portals.items():
        light.energy = 170. if side == key else 0.
    scene.render.filepath = str(out/(key+".exr"))
    bpy.ops.render.render(write_still=True)
