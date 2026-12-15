"""Build an editable 3-window observation cell; bake linear transfer plates in Cycles.

Usage (in repo): blender -b --factory-startup --python-exit-code 1
  -P assets/spacecraft/observation_cell.py -- --output output/cell --save-blend
The eye is fixed at (0,0,0); +X right, +Y forward, +Z up; metres.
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

args = argparse.ArgumentParser()
args.add_argument("--output", required=True, type=Path)
args.add_argument("--width", type=int, default=2048, help="angular resolution over 360 deg")
args.add_argument("--samples", type=int, default=4)
args.add_argument("--save-blend", action="store_true")
opts = args.parse_args(sys.argv[sys.argv.index("--") + 1:])
folder = opts.output.resolve()
folder.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.render.engine = 'CYCLES'
configure_cycles(scene)
scene.cycles.samples = opts.samples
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
scene.render.resolution_x = opts.width
scene.render.resolution_y = round(opts.width / 4)
scene.world = bpy.data.worlds.new("Transfer bake · no external emission")
scene.world.color = (0, 0, 0)


def material(name, rgb, metal=0., rough=.38, emit=0.):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs['Base Color'].default_value = (*rgb, 1)
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Roughness'].default_value = rough
    if emit:
        bs.inputs["Emission Color"].default_value = (*rgb, 1)
        bs.inputs["Emission Strength"].default_value = emit
        m.cycles.emission_sampling = 'NONE'
    return m


hull = material("Carbon / blue phosphate", (.061, .078, .097), .42, .46)
shell = material("Ceramic / service hatch", (.143, .166, .185), .27, .47)
rim = material("Brushed titanium / mating face", (.36, .395, .41), .67, .27)
seat = material("Seat textile / basalt", (.034, .038, .047), 0., .67)
seal = material("Fluoroelastomer", (.009, .011, .013), .0, .63)
bronze = material("Oxidized brass", (.29, .17, .083), .55, .39)
steel = material("Cold rolled steel", (.12, .14, .16), .77, .34)
warm = material("Seat restraint lamp", (.92, .27, .044), emit=2.1)
white = material("Reading light", (.57, .74, .91), emit=1.15)


def group(name, yaw=0):
    global collection, rig
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    rig = bpy.data.objects.new(name + " · datum", None)
    rig.rotation_euler.z = -math.radians(yaw)
    collection.objects.link(rig)


def finish(obj, mat, bevel):
    obj.parent = rig
    obj.data.materials.append(mat)
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    collection.objects.link(obj)
    if bevel:
        edge = obj.modifiers.new("Machined fillet", 'BEVEL')
        edge.width = bevel
        edge.segments = 3
        edge.harden_normals = True
        obj.modifiers.new("Face normals", 'WEIGHTED_NORMAL')
    return obj


def box(name, xyz, dims, mat, bevel=.008):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, mat, bevel)


def bolt(x, y, z, r, mat, vertices=16):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=r, depth=.008,
                                       location=(x, y, z), rotation=(math.pi/2, 0, 0))
    return finish(bpy.context.object, mat, .001)


def outline(y, span, z, taper, relief):
    # Rounded trapezoid; a quadratic shoulder rather than glued-on straight mullions.
    corners = [(-span, -z), (span, -z), (span-taper, z), (-span+taper, z)]
    points = []
    for i, pt in enumerate(corners):
        p = Vector(pt)
        a = p + (Vector(corners[i-1])-p).normalized()*relief
        b = p + (Vector(corners[(i+1) % 4])-p).normalized()*relief
        for k in range(11):
            t = k/10
            q = a*(1-t)**2 + 2*t*(1-t)*p + b*t*t
            points.append((q.x, y, q.y))
    return points


def ring(name, profiles, mat):
    loops = [outline(*p) for p in profiles]
    n, m = len(loops[0]), len(loops)
    faces = [(i*n+j, i*n+(j+1)%n, ((i+1)%m)*n+(j+1)%n, ((i+1)%m)*n+j)
             for i in range(m) for j in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(sum(loops, []), [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    return finish(obj, mat, .002)


def lamp(name, xyz, target, size, power, rgb=(1,1,1)):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = power, size, rgb
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.location = xyz
    obj.rotation_euler = (Vector(target)-Vector(xyz)).to_track_quat('-Z', 'Y').to_euler()
    obj.parent = rig
    return data


# A three-facet enclosing cabin. Shared jambs meet at +/-38 degrees in plan.
portals = {}
for label, angle in [('front', 0), ('left', -76), ('right', 76)]:
    group("01 / pressure frame / " + label, angle)
    span = 1.18 if angle == 0 else 1.085
    half = .73 if angle == 0 else .664
    taper = .105 if angle == 0 else .17

    def profile(y, offset):
        return y, span+offset, half+offset, taper, .145+offset*.4

    ring("Composite load shell",
         [(1.63, 1.291, 1.28, 0, .03), profile(1.63, .047), profile(1.656, .04),
          (1.73, 1.359, 1.28, 0, .03)], hull)
    ring("Cast titanium seat", [profile(1.627, .054), profile(1.604, .024),
                                 profile(1.604, -.018), profile(1.631, -.037),
                                 profile(1.72, -.07), profile(1.772, -.068),
                                 profile(1.778, .00)], rim)
    ring("Inner polished reveal", [profile(1.643, -.044), profile(1.693, -.071),
                                    profile(1.707, -.075), profile(1.708, -.052)], steel)
    ring("Optical gasket", [profile(1.696, -.068), profile(1.703, -.086),
                             profile(1.733, -.09), profile(1.77, -.073)], seal)
    # The optical coating is a separate compositing pass, with no opacity baked into the view.
    for s in [-1, 1]:
        for x in [-.76,-.42,0,.42,.76]:
            bolt(x, 1.603, s*(half+.003), .012, steel)
            bolt(x, 1.598, s*(half+.003), .005, seal, 6)
        for z in [-.38, .0, .38]:
            bolt(s*(span-taper*(z/half+1)/2), 1.602, z, .012, steel)
        # A long access door with a fine inset, latch and a hand grip.
        box("Recess", (0, 1.612, s*(half+.166)), (1.996, .05, .205), seal, .014)
        box("Service hatch", (0, 1.583, s*(half+.164)), (1.961, .038, .18), shell, .014)
        for x in [-.859,.859]:
            box("Access latch", (x, 1.551, s*(half+.141)), (.110,.032,.046), steel,.006)
            box("Latch indicator", (x, 1.534, s*(half+.139)), (.045,.006,.008), bronze,.002)
    box("Padded brow", (0,1.447, half+.120), (1.473,.219,.077), hull,.024)
    box("Recessed lower rail", (0,1.452, -half-.120), (1.894,.19,.091), steel,.023)
    box("Warm guide", (-.671,1.349,-half-.11), (.10,.012,.009), warm, .002)
    for x in [.66,.694]:
        box("Guide stud", (x,1.349,-half-.11), (.012,.012,.008), white,.002)
    if angle:
        # Side-window back rib and egress handle.
        side = 1 if angle > 0 else -1
        box("Rear rib", (side*1.12,1.48,0), (.14,.19,1.67), shell,.023)
    portals[label] = lamp("Transfer / " + label, (0,2.89,.15), (0,.25,-.16), 2.2, 0)

for a in [-38, 38]:
    group("02 / common upright / " + str(a), a)
    box("Load strut", (0,1.93,0), (.126,.254,2.01), shell,.020)
    box("Cable recess", (0,1.793,0), (.079,.04,1.46), seal,.012)
    box("Harness", (0,1.760,0), (.038,.034,1.41), steel,.01)
    for z in [-.56,.47]:
        box("Saddle", (0,1.735,z), (.092,.05,.091), rim,.013)
        bolt(0,1.701,z,.014,seal,6)
    for z in [-.45,-.424]:
        box("Lock guide", (0,1.739,z), (.016,.012,.009), warm,.002)

group("03 / interior")
box("Floor", (0,0,-1.09), (4.4,4.2,.11), hull)
box("Headliner", (0,0,1.02), (4.4,4.2,.11), hull)
box("Rear pressure wall", (0,-1.485,0), (4.2,.165,2.43), hull)
lamp("Cabin fill", (0,-.64,.695), (0,1.1,-.15), 1.75, 27, (.52,.665,.886))
lamp("Overhead wash", (.69,.09,.821), (-.46,.62,-.91), .96, 13, (.95,.746,.564))

group("04 / restraint seat")
box("Cushion", (0,0,-.588), (.58,.54,.145), seat,.068)
box("Seat back", (0,-.318,-.33), (.54,.149,.66), seat,.062)
box("Headrest", (0,-.287,.025), (.35,.131,.29), seat,.055)
for s in [-1,1]:
    box("Harness", (s*.17,-.23,-.26), (.057,.024,.49), seal,.012)
    box("Restraint latch", (s*.17,-.215,-.37), (.068,.036,.061), bronze,.009)
    box("Arm rest", (s*.343,.042,-.385), (.088,.48,.071), seat,.026)

# A little extra span on the pressure shell leaves the flight sightline open.
cell = bpy.data.objects.new("Cell / adjustable hull envelope", None)
scene.collection.objects.link(cell)
for obj in list(scene.objects):
    if obj != cell and obj.type == 'EMPTY' and obj.name.startswith(("01 /", "02 /", "03 /")):
        obj.parent = cell
cell.scale = (1.105, 1., 1.07)

bpy.ops.object.camera_add(location=(0,0,0), rotation=(math.pi/2,0,0))
cam = scene.camera = bpy.context.object
cam.name = "Pilot / fixed optical centre"
cam.data.clip_start = .03
cam.data.type = 'PANO'
cam.data.panorama_type = 'EQUIRECTANGULAR'
cam.data.latitude_min = -math.pi/4
cam.data.latitude_max = math.pi/4
if opts.save_blend:
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/"observation_cell.blend"), compress=True)
for key in ("base", "front", "left", "right"):
    for side, light in portals.items():
        light.energy = 160. if side == key else 0.
    scene.render.filepath = str(folder/(key+".exr"))
    bpy.ops.render.render(write_still=True)
