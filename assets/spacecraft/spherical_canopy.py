"""Spherical observation capsule. Run as a Blender script or import the mesh generator.

blender -b --factory-startup --python-exit-code 1 -P assets/spacecraft/spherical_canopy.py \
  -- --output output/globe-source --width 2048 --samples 4 --save-blend
Metres. The pilot remains at (0, 0, 0), looking along +Y with +Z up.
"""
import argparse
import math
from pathlib import Path
import sys

RADIUS = 2.30
CENTRE = (0., -.315, 0.)
LIMIT = math.radians(29.5)
WALL = .012


def spherical_point(azimuth, latitude, radius=RADIUS):
    rho = radius * math.cos(latitude)
    return (CENTRE[0] + rho * math.sin(azimuth),
            CENTRE[1] + rho * math.cos(azimuth),
            CENTRE[2] + radius * math.sin(latitude))


def shell_mesh(nlon=360, nlat=60):
    """Concentric inner/outer optical surfaces and two annular rim faces.

    Angular sampling spans the whole 360 degrees with a welded meridian;
    neither edge can produce a radial seam across the field of view.
    """
    points, faces = [], []
    stride = nlat + 1
    size = stride * nlon
    for side, radius in enumerate((RADIUS, RADIUS-WALL)):
        for i in range(nlon):
            a = 2*math.pi*i/nlon
            start = side*size + i*stride
            nxt = side*size + ((i+1) % nlon)*stride
            for j in range(stride):
                lat = (2*j/nlat-1)*LIMIT
                points.append(spherical_point(a, lat, radius))
                if j < nlat:
                    face = (start+j, start+j+1, nxt+j+1, nxt+j)
                    faces.append(face if side == 0 else face[::-1])
            if side == 0:
                faces.append((start, nxt, nxt+size, start+size))
                faces.append((start+nlat, start+nlat+size, nxt+nlat+size, nxt+nlat))
    return points, faces


def main():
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


    def xyz(a, side, depth, offset):
        return spherical_point(a, side*(LIMIT + offset/RADIUS), RADIUS + depth)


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
        sweep(col,"Polar cap",side,
              [(-.084,.076),(-.1,.099),(-.12,.123),(-.12,.162),
               (-.085,.185),(-.065,1.69),(.16,1.69),(.14,.069)],shell)
        sweep(col,"Titanium threshold",side,
              [(-.068,.034),(-.080,.040),(-.087,.055),(-.083,.076),
               (-.062,.087),(-.011,.092),(.04,.054),(.01,.034)],titanium)
        sweep(col,"Recessed black expansion joint",side,
              [(-.071,.013),(-.075,.037),(-.064,.046),(.009,.039),(.055,.016),(.042,.002)],seal)
        sweep(col,"Polished glass capture bead",side,
              [(-.068,.005),(-.078,.011),(-.078,.018),(-.055,.022),(.045,.008),(.047,0)],lip)

        sweep(col,"Inset ceramic trim",side,
              [(-.123,.126),(-.125,.132),(-.125,.143),(-.113,.151),(-.106,.126)],titanium)
        for n in range(12):
            # A few millimetre-scale recessed joints break up the metal, not the glass.
            a = math.radians(15+30*n)
            sweep(col,"Expansion slot",side,
                  [(-.131,.11),(-.132,.163),(-.110,.163),(-.110,.11)],seal,
                  a-.007,a+.007,4)

    col = group("Spherical pressure vessel / optical shell")
    # Straight-through AR glazing: no lensing a second time. The weak diffuse
    # coating is a separable linear optical pass in film.py, not baked here.
    glass = bpy.data.materials.new("Continuous antireflective pane")
    glass.use_nodes = True
    nodes = glass.node_tree.nodes
    nodes.clear()
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    output = nodes.new("ShaderNodeOutputMaterial")
    glass.node_tree.links.new(transparent.outputs[0], output.inputs[0])
    mesh = bpy.data.meshes.new("Concentric optical shell")
    vertices, faces = shell_mesh()
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(glass)
    pane = object_in(col, mesh, "Uninterrupted spherical viewport")
    pane["radius_m"] = RADIUS
    pane["centre_m"] = CENTRE
    pane["glass_wall_m"] = WALL
    # Check actual single-precision Blender vertex storage as well as the analytic source.
    error = max(abs((v.co-Vector(CENTRE)).length -
                    (RADIUS if v.index < len(vertices)//2 else RADIUS-WALL))
                for v in mesh.vertices)
    if error > 1e-6:
        raise ValueError(f"Glass radius error: {error:g} m")
    print(f"Glass: {len(vertices)} vertices, maximum radial error: {error:.6g} m")
    for mark in (-86, -19, 19, 86):
        angle = math.radians(mark)
        for d in (-.014, .014):
            sweep(col, "Amber collar locator", -1,
                  [(-.097,.044),(-.097,.064),(-.091,.064),(-.091,.044)],
                  amber,angle+d-.007,angle+d+.007,6)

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
        bpy.ops.wm.save_as_mainfile(filepath=str(out/"spherical_canopy.blend"), compress=True)
    for key in ("base","front","left","right"):
        for side,light in portals.items():
            light.energy = 170. if side == key else 0.
        scene.render.filepath = str(out/(key+".exr"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
