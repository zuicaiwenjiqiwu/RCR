"""Blender background render of two synchronized views of a single surface model."""
import argparse
from pathlib import Path
import sys
import math

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lotus_shape import FRAMES, FPS, NU, NV, petal, tint


def material(name,rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = .54
    if rgb is None:
        attr = nodes.new('ShaderNodeVertexColor')
        attr.layer_name = 'pigment'
        mat.node_tree.links.new(attr.outputs['Color'],bsdf.inputs['Base Color'])
    else:
        bsdf.inputs['Base Color'].default_value = (*rgb,1)
    return mat


def surface(name,pts,mat,closed=False):
    n,m = pts.shape[:2]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(pts.reshape(-1,3).tolist(),[],quads(n,m,closed))
    mesh.materials.append(mat)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),bool))
    mesh.update()
    for k,root in enumerate(roots):
        obj = bpy.data.objects.new(name+str(k),mesh)
        bpy.context.collection.objects.link(obj)
        obj.parent = root
    return mesh


def quads(n,m,closed=False):
    return [(i*m+j,(i+1)*m+j,(i+1)*m+(j+1)%m,i*m+(j+1)%m)
            for i in range(n-1) for j in range(m if closed else m-1)]


def check_petals():
    from mathutils.bvhtree import BVHTree
    faces = quads(NU+1,NV+1)
    checks = 0
    for frame in range(FRAMES):
        trees = []
        for inner in (False,True):
            for index in range(3 if inner else 6):
                vertices = petal(frame/FPS,inner,index).reshape(-1,3)
                if not np.isfinite(vertices).all():
                    raise ValueError('Nonfinite surface')
                tree = BVHTree.FromPolygons(vertices.tolist(),faces)
                for other,previous in enumerate(trees):
                    if tree.overlap(previous):
                        raise ValueError((frame,len(trees),other))
                    checks += 1
                trees.append(tree)
    print('Petal pairs checked:',checks)


def tube(name,profile,mat,sides=16):
    a = np.arange(sides)*math.tau/sides
    pts = np.array([np.stack([x+r*np.cos(a),y+r*np.sin(a),np.full_like(a,z)],axis=1)
                    for x,y,z,r in profile])
    surface(name,pts,mat,True)


def centre():
    green = material('Stem',(.092,.24,.105))
    lime = material('Receptacle',(.54,.59,.088))
    seed = material('Stigma',(.23,.21,.021))
    ochre = material('Anthers',(1.,.49,.024))
    yellow = material('Filaments',(.99,.78,.21))
    tube('Stem',[(0.,0.,z,r) for z,r in [(-3.0,.042),(-.20,.049),(-.065,.055),
          (-.024,.101),(.002,.143),(.03,.097),(.102,.073)]],green,48)
    tube('Heart',[(0.,0.,z,r) for z,r in [(.04,.048),(.197,.094),(.25,.131),
          (.264,.131),(.27,.12),(.276,.063),(.278,.0001)]],lime,48)
    for j in range(17):
        r = .108*np.sqrt(j/17)
        x,y = r*np.cos(j*2.4),r*np.sin(j*2.4)
        z = .278-.006*j/17
        tube('Stigma',[(x,y,z-.007,.012),(x,y,z+.004,.009),(x,y,z+.006,0.)],seed,10)
    for j in range(112):
        theta = j*2.39996
        a,b = np.cos(theta),np.sin(theta)
        r = .158+.073*(j%7)/6
        z = .23+.025*np.cos(17*theta)+.040*(1-(j%7)/6)
        tube('Filament',[(.083*a,.083*b,.071,.004),(.11*a,.11*b,.16,.004),
                         (r*a,r*b,z,.003)],yellow,6)
        tube('Anther',[(r*a,r*b,z-.005,.004),(r*a,r*b,z,.010),
                       ((r+.012)*a,(r+.012)*b,z+.026,.008),
                       ((r+.014)*a,(r+.014)*b,z+.032,0.)],ochre,8)


def setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    if args.device=='OPTIX':
        pref = bpy.context.preferences.addons['cycles'].preferences
        pref.compute_device_type = 'OPTIX'
        pref.refresh_devices()
        if not any(d.type=='OPTIX' for d in pref.devices):
            raise RuntimeError('OptiX unavailable, use --device CPU explicitly')
        for d in pref.devices:
            d.use = d.type=='OPTIX'
        sc.cycles.device = 'GPU'
    sc.cycles.samples = args.samples
    sc.cycles.max_bounces = 3
    sc.cycles.use_denoising = True
    sc.cycles.seed = 481
    sc.render.use_persistent_data = True
    sc.render.resolution_x,sc.render.resolution_y = 1024,448
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = 'AgX'
    world = bpy.data.worlds.new('Studio')
    sc.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    bg = nodes.get('Background')
    mix = nodes.new('ShaderNodeMixRGB')
    mix.inputs[1].default_value = (.55,.59,.65,1.)
    mix.inputs[2].default_value = (.012,.022,.030,1.)
    links = world.node_tree.links
    links.new(nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'],mix.inputs[0])
    links.new(mix.outputs[0],bg.inputs['Color'])
    for loc,power,size in [((-3,-4,5),355,3.8),((3,2,4),515,3.),((1,-3,1),46,2.5)]:
        bpy.ops.object.light_add(type='AREA',location=loc)
        lamp = bpy.context.object
        lamp.rotation_euler = (-Vector(loc)).to_track_quat('-Z','Y').to_euler()
        lamp.data.energy = power
        lamp.data.shape = 'DISK'
        lamp.data.size = size
    bpy.ops.object.camera_add(location=(0,-10,0),rotation=(math.pi/2,0.,0.))
    sc.camera = bpy.context.object
    sc.camera.data.type = 'ORTHO'
    sc.camera.data.ortho_scale = 6.52
    # Render both linked instances in one pass, with a fixed camera for each.
    for k in range(2):
        obj = bpy.data.objects.new('Elevation' if k==0 else 'Plan',None)
        bpy.context.collection.objects.link(obj)
        obj.location = (1.63 if k else -1.63,0.,0. if k else -.43)
        obj.rotation_mode = 'ZXY'
        obj.rotation_euler[0] = math.radians(90 if k else 28)
        obj.rotation_euler[2] = math.radians(-4.)
        roots.append(obj)
    centre()
    petals = []
    mat = material('Blush',None)
    for inner in (False,True):
        for i in range(3 if inner else 6):
            mesh = surface('Inner' if inner else 'Outer',petal(0.,inner,i),mat)
            attr = mesh.color_attributes.new(name='pigment',type='FLOAT_COLOR',domain='POINT')
            rgba = np.ones(((NU+1)*(NV+1),4),np.float32)
            rgba[:,:3] = tint(inner,i).reshape(-1,3)
            attr.data.foreach_set('color',rgba.ravel())
            petals.append((mesh,inner,i))
    return sc,petals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path,nargs='?')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--device',choices=('CPU','OPTIX'),default='OPTIX')
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--frames',nargs='+',type=int)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.check:
        check_petals()
        return
    if args.out is None:
        parser.error('An output directory is required for rendering')
    args.out.mkdir(parents=True,exist_ok=False)
    sc,petals = setup(args)
    for frame in args.frames or range(FRAMES):
        for mesh,inner,index in petals:
            pts = petal(frame/FPS,inner,index)
            mesh.vertices.foreach_set('co',pts.astype(np.float32).ravel())
            mesh.update()
        sc.render.filepath = str((args.out/f'{frame:04}.png').resolve())
        bpy.ops.render.render(write_still=True)


roots = []
if __name__=='__main__':
    main()
