"""Continuous vertex/triangle contact in a piecewise-linear null pencil."""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .run import rhs
from .topology import graph_components, mesh_edges, seed_mesh, signed_area

SAMPLE = np.linspace(0, 1, 4)
VANDER = np.linalg.inv(np.polynomial.polynomial.polyvander(SAMPLE, 3))


def contacts(old, new, faces, edges, pair_limit=300_000):
    """Solve the swept-face coplanarity cubic, then test triangle membership.

    One-ring contacts are ignored. Persistent coplanarity is ambiguous, and
    general edge-edge intersections are not covered.
    """
    mid = (old+new)*.5
    tri_mid = mid[faces].mean(axis=1)
    tri_radius = np.linalg.norm(np.concatenate([old[faces],new[faces]],axis=1)
                                -tri_mid[:,None],axis=2).max(axis=1)
    travel = np.linalg.norm(new-old,axis=1).max()*.5
    tree = cKDTree(mid)
    radii = tri_radius+travel+1e-10
    count = int(tree.query_ball_point(tri_mid,radii,return_length=True).sum())
    if count > pair_limit:
        return [], dict(broadphase_pairs=count, cap_hit=True, coplanar=0)
    lists = tree.query_ball_point(tri_mid,radii)
    ti = np.repeat(np.arange(len(faces)), [len(row) for row in lists])
    vi = np.concatenate(lists).astype(int)
    near = np.concatenate([edges,edges[:,::-1]],axis=0)
    closed = vi[:,None] == faces[ti]
    closed |= np.isin(vi[:,None]*len(old)+faces[ti],
                      near[:,0]*len(old)+near[:,1])
    keep = ~closed.any(axis=1)
    ti, vi = ti[keep], vi[keep]
    tris = faces[ti]
    seq = old[None]+SAMPLE[:,None,None]*(new-old)[None]
    a,b,c = np.moveaxis(seq[:,tris],2,0)
    p = seq[:,vi]
    moments = np.einsum("sni,sni->sn", p-a, np.cross(b-a,c-a))
    coef = VANDER@moments
    # Bernstein bounds exclude intervals whose four coefficients have equal sign.
    c0,c1,c2,c3 = coef
    bern = np.stack([c0,c0+c1/3,c0+(2*c1+c2)/3,c0+c1+c2+c3])
    span = np.max(abs(bern),axis=0)
    coplanar = span <= 1e-13
    crossings = (bern.min(axis=0) <= 0) & (bern.max(axis=0) >= 0) & ~coplanar
    found = []
    for k in np.flatnonzero(crossings):
        pol = coef[:,k]/span[k]
        for root in np.polynomial.polynomial.polyroots(pol):
            if abs(root.imag)>1e-8 or not -1e-9 <= root.real <= 1+1e-9:
                continue
            s = float(np.clip(root.real,0,1))
            pts = old[tris[k]]+s*(new[tris[k]]-old[tris[k]])
            point = old[vi[k]]+s*(new[vi[k]]-old[vi[k]])
            basis = (pts[1:]-pts[0]).T
            w, _, rank, _ = np.linalg.lstsq(basis,point-pts[0],rcond=1e-10)
            if rank == 2 and min(w.min(),1-w.sum()) >= -1e-8 and (
                    np.linalg.norm(pts[0]+basis@w-point) <= 1e-8):
                found.append((s,int(vi[k]),int(ti[k])))
    return sorted(found), dict(broadphase_pairs=count,cap_hit=False,
                               coplanar=int(coplanar.sum()))


def oriented_faces(directions):
    faces = ConvexHull(directions).simplices.copy()
    a,b,c = directions[faces].transpose(1,0,2)
    rev = np.einsum("ni,ni->n",np.cross(b-a,c-a),a) < 0
    faces[rev] = faces[rev][:,[0,2,1]]
    return faces


def densify(u, faces, flagged, budget):
    """Refine at initial directions attached to flagged faces, then re-trace."""
    hit = np.count_nonzero(flagged[faces],axis=1)
    ids = np.flatnonzero(hit)
    ids = ids[np.argsort(-hit[ids],kind="stable")][:budget]
    added = u[faces[ids]].mean(axis=1)
    added /= np.linalg.norm(added,axis=1)[:,None]
    return np.concatenate([u,added])


def trace(metric, orbit, count, stop, dt=.25, directions=None, seed_scale=1.):
    start = orbit.common+5
    if not (count >= 12 and dt > 0 and start>stop and seed_scale>0):
        raise ValueError("invalid seed/time")
    a = orbit.mf*orbit.chi
    rp = orbit.mf+np.sqrt(orbit.mf**2-a*a)
    axes = np.sqrt([rp*rp+a*a,rp*rp+a*a,rp*rp])
    if directions is None:
        u, faces = seed_mesh(count)
    else:
        u = np.asarray(directions)
        faces = oriented_faces(u)
    y = np.column_stack((seed_scale*u*axes,u/axes))
    edges = mesh_edges(faces)
    area0 = signed_area(y[:,:3],y[:,3:],faces)
    flags = np.zeros(len(u),dtype=np.uint8)
    t = start
    first_contact = first_focus = issue = None
    stat = dict(contacts=0,cap_intervals=0,coplanar_pairs=0,peak_broadphase_pairs=0)
    samples = []
    for target in np.linspace(start,stop,int(np.ceil((start-stop)/dt))+1)[1:]:
        h = target-t
        try:
            k1 = rhs(metric,t,y)
            k2 = rhs(metric,t+h/2,y+h/2*k1)
            k3 = rhs(metric,t+h/2,y+h/2*k2)
            k4 = rhs(metric,target,y+h*k3)
            updated = y+h/6*(k1+2*k2+2*k3+k4)
            if not np.isfinite(updated).all():
                raise ValueError("nonfinite generator")
        except (FloatingPointError,ValueError,np.linalg.LinAlgError) as exc:
            issue = str(exc)
            break
        old,new = y[:,:3],updated[:,:3]
        hits, status = contacts(old,new,faces,edges)
        stat["peak_broadphase_pairs"] = max(stat["peak_broadphase_pairs"],status["broadphase_pairs"])
        stat["cap_intervals"] += int(status["cap_hit"])
        stat["coplanar_pairs"] += status["coplanar"]
        stat["contacts"] += len(hits)
        if hits and first_contact is None:
            first_contact = float(t+h*hits[0][0])
        for _,v,f in hits:
            flags[v] |= 2
            flags[faces[f]] |= 2
        focused = signed_area(new,updated[:,3:],faces) <= .05*area0
        if focused.any() and first_focus is None:
            first_focus = float(target)
        flags[faces[focused].ravel()] |= 1
        y,t = updated,target
        samples.append(dict(t=float(t),masked=int(np.count_nonzero(flags))))
    return dict(count=len(u),start=start,requested_stop=stop,last_t=float(t),dt=dt,
                seed_scale=seed_scale,issue=issue,first_vertex_face_t=first_contact,
                first_focused_face_t=first_focus,retained_components=graph_components(edges,flags),
                **stat,capture_validated=False,topology_status="unresolved",
                samples=samples), dict(directions=u,faces=faces,flags=flags,positions=y[:,:3])
