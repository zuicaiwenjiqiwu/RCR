"""Conservative geometric diagnostics for a backward-evolved null pencil.

No mask bit asserts capture, a generator endpoint, or a global event horizon.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .run import H, rhs

FOCUS = np.uint8(1)
CROSSOVER = np.uint8(2)


def seed_mesh(count):
    i = np.arange(count)
    z = 1 - 2*(i+.5)/count
    phi = i*np.pi*(3-np.sqrt(5.))
    u = np.column_stack((np.sqrt(1-z*z)*np.cos(phi),
                         np.sqrt(1-z*z)*np.sin(phi), z))
    faces = ConvexHull(u).simplices.copy()
    a,b,c = u[faces].transpose(1,0,2)
    flip = np.einsum("ni,ni->n", np.cross(b-a,c-a), a) < 0
    faces[flip] = faces[flip][:, [0,2,1]]
    return u, faces


def mesh_edges(faces):
    return np.unique(np.sort(np.concatenate([faces[:, [0,1]], faces[:, [1,2]],
                                             faces[:, [2,0]]]), axis=1), axis=0)


def signed_area(x, p, faces):
    a,b,c = x[faces].transpose(1,0,2)
    normal = np.mean(p[faces], axis=1)
    size = np.linalg.norm(normal, axis=1)
    # Near-vanishing mean normal is ambiguous, hence mark rather than divide.
    return np.einsum("ni,ni->n", np.cross(b-a,c-a),
                     normal/np.maximum(size[:,None], np.finfo(float).tiny))


def mask_interval(old, new, p, faces, edges, reference_area, scale,
                  focus_fraction=.05, crossover_fraction=.12):
    """Flag focus and synchronous short-distance nonlocal generator passages.

    Proximity is evaluated along linearly interpolated trajectory segments at
    the SAME coordinate time. This is neither an exact segment intersection
    nor continuous colliding-triangle detection.
    """
    mask = np.zeros(len(new), dtype=np.uint8)
    area = signed_area(new, p, faces)
    mask[faces[area <= focus_fraction*reference_area].ravel()] |= FOCUS

    # Exclude the one-ring edges from the nonlocal test.
    radius = crossover_fraction*scale
    midpoint = (old+new)/2
    speed_span = np.linalg.norm(new-old, axis=1).max()
    pairs = cKDTree(midpoint).query_pairs(radius+speed_span, output_type="ndarray")
    code = lambda pairs: pairs[:,0]*len(new)+pairs[:,1]
    pairs = pairs[~np.isin(code(pairs), code(edges), assume_unique=True)]
    i,j = pairs.T
    d = old[i]-old[j]
    dv = (new[i]-new[j])-d
    speed2 = np.einsum("ni,ni->n", dv, dv)
    s = np.clip(-np.einsum("ni,ni->n", d, dv) /
                np.maximum(speed2, np.finfo(float).tiny), 0., 1.)
    near = np.linalg.norm(d+s[:,None]*dv, axis=1) <= radius
    mask[pairs[near].ravel()] |= CROSSOVER
    return mask


def graph_components(edges, mask):
    ok = np.flatnonzero(mask == 0)
    if len(ok) == 0:
        return []
    a,b = edges.T
    keep = (mask[a] == 0) & (mask[b] == 0)
    graph = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])),
                       shape=(len(mask), len(mask))).tocsr()
    _, labels = connected_components(graph[ok][:,ok], directed=False)
    return sorted(np.bincount(labels[labels >= 0]).tolist(), reverse=True)


def trace(metric, orbit, count, dt, seed_scale, stop, *, rtol=1e-8,
          focus_fraction=.05, crossover_fraction=.12):
    start = orbit.common+5
    if not (count >= 12 and dt > 0 and seed_scale > 0 and start > stop):
        raise ValueError("invalid null pencil sampling")
    a = orbit.mf*orbit.chi
    rp = orbit.mf+np.sqrt(orbit.mf**2-a*a)
    axes = np.sqrt([rp*rp+a*a, rp*rp+a*a, rp*rp])
    u, faces = seed_mesh(count)
    seed = np.column_stack((seed_scale*u*axes, u/axes))
    edges = mesh_edges(faces)
    area = signed_area(seed[:,:3], seed[:,3:], faces)
    if np.any(area <= 0):
        raise ValueError("bad initial mesh orientation")
    length = np.linalg.norm(seed[edges[:,0],:3]-seed[edges[:,1],:3], axis=1)
    scale = np.median(length)
    kwargs = dict(method="DOP853", rtol=rtol, atol=rtol*.01, max_step=dt)
    times = [start]
    positions = [seed[:,:3].copy()]
    masks = [np.zeros(count, dtype=np.uint8)]
    status, issue = "integrated", None
    # Integrate in separately accepted output intervals. If any ray cannot
    # be evolved safely, preserve previous intervals; do not fill in geometry.
    for t in np.linspace(start, stop, int(np.ceil((start-stop)/dt))+1)[1:]:
        try:
            sol = solve_ivp(lambda T, Y: rhs(metric, T, Y.reshape(-1,6)).ravel(),
                            (times[-1], t), seed.ravel(), **kwargs)
            if not sol.success or not np.all(np.isfinite(sol.y[:,-1])):
                raise ValueError(sol.message)
            seed = sol.y[:,-1].reshape(-1,6)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            status, issue = "unresolved_integration", str(e)
            break
        positions.append(seed[:,:3].copy())
        masks.append(masks[-1] | mask_interval(positions[-2], positions[-1], seed[:,3:],
                     faces, edges, area, scale, focus_fraction, crossover_fraction))
        times.append(float(t))
    summaries = []
    for t, mask in zip(times,masks):
        summaries.append(dict(t=t, focus=int(np.count_nonzero(mask & FOCUS)),
                         crossover=int(np.count_nonzero(mask & CROSSOVER)),
                         masked=int(np.count_nonzero(mask)),
                         component_sizes=graph_components(edges,mask)))
    return dict(integration_status=status, issue=issue, seed_scale=seed_scale, dt=dt,
                spatial_step=H, rtol=rtol, focus_fraction=focus_fraction,
                crossover_fraction=crossover_fraction, requested_stop=stop,
                count=count, topology_status="unresolved", capture_validated=False,
                summaries=summaries), dict(t=np.array(times), position=np.array(positions),
                                            flags=np.array(masks), faces=faces, direction=u)
