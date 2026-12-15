"""E07 and E08 diagnostics in Cartesian Kerr-Schild coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.optimize import least_squares

from engines.binary_black_hole.physics.orbit import Orbit

SAMPLE = Path("engines/binary_black_hole/examples/gw150914.npz")
OUT = Path("output/bbh-horizons")
H = 1.e-4


def directions(n):
    z, phi = np.meshgrid(np.polynomial.legendre.leggauss(n)[0],
                         np.arange(2*n)*np.pi/n, indexing="ij")
    u = np.sqrt(1-z*z)
    return np.stack((u*np.cos(phi), u*np.sin(phi), z), axis=-1).reshape(-1, 3)


def expansion(metric, t, point, gradient, hessian, h=H):
    """Outgoing expansion for level function F using spatial derivatives."""
    g = metric(t, point)
    gamma = g[:, 1:, 1:]
    inverse = np.linalg.inv(gamma)
    beta = np.einsum("nij,nj->ni", inverse, g[:, 0, 1:])
    alpha = np.sqrt(-g[:, 0, 0]+(beta*g[:, 0, 1:]).sum(1))
    dgt = (metric(t+h, point)-metric(t-h, point))[:, 1:, 1:]/(2*h)
    gp, gm = metric(t, point[:, None]+h*np.eye(3)), metric(t, point[:, None]-h*np.eye(3))
    dg = (gp-gm)/(2*h)
    d = dg[:, :, 1:, 1:]
    connection = .5*(d+d.swapaxes(1, 2)-d.transpose(0, 2, 3, 1))
    db = dg[:, :, 0, 1:]-np.einsum("nijk,nk->nij", connection, beta)
    extrinsic = (db+db.swapaxes(1, 2)-dgt)/(2*alpha[:, None, None])
    normal = np.einsum("nij,nj->ni", inverse, gradient)
    scale = np.sqrt((normal*gradient).sum(1))
    normal /= scale[:, None]
    q = inverse-normal[:, :, None]*normal[:, None, :]
    ds = hessian/scale[:, None, None]-np.einsum("nijk,nk->nij", connection, normal)
    return np.einsum("nij,nij->n", q, ds-extrinsic)


def basis(x, degree):
    u = x/np.linalg.norm(x, axis=-1, keepdims=True)
    return np.stack([u[..., 0]**i*u[..., 1]**(k-i)
                     for k in range(degree+1) for i in range(k+1)], axis=-1)


def surface(n, degree, center):
    u = directions(n)
    b = basis(u, degree)
    offsets = H*np.eye(3)
    def evaluate(dx):
        return basis(u+dx, degree)
    db = np.stack([(evaluate(e)-evaluate(-e))/(2*H) for e in offsets], axis=1)
    ddb = np.stack([np.stack([(evaluate(e+f)-evaluate(e-f)-evaluate(-e+f)+evaluate(-e-f))
                              /(4*H**2) for e in offsets], axis=1) for f in offsets], axis=1)
    def geometry(c):
        r = (b@c)[:, None]
        if r.min() <= 0:
            raise ValueError("nonpositive radius")
        gradient = u-(db@c)/r
        hessian = ((np.eye(3)-u[:, :, None]*u[:, None, :])-(ddb@c)/r[:, :, None])/r[:, :, None]
        return center+u*r, gradient, hessian
    return geometry


def stats(x):
    return dict(rms=np.sqrt(np.mean(x*x)), peak=np.max(abs(x)))


def search(metric, t, center, seed, degree=4):
    result = dict(t=t, center=center.tolist(), seed=seed, degree=degree)
    train = surface(8, degree, center)
    check = surface(18, degree, center)
    def residual(c):
        return expansion(metric, t, *train(c))
    c0 = np.zeros((degree+1)*(degree+2)//2)
    c0[0] = seed
    try:
        result["initial"] = stats(residual(c0))
        fit = least_squares(residual, c0, max_nfev=18, diff_step=1.e-4,
                            ftol=1.e-8, gtol=1.e-8)
        result.update(status=fit.message, evaluations=fit.nfev, coefficients=fit.x.tolist(),
                      training=stats(fit.fun), validation=stats(expansion(metric, t, *check(fit.x))))
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["abort"] = str(exc)
    return result


def kerr(orbit, n):
    a = orbit.mf*orbit.chi
    rp = orbit.mf+np.sqrt(orbit.mf**2-a*a)
    axes = np.sqrt([rp*rp+a*a, rp*rp+a*a, rp*rp])
    u = directions(n)
    return u*axes, u/axes, np.diag(axes**-2)[None]


def hamiltonian(metric, t, x, p):
    g = metric(t, x)
    inverse = np.linalg.inv(g[..., 1:, 1:])
    beta = (inverse@g[..., 1:, 0, None])[..., 0]
    alpha = np.sqrt(-g[..., 0, 0]+(beta*g[..., 0, 1:]).sum(-1))
    raised = (inverse@p[..., None])[..., 0]
    energy = np.sqrt((raised*p).sum(-1))
    return alpha*energy-(beta*p).sum(-1), (alpha/energy)[..., None]*raised-beta


def rhs(metric, t, y):
    x, p = y[:, :3], y[:, 3:]
    offsets = np.concatenate((np.zeros((1, 3)), H*np.eye(3), -H*np.eye(3)))
    energy, dx = hamiltonian(metric, t, x[:, None]+offsets, p[:, None])
    return np.column_stack((dx[:, 0], (energy[:, 4:]-energy[:, 1:4])/(2*H)))


def evolve(metric, orbit, steps, n=8):
    x, p, _ = kerr(orbit, n)
    y = np.column_stack((x, p))
    start = orbit.common+5
    dt = -1/steps
    report = dict(steps_per_M=steps, generators=len(y))
    history = [y]
    try:
        for i in range(13*steps):
            t = start+i*dt
            a = rhs(metric, t, y)
            b = rhs(metric, t+dt/2, y+a*dt/2)
            c = rhs(metric, t+dt/2, y+b*dt/2)
            d = rhs(metric, t+dt, y+c*dt)
            y = y+(a+2*b+2*c+d)*(dt/6)
            if not np.isfinite(y).all():
                raise ValueError("nonfinite generator")
            history.append(y)
    except (ValueError, np.linalg.LinAlgError) as exc:
        report.update(abort=str(exc), step_start=t)
    path = np.array(history)
    times = start+np.arange(len(path))*dt
    report.update(last_t=times[-1], kerr_ellipsoid_peak=np.max(abs(
        (path[:2*steps+1, :, :3]**2*kerr(orbit, n)[2][0].diagonal()).sum(-1)-1)))
    return report, times, path


def main():
    from engines.binary_black_hole.physics.candidates import Candidate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output
    orbit = Orbit(SAMPLE)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
                  common=orbit.common, mf=orbit.mf, chi=orbit.chi, h=H)
    late = orbit.common+5
    kmetric = Candidate(orbit, "sks").metric
    report["kerr"] = dict(exact_surface=stats(expansion(kmetric, late, *kerr(orbit, 18))),
                          fit=search(kmetric, late, np.zeros(3), 1.7))
    for model in ("sks", "adm", "hybrid"):
        metric = Candidate(orbit, model).metric
        fits = {}
        for t in (450., 890.):
            for name, (m, a, center, _) in zip("AB", orbit.bodies(t)):
                fits[f"{name}{int(t)}"] = search(metric, t, center, m+np.sqrt(m*m-a*a))
        for offset in (-4, -2, 0):
            fits[f"common{offset}"] = search(metric, orbit.common+offset, np.zeros(3), 1.8)
        coarse, tc, yc = evolve(metric, orbit, 8)
        fine, tf, yf = evolve(metric, orbit, 16)
        np.savez_compressed(output/f"{model}.npz", t=tf, y=yf, coarse_t=tc, coarse_y=yc)
        size = min(len(tc), len(tf[::2]))
        discrepancy = np.linalg.norm(yc[:size, :, :3]-yf[:2*size:2, :, :3], axis=-1)
        report[model] = dict(E07=fits, E08=dict(coarse=coarse, fine=fine,
                             peak_position_difference=discrepancy.max(), compared_until=tc[size-1]))
        (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(model, [(name, info.get("validation", {}).get("peak")) for name, info in fits.items()],
              report[model]["E08"], flush=True)


if __name__ == "__main__":
    main()
