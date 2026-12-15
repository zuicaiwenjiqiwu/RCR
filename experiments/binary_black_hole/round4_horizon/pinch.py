"""Independent extreme-mass-ratio Schwarzschild congruence control.

Emparan & Martínez, arXiv:1603.00712, Eqs. (3.4), (3.6)–(3.8).
Use r0=1 throughout. This is not a comparable-mass BBH solution.
"""
import json
import math

from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


def tail(q, radius):
    """Outgoing null plane at infinity: matched phase at a finite sphere."""
    if not (radius >= 4 and 0 < q < 3):
        raise ValueError('outside the control domain')
    return quad(lambda x: q/math.sqrt(1-q*q*x*x*(1-x)), 0, 1/radius,
                epsabs=1e-13, epsrel=1e-13)[0]


def generator(q, radius, step):
    """u=1/r, phi increasing towards the past; regular at the radial turn."""
    u = 1/radius
    start = tail(q, radius)
    y = [u, math.sqrt(1/q**2-u*u*(1-u))]
    solution = solve_ivp(lambda phi, y: (y[1], -y[0]+1.5*y[0]**2),
                         (start, math.pi), y, method='RK45', max_step=step,
                         rtol=1e-7, atol=1e-10)
    if not solution.success:
        raise ValueError(solution.message)
    return solution.y[:, -1]


def numerical(radius, step):
    qc = brentq(lambda q: generator(q, radius, step)[0]-1, 2.15, 2.35)
    qs = brentq(lambda q: generator(q, radius, step)[1], 2.62, 2.75)
    return dict(radius=radius, step=step, qc=qc, qs=qs,
                rs=1/generator(qs, radius, step)[0], seed_phase=tail(qs, radius))


def reference():
    # Remove the endpoint square root with u = u_turn*(1-v^2).
    # D = 1-q^2*u^2*(1-u); in the turning solution D/v^2 is quadratic in v^2.
    def integral(z, time=False):
        q = 1/(z*math.sqrt(1-z))

        def kernel(v):
            root = math.sqrt(((2-3*z)+(3*z-1)*v*v-z*v**4)/(1-z))
            return 2*z*q/root * (q/(1+v*root) if time else 1.)
        return quad(kernel, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    qc = brentq(lambda q: quad(lambda x: q/math.sqrt(1-q*q*x*x*(1-x)),
                               0, 1, epsabs=1e-12, epsrel=1e-12)[0]-math.pi, 2., 2.5)
    z = brentq(lambda x: integral(x)-math.pi, .45, .64, xtol=1e-14)
    rs = 1/z
    return dict(qc=qc, qs=rs/math.sqrt(1-z), rs=rs,
                ts=rs+math.log(rs-1)-integral(z, time=True))


if __name__ == '__main__':
    print(json.dumps(dict(reference=reference(), results=[
        numerical(r, h) for r in (20., 50., 100.) for h in (.2, .1, .05, .025)
    ]), indent=2))
