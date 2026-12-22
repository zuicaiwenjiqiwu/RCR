"""Unitless petal study. No dependency on the fluid solver."""
import numpy as np

FPS = 24
FRAMES = 168
OUTER_START, OUTER_END = .45, 4.
INNER_END = 6.
NU, NV = 72, 48
U, V = np.meshgrid(np.linspace(0,1,NU+1),np.linspace(-1,1,NV+1),indexing='ij')


def smooth(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def phase(t,inner):
    # Neighbouring margins stay in the same order as the bud unwraps.
    start,end = (INNER_START,INNER_END) if inner else (OUTER_START,OUTER_END)
    return smooth((t-start)/(end-start))


def petal(t,inner,index,u=U,v=V):
    return surface(phase(t,inner),inner,index,u,v)


def surface(a,inner,index,u,v):
    n = 3 if inner else 6
    phi = (np.pi/2 if inner else np.pi/3)+2*np.pi*index/n
    # The distal end releases before the rest of the bowl.
    f = a+.62*a*(1.-a)*(u-.42)
    rib = np.maximum(np.sin(np.pi*u),0.)**.78
    base = .117 if inner else .142
    r0 = base*(1-u)+(.004 if inner else .009)*u
    r0 += (.285 if inner else .396)*rib*(1.15-.53*u)
    z0 = (.092 if inner else 0.)+(.96 if inner else 1.104)*u**1.32
    if inner:
        r1 = base+.84*u+.063*np.sin(np.pi*u)
        z1 = .092+.824*(.51*u+.49*u*u)-.044*u**9
    else:
        r1 = base+1.166*u+.065*np.sin(np.pi*u)
        z1 = .60*(.48*u+.52*u*u)+.035*np.sin(np.pi*u)-.058*u**9
    r = (1.-f)*r0+f*r1+.11*np.sin(np.pi*f)*u
    z = (1.-f)*z0+f*z1+.154*np.sin(np.pi*f)*u
    # A broad base, rounded shoulders and a short taper ending in a point.
    width = (.425 if inner else .565)*np.maximum(np.sin(np.pi*u**.98),0.)**.68
    width *= 1.-.102*u+.016*np.sin(10*u+phi)
    # Wrapped cross sections open into shallow, transversely concave arcs.
    width = np.hypot(width,(.176 if inner else .133)*(1.-u)**3)
    limit = 1.26-.09*f if inner else .82-.145*f
    q = width/(r*np.sin(limit))
    angle = np.arcsin(np.sin(limit)*q/(1+q**10)**.1)*v
    offset = (.016 if inner else .021)*v*rib
    radius = r+(1.-f)*offset
    radial = radius*np.cos(angle)
    lateral = radius*np.sin(angle)
    z += f*rib*((.135 if inner else .080)*v*v-.055*v)
    z += (.028*np.sin(phi*3.6+1.2)+.024*np.sin(phi+1.))*u**3*f*smooth((a-.3)/.7)
    z -= .008*v*(1-u)**3
    z += .007*f*rib*v**4*np.sin(16*u+phi+2*v)
    theta = phi+.065*(1.-f)*u+.035*np.sin(1.8*phi)*f*u
    return np.stack((radial*np.cos(theta)-lateral*np.sin(theta),
                     radial*np.sin(theta)+lateral*np.cos(theta),z),axis=-1)


def outer_release_time(fraction):
    """Invert the actual tip radius, including longitudinal easing and bow."""
    def radius(s):
        x,y,_ = surface(smooth(s),False,0,1.,0.)
        return np.hypot(x,y)

    lo,hi = 0.,1.
    target = radius(lo)+fraction*(radius(hi)-radius(lo))
    for _ in range(48):
        mid = (lo+hi)/2
        if radius(mid)<target:
            lo = mid
        else:
            hi = mid
    return OUTER_START+(OUTER_END-OUTER_START)*(lo+hi)/2


INNER_START = outer_release_time(.70)


def tint(inner,index):
    u,v = U,V
    pink = .085+.85*u**2.65+.19*abs(v)**5
    pink += .028*np.cos(54*v+2*np.sin(4*u+v)+index)*u
    pink += .016*np.cos(134*v+7*u)*u
    ivory = np.array([.99,.83,.73])
    rose = np.array([.78,.032,.145])
    return ivory+(rose-ivory)*np.clip(pink,0,1)[...,None]
