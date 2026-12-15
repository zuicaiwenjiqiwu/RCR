// E36. Append to normalized.cl with -DANALYTIC=1; explicitly differentiate
// at fixed coordinate time (including instantaneous spatial boost Jacobian).
// The force only needs k^T dg k. Avoid materializing three 4x4 tensors.
int derivative(__global const R *p, State y, R unused, State *dy) {
    V giq,shift; R alpha,n;
    int code=energy(p,y,&giq,&shift,&alpha,&n);
    if (code) return code;
    R kt=n/alpha;
    V k=giq-shift*kt, grad=(V)(0,0,0);
    int dual=p[0]>(R)0 && p[8]>(R)0;
    for (int j=0;j<2;++j,p+=8) {
        R mass=p[0], a=p[1];
        if (mass==0) continue;
        V v=vload3(0,p+5), d=y.x-vload3(0,p+2);
        R ga=1/sqrt(1-dot(v,v)), c=ga*ga/(ga+1);
        V x=d+c*dot(d,v)*v;
        R a2=a*a, b=dot(x,x)-a2, disc=hypot(b,2*a*x.z);
        R u=((R).5)*(b+disc);
        if (!(u>0) || !(disc>0)) return 4;
        R r=sqrt(u), div=u+a2, den=u*u+a2*x.z*x.z;
        V l=(V)((r*x.x+a*x.y)/div,(r*x.y-a*x.x)/div,x.z/r);
        R proj=dot(l,v), t=ga*(1-proj);
        V m=l+(c*proj-ga)*v;
        R s=2*mass*r*u/den, ks=dot(m,k), st=dot(m,shift);
        // For two ADM terms g00=b^T gamma^-1 b - 1/(1+sum s t^2);
        // d g00 = 2 shift.db - shift.dgamma.shift + alpha^4 d(sum s t^2).
        R a4=alpha*alpha*alpha*alpha;
        R c00=dual ? 2*t*st-st*st+a4*t*t : t*t;
        R A=ks*ks+2*kt*t*ks+kt*kt*c00;
        V force=(V)(0,0,0);
        for (int i=0;i<3;++i) {
            V e=(V)(0,0,0); e[i]=1;
            R du=2*(u*x[i]+a2*x.z*e.z)/disc, dr=du/(2*r);
            V dl=(V)((dr*x.x+r*e.x+a*e.y-l.x*du)/div,
                     (dr*x.y+r*e.y-a*e.x-l.y*du)/div,
                     (e.z-l.z*dr)/r);
            R dv=dot(dl,v), dt=-ga*dv;
            V dm=dl+c*dv*v;
            R ds=s*(3*dr/r-2*(u*du+a2*x.z*e.z)/den);
            R dks=dot(dm,k), dst=dot(dm,shift);
            R dc=dual ? dt*(st+a4*t)+(t-st)*dst : t*dt;
            force[i]=ds*A+2*s*((ks+kt*t)*dks+kt*ks*dt+kt*kt*dc);
        }
        grad+=force+c*dot(force,v)*v;
    }
    V F=grad/(2*kt);
    R L=dot(y.q,F);
    *dy=(State){k/kt,F-y.q*L,L};
    return all(isfinite(dy->x)) && all(isfinite(dy->q)) && isfinite(dy->L) ? 0 : 6;
}
