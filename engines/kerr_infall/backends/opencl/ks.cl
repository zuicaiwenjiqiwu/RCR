// Past-directed affinely parametrised null rays, Cartesian ingoing Kerr-Schild.
// Private vector layout xyz,T; host arrays are T,xyz. M=1, signature -+++.
#if USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
typedef double3 v3;
typedef double4 v4;
#else
typedef float real;
typedef float3 v3;
typedef float4 v4;
#endif
#if STORAGE_FP32
typedef float storage;
#else
typedef double storage;
#endif

inline real radius(v3 x, real a) {
    real s = dot(x,x) - a*a;
    return sqrt((s + sqrt(s*s + 4*a*a*x.z*x.z)) / 2);
}
inline v3 null_l(v3 x, real a, real r) {
    real q = r*r+a*a;
    return (v3)((r*x.x+a*x.y)/q, (r*x.y-a*x.x)/q, x.z/r);
}
inline real pot(v3 x, real a, real r) {
    real rr = r*r;
    return rr*r/(rr*rr + a*a*x.z*x.z);
}
typedef struct { v4 dx; v4 dp; } RHS;
inline RHS rhs(v4 X, v4 P, real a) {
    v3 x=X.xyz, p=P.xyz;
    real r=radius(x,a), q=r*r+a*a, d=r*r*r*r+a*a*x.z*x.z;
    real H=pot(x,a,r);
    v3 l=null_l(x,a,r);
    real f=dot(l,p)-P.w;
    const v3 ez=(v3)(0,0,1);
    v3 dr=(r*x+(a*a*x.z/r)*ez)/(2*r*r-dot(x,x)+a*a);
    v3 dh=H*((3/r)*dr-(4*r*r*r*dr+(2*a*a*x.z)*ez)/d);
    v3 df=((p.x*x.x+p.y*x.y-2*r*(p.x*l.x+p.y*l.y))*dr+
           (v3)(r*p.x-a*p.y,a*p.x+r*p.y,0))/q + (p.z/r)*(ez-l.z*dr);
    RHS k;
    k.dx=(v4)(p-(2*H*f)*l, -P.w+2*H*f);
    k.dp=(v4)(f*f*dh+(2*H*f)*df, 0);
    return k;
}
inline v4 fromRow(__constant const real *row) {
    return (v4)(row[1],row[2],row[3],row[0]);
}
__kernel void trace(__constant const real *cam, __global const storage *dirs,
    __global storage *results, __global int *meta, real a, real sky, real past,
    real step, int max_steps) {
    size_t i=get_global_id(0);
    v3 dir=normalize((v3)(dirs[3*i], dirs[3*i+1], dirs[3*i+2]));
    v4 X=fromRow(cam);
    real t0=X.w;
    v4 K=-fromRow(cam+4)+dir.x*fromRow(cam+8)+dir.y*fromRow(cam+12)+dir.z*fromRow(cam+16);
    real r=radius(X.xyz,a), rplus=1+sqrt(1-a*a), cutoff=1-sqrt(1-a*a)+(real)0.12;
    v3 l=null_l(X.xyz,a,r);
    v4 P=(v4)(K.xyz,-K.w)+2*pot(X.xyz,a,r)*(K.w+dot(K.xyz,l))*(v4)(l,1);
    int status=4, count=0, guard=0;
    real lz=X.x*P.y-X.y*P.x;
    v3 src=(v3)(0);
    real shift=0;
    for (int n=0; n<max_steps; n++) {
        RHS A=rhs(X,P,a);
        real h=step*r/fmax(fmax(fabs(A.dx.w),length(A.dx.xyz)),(real)1e-30);
        RHS B=rhs(X+(h/2)*A.dx,P+(h/2)*A.dp,a);
        RHS C=rhs(X+(h/2)*B.dx,P+(h/2)*B.dp,a);
        RHS D=rhs(X+h*C.dx,P+h*C.dp,a);
        v4 last=X;
        X+=(h/6)*(A.dx+2*B.dx+2*C.dx+D.dx);
        P+=(h/6)*(A.dp+2*B.dp+2*C.dp+D.dp);
        r=radius(X.xyz,a);
        count=n+1;
        if (!all(isfinite(X)) || !all(isfinite(P)) || !isfinite(r) || !(X.w<last.w)) { status=5; break; }
        if (r>=sky && P.w>0) {
            v3 delta=X.xyz-last.xyz;
            real inv=1/(sky*sky+a*a);
            v3 invq=(v3)(inv,inv,1/(sky*sky));
            real aa=dot(delta*invq,delta), b=dot(last.xyz*invq,delta);
            real c=dot(last.xyz*invq,last.xyz)-1;
            real u=clamp(-c/(b+sqrt(fmax(b*b-aa*c,(real)0))),(real)0,(real)1);
            if (t0-(last.w+u*(X.w-last.w))<past) {
                v3 hit=last.xyz+u*delta;
                src=normalize(hit);
                shift=sqrt(1-2*pot(hit,a,sky))/P.w;
                status=isfinite(shift) ? 0 : 5;
                break;
            }
        }
        guard=(fabs(r-rplus)<(real)1e-4 && fmax(fmax(fabs(P.x),fabs(P.y)),fabs(P.z))>10000);
        if (r<=cutoff || guard) { status=2; break; }
        if (t0-X.w>=past) { status=3; break; }
    }
    results[6*i]=src.x; results[6*i+1]=src.y; results[6*i+2]=src.z;
    results[6*i+3]=shift;
    results[6*i+4]=fabs(dot(P,rhs(X,P,a).dx))/fmax(dot(P,P),(real)1e-30);
    results[6*i+5]=fabs(X.x*P.y-X.y*P.x-lz);
    meta[3*i]=status; meta[3*i+1]=count; meta[3*i+2]=guard;
}
