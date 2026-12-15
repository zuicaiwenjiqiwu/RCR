// Research backend for the V1 and wide-window ADM candidates only.
// Orbit/transition sampling is performed by Python on exactly the RK4 time grid.
#if FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double R;
typedef double3 V;
#else
typedef float R;
typedef float3 V;
#endif

typedef struct { V x,q; R L; } State;
typedef struct { R m[16]; } Metric;

int metric(__global const R *p, V x, Metric *g) {
    for (int i=0; i<16; ++i) g->m[i]=(R)0;
    g->m[0]=-1; g->m[5]=g->m[10]=g->m[15]=1;
    int terms=0;
    for (int j=0; j<2; ++j, p+=8) {
        R mass=p[0], a=p[1];
        if (mass==0) continue;
        ++terms;
        V v=vload3(0,p+5), d=x-vload3(0,p+2);
        R ga=1/sqrt(1-dot(v,v)), c=ga*ga/(ga+1);
        V y=d+c*dot(d,v)*v;
        R b=dot(y,y)-a*a, r2=((R).5)*(b+hypot(b,2*a*y.z));
        if (!(r2>0)) return 0;
        R r=sqrt(r2), div=r2+a*a;
        V l=(V)((r*y.x+a*y.y)/div,(r*y.y-a*y.x)/div,y.z/r);
        R proj=dot(l,v);
        V u=l+(c*proj-ga)*v;
        R cov[4]={ga*(1-proj),u.x,u.y,u.z};
        R s=2*mass*r*r2/(r2*r2+a*a*y.z*y.z);
        for (int i=0; i<4; ++i)
            for (int k=0; k<4; ++k) g->m[4*i+k]+=s*cov[i]*cov[k];
    }
    // For two terms the caller computes g00 through ADM, leaving gamma and beta_i intact.
    return terms+1;
}

// Cholesky: the positive spatial block is I plus PSD Kerr-Schild terms.
typedef struct { R a,b,c,d,e,f; } Tri;
Tri factor(Metric g) {
    R a=sqrt(g.m[5]), b=g.m[9]/a, c=sqrt(g.m[10]-b*b);
    R d=g.m[13]/a, e=(g.m[14]-b*d)/c, f=sqrt(g.m[15]-d*d-e*e);
    return (Tri){a,b,c,d,e,f};
}
V solve(Tri t,V v) {
    R x=v.x/t.a, y=(v.y-t.b*x)/t.c, z=(v.z-t.d*x-t.e*y)/t.f;
    R w=z/t.f, u=(y-t.e*w)/t.c;
    return (V)((x-t.b*u-t.d*w)/t.a,u,w);
}
R adm00(Metric g, int kind, V shift, V beta) {
    return kind==3 ? dot(shift,beta)-1/(2+g.m[0]) : g.m[0];
}
void complete(Metric *g, int kind) {
    V beta=(V)(g->m[1],g->m[2],g->m[3]);
    if (kind==3) g->m[0]=adm00(*g,kind,solve(factor(*g),beta),beta);
}
R contracted(Metric g, R kt, V k) {
    V beta=(V)(g.m[1],g.m[2],g.m[3]);
    R g00=g.m[0];
    V spatial=(V)(dot((V)(g.m[5],g.m[6],g.m[7]),k),
                  dot((V)(g.m[9],g.m[10],g.m[11]),k),
                  dot((V)(g.m[13],g.m[14],g.m[15]),k));
    return kt*(kt*g00+2*dot(beta,k))+dot(k,spatial);
}
int energy(__global const R *p, State y, V *giq, V *shift, R *alpha, R *en) {
    Metric g;
    int kind=metric(p,y.x,&g);
    if (!kind) return 4;
    Tri l=factor(g);
    V beta=(V)(g.m[1],g.m[2],g.m[3]);
    *shift=solve(l,beta);
    R a2=kind==3 ? 1/(2+g.m[0]) : dot(beta,*shift)-g.m[0];
    *alpha=sqrt(a2); *giq=solve(l,y.q); *en=sqrt(dot(*giq,y.q));
    return *alpha>0 && *en>0 && isfinite(*alpha) && isfinite(*en) ? 0 : 4;
}
#if ANALYTIC
int derivative(__global const R *p, State y,R h,State *dy);
#else
int derivative(__global const R *p, State y,R h,State *dy) {
    V giq,shift; R alpha,n;
    int code=energy(p,y,&giq,&shift,&alpha,&n);
    if (code) return code;
    R kt=n/alpha;
    V k=giq-shift*kt, F=(V)(0,0,0);
    for (int i=0;i<3;++i) {
        V d=(V)(0,0,0); d[i]=h;
        Metric a,b;
        int ka=metric(p,y.x+d,&a), kb=metric(p,y.x-d,&b);
        if (!ka || !kb) return 4;
        complete(&a,ka); complete(&b,kb);
        for (int j=0;j<16;++j) a.m[j]-=b.m[j];
        F[i]=contracted(a,kt,k)/(4*h*kt);
    }
    R longitudinal=dot(y.q,F);
    // Match CPU projection: normalize only at accepted nodes and sphere output.
    *dy=(State){k/kt,F-y.q*longitudinal,longitudinal};
    return all(isfinite(dy->x)) && all(isfinite(dy->q)) && isfinite(dy->L) ? 0 : 6;
}
#endif
#if MIXED
typedef float OutputReal;
#else
typedef R OutputReal;
#endif
State advance(State y, State dy,R dt) {
    return (State){y.x+dt*dy.x,y.q+dt*dy.q,y.L+dt*dy.L};
}
State unit(State y) {
    y.q/=length(y.q);
    return y;
}
__kernel void trace(__global const R *table,__global const R *input,
                    __global OutputReal *output,__global int *status,int steps,
                    int domain_limited,R dt,R h,R rad) {
    size_t i=get_global_id(0);
    __global const R *in=input+7*i;
    __global OutputReal *out=output+10*i;
    State y={vload3(0,in),vload3(0,in+3),in[6]}, a,b,c,d;
    int tag=0; R elapsed=0, en=0, alpha=0; V giq,shift;
    int j=0; R drift=0;
    for (;j<steps;++j) {
        __global const R *p=table+32*j;
        if ((tag=derivative(p,y,h,&a)) ||
            (tag=derivative(p+16,advance(y,a,-dt/2),h,&b)) ||
            (tag=derivative(p+16,advance(y,b,-dt/2),h,&c)) ||
            (tag=derivative(p+32,advance(y,c,-dt),h,&d))) break;
        State k={a.x+2*b.x+2*c.x+d.x,a.q+2*b.q+2*c.q+d.q,a.L+2*b.L+2*c.L+d.L};
        State z=advance(y,k,-dt/6);
        R qnorm=length(z.q);
        if (!all(isfinite(z.x)) || !(qnorm>0) || !isfinite(qnorm) || !isfinite(z.L)) {tag=6; break;}
        drift=fmax(drift,fabs(qnorm-1));
        z=unit(z);
        R fraction=1;
        if (dot(z.x,z.x)>=rad*rad) {
            V dx=z.x-y.x;
            R v=dot(dx,y.x), gap=rad*rad-dot(y.x,y.x);
            fraction=gap/(sqrt(v*v+gap*dot(dx,dx))+v);
            z=(State){mix(y.x,z.x,fraction),normalize(mix(y.q,z.q,fraction)),mix(y.L,z.L,fraction)};
            tag=1;
        }
        y=z;
        elapsed=(j+fraction)*dt;
        if (tag) break;
    }
    if (!tag && domain_limited) tag=5;
    // Sphere-end energy recomputed at the exact interpolated x,t on the host.
    // Unescaped energy evaluated here at the last accepted grid node.
    if (tag!=1 && !energy(table+32*j,y,&giq,&shift,&alpha,&en)) out[8]=y.L+log(en);
    else out[8]=(R)NAN;
#if MIXED
    vstore3(convert_float3(y.x),0,out); vstore3(convert_float3(y.q),0,out+3);
#else
    vstore3(y.x,0,out); vstore3(y.q,0,out+3);
#endif
    out[6]=y.L; out[7]=elapsed; out[9]=drift;
    status[i]=tag;
}
