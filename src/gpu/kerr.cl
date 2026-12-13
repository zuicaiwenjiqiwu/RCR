// RCR null rays in ingoing Kerr coordinates. Slots in P are packed by gpu-plan.js.
#ifdef DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double R;
typedef double3 V;
typedef double4 W;
#else
typedef float R;
typedef float3 V;
typedef float4 W;
#endif
#define PI ((R)3.14159265358979323846)
typedef struct { R u,p,psi; V x,v; } State;
typedef struct { R a,E,L,Q,K,A,scale; } Constants;
typedef struct { W data,aux; } Hit; // xyz: unit sky direction or (r,psi,0); w: 0 shadow,1 sky,2 disk,-1 error

inline R sq(R x){return x*x;}
inline State rhs(Constants c,State y){
    R u=y.u,p=y.p,z=y.x.y,uu=u*u;
    R P=c.E+c.a*(c.a*c.E-c.L)*uu;
    R H=P*p>0 ? c.K*uu/(P+p) : (P-p)/(1-2*u+c.a*c.a*uu);
    R f=-(dot(y.v,y.v)+c.A*z*z);
    State d={p,(c.A-c.L*c.L-c.Q)*u+3*c.K*uu-2*c.a*c.a*c.Q*uu*u,
             c.a*(H-c.E),y.v,f*y.x};
    d.v.y+=c.A*z;
    return d;
}
inline State add(State y,R h,State d){
    State z={y.u+h*d.u,y.p+h*d.p,y.psi+h*d.psi,y.x+h*d.x,y.v+h*d.v};
    return z;
}
inline State advance(Constants c,State y,R h){
    State a=rhs(c,y),b=rhs(c,add(y,h/2,a)),d=rhs(c,add(y,h/2,b)),e=rhs(c,add(y,h,d));
    State s=add(add(add(a,2,b),2,d),1,e);
    return add(y,h/6,s);
}
inline R defect(Constants c,State y){
    R u=y.u,p=y.p;
    R radial=sq(c.E+c.a*(c.a*c.E-c.L)*u*u)-(1-2*u+c.a*c.a*u*u)*c.K*u*u;
    R a=fabs(p*p-radial)/(1+p*p);
    R b=fabs(dot(y.x,y.x)-1);
    R d=fabs(y.x.z*y.v.x-y.x.x*y.v.z-c.L)/(1+fabs(c.L));
    R e=fabs(dot(y.v,y.v)-c.L*c.L-c.A*y.x.y*y.x.y-c.Q)/(1+c.scale*c.scale);
    return fmax(fmax(a,b),fmax(d,e));
}
inline V ray(__constant R* P,R x,R y,int w,int h,int pano){
    if(pano){
        R az=PI*(1-2*(x+.5)/w),th=PI*(y+.5)/h;
        return (V)(-sin(th)*sin(az),-cos(th),sin(th)*cos(az));
    }
    V v=normalize((V)(-1,(y-(h-1)*.5)*P[16],(x-(w-1)*.5)*P[16]));
    V q=vload3(0,P+17);
    V t=2*cross(q,v);
    return v+P[20]*t+cross(q,t);
}
inline Hit trace(__constant R* P,V dir,R step,int limit){
    W localRay=(W)(-1,dir);
    R E=dot(vload4(0,P),localRay),L=dot(vload4(1,P),localRay);
    R p=dot(vload4(2,P),localRay),B=dot(vload4(3,P),localRay);
    R a=P[21],z=P[23],b=P[24],l=L/b,inner=P[27],outer=P[28];
    R A=a*a*E*E,Q=B*B+z*z*(l*l-A),K=Q+sq(L-a*E);
    R scale=fmax((R)1,sqrt(fmax((R)0,K))+fabs(a*E)),h=step/scale;
    Constants c={a,E,L,Q,K,A,scale};
    State y={P[22],p,P[25],(V)(0,fabs(z)<1e-14?0:z,b),(V)(l,-b*B,z*B)};
    int plane=y.x.y==0 && y.v.y==0;
    Hit result={(W)(0,0,0,-1),(W)(E,L,0,0)};
    for(int n=1;n<=limit;n++){
        State next=advance(c,y,h);
        if(outer>0 && (y.x.y*next.x.y<0 || (next.x.y==0 && y.x.y!=0) ||
            (plane && ((y.u<1/outer && next.u>=1/outer)||(y.u>1/inner && next.u<=1/inner))))){
            R target=plane?(y.u<1/outer?1/outer:1/inner):0;
            R t=plane?(target-y.u)/(next.u-y.u):y.x.y/(y.x.y-next.x.y);
            State hit;
            for(int j=0;j<3;j++){
                hit=advance(c,y,h*t);
                R slope=(plane?hit.p:hit.v.y)*h;
                if(slope==0)break;
                t=clamp(t-((plane?hit.u:hit.x.y)-target)/slope,(R)0,(R)1);
            }
            R r=plane?1/target:1/hit.u;
            if(r>=inner && r<=outer){
                R err=defect(c,hit);
                if(err<.002 && isfinite(hit.psi)){
                    result.data=(W)(r,hit.psi+atan2(hit.x.x,hit.x.z),0,2);
                    result.aux.z=err;
                }
                return result;
            }
        }
        if(next.u>=P[26] || next.u<=0){
            int sky=next.u<=0;
            if(sky){
                R t=y.u/(y.u-next.u);
                next=advance(c,y,h*t);
                t-=next.u/(h*next.p);
                next=advance(c,y,h*t);
            }
            R err=defect(c,next);
            if(!(err<.002))return result;
            result.aux.z=err;
            if(!sky)result.data=(W)(0);
            else if(E<0 && isfinite(next.psi)){
                R co=cos(next.psi),si=sin(next.psi);
                V v=next.x;
                result.data=(W)(normalize((V)(v.x*co+v.z*si,v.y,v.z*co-v.x*si)),1);
            }
            return result;
        }
        if(!isfinite(next.u+next.psi))break;
        y=next;
    }
    return result;
}
inline Hit shoot(__constant R* P,V d){
    Hit hit=trace(P,d,P[29],1800);
    if(hit.data.w<0){
        hit=trace(P,d,P[29]*.5,5000);
        hit.aux.w=1;
    }
    return hit;
}
__kernel void primary(__constant R* P,int w,int h,int pano,__global Hit* hits){
    int i=get_global_id(0);
    if(i<w*h)hits[i]=shoot(P,ray(P,i%w,i/w,w,h,pano));
}
