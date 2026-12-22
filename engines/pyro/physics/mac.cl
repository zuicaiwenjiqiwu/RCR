// MAC grids use padded (N+1)^3 storage, cell pressure is compact.
#define D (N+1)
#define X (D*D)
#define Y D
#define T (N*N*N)
#define XYZ int z=get_global_id(0),y=get_global_id(1),x=get_global_id(2),i=x*X+y*Y+z
#define G __global
#define F G float*
#define C G const float*
#define PI 3.14159265358979323846f

// Real DCT-II, inverse II, and self-adjoint IV via one N-point complex FFT.
// Reorder even samples forward and odd samples backward.
inline float2 rotate_complex(float2 v,float a){
    float c=native_cos(a),s=native_sin(a);
    return (float2)(c*v.x-s*v.y,s*v.x+c*v.y);
}
__kernel void cosine(F p,int mode){
    __local float2 work[N];
    int k=get_local_id(0), b=get_group_id(0)*N;
    int j=k<N/2?2*k:2*N-1-2*k;
    float2 v;
    if(mode==1){
        v=rotate_complex((float2)(p[b+k],k ? -p[b+N-k] : 0.f),PI*k/(2*N));
        v.y=-v.y;
    }else{
        v=(float2)(p[b+j],0.f);
        if(mode==2) v=rotate_complex(k<N/2?v:-v,-PI*k/N);
    }
    int r=0;
    #pragma unroll
    for(int m=1;m<N;m*=2) r=2*r+((k&m)!=0);
    work[r]=v;
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for(int h=1;h<N;h*=2){
        int l=k&~h;
        float2 a=work[l],d=work[l+h];
        float2 q=rotate_complex(d,-PI*(k&(h-1))/h);
        barrier(CLK_LOCAL_MEM_FENCE);
        work[k]=k&h?a-q:a+q;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(mode==1) p[b+j]=work[k].x/N;
    else p[b+k]=rotate_complex(work[k],-PI*(k+(mode==2?.5f:0.f))/(2*N)).x;
}
__kernel void swap_axis(C a,F b,int axis){
    __local float tile[16][17];
    int l=get_local_id(0),m=get_local_id(1);
    int u=get_group_id(0)*16,v=get_group_id(1)*16;
    int stride=axis==0?N*N:N;
    int base=get_global_id(2)*(axis==0?N:N*N);
    tile[m][l]=a[base+(v+m)*stride+u+l];
    barrier(CLK_LOCAL_MEM_FENCE);
    b[base+(u+m)*stride+v+l]=tile[l][m];
}
__kernel void solve(F p,C inv){
    int k=get_global_id(0);
    p[k]*=inv[k];
}

inline float interp(C a,float3 q,int3 lim,float *lo,float *hi){
    q=clamp(q,(float3)(0),convert_float3(lim));
    int3 j=min(convert_int3(q),lim-1);
    int b=j.x*X+j.y*Y+j.z;
    float3 f=q-convert_float3(j);
    float4 s=(float4)(a[b],a[b+Y],a[b+X],a[b+X+Y]);
    float4 t=(float4)(a[b+1],a[b+Y+1],a[b+X+1],a[b+X+Y+1]);
    float4 mn=min(s,t),mx=max(s,t);
    *lo=min(min(mn.x,mn.y),min(mn.z,mn.w));
    *hi=max(max(mx.x,mx.y),max(mx.z,mx.w));
    float4 h=mix(s,t,f.z);
    return mix(mix(h.x,h.y,f.y),mix(h.z,h.w,f.y),f.x);
}
inline float back(C a,float3 q,int3 lim){
    float lo,hi;
    return interp(a,q,lim,&lo,&hi);
}
__kernel void trace(C a,C u,C v,C w,F pred,F out,float scale,int axis,int correct){
    XYZ;
    int3 j=(int3)(x,y,z),lim=(int3)(N-1)+(int3)(axis==0,axis==1,axis==2);
    if(any(j>lim))return;
    float3 q=convert_float3(j);
    float3 pos=q-.5f*convert_float3(lim-(N-1));
    float3 vel=(float3)(
        axis==0?u[i]:back(u,pos+(float3)(.5f,0,0),(int3)(N,N-1,N-1)),
        axis==1?v[i]:back(v,pos+(float3)(0,.5f,0),(int3)(N-1,N,N-1)),
        axis==2?w[i]:back(w,pos+(float3)(0,0,.5f),(int3)(N-1,N-1,N)));
    float3 d=vel*scale;
    if(!correct){
        pred[i]=(axis<0 && q.z-d.z>N-.5f)?0.f:back(a,q-d,lim);
    }else{
        float val=pred[i];
        if(all(q>=fabs(d))&&all(q<convert_float3(lim)-fabs(d))){
            float lo,hi;
            interp(a,q-d,lim,&lo,&hi);
            val=clamp(val+.5f*(a[i]-back(pred,q+d,lim)),lo,hi);
        }
        out[i]=val;
    }
}

inline void addf(volatile G float *v,float a){
    volatile G uint *p=(volatile G uint *)v;
    uint old=*p,prior;
    do{prior=old;old=atomic_cmpxchg(p,prior,as_uint(as_float(prior)+a));}while(old!=prior);
}
__kernel void splat(G const float4 *src,G const float4 *mom,G float4 *grid,int n,float invh){
    int k=get_global_id(0);
    float3 p=src[k].xyz*invh-.5f;
    int3 j=convert_int3(floor(p));
    float3 f=p-convert_float3(j);
    for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
        int3 m=j+(int3)(a,b,c);
        if(any(m<0)||any(m>=n))continue;
        float4 q=mom[k]*(a?f.x:1-f.x)*(b?f.y:1-f.y)*(c?f.z:1-f.z);
        G float4 *dst=grid+(m.x*n+m.y)*n+m.z;
        for(int l=0;l<4;l++)addf((F)dst+l,q[l]);
    }
}
__kernel void smooth32(G const float4 *a,G float4 *b,int stride){
    int i=get_global_id(0),m=(i/stride)%32;
    float4 s=0;
    for(int j=-3;j<=3;j++)if(m+j>=0&&m+j<32)
        s+=a[i+j*stride]*(.39905028f*native_exp(-.5f*j*j));
    b[i]=s*(stride==1024?450.f:1.f);
}
inline float4 guide(G const float4 *g,float3 p){
    p=clamp(p*32.f/N-.5f,0.f,31.f);
    int3 j=min(convert_int3(p),30);
    int i=(j.x*32+j.y)*32+j.z;
    float3 f=p-convert_float3(j);
    float4 a=mix(mix(g[i],g[i+1],f.z),mix(g[i+32],g[i+33],f.z),f.y);
    i+=1024;
    return mix(a,mix(mix(g[i],g[i+1],f.z),mix(g[i+32],g[i+33],f.z),f.y),f.x);
}
__kernel void burn(F fuel,F heat,G const float4 *src,float amount,float dt){
    XYZ;
    float f=fuel[i]+amount*src[(x*N+y)*N+z].w;
    float b=f*(-expm1(-dt*9.f));
    fuel[i]=f-b;
    heat[i]=heat[i]*exp(-4.8f*dt)+b;
}
__kernel void force(F u,F v,F w,C heat,G const float4 *src,G const float4 *g,
                    float dt,float factor,float guidance){
    XYZ;
    int id=(x*N+y)*N+z;
    float3 p=(float3)(x,y,z)+.5f;
    float4 s=src[id];
    float3 t=(float3)(u[i],v[i],w[i]);
    #pragma unroll
    for(int l=0;l<3;l++){
        if((l==0?x:l==1?y:z)==0){t[l]=0;continue;}
        float4 m=s+src[id-(l==0?N*N:l==1?N:1)];
        if(m.w>1.e-14f)t[l]+=-expm1(-dt/.045f*min(1.f,m.w*factor))*(m[l]/m.w-t[l]);
        float3 q=p;q[l]-=.5f;
        float4 h=guide(g,q);
        if(h.w>1.e-5f)t[l]+=-expm1(-dt*guidance*min(1.f,h.w))*(h[l]/h.w-t[l]);
    }
    u[i]=t.x;v[i]=t.y;w[i]=t.z+(z?4*dt*(heat[i]+heat[i-1]):0.f);
    if(z==N-1){
        p.z=N;
        float4 h=guide(g,p);
        if(h.w>1.e-5f)w[i+1]+=-expm1(-dt*guidance*min(1.f,h.w))*(h.z/h.w-w[i+1]);
    }
}
__kernel void curl(C u,C v,C w,G float4 *a,float factor){
    XYZ;
    if(min(x,min(y,z))<1||max(x,max(y,z))>=N-1){a[i]=0;return;}
    #define DER(f,s,h) (f[i+h]+f[i+h+s]-f[i-h]-f[i-h+s])
    float3 c=factor*(float3)(DER(w,1,Y)-DER(v,Y,1),DER(u,X,1)-DER(w,1,X),DER(v,Y,X)-DER(u,X,Y));
    a[i]=(float4)(c,length(c));
}
__kernel void impulse(G const float4 *a,G float4 *b,float factor){
    XYZ;
    if(min(x,min(y,z))<2||max(x,max(y,z))>=N-2){b[i]=0;return;}
    float3 d=(float3)(a[i+X].w-a[i-X].w,a[i+Y].w-a[i-Y].w,a[i+1].w-a[i-1].w);
    b[i]=(float4)(cross(d,a[i].xyz)*(factor/max(1.e-12f,length(d))),0);
}
__kernel void apply_force(F u,F v,F w,G const float4 *a){
    XYZ;
    if(x)u[i]+=.5f*(a[i].x+a[i-X].x);
    if(y)v[i]+=.5f*(a[i].y+a[i-Y].y);
    if(z)w[i]+=.5f*(a[i].z+a[i-1].z);
}
__kernel void divergence(C u,C v,C w,F rhs,G uint *metrics,int post){
    XYZ;
    float div=u[i+X]-u[i]+v[i+Y]-v[i]+w[i+1]-w[i];
    rhs[(x*N+y)*N+z]=div;
    float speed=max(fabs(u[i]),max(fabs(v[i]),fabs(w[i])));
    if(z==N-1)speed=max(speed,fabs(w[i+1]));
    if(!isfinite(div))atomic_or(metrics+3,1u);
    __local uint a,b;
    if(!get_local_id(0)){a=0;b=0;}
    barrier(CLK_LOCAL_MEM_FENCE);
    atomic_max(&a,as_uint(fabs(div)));
    if(post)atomic_max(&b,as_uint(speed));
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!get_local_id(0)){
        atomic_max(metrics+post,a);
        if(post)atomic_max(metrics+2,b);
    }
}
__kernel void gradient(F u,F v,F w,C p){
    XYZ;
    int k=(x*N+y)*N+z;
    if(x)u[i]-=p[k]-p[k-N*N];
    if(y)v[i]-=p[k]-p[k-N];
    if(z)w[i]-=p[k]-p[k-1];
    if(z==N-1)w[i+1]+=2*p[k];
}
