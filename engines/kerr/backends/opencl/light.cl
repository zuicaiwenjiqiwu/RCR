// Mirror render.js. Retain integer hash wraparound and log-radiance interpolation.
inline R hash3(int x,int y,int z){
    uint n=(uint)x*374761393u+(uint)y*668265263u+(uint)z*1274126177u;
    n=(n^(n>>13))*1274126177u;
    return (R)(n^(n>>16))/(R)4294967296.0;
}
inline R smooth(R t){return t*t*(3-2*t);}
inline R sliceNoise(int i,int j,int k,R u,R v){
    return mix(mix(hash3(i,j,k),hash3(i+1,j,k),u),mix(hash3(i,j+1,k),hash3(i+1,j+1,k),u),v);
}
inline R noise3(R x,R y,R z){
    int i=(int)floor(x),j=(int)floor(y),k=(int)floor(z);
    R u=smooth(x-i),v=smooth(y-j);
    return mix(sliceNoise(i,j,k,u,v),sliceNoise(i,j,k+1,u,v),smooth(z-k));
}
inline V blackbody(__global const R* lut,R T){
    if(T<100)return (V)(0);
    if(!(T<=1e6))return (V)(NAN);
    R p=256*log2(T/6500)+1600;
    int i=(int)floor(p);
    R t=p-i;
    V a=vload3(i,lut), b=vload3(i+1,lut),rgb;
    for(int c=0;c<3;c++)
        rgb[c]=a[c]>0 && b[c]>0 ? a[c]*pow(b[c]/a[c],t):mix(a[c],b[c],t);
    return rgb;
}
inline V shade(Hit hit,__constant R* P,__global const R* lut,R span){
    R E=hit.aux.x,L=hit.aux.y;
    if(hit.data.w==1){
        V dir=hit.data.xyz;
        R dust=0;
        for(int f=5;f<=160;f*=2)
            dust+=(noise3(f*dir.x,f*dir.y,f*dir.z)-.5)*sqrt((R)5/f);
        R b=3.8*(dir.y+.38*dir.x-.12*dir.z)+.41*dust;
        R gas=exp(-b*b+2.5*dust)*.012,star=0;
        for(int j=0;j<3;j++){
            int f=j==0?16:(j==1?42:88);
            V v=dir*f,c=floor(v+(R).5);
            R h=hash3((int)c.x,(int)c.y,(int)c.z);
            if(h<.74)continue;
            R variance=.004+fmin((R).018,sq(f*span)/12);
            star+=exp(-.5*dot(v-c,v-c)/variance)*.004/variance*pown(h,23)*24/f;
        }
        return blackbody(lut,-7400/E)*(star+(V)(.001,.002,.004)+gas*(V)(.63,.88,1));
    }
    if(hit.data.w==2){
        R r=hit.data.x,a=P[21],r32=r*sqrt(r),omega=1/(r32+a);
        R uT=(1+a/r32)/sqrt(1-3/r+2*a/r32),g=1/(uT*(-E+omega*L));
        R x=P[27]/r;
        R temp=P[30]*sqrt(sqrt(x*x*x*(1-sqrt(x))*7*pown((R)49/36,3)));
        R phase=hit.data.y+1.8*log(r),cx=cos(phase),cy=sin(phase);
        R ripple=.30+.64*noise3(3*r,cx*3,cy*3)+.52*noise3(13*r,cx*5,cy*5);
        return blackbody(lut,temp*g)*ripple*smooth(fmin((R)1,(P[28]-r)*.55))*P[31];
    }
    return hit.data.w==0?(V)(0):(V)(1,0,1);
}
__kernel void lighting(__constant R* P,__global const R* lut,int count,
                       __global const Hit* hits,__global W* pilot){
    int i=get_global_id(0);
    if(i<count){
        V v=shade(hits[i],P,lut,0);
        pilot[i]=(W)(v,dot(v,(V)(.2126,.7152,.0722)));
    }
}
inline R beam(int i,int w,int h,__global const Hit* hits,__global const W* pilot){
    int x=i%w,y=i/w,edge=0;
    int adj[4]={x?i-1:-1,x+1<w?i+1:-1,y?i-w:-1,y+1<h?i+w:-1};
    V d[2]={(V)(0),(V)(0)};
    int count[2]={0,0};
    W a=hits[i].data;
    R lum=pilot[i].w;
    for(int k=0;k<4;k++){
        int j=adj[k];
        if(j<0)continue;
        W b=hits[j].data;
        if(a.w!=b.w){edge=1;continue;}
        R other=pilot[j].w;
        if(fabs(lum-other)>.005+.35*fmax(lum,other))edge=1;
        if(a.w!=1)continue;
        R c=dot(a.xyz,b.xyz);
        if(c<.995)edge=1;
        V off=b.xyz-c*a.xyz;
        R s=length(off);
        if(s>=1e-14)d[k/2]+=(k%2?1:-1)*off*(atan2(s,c)/s);
        count[k/2]++;
    }
    for(int k=0;k<2;k++)if(count[k]==2)d[k]*=(R).5;
    R xx=dot(d[0],d[0]),yy=dot(d[1],d[1]),xy=dot(d[0],d[1]);
    R gap=hypot(xx-yy,2*xy),major=sqrt((xx+yy+gap)/2);
    R minor=sqrt(fmax((R)0,(xx+yy-gap)/2));
    if(major>.04 || (count[0] && count[1] && major>.006 && major>5*minor))edge=1;
    return edge?major:-1;
}
// One counter block per dispatch: shadow, sky, disk, failed, retries, refined.
inline void recordHit(__global uint* stats,Hit hit){
    atomic_inc(stats+(hit.data.w<0?3:(int)hit.data.w));
    if(hit.aux.w)atomic_inc(stats+4);
}
__kernel void resolve(__constant R* P,__global const R* lut,int w,int h,int pano,int side,
                      __global const Hit* hits,__global const W* pilot,
                      __global float* rgb,__global uint* stats){
    int i=get_global_id(0);
    if(i>=w*h)return;
    recordHit(stats,hits[i]);
    R span=side>1?beam(i,w,h,hits,pilot):-1;
    V v=pilot[i].xyz;
    if(span>=0){
        atomic_inc(stats+5);
        v=(V)(0);
        for(int j=0;j<side;j++)for(int k=0;k<side;k++){
            V d=ray(P,i%w+(k+.5)/side-.5,i/w+(j+.5)/side-.5,w,h,pano);
            Hit hit=shoot(P,d);
            recordHit(stats,hit);
            v+=shade(hit,P,lut,span/side);
        }
        v/=side*side;
    }
    vstore3(convert_float3(v),i,rgb);
}
