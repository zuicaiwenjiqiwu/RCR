inline float2 lookup(__global const float2 *v, float3 p, int n) {
    p = clamp(p,0.f,(float)(n-1));
    int3 q = min(convert_int3(p),n-2);
    float3 f = p-convert_float3(q);
    int a = (q.x*n+q.y)*n+q.z, b = a+n*n;
    float2 l = mix(mix(v[a],v[a+1],f.z),mix(v[a+n],v[a+n+1],f.z),f.y);
    float2 r = mix(mix(v[b],v[b+1],f.z),mix(v[b+n],v[b+n+1],f.z),f.y);
    return mix(l,r,f.x);
}

__kernel void project(__global const float2 *vol, __constant float *cam,
                      int n, int steps, __global float *out) {
    int col=get_global_id(0), row=get_global_id(1), size=get_global_size(0);
    float a=((row+.5f)/size-.5f)*cam[12], b=((col+.5f)/size-.5f)*cam[12];
    float3 start=(vload3(3,cam)+a*(float3)(cam[0],cam[3],cam[6])
                  +b*(float3)(cam[1],cam[4],cam[7]))/cam[13]-.5f;
    float3 ray=(float3)(cam[2],cam[5],cam[8]);
    float ds=2.8f/steps, trans=1.f;
    float3 rgb=0.f;
    for(int i=0;i<steps;i++){
        float3 p=start+((i+.5f-steps*.5f)*ds/cam[13])*ray;
        if(any(p<-.5f)||any(p>=n-.5f)) continue;
        float2 v=lookup(vol,p,n);
        if(v.x<=0.f && v.y<=0.f) continue;
        float tau=2.8f*v.x*ds, alpha=-expm1(-tau);
        float value=trans*ds*(tau>0.f ? alpha/tau : 1.f)*v.y;
        trans*=1.f-alpha;
        float w=clamp((v.x-.06f)/1.85f,0.f,1.f);
        rgb+=value*(float3)(.004f+.19f*w*w*w,.055f+.59f*pow(w,1.6f),1.f);
    }
    vstore3(rgb,row*size+col,out);
}
