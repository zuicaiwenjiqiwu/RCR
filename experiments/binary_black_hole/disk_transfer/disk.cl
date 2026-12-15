// Append to the E33 FP64 program. Modifies no reference paths.
// Relative bolometric radiance in a prescribed, optically thin gas.
R cubesmooth(R a) {
    R z=clamp(a,(R)0,(R)1);
    return z*z*(3-2*z);
}
typedef struct { V rgb; R weighted_g; R mini1,mini2,outer; } Light;
R gas_increment(__global const R *p,State y,R dt,V center,R mass,R inner,R outer,
                R weight,R aspect,R phase,Light *light,int component) {
    if (!(outer>inner) || weight<=0) return 0;
    V d=y.x-center;
    R r=hypot(d.x,d.y), height=aspect*r;
    if (!(r>inner && r<outer) || fabs(d.z)>4*height) return 0;
    R width=outer-inner, u=(r-inner)/width;
    R taper=cubesmooth(u/.12)*cubesmooth((1-u)/.32);
    R z=d.z/height;
    R phi=atan2(d.y,d.x);
    R strands=.79+.13*cos(3*phi+10*log(r/inner)-phase)+.08*cos(7*phi-19*log(r/inner)+phase);
#if DISK_LEVEL
    // Advected harmonics: integer winding, no branch seam or per-frame noise.
    R a=phi-.65*phase, b=log(r/inner);
    strands=.81+.105*cos(3*a+10*b)+.06*cos(7*a-19*b+.24*phase)
             +.025*cos(13*a+31*b-.35*phase);
#if SMOOTH_DISK
    strands=.81;  // azimuthal mean of the same film prescription
#endif
    taper*=cubesmooth((4-fabs(z))/.5);
#endif
    R j=weight*taper*exp(-.5*z*z)*pown(inner/r,2)*strands;
    Metric g;
    int kind=metric(p,y.x,&g);
    if (!kind) return -1;
    Tri l=factor(g);
    V beta=(V)(g.m[1],g.m[2],g.m[3]), shift=solve(l,beta);
    R alpha=sqrt(kind==3 ? 1/(2+g.m[0]) : dot(beta,shift)-g.m[0]);
    R en=sqrt(dot(y.q,solve(l,y.q)));
    V tangent=(V)(-d.y/r,d.x/r,0);
    R len2=tangent.x*tangent.x*g.m[5]+2*tangent.x*tangent.y*g.m[6]+tangent.y*tangent.y*g.m[10];
    R speed=.72*sqrt(mass/(r+mass));
    V velocity=tangent*(speed/sqrt(len2));
    R factor_e=(1-dot(velocity,y.q)/en)/sqrt(1-speed*speed);
    if (!(factor_e>0 && alpha>0 && en>0 && speed<.5)) return -1;
    R gobs=exp(-y.L)/(en*factor_e);
#if NO_G4
    R f=j*alpha*factor_e*dt;  // emitted proxy on the same path (not an observable)
#else
    R f=pown(gobs,4)*j*alpha*factor_e*dt;
#endif
    if (!(isfinite(f) && isfinite(gobs))) return -1;
    // Artistic color temperature only. Keep red channel = bolometric transfer.
    V rgb=(V)(1., .058+.52*pown(1-u,2), .005+.175*pown(1-u,4));
    light->rgb+=f*rgb;
    light->weighted_g+=f*gobs;
    if (component==0) light->mini1+=f;
    else if(component==1) light->mini2+=f;
    else light->outer+=f;
    return f;
}

// Launch E33 in fixed FP64. Table p is at RK4 half-steps. Domain validated by host.
__kernel void disk_trace(__global const R *table,__global const R *matter,__global const R *input,
                         __global R *output,__global int *status,int steps,
                         R dt, R rad, R time, R tc, R remnant, int split) {
    size_t i=get_global_id(0);
    __global const R *in=input+7*i;
    __global R *out=output+18*i;
    State y={vload3(0,in),vload3(0,in+3),in[6]}, a,b,c,d;
    int tag=0;
    R elapsed=0, en=0, alpha=0; V giq,shift;
    Light light={(V)(0,0,0),0,0,0,0};
    R late=0,checkpoint=0,checkpoint_log=(R)NAN;
    R peakDrift=0, late_gmax=0;
    int j=0;
    for (;j<steps;++j) {
        __global const R *p=table+32*j;
        if ((tag=derivative(p,y,1.e-4,&a)) ||
            (tag=derivative(p+16,advance(y,a,-dt/2),1.e-4,&b)) ||
            (tag=derivative(p+16,advance(y,b,-dt/2),1.e-4,&c)) ||
            (tag=derivative(p+32,advance(y,c,-dt),1.e-4,&d))) break;
        State k={a.x+2*b.x+2*c.x+d.x,a.q+2*b.q+2*c.q+d.q,a.L+2*b.L+2*c.L+d.L};
        State z=advance(y,k,-dt/6);
        R qnorm=length(z.q);
        if (!all(isfinite(z.x)) || !(qnorm>0) || !isfinite(qnorm) || !isfinite(z.L)) {tag=6; break;}
        peakDrift=fmax(peakDrift,fabs(qnorm-1));
        z=unit(z);
        R fraction=1;
        if (dot(z.x,z.x)>=rad*rad) {
            V dx=z.x-y.x;
            R v=dot(dx,y.x), gap=rad*rad-dot(y.x,y.x);
            fraction=gap/(sqrt(v*v+gap*dot(dx,dx))+v);
            z=(State){mix(y.x,z.x,fraction),normalize(mix(y.q,z.q,fraction)),mix(y.L,z.L,fraction)};
            tag=1;
        }
        __global const R *m=p+16;
        __global const R *em=matter+32*j+16;
        int count=1;
#if DISK_LEVEL > 1
        // Detect the thin common annulus *before* sampling it. The two moving
        // mini-disks need a separate local test, including center displacement.
        R pad=2*dt;
        R r0=length(y.x.xy);
        R sep0=length(vload3(0,em+2)-vload3(0,em+10));
        R w0=cubesmooth((time-(j+.5)*dt-(tc-29.))/28.);
        R ri0=(1-w0)*fmax(4.3,1.1*sep0)+w0*3.1*remnant;
        if (fabs(y.x.z)<.292*(r0+pad)+pad && r0+pad>=ri0 && r0-pad<=9.65)
            count=9.65-ri0<1. ? DISK_LEVEL : DISK_LEVEL/4;
        if (w0<1 && em[8]>0) {
            for (int l=0;l<2;++l) {
                R r=length(y.x.xy-vload3(0,em+8*l+2).xy);
                R mass=em[8*l], edge=fmin(6.9*mass,.42*sep0);
                if (r+pad>=2.55*mass && r-pad<=edge && fabs(y.x.z)<.356*(r+pad)+pad)
                    count=max(count,edge-2.55*mass<.45 ? DISK_LEVEL : DISK_LEVEL/2);
            }
        }
#endif
        for (int part=0;part<count;++part) {
            R f=(part+.5)/count;
            State mid=unit(advance(y,b,-dt/2));
#if DISK_LEVEL > 1
            if (count>1) {
                // Quadratic dense extension through the accepted RK endpoints
                // and the stored stage. Metric source table frozen at midpoint.
                R u=4*f*(1-f);
                mid=unit((State){mix(y.x,z.x,f)+u*(mid.x-.5*(y.x+z.x)),
                                 mix(y.q,z.q,f)+u*(mid.q-.5*(y.q+z.q)),
                                 mix(y.L,z.L,f)+u*(mid.L-.5*(y.L+z.L))});
            }
#endif
            R t=time-(j+f)*dt, phase=t*.071;
            V centers[2];
            for (int l=0;l<2;++l) {
                __global const R *src=em+8*l+2;
                centers[l]=vload3(0,src);
#if DISK_LEVEL > 1
                centers[l]+=(f-.5)*(vload3(0,src+16)-vload3(0,src-16));
#endif
            }
            R sep=length(centers[0]-centers[1]);
            R trans=cubesmooth((t-(tc-29.))/28.);
            R sum=0;
            if (em[8]>0) {
                for (int l=0;l<2;++l) {
                    R mass=em[8*l],ri=2.55*mass,ro=fmin(6.9*mass,.42*sep);
                    R weight=(1-trans)*cubesmooth((ro-ri)/(.55*mass));
                    R inc=gas_increment(m,mid,dt/count,centers[l],mass,ri,ro,weight,.089,phase+l,&light,l);
                    if (inc<0) {tag=6; break;}
                    sum+=inc;
                }
            }
            if (tag==6) break;
            R inner=(1-trans)*fmax(4.3,1.1*sep)+trans*3.1*remnant;
            R strength=.012+.34*trans;
#if DISK_LEVEL
            // Birth/death of a vanishingly thin annulus must be continuous.
            strength=.065*cubesmooth((9.65-inner)/.35);
#endif
            R inc=gas_increment(m,mid,dt/count,(V)(0,0,0),remnant,inner,9.65,strength,
                                .073,phase,&light,2);
            if (inc<0) {tag=6; break;}
            sum+=inc;
            if (j>=split) {
                late+=sum;
                if (energy(m,mid,&giq,&shift,&alpha,&en)) {tag=4; break;}
                late_gmax=fmax(late_gmax,exp(-mid.L)/en);
            }
        }
        if (tag>=4) break;
        y=z;
        elapsed=(j+fraction)*dt;
        if (j+1==split && !tag) {
            checkpoint=light.rgb.x;
            if (energy(p+32,y,&giq,&shift,&alpha,&en)) {tag=4; break;}
            checkpoint_log=y.L+log(en);
        }
        if (tag) break;
    }
    R end_log=(R)NAN;
    if (!tag) {
        if (energy(table+32*j,y,&giq,&shift,&alpha,&en)) tag=4;
        else end_log=y.L+log(en);
    }
    vstore3(light.rgb,0,out);
    out[3]=light.weighted_g;
    out[4]=light.mini1; out[5]=light.mini2; out[6]=light.outer;
    out[7]=elapsed; out[8]=end_log; out[9]=late;
    out[10]=checkpoint; out[11]=checkpoint_log; out[12]=peakDrift;
    vstore3(y.x,0,out+13); out[16]=late_gmax; out[17]=y.L;
    status[i]=tag;
}
