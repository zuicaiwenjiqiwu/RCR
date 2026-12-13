#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 frag;
uniform float P[32];
uniform int w,h;
uniform highp sampler2D lut;
uniform vec3 tint,bandNormal,radiance;
uniform float bandWidth;
struct State{float u,p,phi;vec3 n,v;};
float a,E,L,A,Q,K,scale;
float sq(float x){return x*x;}
State slope(State y){
 float u=y.u, u2=u*u, g=E+a*(a*E-L)*u2;
 float H=g*y.p>0.?K*u2/(g+y.p):(g-y.p)/(1.-2.*u+a*a*u2);
 float f=-(dot(y.v,y.v)+A*y.n.y*y.n.y);
 return State(y.p,(A-L*L-Q)*u+3.*K*u2-2.*a*a*Q*u2*u,a*(H-E),y.v,f*y.n+vec3(0.,A*y.n.y,0.));
}
State add(State a,State b,float h){return State(a.u+h*b.u,a.p+h*b.p,a.phi+h*b.phi,a.n+h*b.n,a.v+h*b.v);}
State advance(State y,float h){
 State a=slope(y),b=slope(add(y,a,h*.5)),c=slope(add(y,b,h*.5)),d=slope(add(y,c,h));
 return add(add(add(add(y,a,h/6.),b,h/3.),c,h/3.),d,h/6.);
}
float defect(State y){
 float u=y.u;
 float s=sq(E+a*(a*E-L)*u*u)-(1.-2.*u+a*a*u*u)*K*u*u;
 return max(max(abs(y.p*y.p-s)/(1.+y.p*y.p),abs(dot(y.n,y.n)-1.)),max(
 abs(y.n.z*y.v.x-y.n.x*y.v.z-L)/(1.+abs(L)),
 abs(dot(y.v,y.v)-L*L-A*y.n.y*y.n.y-Q)/(1.+scale*scale)));
}
float hash(ivec3 p){uint n=uint(p.x)*374761393u+uint(p.y)*668265263u+uint(p.z)*1274126177u;n=(n^(n>>13))*1274126177u;return float(n^(n>>16))*(1./4294967296.);}
float noise(vec3 v){
 ivec3 q=ivec3(floor(v)); vec3 t=fract(v); t=t*t*(3.-2.*t);
 float a=mix(mix(hash(q),hash(q+ivec3(1,0,0)),t.x),mix(hash(q+ivec3(0,1,0)),hash(q+ivec3(1,1,0)),t.x),t.y);
 float b=mix(mix(hash(q+ivec3(0,0,1)),hash(q+ivec3(1,0,1)),t.x),mix(hash(q+ivec3(0,1,1)),hash(q+ivec3(1,1,1)),t.x),t.y);
 return mix(a,b,t.z);
}
vec3 black(float T){
 if(T<100.)return vec3(0.);
 float p=clamp(1600.+256.*log2(T/6500.),0.,3499.99);
 int i=int(floor(p)); float f=fract(p);
 vec3 x=texelFetch(lut,ivec2(i,0),0).rgb,y=texelFetch(lut,ivec2(i+1,0),0).rgb;
 return mix(mix(x,y,f),x*pow(max(y,vec3(1e-20))/max(x,vec3(1e-20)),vec3(f)),step(vec3(1e-20),min(x,y)));
}
vec3 sky(vec3 d,float g){
 float dust=0.;
 for(int i=5;i<=160;i*=2)dust+=(noise(float(i)*d)-.5)*sqrt(5./float(i));
 float z=3.8*(d.y+.38*d.x-.12*d.z)+.41*dust;
 float gas=exp(-z*z+2.5*dust)*.012, star=0.;
 for(int i=0;i<3;i++){
  float f=i==0?16.:i==1?42.:88.;
  vec3 v=f*d,q=floor(v+.5);
  float x=hash(ivec3(q));if(x<.74)continue;
  star+=exp(-.5*dot(v-q,v-q)/.004)*pow(x,23.)*24./f;
 }
 float B=dot(bandNormal,d)/bandWidth;
 float texture=.84+.16*sin(15.*d.x+11.*d.z+3.*sin(13.*d.y));
 float glow=exp(-B*B)*texture*min(2.5,g*g*g);
 return tint*black(7400.*g)*(star+vec3(.001,.002,.004)+gas*vec3(.63,.88,1.))+radiance*glow;
}
vec4 trajectory(vec2 z,float quality,int limit){
 vec3 d=normalize(vec3(-1.,z.y*P[16],z.x*P[16])),q=vec3(P[17],P[18],P[19]);
 vec3 t=2.*cross(q,d);d+=P[20]*t+cross(q,t);
 vec4 loc=vec4(-1.,d);
 E=dot(loc,vec4(P[0],P[1],P[2],P[3]));L=dot(loc,vec4(P[4],P[5],P[6],P[7]));
 float p=dot(loc,vec4(P[8],P[9],P[10],P[11])),B=dot(loc,vec4(P[12],P[13],P[14],P[15]));
 a=P[21];float z0=P[23],b=P[24],l=L/b;
 A=a*a*E*E;Q=B*B+z0*z0*(l*l-A);K=Q+sq(L-a*E);
 scale=max(1.,sqrt(max(0.,K))+abs(a*E));
 float step=quality/scale;
 State y=State(P[22],p,P[25],vec3(0.,z0,b),vec3(l,-b*B,z0*B));
 for(int i=0;i<5000;i++){
  if(i>=limit)break;
  State n=advance(y,step);
  if(n.u>=P[26]||n.u<=0.){
   bool escape=n.u<=0.;
   if(escape){
    float t=y.u/(y.u-n.u);
    n=advance(y,t*step);
    t-=n.u/(step*n.p);
    n=advance(y,t*step);
   }
   if(!(defect(n)<.002))break;
   if(!escape)return vec4(0.,0.,0.,0.);
   if(!(E<0.)||isnan(n.phi)||isinf(n.phi))break;
   float c=cos(n.phi),s=sin(n.phi);
   return vec4(sky(normalize(vec3(n.n.x*c+n.n.z*s,n.n.y,n.n.z*c-n.n.x*s)),-1./E),1.);
  }
  if(isnan(n.u+n.phi)||isinf(n.u+n.phi))break;
  y=n;
 }
 return vec4(0.,0.,0.,-100.);
}
void main(){
 vec2 p=vec2(gl_FragCoord.x-float(w)*.5,float(h)*.5-gl_FragCoord.y);
 vec4 outc=vec4(0.);
 for(int k=0;k<4;k++){
  vec2 offset=vec2(k%2==0?-.25:.25,k<2?-.25:.25);
  vec4 v=trajectory(p+offset,P[29],1800);
  if(v.a<0.)v=trajectory(p+offset,P[29]*.5,5000);
  outc+=v;
 }
 frag=outc*.25;
}
