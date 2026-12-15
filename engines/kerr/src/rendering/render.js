import {createLens,isco,circularEmitter} from '../physics/lens.js'
import {sampleImage,shutterTimes} from './beam.js'
import {blackbodyRGB,redshift,displayRGB} from '../radiation/radiation.js'
import {pixelDirection,slerp} from '../camera/camera.js'
import {geodesic} from '../physics/physics.js'

function hash(x,y,z) {
  let n = Math.imul(x,374761393) + Math.imul(y,668265263) + Math.imul(z,1274126177)
  n = Math.imul(n^(n>>>13),1274126177)
  return ((n^(n>>>16))>>>0)/4294967296
}
const mix = (x,y,t)=>x+(y-x)*t
const smooth = x=>x*x*(3-2*x)
function noise(x,y,z) {
  const i=Math.floor(x), j=Math.floor(y), k=Math.floor(z)
  const u=smooth(x-i), v=smooth(y-j), w=smooth(z-k)
  const plane = h=>mix(mix(hash(i,j,h),hash(i+1,j,h),u),
    mix(hash(i,j+1,h),hash(i+1,j+1,h),u),v)
  return mix(plane(k),plane(k+1),w)
}

// Synthetic distant sky, fixed in asymptotic coordinates. Sample a smooth
// emission band plus compact sources, using 3-D cells to avoid polar seams.
export function skyRGB([x,y,z],g,span=0) {
  let dust=0
  for(let f=5; f<=160; f*=2) dust+=(noise(f*x,f*y,f*z)-.5)*Math.sqrt(5/f)
  const b=3.8*(y+.38*x-.12*z)+.41*dust
  const gas=Math.exp(-b*b+2.5*dust)*.012
  let star=0
  for(const f of [16,42,88]) {
    const u=x*f, v=y*f, w=z*f
    const i=Math.round(u), j=Math.round(v), k=Math.round(w)
    const h=hash(i,j,k)
    if(h<.74) continue
    const d2=(u-i)**2+(v-j)**2+(w-k)**2
    const variance=.004+Math.min(.018,(f*span)**2/12)
    star+=Math.exp(-.5*d2/variance)*.004/variance*(h**23)*24/f
  }
  const tint=blackbodyRGB(7400*g)
  return tint.map((c,i)=>c*(star+[.001,.002,.004][i]+gas*[.63,.88,1][i]))
}

function shadeDisk(hit,a,disk) {
  const {r,psi,E,L}=hit
  const {omega,uT}=circularEmitter(a,r)
  const g=redshift(E,L,uT,omega)
  const x=disk.inner/r
  // Zero-torque Newtonian temperature profile, normalized at r=49/36 r_in.
  const temp=disk.temperature*(x**3*(1-Math.sqrt(x))*7*(49/36)**3)**.25
  const phase=psi+1.8*Math.log(r)
  const x1=Math.cos(phase), y1=Math.sin(phase)
  const ripples=.30+.64*noise(3*r,x1*3,y1*3)+.52*noise(13*r,x1*5,y1*5)
  const edge=smooth(Math.min(1,(disk.outer-r)*.55))
  return blackbodyRGB(temp*g).map(c=>c*ripples*edge*(disk.gain??1))
}

// Interpolate camera optics in shot time. Reintegrate moving observers from
// the left endpoint; interpolating tetrad components would violate FgF^t=eta.
export function subframe(seq,time) {
  const i=Math.floor(time), t=time-i
  const left=seq.frames[i], right=seq.frames[i+1]
  if(!left) throw RangeError('frame outside sequence')
  if(t===0) return left
  if(left.shot!==right?.shot || left.entity!==right.entity) throw RangeError('cut')
  const tau=mix(left.tau,right.tau,t)
  const fixed=left.X.slice(1).every((x,j)=>x===right.X[j+1]) &&
    left.F[0].slice(1).every(v=>Math.abs(v)<1e-12)
  const event=fixed ? {X:[mix(left.X[0],right.X[0],t),...left.X.slice(1)]} :
    geodesic(left,[tau-left.tau])[0]
  const camera={...left.camera,orientation:slerp(left.camera.orientation,right.camera.orientation,t)}
  for(const key of ['fovYDeg','exposureEV','shutterFraction'])
    camera[key]=mix(left.camera[key],right.camera[key],t)
  return {...left,...event,frame:time,filmTime:time/seq.fps,tau,camera}
}

export function renderFrame(seq,index,options={}) {
  const {width=320,level=1,temporal=1,sky=skyRGB,exposureEV=0}=options
  const times=shutterTimes(seq,index,temporal)
  const f=seq.frames[index]
  const height=options.height??Math.round(width*f.camera.height/f.camera.width)
  if(![width,height].every(n=>Number.isSafeInteger(n)&&n>0)) throw RangeError('image size')
  const disk=options.disk ? {inner:isco(f.a),temperature:6100,...options.disk} : null
  if(disk && !(Number.isFinite(disk.temperature)&&disk.temperature>0)) throw RangeError('temperature')
  if(disk && disk.gain!==undefined && !(Number.isFinite(disk.gain)&&disk.gain>=0)) throw RangeError('gain')
  const hdr=new Float32Array(width*height*3)
  const stats={samples:0,refined:0,sky:0,shadow:0,disk:0,error:0,retries:0}
  for(const time of times) {
    const frame=subframe(seq,time)
    const camera={...frame.camera,width,height}
    const step=options.step??.075
    const lens=createLens(frame,{disk,step})
    const retry=createLens(frame,{disk,step:step/2,limit:5000})
    const sample=(x,y,beam)=>{
      const d=options.direction ? options.direction(camera,x,y) : pixelDirection(camera,x,y)
      let hit=lens(d)
      if(hit.kind==='error') {stats.retries++;hit=retry(d)}
      stats[hit.kind]++
      const rgb=hit.kind==='sky'?sky(hit.dir,redshift(hit.E,hit.L,1),beam?.major):
        hit.kind==='disk'?shadeDisk(hit,f.a,disk):hit.kind==='shadow'?[0,0,0]:[1,0,1]
      return {kind:hit.kind,dir:hit.dir,rgb}
    }
    const plane=sampleImage(width,height,sample,{level})
    stats.samples+=plane.samples
    stats.refined+=plane.refined
    for(let j=0;j<hdr.length;j++) hdr[j]+=plane.hdr[j]/times.length
  }
  if(options.hdrOnly) return {width,height,hdr,stats}
  const rgb=new Uint8Array(hdr.length)
  for(let i=0;i<hdr.length;i+=3)
    rgb.set(displayRGB(hdr.subarray(i,i+3),f.camera.exposureEV+exposureEV),i)
  return {width,height,hdr,rgb,stats}
}
