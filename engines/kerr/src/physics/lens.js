import {seedRows, launch, horizon, rk, skyDir, defect} from '../../vendor/kerr.js'
import {tetradError} from '../protocol/protocol.js'

// Circular motion in the positive azimuthal direction (signed spin).
export function isco(a) {
  if (!Number.isFinite(a) || Math.abs(a) > .998) throw RangeError('spin')
  let lo = horizon(a), hi = 10
  for (let i = 0; i < 54; i++) {
    const r = (lo + hi)/2
    if (r*r - 6*r + 8*a*Math.sqrt(r) - 3*a*a < 0) lo = r
    else hi = r
  }
  return hi
}

export function circularEmitter(a, r) {
  const omega = 1/(r**1.5 + a)
  const uT = (1 + a/r**1.5)/Math.sqrt(1 - 3/r + 2*a/r**1.5)
  if (!(r >= isco(a) - 1e-12 && Number.isFinite(uT))) throw RangeError('unstable emitter')
  return {omega, uT}
}

// Scratch storage is local to one observer. No trajectory lists in the pixel loop.
// E and L are for the past tangent normalized to k.u_obs = +1.
export function createLens(frame, {step=.075, limit=1800, disk=null}={}) {
  if (!(tetradError(frame)<1e-8 && Number.isFinite(step) && step>0 && step<=.2 &&
      Number.isSafeInteger(limit) && limit>0)) throw RangeError('invalid lens')
  const {a,X,F} = frame
  const inner = disk?.inner ?? isco(a), outer = disk?.outer
  if (disk && !(inner >= isco(a)-1e-12 && Number.isFinite(outer) && outer>inner))
    throw RangeError('disk radii must satisfy ISCO <= inner < outer')
  if (disk && Math.abs(Math.cos(X[2]))<1e-12 && X[1]>=inner && X[1]<=outer)
    throw RangeError('camera lies on the opaque disk')
  const event = {a,X,F,rows:seedRows(frame)}
  const advance = rk(9), buf = new Float64Array(9), tmp = buf.slice(), hit = buf.slice()
  const stop = 1/(horizon(a)+1e-5)
  return function trace(d) {
    if (!(d?.length===3 && Math.abs(d[0]**2+d[1]**2+d[2]**2-1)<1e-7))
      throw RangeError('expected unit ray')
    const c = launch(event, [-1,d[0],d[1],d[2]])
    const {E,L,Q} = c
    let y = buf, next = tmp
    for (let i=0;i<9;i++) y[i]=c.initial[i]
    if (Math.abs(y[3])<1e-14) y[3]=0
    const coplanar = y[3]===0 && y[6]===0
    const h = step/c.scale
    for (let n=1;n<=limit;n++) {
      advance(c,y,h,next)
      // Refine crossings inside one step, before the endpoint is reused.
      if (disk && (y[3]*next[3]<0 || (next[3]===0 && y[3]!==0) ||
        (coplanar && y[0]<1/outer && next[0]>=1/outer) ||
        (coplanar && y[0]>1/inner && next[0]<=1/inner))) {
        const j = coplanar ? 0 : 3
        const target = coplanar ? (y[0]<1/outer ? 1/outer : 1/inner) : 0
        let t = (target-y[j])/(next[j]-y[j])
        for (let k=0;k<3;k++) {
          advance(c,y,h*t,hit)
          const slope = hit[coplanar ? 1 : 6]*h
          if (!slope) break
          t = Math.min(1, Math.max(0,t-(hit[j]-target)/slope))
        }
        const r = coplanar ? 1/target : 1/hit[0]
        if (r>=inner && r<=outer) {
          const error = defect(c,hit)
          if (!(error<.002 && Number.isFinite(hit[8]))) break
          return {kind:'disk',r,psi:hit[8]+Math.atan2(hit[2],hit[4]),dir:null,E,L,Q,error,steps:n}
        }
      }
      if (next[0]>=stop || next[0]<=0) {
        const sky = next[0]<=0
        if (sky) {
          let t = y[0]/(y[0]-next[0])
          advance(c,y,h*t,hit)
          t -= hit[0]/(h*hit[1])
          advance(c,y,h*t,hit)
        }
        const error = defect(c,sky?hit:next)
        if (!(error<.002)) break
        if (!sky) return {kind:'shadow',dir:null,E,L,Q,error,steps:n}
        const v = skyDir(hit), norm = Math.hypot(...v)
        if (!(norm>0 && E<0)) break
        return {kind:'sky',dir:v.map(x=>x/norm),E,L,Q,error,steps:n}
      }
      if (!Number.isFinite(next[0]+next[8])) break
      const swap=y; y=next; next=swap
    }
    return {kind:'error',dir:null,E,L,Q}
  }
}
