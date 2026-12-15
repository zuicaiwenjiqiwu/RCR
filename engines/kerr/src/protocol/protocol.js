import { metric, horizon } from '../physics/physics.js'
import { validateCamera } from '../camera/camera.js'

export const SCENE = 'rcr.scene/1'
export const SEQUENCE = 'rcr.sequence/1'
export const CHART = 'Kerr-ingoing-T-r-theta-psi'
export const SIGNATURE = '-+++'

export function requireValue(ok, message) {
  if (!ok) throw new RangeError(message)
}

export function vector(v, n) {
  return Array.isArray(v) && v.length === n && Array.from(v).every(Number.isFinite)
}

export function units(massSolar) {
  // IAU 2015 B3 nominal solar mass parameter (m^3/s^2).
  const c = 299792458
  const lengthM = massSolar * 1.3271244e20 / c ** 2
  const timeS = lengthM / c
  requireValue(Number.isFinite(massSolar) && Number.isFinite(lengthM) && timeS > 0, 'invalid massSolar')
  return {massSolar, lengthM, timeS}
}

export function inner(g, u, v) {
  return g.reduce((s,row,i) => s + u[i]*row.reduce((t,x,j)=> t+x*v[j],0),0)
}

export function tetradError({a,X,F}) {
  requireValue(Number.isFinite(a) && Math.abs(a)<=0.998 && vector(X,4)
    && X[1]>horizon(a) && X[2]>0 && X[2]<Math.PI, 'invalid Kerr event')
  requireValue(Array.isArray(F) && F.length===4 && Array.from(F).every(row=>vector(row,4))
    && F[0][0]>0, 'invalid future tetrad')
  const g = metric(a,X)
  return Math.max(...F.flatMap((u,i)=>F.map((v,j)=>
    Math.abs(inner(g,u,v)-(i===j ? (i===0 ? -1:1):0)))))
}

export function validateSequence(seq) {
  requireValue(seq?.schema===SEQUENCE && seq.chart===CHART && seq.signature===SIGNATURE
    && Number.isFinite(seq.fps) && seq.fps>0 && Array.isArray(seq.frames) && seq.frames.length>0,
    'invalid sequence header')
  const scale = units(seq.units.massSolar)
  for(const k of ['lengthM','timeS'])
    requireValue(seq.units[k]===scale[k], 'inconsistent units')
  for (const [i,f] of seq.frames.entries()) {
    requireValue(f.frame===i && f.filmTime===i/seq.fps && Number.isFinite(f.filmTime)
      && Number.isFinite(f.tau) && f.tau>=0 && f.a===seq.frames[0].a
      && [f.shot,f.entity].every(s=>typeof s==='string' && s.trim()), 'invalid frame '+i)
    validateCamera(f.camera)
    requireValue(tetradError(f)<1e-8, 'tetrad residual at frame '+i)
    const prev=seq.frames[i-1]
    if(prev?.shot===f.shot) requireValue(prev.entity===f.entity && f.tau>prev.tau && f.X[0]>prev.X[0],
      'non-monotonic shot at frame '+i)
  }
  return seq
}

export function encodeSequence(seq) {
  return JSON.stringify(validateSequence(seq),null,2)+'\n'
}

export function decodeSequence(text) {
  return validateSequence(JSON.parse(text))
}
