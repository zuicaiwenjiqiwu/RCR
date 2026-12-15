const luminance = ([r,g,b]) => 0.2126*r + 0.7152*g + 0.0722*b
const dot = (a,b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

// Log map on the unit sphere. All offsets live in the center tangent
// plane, including when a longitude seam runs through this pixel.
function offset(u,v) {
  const c = dot(u,v)
  const d = [v[0]-c*u[0],v[1]-c*u[1],v[2]-c*u[2]]
  const s = Math.sqrt(dot(d,d))
  if (s < 1e-14) return [0,0,0]
  const scale = Math.atan2(s,c)/s
  return [scale*d[0],scale*d[1],scale*d[2]]
}

/**
 * Arguments are sample results, with missing neighbors null or undefined.
 * gram = J^T J in radians²/pixel². major and minor give angular spans
 * per pixel (singular values of J), angle is the screen major direction
 * in radians measured from +x toward +y. Missing derivatives are zero.
 */
export function footprint(center,left,right,up,down) {
  const {dir,kind} = center
  const y = luminance(center.rgb)
  let edge = false
  function neighbor(n) {
    if (!n) return null
    if (n.kind !== kind || !!dir !== !!n.dir) {
      edge = true
      return null
    }
    const yn = luminance(n.rgb)
    if (Math.abs(y-yn) > 0.005 + 0.35*Math.max(y,yn)) edge = true
    if (!dir) return null
    // Large angular jumps can cancel out of a centered difference.
    if (dot(dir,n.dir) < 0.995) edge = true
    return offset(dir,n.dir)
  }
  function derivative(a,b) {
    if (a && b) return [(b[0]-a[0])/2,(b[1]-a[1])/2,(b[2]-a[2])/2]
    if (a) return [-a[0],-a[1],-a[2]]
    return b
  }
  const dx = derivative(neighbor(left),neighbor(right))
  const dy = derivative(neighbor(up),neighbor(down))
  const xx = dx ? dot(dx,dx) : 0
  const yy = dy ? dot(dy,dy) : 0
  const xy = dx && dy ? dot(dx,dy) : 0
  const gap = Math.hypot(xx-yy,2*xy)
  const major = Math.sqrt((xx+yy+gap)/2)
  const minor = Math.sqrt(Math.max(0,(xx+yy-gap)/2))
  const angle = gap ? Math.atan2(2*xy,xx-yy)/2 : 0
  if (major > 0.04 || (dx && dy && major > 0.006 && major > 5*minor)) edge = true
  return {gram:[[xx,xy],[xy,yy]],major,minor,angle,edge}
}

/**
 * Integer centers call sample(x,y). Only refined pixels call
 * sample(x,y,beam), with the parent footprint scaled to one subcell.
 * Use beam.major for a source-space filter width (radians per subcell).
 * The center is a pilot and has zero weight when the grid replaces it.
 */
export function sampleImage(width,height,sample,{level=1}={}) {
  if (![width,height].every(n=>Number.isSafeInteger(n) && n>0))
    throw new RangeError('invalid image size')
  if (![0,1,2].includes(level)) throw new RangeError('invalid sampling level')
  const hdr = new Float32Array(3*width*height)
  const side = 1 << level
  let refined = 0
  // Keep three rows of unfiltered pilots, so refinement never depends
  // on the traversal order or requires a full frame of ray records.
  const row = y => Array.from({length:width},(_,x)=>sample(x,y))
  let prev, current, next = row(0)
  for (let y=0;y<height;y++) {
    prev = current
    current = next
    next = y+1<height ? row(y+1) : null
    for (let x=0;x<width;x++) {
      const index = 3*(y*width+x)
      const beam = level && footprint(current[x],current[x-1],current[x+1],prev?.[x],next?.[x])
      if (!beam || !beam.edge) {
        hdr.set(current[x].rgb,index)
        continue
      }
      refined++
      beam.major /= side
      beam.minor /= side
      for (const axis of beam.gram) {
        axis[0] /= side*side
        axis[1] /= side*side
      }
      let r=0,g=0,b=0
      for (let j=0;j<side;j++) for (let i=0;i<side;i++) {
        const {rgb} = sample(x+(i+0.5)/side-0.5,y+(j+0.5)/side-0.5,beam)
        r += rgb[0]
        g += rgb[1]
        b += rgb[2]
      }
      hdr[index] = r/(side*side)
      hdr[index+1] = g/(side*side)
      hdr[index+2] = b/(side*side)
    }
  }
  return {hdr,samples:width*height+refined*side*side,refined}
}

// Return fractional frame indices, clipping the exposure before dividing
// it into strata so no sample needs interpolation across a cut.
export function shutterTimes(sequence,index,count=1) {
  const frames = sequence.frames
  if (!Number.isSafeInteger(index) || !frames[index]) throw new RangeError('invalid frame index')
  if (!Number.isSafeInteger(count) || count<1) throw new RangeError('invalid shutter sample count')
  const {shot,camera:{shutterFraction:f}} = frames[index]
  if (!Number.isFinite(f) || f<0 || f>1) throw new RangeError('invalid shutter fraction')
  const start = frames[index-1]?.shot === shot ? index-f/2 : index
  const end = frames[index+1]?.shot === shot ? index+f/2 : index
  if (count===1 || start===end) return [index]
  return Array.from({length:count},(_,i)=>start+(i+0.5)*(end-start)/count)
}
