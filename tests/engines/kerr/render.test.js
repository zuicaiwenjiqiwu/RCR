import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {observer,isco,metric,inner,createLens,compileScene,subframe,
  renderFrame,tetradError,circularEmitter,redshift} from '../../../engines/kerr/src/index.js'

const load=name=>JSON.parse(readFileSync(new URL('../../../engines/kerr/examples/'+name+'.json',import.meta.url),'utf8'))
const seq=compileScene(load('inclined'))

test('Schwarzschild shadow converges to the finite-distance angular radius',()=>{
  const analytic=Math.asin(3*Math.sqrt(3)*Math.sqrt(.8)/10)
  for(const [step,tolerance] of [[.15,5e-7],[.075,4e-8],[.035,2e-9]]) {
    const lens=createLens(observer(0,10),{step})
    let lo=.3, hi=.6
    for(let i=0;i<32;i++) {
      const angle=(hi+lo)/2
      const hit=lens([-Math.cos(angle),0,Math.sin(angle)])
      assert.notEqual(hit.kind,'error')
      if(hit.kind==='shadow')lo=angle
      else hi=angle
    }
    assert.ok(Math.abs(lo-analytic)<tolerance)
  }
})

test('escaping radial ray, sky redshift, capture and step exhaustion',()=>{
  const f=observer(0,10)
  const lens=createLens(f)
  const hit=lens([1,0,0])
  assert.equal(hit.kind,'sky')
  assert.ok(Math.abs(hit.dir[2]-1)<1e-12)
  assert.ok(Math.abs(redshift(hit.E,hit.L,1)-1/Math.sqrt(.8))<1e-12)
  assert.equal(lens([-1,0,0]).kind,'shadow')
  assert.equal(createLens(f,{limit:1})([1,0,0]).kind,'error')
  assert.throws(()=>lens([1,2,3]))
})

test('first disk intersection, ISCO guard, circular emitter normalization',()=>{
  assert.ok(Math.abs(isco(0)-6)<1e-12)
  const f=observer(0,10)
  assert.throws(()=>createLens(f,{disk:{inner:5,outer:8}}))
  assert.throws(()=>createLens(f,{disk:{outer:11}}))
  const hit=createLens(f,{disk:{outer:8}})([-1,0,0])
  assert.equal(hit.kind,'disk')
  assert.equal(hit.r,8)
  for(const a of [-.9,0,.9]) {
    const r=isco(a), {omega,uT}=circularEmitter(a,r)
    const u=[uT,0,0,omega*uT]
    assert.ok(Math.abs(inner(metric(a,[0,r,Math.PI/2,0]),u,u)+1)<1e-12)
  }
})

test('non-equatorial disk intercept converges under step halving',()=>{
  const f=observer(.8,20,1.3)
  const d=[-Math.sqrt(.91),.3,0]
  const hits=[.1,.05,.025].map(step=>createLens(f,{disk:{outer:16},step})(d))
  assert.ok(hits.every(h=>h.kind==='disk'))
  assert.ok(Math.abs(hits[0].r-hits[2].r)<.001)
  assert.ok(Math.abs(hits[1].r-hits[2].r)<.0001)
})

test('shutter samples remain orthonormal, never span a cut',()=>{
  assert.ok(tetradError(subframe(seq,38.3))<1e-12)
  assert.throws(()=>subframe(seq,143.1))
  const s=load('inclined')
  s.entities[0].motion='static'
  delete s.entities[0].velocity
  const fixed=compileScene(s)
  assert.ok(tetradError(subframe(fixed,22.5))<1e-12)
})

test('deterministic HDR rendering includes all three physical terminations',()=>{
  const opts={...load('cinema'),width:48}
  const a=renderFrame(seq,48,opts)
  const b=renderFrame(seq,48,{...opts,exposureEV:1})
  assert.deepEqual(a.hdr,b.hdr)
  assert.notDeepEqual(a.rgb,b.rgb)
  assert.ok(a.hdr.every(v=>Number.isFinite(v)&&v>=0))
  assert.ok(Math.max(...a.hdr)>1)
  const {samples,sky,shadow,disk,error,refined}=a.stats
  assert.ok(sky && shadow && disk && refined)
  assert.equal(error,0)
  assert.equal(samples,sky+shadow+disk)
})
