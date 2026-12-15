import test from 'node:test'
import assert from 'node:assert/strict'
import {footprint,sampleImage,shutterTimes} from '../../../engines/kerr/src/rendering/beam.js'

const close = (a,b)=>assert.ok(Math.abs(a-b)<1e-12,a+' vs '+b)
const sky = (a,y=1)=>({kind:'sky',dir:[Math.cos(a),Math.sin(a),0],rgb:[y,y,y]})

test('rank-one diagonal beam across longitude seam',()=>{
  const c = sky(Math.PI)
  const a = sky(Math.PI-0.01), b = sky(-Math.PI+0.01)
  const f = footprint(c,a,b,a,b)
  for (const entry of f.gram.flat()) close(entry,1e-4)
  close(f.major,Math.SQRT2*0.01)
  close(f.minor,0)
  close(f.angle,Math.PI/4)
  assert.ok(f.edge)
})

test('one-sided derivatives on a smooth field and opposite directions',()=>{
  const c = sky(0)
  const f = footprint(c,null,sky(0.01),null,{...c,dir:[Math.cos(0.02),0,Math.sin(0.02)]})
  close(f.major,0.02)
  close(f.minor,0.01)
  close(f.angle,Math.PI/2)
  assert.equal(f.edge,false)
  assert.equal(footprint(c,sky(Math.PI),sky(Math.PI)).edge,true)
})

test('uniform image stays at one sample per pixel, including borders',()=>{
  const {samples,hdr,refined} = sampleImage(7,4,x=>sky(x*0.001,8),{level:2})
  assert.equal(samples,28)
  assert.equal(refined,0)
  assert.ok(hdr instanceof Float32Array && hdr.length===84 && hdr.every(x=>x===8))
})

test('refine both sides of a silhouette and integrate linear radiance',()=>{
  for (const level of [0,1,2]) {
    let calls=0
    const result = sampleImage(5,2,(x,y,beam)=>{
      calls++
      if (beam && x<1.25) {
        close(beam.major,0.005/(1<<level))
        close(beam.gram[0][0],beam.major**2)
      }
      return x<1.25 ? sky(x*0.005,8) : {kind:'shadow',dir:null,rgb:[0,0,0]}
    },{level})
    assert.equal(result.refined,level ? 4 : 0)
    assert.equal(result.samples,calls)
    assert.equal(calls,10+result.refined*4**level)
    assert.equal(result.hdr[3],[8,4,6][level])
  }
})

test('brightness gradient refines without direction, no feedback',()=>{
  const render = ()=>sampleImage(1,5,(_,y)=>({kind:'disk',dir:null,rgb:[0,y<2 ? 0 : 2,0]}))
  const r = render()
  assert.equal(r.refined,2)
  assert.equal(r.samples,13)
  assert.equal(r.hdr[7],1)
  assert.deepEqual(r,render())
  assert.throws(()=>sampleImage(1,1,sky,{level:3}))
})

test('midpoint shutter strata stay in the active shot',()=>{
  const seq = {frames:['a','a','a','b','b','c'].map(shot=>({shot,camera:{shutterFraction:1}}))}
  assert.deepEqual(shutterTimes(seq,1,4),[0.625,0.875,1.125,1.375])
  assert.deepEqual(shutterTimes(seq,0,2),[0.125,0.375])
  assert.deepEqual(shutterTimes(seq,2,2),[1.625,1.875])
  assert.deepEqual(shutterTimes(seq,3,2),[3.125,3.375])
  assert.deepEqual(shutterTimes(seq,5,2),[5])
  assert.deepEqual(shutterTimes(seq,2,1),[2])
  seq.frames[1].camera.shutterFraction=0
  assert.deepEqual(shutterTimes(seq,1,3),[1])
  assert.throws(()=>shutterTimes(seq,1,0))
  assert.throws(()=>shutterTimes(seq,6,1))
})
