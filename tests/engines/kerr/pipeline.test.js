import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {compileScene,units,encodeSequence,decodeSequence,metric,inner,pixelRay,
  traceRay,pixelDirection,invariants,tetradError} from '../../../engines/kerr/src/index.js'

const scene=()=>JSON.parse(readFileSync(new URL('../../../engines/kerr/examples/flyby.json',import.meta.url),'utf8'))
const close=(x,y,tol=1e-11)=>assert.ok(Math.abs(x-y)<tol,x+' vs '+y)

test('nominal solar units and invalid masses',()=>{
  close(units(1).lengthM,1476.62503805,1e-7)
  close(units(1).timeS,4.925490947641267e-6,1e-20)
  for(const x of [0,-1,Infinity,NaN,'1']) assert.throws(()=>units(x))
})

test('flyby through all four modules and JSON exchange',()=>{
  const s=scene(),original=structuredClone(s)
  const seq=compileScene(s)
  assert.deepEqual(s,original)
  const {frames}=decodeSequence(encodeSequence(seq))
  assert.equal(frames.length,144)
  assert.equal(frames[72].camera.fovYDeg,54)
  close(frames[36].camera.fovYDeg,62)
  close(frames[36].camera.orientation[1],Math.sin(.045))
  close(frames[72].tau*seq.units.timeS,12000)
  assert.ok(frames[0].F[0][1]<0 && frames.at(-1).F[0][1]>0)
  for(const f of frames){
    const g=metric(f.a,f.X)
    assert.ok(tetradError(f)<1e-12)
    for(const [x,y] of [[0,0],[959.5,539.5],[1919,1079]]){
      const k=pixelRay(f,x,y)
      close(inner(g,k,k),0)
      close(inner(g,k,f.F[0]),1)
    }
  }
  const f=frames[38], k=pixelRay(f,721,410)
  const ray=traceRay(f,pixelDirection(f.camera,721,410))
  const integrals=invariants(f,k,0)
  for(const name of ['E','L','Q']) close(ray[name],integrals[name])
  assert.ok(ray.error<1e-6)
})

test('cuts, overlapping clocks, static redshift and held camera',()=>{
  const s=scene()
  s.entities.push({id:'base',motion:'static',X:[2,8,Math.PI/2,.1]})
  const a=s.shots[0]
  a.keys.length=1
  a.count=3
  s.shots.push({...a,id:'cut',entity:'base',tauStart:5},{...a,id:'repeat'})
  const {frames:f}=compileScene(s)
  close(f[3].filmTime,3/s.fps)
  close(f[3].X[0],2+5/Math.sqrt(1-2/8))
  assert.deepEqual(f[3].X.slice(1),f[5].X.slice(1))
  assert.deepEqual(f[3].camera,f[5].camera)
  assert.deepEqual(f[0].X,f[6].X)
  assert.notEqual(f[0].F[0],f[6].F[0])
})

test('reject broken scenes and corrupted sequences',()=>{
  for(const mutate of [s=>s.schema='rcr.scene/2',s=>s.fps=0,s=>s.shots.push(s.shots[0]),
    s=>s.shots[0].entity='missing',s=>s.shots[0].keys[1].at=0,s=>s.shots[0].rate=0,
    s=>s.entities[0].velocity=[1,0,0]]){
    const s=scene();mutate(s);assert.throws(()=>compileScene(s))
  }
  const seq=compileScene(scene())
  for(const mutate of [s=>s.units.lengthM=1,s=>s.chart='BL',s=>s.frames[1].tau=0,
    s=>s.frames[0].F[0][0]+=1,s=>s.frames[0].camera.width=0]){
    const copy=structuredClone(seq);mutate(copy)
    assert.throws(()=>decodeSequence(JSON.stringify(copy)))
  }
})
