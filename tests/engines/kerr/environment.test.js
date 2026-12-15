import test from 'node:test'
import assert from 'node:assert/strict'
import {panoramaDirection,environmentFrame,skyMean,cameraPose,pixelDirection,observer} from '../../../engines/kerr/src/index.js'

const camera={width:64,height:32,fovYDeg:60,orientation:[0,0,0,1],shutterFraction:0,exposureEV:0}
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-10)

test('Cycles panorama north, +Y and camera direction agree',()=>{
  const forward=panoramaDirection(camera,15.5,15.5)
  const center=pixelDirection(camera,31.5,15.5)
  center.forEach((x,i)=>close(x,forward[i]))
  close(panoramaDirection(camera,31.5,15.5)[2],1)
  close(panoramaDirection(camera,31.5,-.5)[1],-1)
  close(cameraPose(camera).lensMM,12*Math.sqrt(3))
  for(let i=0;i<64;i++) close(Math.hypot(...panoramaDirection(camera,i,7)),1)
})

test('integrated constant sky is independent of resolution',()=>{
  for(const width of [8,32,64]) {
    const height=width/2
    const mean=skyMean({width,height,hdr:new Float32Array(width*height*3).fill(8)})
    mean.forEach(v=>close(v,8))
  }
})

test('tetrad panorama does not rotate with the lens or change with EV',()=>{
  const frame={...observer(.6,12),camera,shot:'A'}
  const seq={frames:[frame]}
  const plane=()=>environmentFrame(seq,0,{width:32,level:0})
  const a=plane()
  frame.camera={...camera,orientation:[0,1,0,0],exposureEV:3}
  assert.deepEqual(plane().hdr,a.hdr)
  assert.equal(a.stats.error,0)
  assert.ok(a.stats.shadow>0 && a.stats.sky>0)
  assert.throws(()=>environmentFrame(seq,0,{width:31}))
})
