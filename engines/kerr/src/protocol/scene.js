import {observer,geodesic} from '../physics/physics.js'
import {validateCamera,slerp} from '../camera/camera.js'
import {requireValue as check,vector,units,SCENE,SEQUENCE,CHART,SIGNATURE,validateSequence} from './protocol.js'

function indexById(list,name) {
  check(Array.isArray(list) && list.length>0,'missing '+name)
  const index=new Map()
  for(const item of list) {
    check(typeof item?.id==='string' && item.id.trim() && !index.has(item.id),'invalid or duplicate '+name+' id')
    index.set(item.id,item)
  }
  return index
}

function initial(a,entity) {
  const {motion,X,velocity}=entity
  check(vector(X,4),'invalid X for '+entity.id)
  check(motion==='static' ? velocity===undefined : motion==='geodesic' && vector(velocity,3),
    'invalid motion or velocity for '+entity.id)
  const event=observer(a,X[1],X[2],X[3],velocity,motion==='static')
  event.X[0]=X[0]
  return event
}

function cameraTrack(shot) {
  const {width,height,keys}=shot
  check(Array.isArray(keys) && keys[0]?.at===0,'camera keys must start at 0')
  for(const [i,key] of keys.entries()){
    check(Number.isSafeInteger(key.at) && key.at<shot.count && (!i || key.at>keys[i-1].at),
      'camera keys must increase within shot')
    check(vector(key.orientation,4),'invalid orientation')
    validateCamera({...key,width,height})
  }
  let j=0
  return i=>{
    while(keys[j+1]?.at<=i) j++
    const left=keys[j], right=keys[j+1]??left
    const t=left===right ? 0 : (i-left.at)/(right.at-left.at)
    const mix=k=>(1-t)*left[k]+t*right[k]
    return {width,height,orientation:slerp(left.orientation,right.orientation,t),
      fovYDeg:mix('fovYDeg'),exposureEV:mix('exposureEV'),shutterFraction:mix('shutterFraction')}
  }
}

// Each cut explicitly selects an entity and its own clock. Sort once per
// entity so overlapping takes reuse precisely the same worldline events.
export function compileScene(scene) {
  const {schema,a,massSolar,fps,entities,shots}=scene
  check(schema===SCENE && Number.isFinite(fps) && fps>0,'invalid scene version or fps')
  const scale=units(massSolar)
  const tracks=indexById(entities,'entity')
  for(const [id,e] of tracks) tracks.set(id,{motion:e.motion,start:initial(a,e),samples:new Map()})
  indexById(shots,'shot')
  const frames=[]
  for(const shot of shots){
    const {id,entity,count,tauStart,rate}=shot
    const track=tracks.get(entity)
    check(track && Number.isSafeInteger(count) && count>0 && Number.isFinite(tauStart)
      && tauStart>=0 && Number.isFinite(rate) && rate>0,'invalid timing or entity in '+id)
    const cameraAt=cameraTrack(shot)
    for(let i=0;i<count;i++){
      const tau=tauStart+(i/fps)*rate/scale.timeS
      check(Number.isFinite(tau),'invalid tau in '+id)
      const frame={frame:frames.length,filmTime:frames.length/fps,shot:id,entity,tau,camera:cameraAt(i)}
      frames.push(frame)
      if(!track.samples.has(tau)) track.samples.set(tau,[])
      track.samples.get(tau).push(frame)
    }
  }
  for(const {motion,start,samples} of tracks.values()){
    const times=[...samples.keys()].sort((a,b)=>a-b)
    const events=motion==='geodesic'? geodesic(start,times):times.map(tau=>{
      const X=start.X.slice()
      X[0]+=tau*start.F[0][0]
      return {...start,X}
    })
    times.forEach((tau,i)=>{
      for(const frame of samples.get(tau)) Object.assign(frame,structuredClone(events[i]))
    })
  }
  return validateSequence({schema:SEQUENCE,chart:CHART,signature:SIGNATURE,units:scale,fps,frames})
}
