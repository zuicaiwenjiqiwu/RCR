import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {cameraPose,decodeSequence,environmentFrame,renderFrame,shutterTimes,skyMean,subframe} from '../src/index.js'

const [input,config,root,id]=process.argv.slice(2)
const seq=decodeSequence(readFileSync(input,'utf8'))
const options=JSON.parse(readFileSync(config,'utf8'))
const index=Number(id)
const times=shutterTimes(seq,index,options.temporal)
const planes=times.map((time,j)=>{
  const frame=subframe(seq,time)
  const local={frames:[frame]}
  const params={width:options.width,level:options.level,step:options.step,disk:options.disk,hdrOnly:true}
  const bg=renderFrame(local,0,params)
  const env=environmentFrame(local,0,{...params,width:options.envWidth,level:options.envLevel??0})
  for(const [name,p] of [['bg',bg],['env',env]]) {
    if(p.stats.error || !p.hdr.every(Number.isFinite)) throw Error('unresolved ray or invalid HDR')
    writeFileSync(join(root,name+j+'.rgb'),Buffer.from(p.hdr.buffer))
  }
  return {time,...cameraPose(frame.camera),ev:frame.camera.exposureEV,
    width:bg.width,height:bg.height,envWidth:env.width,mean:skyMean(env),
    skyStats:env.stats,backgroundStats:bg.stats}
})
writeFileSync(join(root,'plates.json'),JSON.stringify({index,fps:seq.fps,planes},null,2))
