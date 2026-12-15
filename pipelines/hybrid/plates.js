import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {cameraPose,decodeSequence,environmentFrame,renderFrame,shutterTimes,skyMean,skyRGB,subframe} from '../../engines/kerr/src/index.js'

const [input,config,root,id]=process.argv.slice(2)
const seq=decodeSequence(readFileSync(input,'utf8'))
const options=JSON.parse(readFileSync(config,'utf8'))
const tint=options.skyTint
if (tint!==undefined && (!Array.isArray(tint) || tint.length!==3 ||
     tint.some(x=>!Number.isFinite(x)||x<0))) throw RangeError('skyTint expects three nonnegative linear gains')
const band=options.skyBand
const isVec=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite)
if (band!==undefined&&(!band||!isVec(band.normal)||
    Math.abs(Math.hypot(...band.normal)-1)>1e-3||
    !isVec(band.radiance)||band.radiance.some(v=>v<0)||
    !Number.isFinite(band.width)||band.width<=0)) throw RangeError('invalid skyBand')
// Art direction at the emitter, not a projected screen-space halo. The
// camera plate and illumination panorama see the same lensed source.
const sky=tint||band ? (dir,g,span)=>{
  const base=skyRGB(dir,g,span)
  let glow=0
  if(band){
    const [x,y,z]=dir
    const b=band.normal[0]*x+band.normal[1]*y+band.normal[2]*z
    const sigma=Math.hypot(band.width,span??0)
    const texture=.84+.16*Math.sin(15*x+11*z+3*Math.sin(13*y))
    glow=Math.exp(-((b/sigma)**2))*texture*band.width/sigma*Math.min(2.5,g**3)
  }
  return base.map((c,i)=>c*(tint?.[i]??1)+glow*(band?.radiance[i]??0))
} : undefined
const index=Number(id)
const times=shutterTimes(seq,index,options.temporal)
const planes=times.map((time,j)=>{
  const frame=subframe(seq,time)
  const local={frames:[frame]}
  const params={width:options.width,level:options.level,step:options.step,disk:options.disk,hdrOnly:true,sky}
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
