import {readFileSync} from 'node:fs'
import {blackbodyRGB,cameraPose,createLens,decodeSequence,horizon,isco,shutterTimes,subframe} from '../../../../engines/kerr/src/index.js'
import {seedRows} from '../../../../engines/kerr/vendor/kerr.js'

const [input,config,first,last]=process.argv.slice(2)
const seq=decodeSequence(readFileSync(input,'utf8')),opt=JSON.parse(readFileSync(config,'utf8'))
const width=opt.width??320, frames=[]
for(let i=+first;i<=+last;i++){
  const times=shutterTimes(seq,i,opt.temporal)
  const planes=times.map(time=>{
    const f=subframe(seq,time),{a,camera,X}=f, disk=opt.disk
    createLens(f,opt)
    const height=opt.height??Math.round(width*camera.height/camera.width)
    const p=[...seedRows(f).flat(),2*Math.tan(camera.fovYDeg*Math.PI/360)/height,
      ...camera.orientation.map(x=>x/Math.hypot(...camera.orientation)),a,1/X[1],
      Math.cos(X[2]),Math.sin(X[2]),X[3],1/(horizon(a)+1e-5),disk?.inner??isco(a),
      disk?.outer??0,opt.step??.075,disk?.temperature??6100,disk?.gain??1]
    if(!(p[30]>0 && p[31]>=0 && p.every(Number.isFinite)))throw Error('invalid parameters')
    return {p,width,height,envWidth:opt.envWidth,time,ev:camera.exposureEV,...cameraPose(camera)}
  })
  frames.push({planes,index:i,ev:seq.frames[i].camera.exposureEV})
}
const lut=Array.from({length:3501},(_,j)=>blackbodyRGB(6500*2**((j-1600)/256)))
process.stdout.write(JSON.stringify({frames,opt,lut,fps:seq.fps}))
