import {compileScene,renderFrame} from '../src/index.js'
import {readFileSync} from 'node:fs'

const read=name=>JSON.parse(readFileSync('engines/kerr/examples/'+name+'.json','utf8'))
const seq=compileScene(read('inclined'))
const width=96, height=54
const cfg={...read('cinema'),step:.075,width}
const scores=[0,1,2].map(level=>({level,mae:0,temporal:0,samples:0}))
const previous=[]
const frames=[46,47,48,49,50]
function luminance({hdr,width:w}) {
  const factor=w/width
  const out=new Float64Array(width*height)
  for(let i=0;i<hdr.length;i+=3) {
    const x=Math.floor((i/3%w)/factor),y=Math.floor(i/3/w/factor)
    out[y*width+x]+=(.2126*hdr[i]+.7152*hdr[i+1]+.0722*hdr[i+2])/factor**2
  }
  return out.map(x=>x/(1+x))
}
for(const index of frames) {
  const reference=luminance(renderFrame(seq,index,{...cfg,width:width*4,level:0,temporal:4}))
  for(const score of scores) {
    const level=score.level
    const frame=renderFrame(seq,index,{...cfg,level,temporal:level?2:1})
    const errors=luminance(frame).map((v,i)=>v-reference[i])
    score.samples+=frame.stats.samples
    for(const [i,e] of errors.entries()){
      score.mae+=Math.abs(e)/(errors.length*frames.length)
      if(previous[level])score.temporal+=Math.abs(e-previous[level][i])/(errors.length*(frames.length-1))
    }
    previous[level]=errors
  }
}
console.log(JSON.stringify({width,height,frames,scores},null,2))
