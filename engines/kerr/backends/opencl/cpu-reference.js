import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {cpus} from 'node:os'
import {createLens,decodeSequence,pixelDirection,renderFrame,subframe,shutterTimes} from '../../../../engines/kerr/src/index.js'
const [sequence,config,folder,indices='0,48,143',loops='3']=process.argv.slice(2)
const opt=JSON.parse(readFileSync(config,'utf8'))
const seq=decodeSequence(readFileSync(sequence,'utf8'))
mkdirSync(folder,{recursive:true})
const ids=indices.split(',').map(Number)
const save=(name,arr)=>writeFileSync(join(folder,name),Buffer.from(arr.buffer))
const report={cpu:cpus()[0].model,threads:cpus().length,version:process.version,sequence,config:opt,frames:[]}
for(const index of ids){
  const times=shutterTimes(seq,index,opt.temporal)
  const lenses=times.map(time=>{
    const f=subframe(seq,time)
    const w=opt.width,h=opt.height??Math.round(w*f.camera.height/f.camera.width)
    const camera={...f.camera,width:w,height:h}
    const lens=createLens(f,opt)
    return ()=>{
      const data=new Float64Array(w*h*8)
      for(let i=0;i<w*h;i++){
        const hit=lens(pixelDirection(camera,i%w,Math.floor(i/w)))
        const off=i*8
        if(hit.kind==='sky'){
          data.set(hit.dir,off)
          data[off+3]=1
        }else if(hit.kind==='disk'){
          data[off]=hit.r
          data[off+1]=hit.psi
          data[off+3]=2
        }else if(hit.kind!=='shadow')throw Error('reference ray failed')
        data[off+4]=hit.E
        data[off+5]=hit.L
        data[off+6]=hit.error
      }
      return data
    }
  })
  const traceMs=[],frameMs=[]
  for(let i=-1;i<Number(loops);i++){
    const start=performance.now()
    const hits=lenses.map(fn=>fn())
    const mid=performance.now()
    const image=renderFrame(seq,index,{...opt,hdrOnly:true})
    const end=performance.now()
    if(i>=0){ traceMs.push(mid-start);frameMs.push(end-mid) }
    if(i===0){
      hits.forEach((data,j)=>save(index+'-'+j+'.hits',data))
      save(index+'.hdr',image.hdr)
      report.frames.push({index,stats:image.stats,traceMs,frameMs})
    }
  }
  console.log(index,traceMs,frameMs)
}
writeFileSync(join(folder,'cpu.json'),JSON.stringify(report,null,2))
