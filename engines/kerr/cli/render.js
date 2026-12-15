import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {availableParallelism,endianness} from 'node:os'
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {crc32,deflateSync} from 'node:zlib'
import {decodeSequence,renderFrame} from '../src/index.js'

function chunk(type,data) {
  const b=Buffer.alloc(data.length+12)
  b.writeUInt32BE(data.length)
  b.write(type,4)
  data.copy(b,8)
  b.writeUInt32BE(crc32(b.subarray(4,-4)),b.length-4)
  return b
}
function save(path,{width:w,height:h,rgb,hdr},linear) {
  const header=Buffer.alloc(13)
  header.writeUInt32BE(w)
  header.writeUInt32BE(h,4)
  header.set([8,2],8)
  const scan=Buffer.alloc(h*(3*w+1))
  for(let y=0;y<h;y++) scan.set(rgb.subarray(y*w*3,(y+1)*w*3),y*(w*3+1)+1)
  writeFileSync(path+'.png',Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
    chunk('IHDR',header),chunk('IDAT',deflateSync(scan)),chunk('IEND',Buffer.alloc(0))]))
  if(linear) {
    const rows=[Buffer.from('PF\n'+w+' '+h+'\n'+(endianness()==='LE'?'-1.0':'1.0')+'\n')]
    for(let y=h-1;y>=0;y--) rows.push(Buffer.from(hdr.buffer,y*w*12,w*12))
    writeFileSync(path+'.pfm',Buffer.concat(rows))
  }
}

if(isMainThread) {
  const [input,out,config,first='0',last=first]=process.argv.slice(2)
  if(!config) throw Error('node engines/kerr/cli/render.js sequence.json outputDir settings.json [first [last]]')
  const seq=decodeSequence(readFileSync(input,'utf8'))
  const options=JSON.parse(readFileSync(config,'utf8'))
  let next=Number(first)
  const end=Number(last)
  if(!Number.isSafeInteger(next)||!Number.isSafeInteger(end)||next<0||end<next||end>=seq.frames.length)
    throw RangeError('invalid frame range')
  mkdirSync(out,{recursive:true})
  const stats={}
  const count=Math.min(8,availableParallelism(),end-next+1)
  const start=Date.now()
  const tasks=Array.from({length:count},()=>new Promise((resolve,reject)=>{
    const worker=new Worker(new URL(import.meta.url),{workerData:{seq,out,options}})
    worker.on('error',reject)
    worker.on('exit',code=>code?reject(Error('worker exit '+code)):resolve())
    const dispatch=()=>worker.postMessage(next<=end?next++:null)
    worker.on('message',({index,result})=>{
      stats[index]=result
      if(result.error) process.exitCode=1
      if(Object.keys(stats).length%24===0) console.log(Object.keys(stats).length,'frames')
      dispatch()
    })
    dispatch()
  }))
  await Promise.all(tasks)
  const totals={}
  for(const frame of Object.values(stats))
    for(const [k,n] of Object.entries(frame)) totals[k]=(totals[k]??0)+n
  console.log(totals,(Date.now()-start)/1000,'s')
  writeFileSync(join(out,'stats-'+first+'-'+last+'.json'),JSON.stringify({input,options,fps:seq.fps,totals,stats},null,2))
} else {
  const {seq,out,options}=workerData
  parentPort.on('message',index=>{
    if(index===null) return parentPort.close()
    const image=renderFrame(seq,index,options)
    save(join(out,String(index).padStart(4,'0')),image,options.linear)
    parentPort.postMessage({index,result:image.stats})
  })
}
