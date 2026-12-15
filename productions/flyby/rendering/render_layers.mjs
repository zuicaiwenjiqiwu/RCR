import {readFileSync,writeFileSync,mkdirSync,existsSync,renameSync} from 'node:fs';
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads';
import {availableParallelism} from 'node:os';
import {join} from 'node:path';
import {decodeSequence,skyRGB,renderFrame,environmentFrame,skyMean,cameraPose} from '../../../engines/kerr/src/index.js';
if(isMainThread){
 const [, , type, mode='full']=process.argv;
 const run=process.env.RCR_SHORT_DIR||'output/short';
 if(!['external','cabin'].includes(type))throw Error('shot name');
 const seq=decodeSequence(readFileSync(join(run,type+'.json'),'utf8'));
 const config=JSON.parse(readFileSync('engines/kerr/examples/observation_window.json'));
 const o=join(run,type+'-'+mode);mkdirSync(o,{recursive:true});
 const n=seq.frames.length;
 let queue=mode==='scout'?[0,Math.floor(n/4),Math.floor(n/2),Math.floor(n*3/4),n-1]:
   [...Array(n).keys()];
 if (mode==='full') {
  const lo=+(process.env.RCR_FIRST??0), hi=+(process.env.RCR_LAST??(n-1));
  queue=queue.filter(i=>i>=lo&&i<=hi);
  if (process.env.RCR_RESUME==='1') queue=queue.filter(i=>!existsSync(join(o,String(i).padStart(4,'0'),'meta.json')));
 }
 const count=queue.length;
 const N=Math.min(queue.length,+(process.env.RCR_RAY_JOBS||8),availableParallelism());
 let hit=0;
 await Promise.all(Array.from({length:N},()=>new Promise((res,rej)=>{
  const w=new Worker(new URL(import.meta.url),{workerData:{seq,config,o,mode,type}});
  const go=()=>w.postMessage(queue.shift()??null);
  w.on('message',i=>{hit++;if(hit%12===0||hit===count)console.log(type,mode,hit,'/',count);go()});w.on('error',rej);w.on('exit',c=>c?rej(new Error('worker '+c)):res());go()
 })));
}else{
 const {seq,config,o,mode,type}=workerData, {skyTint:tint,skyBand:band}=config;
 const n=seq.frames.length;
 function sky(dir,g,span){
  const base=skyRGB(dir,g,span);
  const [x,y,z]=dir;const b=band.normal[0]*x+band.normal[1]*y+band.normal[2]*z;
  const sigma=Math.hypot(band.width,span??0), texture=.84+.16*Math.sin(15*x+11*z+3*Math.sin(13*y));
  const glow=Math.exp(-((b/sigma)**2))*texture*band.width/sigma*Math.min(2.5,g**3);
  return base.map((c,i)=>c*tint[i]+glow*band.radiance[i])
 }
 parentPort.on('message',i=>{
  if(i===null)return parentPort.close();
  const f=seq.frames[i],q={frames:[f]},w=mode==='scout'?256:(+(process.env.RCR_WIDTH||640));
  const args={width:w,step:+(process.env.RCR_RAY_STEP||.105),level:mode==='scout'?0:+(process.env.RCR_RAY_LEVEL||1),temporal:1,disk:null,sky,hdrOnly:true};
  const p=renderFrame(q,0,args), key=i%(+(process.env.RCR_LIGHT_STRIDE||12))===0||i===n-1;
  const e=(type==='cabin'&&(key||mode==='scout'))?environmentFrame(q,0,{...args,width:mode==='scout'?128:320,level:0}):null;
  const path=join(o,String(i).padStart(4,'0'));mkdirSync(path,{recursive:true});
  if(p.stats.error||e?.stats.error)throw Error('unresolved '+type+' '+i+' '+p.stats.error+' '+e?.stats.error);
  writeFileSync(join(path,'bg.rgb'),Buffer.from(p.hdr.buffer));
  if(e)writeFileSync(join(path,'env.rgb'),Buffer.from(e.hdr.buffer));
  writeFileSync(join(path,'meta.tmp'),JSON.stringify({i,width:w,height:p.height,envWidth:e?.width,op:cameraPose(f.camera),stats:p.stats,envStats:e?.stats,mean:e?skyMean(e):null}));
  renameSync(join(path,'meta.tmp'),join(path,'meta.json'));
  parentPort.postMessage(i)
 });
}
