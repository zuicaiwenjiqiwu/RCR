import {join} from 'node:path';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {compileScene,encodeSequence} from '../../../engines/kerr/src/index.js';
const out=process.env.RCR_SHORT_DIR||'output/short'; mkdirSync(out,{recursive:true});
const base=JSON.parse(readFileSync('engines/kerr/examples/inclined.json'));
const f=base.shots[0].keys;
const s0=structuredClone(base);s0.entities[0].X[1]=48;
s0.entities[0].velocity=[-.055,.015,.19];
s0.shots[0]={...s0.shots[0],id:'exterior',count:168,rate:+(process.env.RCR_EXTERIOR_RATE||11500),keys:[{...f[0],at:0,fovYDeg:28,orientation:[0,.080,-.006,Math.sqrt(1-.080**2-.006**2)]}]};
const s1=structuredClone(base);
s1.shots[0]={...s1.shots[0],id:'cabin',count:240,rate:+(process.env.RCR_CABIN_RATE||28000),keys:[{...f[0],at:0,fovYDeg:31.32,orientation:[0,.1044,-.0107,Math.sqrt(1-.1044**2-.0107**2)]}]};
for(const [n,s] of [['external',s0],['cabin',s1]]){let q=compileScene(s);writeFileSync(join(out,n+'.json'),encodeSequence(q));writeFileSync(join(out,n+'-scene.json'),JSON.stringify(s,null,2)); console.log(n,q.frames.length,[0, Math.floor(q.frames.length/2),q.frames.length-1].map(j=>q.frames[j].X.slice(1)));}
