import {readFile,mkdir,writeFile,realpath} from 'node:fs/promises'
import {dirname,resolve} from 'node:path'
import {compileScene,encodeSequence,tetradError} from '../src/index.js'

try {
  const [input,output]=process.argv.slice(2)
  if(!input || !output) throw Error('Usage: node engines/kerr/cli/cli.js scene.json sequence.json')
  const source=await realpath(input)
  const target=await realpath(output).catch(()=>resolve(output))
  if(source===target) throw Error('input and output must differ')
  const seq=compileScene(JSON.parse(await readFile(source,'utf8')))
  const data=encodeSequence(seq)
  await mkdir(dirname(output),{recursive:true})
  await writeFile(output,data)
  console.log(seq.frames.length,'frames, max tetrad residual',
    seq.frames.reduce((m,f)=>Math.max(m,tetradError(f)),0),'->',output)
} catch(error){
  console.error(error.message)
  process.exitCode=1
}
