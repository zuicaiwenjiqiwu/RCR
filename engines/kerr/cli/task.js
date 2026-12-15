import {spawnSync} from 'node:child_process'
import {join} from 'node:path'
import {parseArgs} from 'node:util'

const {values} = parseArgs({options: Object.fromEntries(
  ['scene','settings','output','frame'].map(key=>[key,{type:'string'}]))})
const sequence = join(values.output, 'sequence.json')
function invoke(script, ...args) {
  const proc = spawnSync(process.execPath, [join(import.meta.dirname, script), ...args], {stdio:'inherit'})
  if (proc.error) throw proc.error
  if (proc.status !== 0) process.exit(proc.status ?? 1)
}
invoke('cli.js', values.scene, sequence)
invoke('render.js', sequence, values.output, values.settings, values.frame)
