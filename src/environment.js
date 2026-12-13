import {renderFrame} from './render.js'

// Blender world (X,Y,Z) = (psi,-r,-theta). Cycles panorama, top row first.
export function panoramaDirection({width,height},x,y) {
  const azimuth = Math.PI*(1-2*(x+.5)/width)
  const theta = Math.PI*(y+.5)/height
  return [-Math.sin(theta)*Math.sin(azimuth),-Math.cos(theta),
    Math.sin(theta)*Math.cos(azimuth)]
}

export function cameraPose(camera) {
  const [r,theta,psi,w]=camera.orientation
  return {wxyz:[w,psi,-r,-theta],lensMM:12/Math.tan(camera.fovYDeg*Math.PI/360)}
}

export function environmentFrame(seq,index,options={}) {
  const width=options.width??512
  if(!Number.isSafeInteger(width)||width<4||width%2) throw RangeError('panorama width')
  return renderFrame(seq,index,{...options,width,height:width/2,direction:panoramaDirection})
}

// Solid angle weighted mean of linear incident radiance over the whole sky.
export function skyMean({width,height,hdr}) {
  const result=[0,0,0]
  for(let y=0;y<height;y++){
    const weight=(Math.cos(y*Math.PI/height)-Math.cos((y+1)*Math.PI/height))/(2*width)
    for(let x=0;x<width;x++)
      for(let c=0;c<3;c++) result[c]+=weight*hdr[3*(width*y+x)+c]
  }
  return result
}
