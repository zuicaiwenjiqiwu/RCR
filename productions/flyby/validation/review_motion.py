"""Frame-by-frame review of the two native-resolution motion tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_batches import D,cv2,np,stamp
def review(shot,start):
 cap=cv2.VideoCapture(str(D/(shot+'-motion.mp4')))
 tiles=[]
 sky=[]
 records=[]
 for j in range(24):
  i=start+j
  a=cv2.imread(str(D/'cut'/f'{i:04}.png'))
  ok,v=cap.read()
  assert ok and v.shape==a.shape==(1080,1920,3)
  y=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
  # Include the star field, thin arcs and shadow edge, excluding foreground.
  region=y[240:460,460:1460]
  sky.append(region)
  rec={'frame':i,'sky':float(region.mean()),'psnr':cv2.PSNR(a,v)}
  if shot=='external':
   ship=cv2.imread(str(D/'ship/frames'/f'{i-42:04}.png'),-1)
   alpha=ship[:,:,3]
   x0,y0,w,h=cv2.boundingRect((alpha>127).astype('uint8'))
   rec['bounds']=[x0,y0,w,h]
   # The composite cannot be darker than the transmitted background
   # in any channel. Ignore bloom (nonnegative) for a conservative bound.
   path=D/'external-full'/f'{i-42:04}'/'bg.rgb'
   hdr=np.memmap(path,np.float32,'r',shape=(1080,1920,3))
   edge=(alpha>0)&(alpha<255)
   b=hdr[edge]*2**1.15
   lower=b/(1+b)*(1-alpha[edge,None]/255.)
   threshold=np.where(lower<=.0031308,12.92*lower,1.055*lower**(1/2.4)-.055)*255
   rec['edge_pixels']=int(edge.sum())
   rec['edge_violations']=int(np.any(a[edge][:,::-1]+.51<threshold,axis=1).sum())
   roi=a[510:716,430:1030]
  else:
   rail=a[900:980,300:1600,0].astype(float)
   rec['left']=float(rail[:,:400].mean())
   rec['right']=float(rail[:,-400:].mean())
   rec['center']=float(np.average(np.arange(1300),weights=rail.mean(axis=0)))
   roi=a[812:1018,110:710]
  tile=cv2.resize(np.vstack([a[260:370,620:1220],roi]),(320,168),interpolation=cv2.INTER_AREA)
  cv2.putText(tile,str(i),(6,18),0,.5,(160,210,240),1,cv2.LINE_AA)
  tiles.append(tile)
  records.append(rec)
 assert not cap.read()[0]
 cap.release()
 for k in range(1,23):
  # Lower bound on fast impulses after allowing for nearby motion.
  c=sky[k].astype('int16')
  peaks=np.maximum(*[cv2.dilate(s,np.ones((7,7),np.uint8)) for s in (sky[k-1],sky[k+1])])
  impulse=(c-peaks)
  records[k]['transients_over_40']=int((impulse>40).sum())
  records[k]['peak']=int(impulse.max())
 stamp(D/(shot+'-qc.json'),records)
 cv2.imwrite(str(D/(shot+'-review.png')),np.vstack([np.hstack(tiles[k:k+4]) for k in range(0,24,4)]))
 for field in records[1]:
  if field=='bounds':continue
  vals=[row[field] for row in records if field in row]
  print(shot,field,round(min(vals),3),round(max(vals),3),'max delta',round(float(max(abs(np.diff(vals)))),3))
if __name__=='__main__':
 review('external',126)
 review('cabin',306)
