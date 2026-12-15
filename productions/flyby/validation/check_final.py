"""Check timeline, source PNGs, final decode and score alignment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_batches import D,stamp,sha,cv2,np,subprocess,json,Path
from finish import score
movie=D/'flyby_1080p.mp4'
def probe(*args):
 return json.loads(subprocess.check_output(['ffprobe','-v','error',*args,'-of','json',movie]))
def samples(path):
 raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',path,'-map','0:a:0','-ar','48000','-ac','1','-f','f32le','-'])
 return np.frombuffer(raw,'<f4')
def audio():
 orig=samples(score)
 got=samples(movie)
 assert len(orig)==960000 and len(got)>=len(orig)
 result=[]
 for start in [4800,432000,851200]:
  ref=orig[start:start+96000]
  window=got[start-2400:start+98400]
  corr=cv2.matchTemplate(window[:,None],ref[:,None],cv2.TM_CCORR_NORMED)
  result.append(dict(lag_samples=int(corr.argmax())-2400,correlation=float(corr.max())))
 return result
def check():
 info=probe('-count_frames','-show_entries','stream=codec_name,width,height,avg_frame_rate,r_frame_rate,start_time,duration,nb_read_frames,sample_rate:format=duration,size:format_tags=comment')
 print(info,flush=True)
 v,a=info['streams']
 assert [v['width'],v['height'],v['avg_frame_rate'],v['nb_read_frames']]==[1920,1080,'24/1','480']
 assert float(v['start_time'])==float(a['start_time'])==0 and float(v['duration'])==float(a['duration'])==float(info['format']['duration'])==20
 assert 'Scott Buckley' in info['format']['tags']['comment']
 times=probe('-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time')['frames']
 assert len(times)==480 and all(abs(float(t['best_effort_timestamp_time'])-i/24)<1e-6 for i,t in enumerate(times))
 subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',movie,'-map','0','-f','null','-'],check=True)
 info['audio']=audio()
 print(info['audio'],flush=True)
 cap=cv2.VideoCapture(str(movie))
 seen={};srcseen={};frames=[];thumbs=[]
 assert len(list((D/'cut').glob('*.png')))==480
 for i in range(480):
  ok,im=cap.read()
  assert ok and im.shape==(1080,1920,3)
  src=cv2.imread(str(D/'cut'/f'{i:04}.png'))
  assert src.shape==im.shape
  y=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  row=dict(i=i,mean=float(y.mean()),peak=int(y.max()),psnr=cv2.PSNR(im,src))
  if i:row['difference']=float(cv2.absdiff(y,prev).mean())
  prev=y
  for key,record,array in [('source_repeat',srcseen,src),('decoded_repeat',seen,im)]:
   import hashlib
   digest=hashlib.sha256(array).digest()
   if digest in record:row[key]=record[digest]
   record[digest]=i
  frames.append(row)
  if i in (0,20,40,41,42,43,54,126,150,208,209,210,211,306,330,400,431,448,449,450,451,457,468,479):
   thumbs.append(cv2.resize(im,(320,180),interpolation=cv2.INTER_AREA))
 assert not cap.read()[0]
 cap.release()
 cv2.imwrite(str(D/'cuts.png'),np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]))
 info['sha256']=sha(movie)
 info['proofs']={}
 proofs=D/'baseline/proofs.json'
 for entry in (json.loads(proofs.read_text(encoding='utf-8-sig')) if proofs.is_file() else []):
  old=Path(entry['Path']);new=D/'cut'/old.name
  info['proofs'][old.name]=sha(new)==entry['Hash'].lower()
  if not info['proofs'][old.name] and old.exists():
   delta=cv2.absdiff(cv2.imread(str(new)),cv2.imread(str(old)))
   print('Proof delta',old.name,float(delta.mean()),int(delta.max()))
 info['action_repeats']=[f['i'] for f in frames[42:450] if 'source_repeat' in f or 'decoded_repeat' in f]
 info['dark']=[f['i'] for f in frames if f['peak']<25]
 info['min_psnr']=min(f['psnr'] for f in frames)
 info['motion_min_difference']=min(f['difference'] for f in frames[43:449])
 print({k:v for k,v in info.items() if k not in ['streams','programs','format']})
 stamp(D/'frames.json',frames)
 stamp(D/'validation.json',info)
if __name__=='__main__':check()
