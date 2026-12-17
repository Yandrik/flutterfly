"""Measure the actual live encoder bridge on identical captured RGBA frames.
Software decoding measures reconstruction, not browser or hardware decoder latency.
Use --capture-port with an active hardware-video or raw native viewer, or --rgba.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile
import threading
import time

import live_video as video
from probe_stream_codecs import capture_rgba


def colored_detail_metrics(source, decoded, w, h, count):
    """Deterministic sparse sampling, reference-only mask excludes neutral dark background.
    Not a cell segmentation metric; intentionally supplements whole-image PSNR/SSIM.
    """
    samples=0; squared=0; chroma=0; stride=13
    with source.open('rb') as a, decoded.open('rb') as b:
        for frame in range(count):
            ref=a.read(w*h*4); got=b.read(w*h*4)
            if len(ref)!=w*h*4 or len(got)!=len(ref): raise ValueError('Incomplete RGB metric frames')
            for i in range((frame%stride)*4,len(ref),stride*4):
                r,g,blue=ref[i],ref[i+1],ref[i+2]
                if max(r,g,blue)<48 or max(r,g,blue)-min(r,g,blue)<20: continue
                dr,dg,db=r-got[i],g-got[i+1],blue-got[i+2]
                samples+=1; squared+=dr*dr+dg*dg+db*db
                chroma+=abs(dr-dg)+abs(db-dg)
    return {'colored_samples':samples,'colored_rgb_psnr_db':round(10*math.log10(255**2*3*samples/squared),3) if squared else ('inf' if samples else None),
            'colored_chroma_mae':round(chroma/(2*samples),3) if samples else None}


def decode_metrics(ffmpeg, mode, packets, source, w, h, fps, directory):
    path=Path(directory)/('stream.ivf' if mode=='av1' else 'stream.h264')
    with path.open('wb') as out:
        if mode=='av1':
            out.write(struct.pack('<4sHH4sHHIIII',b'DKIF',0,32,b'AV01',w,h,fps,1,len(packets),0))
        for i,packet in enumerate(packets):
            if mode=='av1':out.write(struct.pack('<IQ',len(packet),i))
            out.write(packet)
    decoded=Path(directory)/'decoded.rgba'
    subprocess.run([ffmpeg,'-v','error','-xerror','-y','-threads','2','-i',str(path),'-filter_threads','1','-vf','scale=in_color_matrix=bt709:in_range=tv,format=rgba','-f','rawvideo',str(decoded)],check=True,timeout=60)
    if decoded.stat().st_size!=w*h*4*len(packets):raise ValueError('Decoded frame count mismatch')
    raw=['-f','rawvideo','-pixel_format','rgba','-video_size',f'{w}x{h}','-framerate',str(fps)]
    p=subprocess.run([ffmpeg,'-hide_banner','-filter_complex_threads','1',*raw,'-i',str(source),*raw,'-i',str(decoded),'-filter_complex','[0:v]format=gbrp,split=2[r1][r2];[1:v]format=gbrp,split=2[d1][d2];[d1][r1]psnr[p];[d2][r2]ssim[s]','-map','[p]','-map','[s]','-frames:v',str(len(packets)),'-f','null','-'],capture_output=True,text=True,check=True,timeout=60)
    psnr=re.findall(r'PSNR .*?average:([\d.]+|inf)',p.stderr);ssim=re.findall(r'SSIM .*?All:([\d.]+)',p.stderr)
    if not psnr or not ssim:raise ValueError('Quality metrics unavailable')
    return {'rgb_psnr_db':float(psnr[-1]) if psnr[-1]!='inf' else 'inf','rgb_ssim':float(ssim[-1]),'decoded_frames':len(packets),**colored_detail_metrics(source,decoded,w,h,len(packets))}


def trial(ffmpeg,encoder,source,w,h,fps,count,directory,policy=video.DEFAULT_POLICY,chroma="420"):
    packets=[];latencies=[];keys=0;error=[];codecs=[];event=threading.Event()
    def output(session,header,started,drops,data,key,codec,index):
        nonlocal keys
        packets.append(data);codecs.append(codec);latencies.append((time.perf_counter()-started)*1000);keys+=int(key);event.set()
    def failed(session,message):error.append(message);event.set()
    session=video.EncoderSession(ffmpeg,encoder,w,h,fps,output,failed,policy,chroma)
    try:
        with source.open('rb') as f:
            for i in range(count):
                raw=f.read(w*h*4)
                if len(raw)!=w*h*4:raise ValueError('Incomplete RGBA capture')
                event.clear()
                writer=threading.Thread(target=video._probe_send,args=(session,bytes(58)+raw,event),daemon=True);writer.start()
                if not event.wait(video.STARTUP_STALL) or error or len(packets)!=i+1:raise RuntimeError(error[-1] if error else 'Encoder failed/stalled')
    finally:session.stop()
    mode='av1' if 'av1' in encoder else 'h264'
    return {'encoder':encoder,'policy':policy,'chroma':'4:4:4' if chroma=='444' else '4:2:0','codec':codecs[0],'rate_control':video.rate_policy(encoder,w,h,fps,policy),'frames':count,'keyframes':keys,'payload_mbps':round(sum(map(len,packets))*8*fps/count/1e6,3),'bridge_p50_ms':round(statistics.median(latencies),3),'bridge_p95_ms':round(sorted(latencies)[max(0,(95*count+99)//100-1)],3),**decode_metrics(ffmpeg,mode,packets,source,w,h,fps,directory)}


def main():
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--rgba',type=Path);src.add_argument('--capture-port',type=int);src.add_argument('--diagnose',action='store_true',help='Print encoder qualification without capturing frames')
    p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720);p.add_argument('--fps',type=int,default=60);p.add_argument('--frames',type=int,default=48);p.add_argument('--world',type=int,default=0,choices=(0,1,2));p.add_argument('--encoder',action='append',choices=(*video.HARDWARE_ENCODERS,'libaom-av1','libx264'));p.add_argument('--out',type=Path);p.add_argument('--compare',action='store_true',help='Compare v0.58 baseline and fidelity policy on identical frames');p.add_argument('--compare-444',action='store_true',help='Add an offline H.264 4:4:4 fidelity trial (NVENC/libx264 only; no browser compatibility claim)');a=p.parse_args()
    hardware=video.capability_report()
    if a.diagnose:
        text=json.dumps(hardware,indent=2);print(text)
        if a.out:a.out.write_text(text+'\n',encoding='utf-8')
        return
    ff=video.ffmpeg_path()
    if not ff:p.error('FFmpeg unavailable. Run the platform Start-FLUTTER launcher (provisions FFmpeg), or set FLUTTER_FFMPEG to a valid executable.')
    if not (1<=a.frames<=240 and 1<=a.fps<=120 and 16<=a.width<=4096 and 16<=a.height<=4096 and a.width%2==a.height%2==0):p.error('Invalid dimensions, FPS or count')
    encoders=a.encoder or [name for name,check in hardware['checks'].items() if check['status']=='Qualified']
    if not encoders:
        p.error('No qualified hardware encoder. Run with --diagnose for details, or explicitly select a software reference encoder.')
    with tempfile.TemporaryDirectory(prefix='flutter-live-benchmark-') as td:
        source=a.rgba;captured=None
        if a.capture_port:
            source=Path(td)/'source.rgba'
            try:(a.width,a.height),captured=capture_rgba(a.capture_port,a.world,a.frames,source,60)
            except (OSError,ValueError) as e:p.error(str(e))
        if source.stat().st_size<a.width*a.height*4*a.frames:p.error('Incomplete source')
        report={'size':[a.width,a.height],'fps':a.fps,'frames':a.frames,'capture':captured,'clock':{'name':'perf_counter','resolution_seconds':time.get_clock_info('perf_counter').resolution},'scope':'Actual live bridge, one outstanding frame at a time; includes CPU pipe upload, conversion, encode, framing; software reconstruction only; not sustained throughput or GPU/browser latency. Payload Mbps normalized to requested FPS; capture may sample irregular simulation ticks. Colored metrics sample reference pixels with max RGB >=48 and chroma span >=20, stride 13 with rotating phase; not segmentation or a direct biological fidelity metric. RGB aggregate metrics alone do not establish membrane/fluorescence fidelity.','results':[],'hardware':hardware}
        for enc in encoders:
            policies=video.POLICIES if a.compare and enc in video.HARDWARE_ENCODERS else (video.DEFAULT_POLICY,)
            trials=[(policy,'420') for policy in policies]
            if a.compare_444 and enc in ('h264_nvenc','libx264'):trials.append((video.DEFAULT_POLICY,'444'))
            for policy,chroma in trials:
                try:report['results'].append(trial(ff,enc,source,a.width,a.height,a.fps,a.frames,td,policy,chroma))
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:report['results'].append({'encoder':enc,'policy':policy,'chroma':chroma,'error':str(e)})
        text=json.dumps(report,indent=2);print(text)
        if a.out:a.out.write_text(text+'\n',encoding='utf-8')

if __name__=='__main__':main()
