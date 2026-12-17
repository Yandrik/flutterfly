"""Optional local codec capability probe; not part of the live streaming path.

Uses an existing FFmpeg executable. Actually encodes and software-decodes a
short sequence, rather than treating `ffmpeg -encoders` as hardware evidence.
No installs, downloads, server changes or simulation work are performed.
"""
import argparse
import json
from pathlib import Path
import re
from ffmpeg_runtime import ffmpeg_path
import subprocess
import tempfile
import time
import struct
from urllib.request import urlopen, Request
from urllib.parse import urlencode


CANDIDATES = (
    ("h264_nvenc", "nv12", []),
    ("av1_nvenc", "nv12", []),
    ("hevc_nvenc", "nv12", []),
    ("h264_nvenc", "yuv444p", ["-profile:v", "high444p"]),
    ("h264_amf", "nv12", []),
    ("av1_amf", "nv12", []),
    ("hevc_amf", "nv12", []),
    ("libx264", "yuv420p", ["-preset", "ultrafast"]),
    ("mjpeg", "yuvj444p", ["-q:v", "2"]),
)


def invoke(args, timeout):
    start = time.perf_counter()
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout, check=False, encoding="utf-8", errors="replace")
        return p.returncode, p.stdout, p.stderr, round(time.perf_counter()-start, 3)
    except subprocess.TimeoutExpired:
        return -1, "", "Timed out", round(time.perf_counter()-start, 3)
    except OSError as e:
        return -1, "", str(e), round(time.perf_counter()-start, 3)


def capture_rgba(port, world, frames, path, timeout):
    """Read existing local stream; no presentation or simulation changes."""
    base=f'http://127.0.0.1:{port}'
    start=time.perf_counter();deadline=start+timeout
    with urlopen(base+'/api/status', timeout=5) as response:
        status=json.load(response)
    if not status.get('native_observation') or not status.get('run'):
        raise ValueError('Start a native run with an active viewer first')
    with urlopen(base+'/api/meta',timeout=20) as response:meta=json.load(response)
    if status.get('native_input_formats',{}).get(str(world))=='GPU NV12 staging':
        raise ValueError('GPU NV12 staging active. Use ?stream=rgba for exact RGBA reference capture.')
    capture=bool(meta.get('native_stream_version'))
    if capture and status.get('native_presentation',{}).get('format') not in ('av1','h264','rgba'):
        raise ValueError('Capture requires automatic hardware video or ?stream=rgba (JPEG has no raw source cache)')
    endpoint='/api/native/capture' if capture else '/api/native'
    headers={'X-Flutter-Token':meta['token']} if capture else {}
    tag=''; size=None; sequences=[]
    with path.open('wb') as out:
        while len(sequences)<frames:
            if time.perf_counter()>=deadline: raise TimeoutError('Capture timed out; keep the native viewer visible and simulation running')
            q=urlencode(dict(run=status['run'],world=world,after=tag,wait=1))
            with urlopen(Request(base+endpoint+'?'+q,headers=headers),timeout=5) as response:
                if response.status==204:
                    time.sleep(.03);continue
                tag=response.headers.get('ETag',tag)
                head=response.read(46)
                if len(head)!=46 or head[:4] not in (b'FLN2',b'FLN3'):raise ValueError('Not a native image frame')
                if head[:4]==b'FLN3':
                    camera=response.read(12)
                    if len(camera)!=12:raise ValueError('Truncated camera metadata')
                    head+=camera
                seq,tick,_,w,h,fmt=struct.unpack_from('<IIIHHB',head,4)
                if fmt!=0:raise ValueError('Open the viewer with ?stream=rgba before capture')
                if struct.unpack_from('<I',head,42)[0]!=world:raise ValueError('Wrong world')
                if not (16<=w<=4096 and 16<=h<=4096 and w%2==h%2==0):raise ValueError('Capture requires even dimensions between 16 and 4096')
                if size is None:size=(w,h)
                if size!=(w,h):raise ValueError('Do not resize the viewer during capture')
                n=w*h*4
                if n*frames>512*1024*1024:raise ValueError('Capture exceeds 512 MiB; reduce frame count or resolution')
                if int(response.headers.get('Content-Length','0'))!=len(head)+n:raise ValueError('Bad raw frame length')
                data=response.read(n)
                if len(data)!=n:raise ValueError('Truncated raw frame')
                if sequences and sequences[-1]['seq']==seq:continue
                out.write(data);sequences.append({'seq':seq,'tick':tick,'capture_ms':round((time.perf_counter()-start)*1000,3)})
    return size,sequences


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ffmpeg', default=None, help='existing executable path (default: PATH)')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, default=60)
    p.add_argument('--frames', type=int, default=24)
    p.add_argument('--rgba', type=Path, help='optional tightly packed RGBA8 frames at specified dimensions')
    p.add_argument('--timeout', type=int, default=20, help='timeout per encode/decode in seconds')
    p.add_argument('--out', type=Path, help='optional JSON report')
    p.add_argument('--capture-port', type=int, help='capture raw source from active hardware-video or RGBA viewer, e.g. 8000')
    p.add_argument('--world', type=int, choices=(0,1,2), default=0)
    p.add_argument('--bitrate', type=int, default=30, help='target inter-frame video bitrate in Mbps')
    p.add_argument('--encoder', action='append', help='restrict trials to this encoder name; repeat for several')
    a=p.parse_args()
    if not (16<=a.width<=4096 and 16<=a.height<=4096 and a.width%2==a.height%2==0 and 1<=a.fps<=120 and 1<=a.frames<=240 and 1<=a.timeout<=120):
        p.error('Even dimensions 16–4096, FPS 1–120, frames 1–240, timeout 1–120')
    if not 1<=a.bitrate<=200:p.error('Bitrate must be 1–200 Mbps')
    if a.capture_port is not None and (a.rgba or not 1<=a.capture_port<=65535):p.error('Use either --rgba or a valid --capture-port')
    capture_dir=None; capture_frames=None
    if a.capture_port is not None:
        capture_dir=tempfile.TemporaryDirectory(prefix='flutter-codec-capture-')
        a.rgba=Path(capture_dir.name)/'frames.rgba'
        try:
            (a.width,a.height),capture_frames=capture_rgba(a.capture_port,a.world,a.frames,a.rgba,a.timeout)
        except (OSError,ValueError) as exc:
            capture_dir.cleanup();p.error(str(exc))
    if a.rgba and (not a.rgba.is_file() or a.rgba.stat().st_size < a.width*a.height*4*a.frames):
        p.error('RGBA file has fewer than the requested number of complete frames')
    ffmpeg=a.ffmpeg or ffmpeg_path()
    report={'input': 'provided RGBA8' if a.rgba else 'synthetic testsrc2',
            'size':[a.width,a.height], 'fps':a.fps, 'frames':a.frames,
            'scope':'Process-level smoke test, including CPU input upload, encoder start/flush and file output. Software decode only. Not live latency, quality, browser acceleration, zero-copy or a simulation benchmark.',
            'results':[], 'target_video_mbps':a.bitrate,'captured_frames':capture_frames}
    if not ffmpeg:
        report['status']='FFmpeg not found; pass --ffmpeg or install separately if desired.'
    else:
        rc, stdout, stderr, _=invoke([ffmpeg,'-hide_banner','-encoders'],a.timeout)
        if rc:
            report['status']='Could not enumerate encoders';report['error']=stderr[-1500:]
        else:
            report['status']='Completed capability attempts'
            names=set(re.findall(r'^\s*V[A-Z.]{5}\s+(\S+)',stdout,flags=re.MULTILINE))
            input_args=(['-f','rawvideo','-pixel_format','rgba','-video_size',f'{a.width}x{a.height}','-framerate',str(a.fps),'-i',str(a.rgba.resolve())] if a.rgba else
                        ['-f','lavfi','-i',f'testsrc2=size={a.width}x{a.height}:rate={a.fps}'])
            with tempfile.TemporaryDirectory(prefix='flutter-codec-probe-') as tmp:
                for i,(name,pix,extra) in enumerate(CANDIDATES):
                    if a.encoder and name not in a.encoder:continue
                    result={'encoder':name,'pixel_format':pix,'listed':name in names}
                    report['results'].append(result)
                    if name not in names: continue
                    path=Path(tmp)/f'{i}.mkv'
                    # One persistent encoder process per sequence, no B frames for
                    # inter-frame live candidates. CPU upload and container included.
                    options=list(extra)
                    if name!='mjpeg':
                        options+=['-g',str(a.fps),'-bf','0','-b:v',f'{a.bitrate}M','-maxrate',f'{a.bitrate}M','-bufsize',f'{max(1,a.bitrate//2)}M']
                    if name=='libx264':options+=['-tune','zerolatency']
                    if name.endswith('_nvenc'):options+=['-preset','p1','-tune','ull','-rc','cbr','-zerolatency','1','-rc-lookahead','0']
                    cmd=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-y','-filter_threads','1',*input_args,'-frames:v',str(a.frames),'-an','-c:v',name,'-pix_fmt',pix,*options,'-threads','2',str(path)]
                    rc,_,err,elapsed=invoke(cmd,a.timeout)
                    result.update(encode_exit=rc,encode_wall_seconds=elapsed,encoded=rc==0 and path.is_file() and path.stat().st_size>0)
                    if not result['encoded']:
                        result['error']=err[-1500:];continue
                    result['container_bytes']=path.stat().st_size
                    result['container_mbps']=round(result['container_bytes']*8*a.fps/a.frames/1e6,3)
                    result['batch_encode_fps']=round(a.frames/max(.001,elapsed),2)
                    rc,_,err,elapsed=invoke([ffmpeg,'-hide_banner','-loglevel','error','-xerror','-nostdin','-threads','2','-i',str(path),'-map','0:v:0','-f','null','-'],a.timeout)
                    result.update(software_decode_exit=rc,software_decode_wall_seconds=elapsed,software_decode_ok=rc==0)
                    if rc: result['decode_error']=err[-1500:]
    if capture_dir:capture_dir.cleanup()
    text=json.dumps(report,indent=2)
    print(text)
    if a.out:a.out.write_text(text+'\n',encoding='utf-8')

if __name__=='__main__': main()
