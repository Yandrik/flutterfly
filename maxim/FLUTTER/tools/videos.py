"""Opt-in, exact-tick video jobs. No dependency other than ffmpeg for export.

The producer is a separate FLUTTER process. The queue is lossless and bounded;
interactive FLV/FLF streams remain latest-only. Browser RGBA is accepted in order.
"""
from collections import deque
from pathlib import Path
from ffmpeg_runtime import ffmpeg_path
import json, os, re, secrets, shutil, socket, struct, subprocess, threading, time

MAX_QUEUE=8
MAX_QUEUE_BYTES=64*1024*1024
MAX_PACKET=512*1024*1024
MAX_JOBS=4
CRF={'compact':24,'high':20,'master':16}

def plain_name(name):
    return isinstance(name,str) and len(name)<=180 and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*\.mp4',name))

def validate_request(raw):
    if not isinstance(raw,dict):raise ValueError('Expected video request')
    def integer(key,lo,hi):
        x=raw.get(key)
        if type(x) is not int or not lo<=x<=hi:raise ValueError(f'Invalid {key}: {lo} to {hi}')
        return x
    width=integer('width',256,3840);height=integer('height',256,3840)
    if width%2 or height%2:raise ValueError('Video dimensions must be even')
    fps=integer('fps',10,60);seconds=integer('seconds',1,600);tpf=integer('ticks_per_frame',1,256)
    if fps*seconds>36000:raise ValueError('Too many frames')
    source=raw.get('from');quality=raw.get('quality');follow=raw.get('follow','off')
    if source not in ('start','now') or quality not in CRF or follow not in ('off','selected','organism'):raise ValueError('Invalid video source, quality or follow mode')
    world=integer('world',0,2)
    if source=='now' and world!=0:raise ValueError('From now supports world A only')
    style=raw.get('style')
    if not isinstance(style,dict) or not isinstance(style.get('appearance'),dict) or not isinstance(style.get('camera'),dict):raise ValueError('Missing view and appearance')
    camera=style['camera']
    import math
    for k,lo,hi in [('x',0,1),('y',0,1),('z',.5,4096)]:
        v=camera.get(k)
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid camera')
    app=style['appearance'];signals=style.get('signals',[])
    if not isinstance(signals,list) or len(signals)>13 or any(type(c) is not int or not 0<=c<13 for c in signals):raise ValueError('Invalid signal overlays')
    if app.get('color')=='groups' or app.get('clusters') or app.get('neighborLinks'):raise ValueError('Turn off tracked-group colors, clusters and retained neighbors before video export (analytical overlays are not supported yet).')
    bg=app.get('field','off');mask={'off':0,'resource':1,'density':2,'smooth':2,'reserve':32768,'food':65536,'polar':0x6000,'contours':0,'contoursFixed':0}.get(bg)
    if mask is None:raise ValueError('Unsupported field background')
    for c in signals:mask|=1<<(c+2)
    if follow=='selected':
        selected=style.get('selected')
        if not isinstance(selected,dict) or any(type(selected.get(k)) is not int or selected[k]<0 for k in ('slot','born')):raise ValueError('Select a living cell before choosing Follow cell')
    client=raw.get('client','')
    if not isinstance(client,str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,100}',client):raise ValueError('Invalid renderer ID')
    return dict(width=width,height=height,fps=fps,seconds=seconds,ticks_per_frame=tpf,frames=fps*seconds,world=world,source=source,quality=quality,follow=follow,style=style,field_mask=mask,client=client,preset_name=str(raw.get('preset_name','FLUTTER'))[:100])


def exact(conn,n):
    data=bytearray(n);v=memoryview(data);at=0
    while at<n:
        got=conn.recv_into(v[at:])
        if not got:raise EOFError()
        at+=got
    return data

class VideoFeed:
    def __init__(self,start,every,frames):
        self.start=start;self.every=every;self.total=frames;self.items=deque();self.nbytes=0;self.received=0;self.released=0
        self.cv=threading.Condition();self.closed=False;self.finished=False;self.error=None;self.conn=None
        self.listener=socket.socket();self.listener.bind(('127.0.0.1',0));self.listener.listen(1);self.listener.settimeout(.2)
        self.port=self.listener.getsockname()[1];self.token=secrets.token_hex(32)
        self.thread=threading.Thread(target=self.receive,daemon=True);self.thread.start()
    def receive(self):
        try:
            while not self.closed:
                try:self.conn,_=self.listener.accept();break
                except socket.timeout:continue
            else:return
            with self.conn as conn:
                conn.settimeout(10)
                if exact(conn,64)!=self.token.encode():raise ValueError('Invalid video producer token')
                conn.settimeout(None)
                while True:
                    with self.cv:
                        self.cv.wait_for(lambda:self.closed or len(self.items)<MAX_QUEUE)
                        if self.closed:return
                    kind,n=struct.unpack('<BI',exact(conn,5))
                    if kind!=5 or not 24<=n<=MAX_PACKET:raise ValueError('Invalid ordered video packet')
                    with self.cv:
                        self.cv.wait_for(lambda:self.closed or not self.items or self.nbytes+n<=MAX_QUEUE_BYTES)
                        if self.closed:return
                    data=exact(conn,n)
                    if data[:4]!=b'FLR1':raise ValueError('Invalid recording envelope')
                    length=struct.unpack_from('<I',data,4)[0]
                    if not 16<=length<=n-8 or data[8:12] not in (b'FLV1',b'FLV2',b'FLV3'):raise ValueError('Invalid recording live frame')
                    tick=struct.unpack_from('<I',data,12)[0]
                    if tick!=self.start+self.received*self.every or self.received>=self.total:raise ValueError('Unexpected video frame tick')
                    if length<n-8 and (n-8-length<24 or data[8+length:12+length]!=b'FLF1' or struct.unpack_from('<I',data,12+length)[0]!=tick):raise ValueError('Mismatched recording fields')
                    with self.cv:
                        self.items.append((self.received,data));self.received+=1;self.nbytes+=n;self.cv.notify_all()
        except EOFError:
            if not self.closed and self.received!=self.total:self.error=f'Engine sent {self.received} of {self.total} video frames'
        except (OSError,ValueError) as e:
            if not self.closed:self.error=str(e)
        finally:
            self.listener.close()
            with self.cv:self.finished=True;self.cv.notify_all()
    def get(self,seq,timeout=10):
        with self.cv:
            self.cv.wait_for(lambda:self.closed or self.finished or any(i==seq for i,_ in self.items),timeout)
            return next((d for i,d in self.items if i==seq),None)
    def release(self,seq):
        with self.cv:
            if not self.items or self.items[0][0]!=seq:raise ValueError('Frame release out of order')
            _,data=self.items.popleft();self.nbytes-=len(data);self.released+=1;self.cv.notify_all()
    def close(self):
        with self.cv:self.closed=True;self.cv.notify_all()
        if self.conn:
            try:self.conn.shutdown(socket.SHUT_RDWR)
            except OSError:pass
        self.listener.close();self.thread.join(2)
        with self.cv:self.items.clear();self.nbytes=0

class Mp4Encoder:
    def __init__(self,ffmpeg,path,request):
        self.stderr=bytearray();self.proc=subprocess.Popen([ffmpeg,'-y','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgba','-s',f"{request['width']}x{request['height']}",'-r',str(request['fps']),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int','-c:v','libx264','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-crf',str(CRF[request['quality']]),'-preset','medium','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709','-movflags','+faststart+write_colr','-f','mp4',str(path)],stdin=subprocess.PIPE,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL)
        def drain():
            with self.proc.stderr as f:
                while True:
                    b=f.read(4096)
                    if not b:break
                    self.stderr.extend(b)
                    if len(self.stderr)>16384:del self.stderr[:-16384]
        self.reader=threading.Thread(target=drain,daemon=True);self.reader.start()
    def write(self,stream,n):
        remaining=n
        try:
            while remaining:
                b=stream.read(min(remaining,1024*1024))
                if not b:raise ValueError('Incomplete RGBA frame')
                self.proc.stdin.write(b);remaining-=len(b)
            self.proc.stdin.flush()
        except (BrokenPipeError,OSError) as e:
            self.reader.join(1);raise RuntimeError('ffmpeg: '+(self.stderr.decode('utf8','replace') or str(e))) from e
    def finish(self,cancel=None):
        try:self.proc.stdin.close()
        except BrokenPipeError:pass
        deadline=time.monotonic()+120
        while self.proc.poll() is None:
            if cancel and cancel.wait(.1):raise RuntimeError("Cancelled")
            if not cancel:time.sleep(.1)
            if time.monotonic()>deadline:raise RuntimeError("ffmpeg finalization timed out")
        rc=self.proc.returncode;self.reader.join(2)
        if rc:raise RuntimeError('ffmpeg: '+self.stderr.decode('utf8','replace'))
    def abort(self):
        if self.proc.poll() is None:self.proc.kill()
        try:self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:pass
        try:self.proc.stdin.close()
        except OSError:pass
        self.reader.join(1)

class VideoManager:
    def __init__(self,manager,directory,engine_args,stop_process,cwd):
        self.manager=manager;self.dir=Path(directory);self.engine_args=engine_args;self.stop_process=stop_process;self.cwd=cwd
        self.ffmpeg=ffmpeg_path();self.cv=threading.Condition();self.jobs={};self.queue=deque();self.closed=False
        self.cleanup();self.thread=threading.Thread(target=self.worker,daemon=True,name='flutter-videos');self.thread.start()
    def cleanup(self):
        if not self.dir.exists():return
        for path in self.dir.glob('.tmp-*'):
            m=re.match(r'\.tmp-(\d+)-',path.name)
            if not m:continue
            old=time.time()-path.stat().st_mtime>86400
            if os.name!='nt':
                try:os.kill(int(m[1]),0);old=False
                except ProcessLookupError:old=True
                except PermissionError:old=False
            if old:
                if path.is_dir():shutil.rmtree(path,ignore_errors=True)
                else:path.unlink(missing_ok=True)
    def status(self):
        with self.cv:
            rows=[{k:j[k] for k in ('id','label','state','frame','frames','error','width','height','fps','client','start_tick','ticks_per_frame')}|{'elapsed_s':max(0,time.monotonic()-j['started']) if j['started'] else 0} for j in self.jobs.values()]
        videos=[]
        if self.dir.exists():
            for path in sorted(self.dir.glob('*.mp4'),key=lambda p:p.stat().st_mtime,reverse=True):
                if not plain_name(path.name):continue
                try:
                    st=path.stat();info=json.loads(path.with_suffix('.json').read_text(encoding='utf8'));videos.append(dict(name=path.name,bytes=st.st_size,created_unix_ms=int(st.st_mtime*1000),info=info))
                except (OSError,ValueError):continue
        return {'ffmpeg':bool(self.ffmpeg),'jobs':rows,'videos':videos}
    def start(self,raw):
        if not self.ffmpeg:raise ValueError('Install ffmpeg with libx264 on PATH, then restart FLUTTER')
        r=validate_request(raw);m=self.manager;ident=secrets.token_hex(16)
        # Serialise scene capture against other manager commands, not against GPU ticks.
        with m.command:
            with self.cv:
                if sum(j['state'] not in ('failed','completed') for j in self.jobs.values())>=MAX_JOBS:raise ValueError('Video queue is full')
            with m.lock:
                state=m.state.copy();out=m.out;recovery=dict(m.recovery or {});config=dict(state.get('config') or {});ids=list(state.get('selection') or [])
            if not config or not out or raw.get('run')!=state.get('run') or not ids:raise ValueError('Select a current run first')
            if state['phase'] not in ('running','completed','stopped'):raise ValueError('Wait until the run is initialized')
            if r['world']>=len(ids):raise ValueError('Selected world is unavailable')
            if state.get('field_edited'):raise ValueError('Video replay after live physics toggles is not supported. Restart the run first.')
            self.dir.mkdir(parents=True,exist_ok=True)
            temp=self.dir/f'.tmp-{os.getpid()}-{ident}'
            temp.mkdir();resume=None;start=0
            try:
                if r['source']=='now':
                    if len(ids)!=1 or state['phase']!='running':raise ValueError('From now requires an active single-world run (paused is allowed)')
                    request=out/'checkpoint.request';pending=out/f'capture-{ident}.flcp';ack=out/f'capture-{ident}.done';tmp=out/f'capture-{ident}.req.tmp'
                    tmp.write_text(ident,encoding='ascii');os.replace(tmp,request)
                    deadline=time.monotonic()+30
                    try:
                        while not ack.exists():
                            if time.monotonic()>=deadline:raise RuntimeError('Checkpoint capture timed out')
                            time.sleep(.05)
                        reply=json.loads(ack.read_text());
                        if 'error' in reply:raise RuntimeError(reply['error'])
                        start=reply['tick'];resume=temp/'world.flcp';shutil.move(str(pending),str(resume))
                    finally:
                        request.unlink(missing_ok=True);ack.unlink(missing_ok=True);tmp.unlink(missing_ok=True)
                elif recovery.get('resume_checkpoint'):
                    resume,start=m.checkpoint_path(recovery['resume_checkpoint'])
                if start+(r['frames']-1)*r['ticks_per_frame']>2147483647:raise ValueError('Video tick horizon exceeds the engine limit')
                r.update(id=ident,label=r['preset_name'],state='queued',frame=0,error='',started=0,last_upload=0,config=config,ids=ids,resume=resume,start_tick=start,temp=temp,runtime_fields=int(bool(state.get('live_field_control'))),feed=None,encoder=None,io_lock=threading.Lock(),cancel=threading.Event())
                with self.cv:self.jobs[ident]=r;self.queue.append(ident);self.cv.notify_all()
            except BaseException:shutil.rmtree(temp,ignore_errors=True);raise
        return self.status()
    def job(self,ident):
        with self.cv:
            j=self.jobs.get(ident)
            if not j:raise ValueError('Video job not found')
            return j
    def style(self,ident):
        j=self.job(ident);return {k:j[k] for k in ('style','width','height','fps','frames','world','follow','start_tick','ticks_per_frame','frame','state','client','field_mask','config')}
    def claim(self,ident,client):
        if not isinstance(client,str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,100}',client):raise ValueError('Invalid renderer ID')
        with self.cv:
            j=self.job(ident)
            if j['state']!='rendering':raise ValueError('Video not rendering')
            if j['client']!=client and (j['frame']>0 or time.monotonic()-j['last_upload']<5):raise ValueError('Another tab owns this video. Retry the export if its renderer closed.')
            j['client']=client
        return self.style(ident)
    def get(self,ident,seq,client):
        with self.cv:
            j=self.job(ident)
            if j['state']!='rendering':return 410,b''
            if j['client']!=client or seq!=j['frame']:return 409,b''
            feed=j['feed']
        data=feed.get(seq)
        return (200,data) if data is not None else (410 if feed.finished else 204,b'')
    def upload(self,ident,seq,client,stream,n):
        j=self.job(ident)
        if n!=j['width']*j['height']*4:raise ValueError('Invalid RGBA frame length')
        with j['io_lock']:
            with self.cv:
                if j['state']!='rendering' or j['client']!=client or seq!=j['frame'] or seq>=j['frames']:return 409
                if j['feed'].get(seq,0) is None:return 409
            try:j['encoder'].write(stream,n)
            except Exception as e:
                with self.cv:j['error']=str(e);j['cancel'].set();self.cv.notify_all()
                raise
            j['feed'].release(seq)
            with self.cv:j['frame']+=1;j['last_upload']=time.monotonic();self.cv.notify_all()
        return 200
    def fail(self,ident,client,error):
        with self.cv:
            j=self.job(ident)
            if j['client']!=client or j['state']!='rendering':raise ValueError('Not the active renderer')
            j['error']=str(error or 'Renderer failed')[:2000];j['cancel'].set();self.cv.notify_all()
        return self.status()
    def cancel(self,ident):
        with self.cv:
            j=self.job(ident)
            if j['state']=='queued':
                self.queue.remove(ident);self.jobs.pop(ident);shutil.rmtree(j['temp'],ignore_errors=True)
            elif j['state'] in ('completed','failed'):self.jobs.pop(ident)
            else:j['state']='cancelling';j['cancel'].set();self.cv.notify_all()
        return self.status()
    def path(self,name):
        if not plain_name(name):raise ValueError('Invalid video name')
        path=self.dir/name
        if path.resolve().parent!=self.dir.resolve() or not path.is_file():raise ValueError('Video not found')
        return path
    def delete(self,name):
        path=self.path(name);path.unlink();path.with_suffix('.json').unlink(missing_ok=True);return self.status()
    def worker(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.closed or self.queue)
                if self.closed:return
                ident=self.queue.popleft();j=self.jobs[ident];j['state']='starting';j['started']=time.monotonic()
            self.render(j)
    def render(self,j):
        feed=proc=encoder=log=None;temp=j['temp'];output=temp/'render.mp4'
        try:
            if j['cancel'].is_set():raise RuntimeError('Cancelled')
            feed=VideoFeed(j['start_tick'],j['ticks_per_frame'],j['frames']);out=temp/'out';out.mkdir();(out/'view.settings').write_text('0 0')
            c=j['config']|{'ticks':0,'record_snapshots':False}
            args=self.engine_args(self.manager.engine,c,j['ids'],out)+['--video-every',str(j['ticks_per_frame']),'--video-frames',str(j['frames']),'--video-fields',str(j['field_mask']),'--video-runtime-fields',str(j['runtime_fields']),'--stream-port',str(feed.port),'--analysis-on-demand','--no-report-file']
            if j['resume'] is not None:args+=['--resume',str(j['resume'])]
            env=os.environ.copy();env['FLUTTER_STREAM_TOKEN']=feed.token
            for key in ('FLUTTER_ABLATION_CONFIG','FLUTTER_ABLATION_SHADERS','FLUTTER_REFERENCE_PORT'):env.pop(key,None)
            log=(temp/'engine.log').open('wb');proc=subprocess.Popen(args,cwd=self.cwd,stdout=log,stderr=subprocess.STDOUT,env=env)
            encoder=Mp4Encoder(self.ffmpeg,output,j)
            with self.cv:j.update(feed=feed,encoder=encoder,state='rendering',last_upload=time.monotonic());self.cv.notify_all()
            while True:
                with self.cv:
                    if j['cancel'].is_set():raise RuntimeError(j['error'] or 'Cancelled')
                    if j['frame']==j['frames']:break
                    elapsed=time.monotonic()-j['last_upload'];count=j['frame']
                    self.cv.wait(.1)
                if feed.error:raise RuntimeError(feed.error)
                if proc.poll() not in (None,0):raise RuntimeError(f'Video engine exited {proc.returncode}')
                if elapsed>(120 if count==0 else 20):raise RuntimeError('The render page was closed or stopped responding')
            if proc.wait(timeout=30)!=0:raise RuntimeError('Video engine failed at completion')
            if feed.received!=j['frames']:raise RuntimeError('Incomplete ordered frame sequence')
            encoder.finish(j['cancel'])
            base=re.sub(r'[^A-Za-z0-9-]+','-',j['preset_name']).strip('-')[:60] or 'FLUTTER';end=j['start_tick']+(j['frames']-1)*j['ticks_per_frame']
            name=f"{base}_s{c['seed']}_t{j['start_tick']}-{end}_{j['height']}p{j['fps']}";path=self.dir/(name+'.mp4');suffix=2
            while path.exists():path=self.dir/f'{name}_{suffix}.mp4';suffix+=1
            info={k:j[k] for k in ('preset_name','width','height','fps','seconds','ticks_per_frame','frames','start_tick','source','world','quality','follow','style')};info.update(seed=c['seed'],end_tick=end,config=j['config'],resolved_adapters=j['ids'],field_mask=j['field_mask'])
            side=path.with_suffix('.json');side.write_text(json.dumps(info,indent=2),encoding='utf8')
            try:os.replace(output,path)
            except BaseException:side.unlink(missing_ok=True);raise
            with self.cv:self.jobs.pop(j['id'],None)
        except BaseException as e:
            tail=''
            try:
                with (temp/'engine.log').open('rb') as f:f.seek(max(0,(temp/'engine.log').stat().st_size-4096));tail=f.read().decode('utf8','replace').strip()
            except OSError:pass
            with self.cv:
                if j['cancel'].is_set() and not j['error']:self.jobs.pop(j['id'],None)
                else:j['state']='failed';j['error']=str(e)+(('\n'+tail) if tail else '')
        finally:
            if feed:feed.close()
            if proc and proc.poll() is None:self.stop_process(proc)
            if encoder:encoder.abort()
            if log:log.close()
            shutil.rmtree(temp,ignore_errors=True)
    def close(self):
        with self.cv:
            self.closed=True
            for j in self.jobs.values():j['cancel'].set()
            for ident in self.queue:shutil.rmtree(self.jobs[ident]['temp'],ignore_errors=True)
            self.queue.clear();self.cv.notify_all()
        self.thread.join(10)
