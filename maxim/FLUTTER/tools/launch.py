"""Loopback-only FLUTTER manager. Python standard library only."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os, json, math, re, secrets, subprocess, sys, threading, time, webbrowser, io, zipfile, socket, struct, tempfile, shutil, errno
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
ROOT = Path(__file__).resolve().parent.parent
def application_version():
    section = None
    for line in (ROOT / 'Cargo.toml').read_text(encoding='utf-8').splitlines():
        text = line.split('#', 1)[0].strip()
        if text.startswith('[') and text.endswith(']'):
            section = text[1:-1].strip()
            continue
        if section == 'package.metadata.flutter' and '=' in text:
            key, value = text.split('=', 1)
            if key.strip() == 'application-version':
                version = value.strip().strip('"')
                if re.fullmatch(r'\d+\.\d+(?:\.\d+)?', version):
                    return version
                raise RuntimeError('Cargo.toml has an invalid Flutter application-version')
    raise RuntimeError('Cargo.toml is missing package.metadata.flutter.application-version')

APP_VERSION = application_version()
SMOKE_TICKS = 96
from videos import VideoManager
from observatory_edge import ObservatoryEdge
from live_video import VideoHub, VIDEO_FORMATS, capabilities as video_capabilities, capability_report as video_report, prefer_vendor as video_prefer_vendor, staged_nv12_to_rgba
from analysis_wire import MAGIC as ANALYSIS_MAGIC, json_payload as analysis_json_payload

def parse_adapters(output):
    found = {}
    for line in output.splitlines():
        match = re.match(r'^\s*(\d+):?\s+AdapterInfo\s*\{(.*?)\}(?:\s+binding=\d+.*)?\s*$', line)
        if not match:
            continue
        index, info = match.groups()
        kind = re.search(r'\bdevice_type:\s*(\w+)', info)
        backend = re.search(r'\bbackend:\s*(\w+)', info)
        if kind and backend:
            found[int(index)] = (kind.group(1), backend.group(1), f'{index}: AdapterInfo {{ {info.strip()} }}')
    return found


def parse_adapter_limits(output):
    result={}
    for line in output.splitlines():
        m=re.match(r'^\s*(\d+):?\s+AdapterInfo\s*\{(.*?)\}\s+binding=(\d+) buffer=(\d+) storage_buffers=(\d+) timestamps=(true|false)\s*$',line)
        if not m: continue
        i,info,binding,buffer,storage,timestamps=m.groups()
        name=re.search(r'\bname:\s*("(?:\\.|[^"\\])*")',info)
        backend=re.search(r'\bbackend:\s*(\w+)',info)
        try: label=json.loads(name.group(1)) if name else f'Adapter {i}'
        except ValueError: label=f'Adapter {i}'
        result[int(i)]={'name':label,'backend':backend.group(1) if backend else None,'binding':int(binding),'buffer':None if int(buffer)==2**64-1 else int(buffer),'storage_buffers':int(storage),'timestamps':timestamps=='true'}
    return result


def adapter_vendor(info):
    # PCI vendor ID is preferable to a name heuristic. Unknown inventory stays unknown.
    match=re.search(r'\bvendor:\s*(\d+)',info)
    if match:
        return {4318:'nvenc',4098:'amf',32902:'qsv',4203:'videotoolbox'}.get(int(match.group(1)))
    return next((vendor for pattern,vendor in ((r'\bnvidia\b','nvenc'),(r'\b(?:amd|radeon)\b','amf'),(r'\bintel\b','qsv'),(r'\bapple\b','videotoolbox')) if re.search(pattern,info,re.I)),None)


def adapter_presets(found):
    # Preserve native indices, backend choice and identical-model multi-GPU devices.
    # The enumeration has no UUID/LUID: physical-device deduplication would be unsafe.
    result={}
    for i,(kind,backend,info) in found.items():
        if kind not in ('DiscreteGpu','IntegratedGpu','VirtualGpu') or backend not in ('Vulkan','Dx12','Metal'):continue
        name=re.search(r'\bname:\s*("(?:\\.|[^"\\])*")',info)
        try: label=json.loads(name.group(1)) if name else f'Adapter {i}'
        except ValueError: label=f'Adapter {i}'
        result[i]=f'{i}: {label} · {backend}'
    return result


def bind_manager(port):
    try: return ThreadingHTTPServer(('127.0.0.1',port),Handler)
    except OSError as e:
        if e.errno==errno.EADDRINUSE or getattr(e,'winerror',None)==10048:
            raise RuntimeError(f'Port {port} is already in use. Stop the previous instance or select another port (--port; 0 for automatic).') from e
        raise


def choose_adapters(found, explicit=None):
    if explicit:
        if not re.fullmatch(r'\d+,\d+,\d+', explicit):
            raise ValueError('Supply three indices, e.g. 0,0,0 or 0,1,2.')
        ids = [int(v) for v in explicit.split(',')]
        if any(i not in found for i in ids):
            raise ValueError('Requested adapter not found; check the printed enumeration.')
        if any(found[i][0] == 'Cpu' for i in ids):
            raise ValueError('CPU/software adapter requested. Choose a hardware GPU.')
        return ids
    # Prefer a discrete GPU, then an integrated GPU. Prefer Vulkan within each class.
    hardware = [(i, info) for i, info in found.items()
                if info[0] in ('DiscreteGpu', 'IntegratedGpu', 'VirtualGpu')
                and info[1] in ('Vulkan', 'Dx12', 'Metal')]
    if not hardware:
        raise ValueError('No supported hardware GPU detected. Install/update the vendor GPU driver. No software fallback is used.')
    rank = {'DiscreteGpu': 0, 'IntegratedGpu': 1, 'VirtualGpu': 2}
    i, _ = min(hardware, key=lambda pair: (rank[pair[1][0]], pair[1][1] != 'Vulkan', pair[0]))
    return [i] * 3


def read_frame(directory):
    try:
        return json.loads((directory / 'latest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def smoke_ok(frame, ticks):
    return (isinstance(frame, dict) and frame.get('tick') == ticks
            and frame.get('control_matches_twin') is True
            and frame.get('genomes_match_at_final') is True
            and isinstance(frame.get('worlds'), list) and len(frame['worlds']) == 3)


def stop_process(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()



# Type, bounds, default, human-readable label. Server is authoritative.
from config import SCHEMA, DEFAULT, TEMPLATE, REFERENCE_TEMPLATE, PRESETS, ACTIVE_PRESETS, MORPHOLOGY, SPARSE_MORPHOLOGY, LEGACY_MORPHOLOGY, PEER_BASELINE, POLAR_BASELINE, STRUCTURAL_BASELINE

from environments import catalog

# Native GPU observation is selected per run (manager options provide defaults). It is a presentation
# backend only: enabling it must not alter simulation configuration or checkpoint provenance.
NATIVE = {'enabled':False,'width':1080,'height':1080,'fps':120,'color':2,'neural_gain':10.0,'format':'jpeg','quality':95,'supersample':False}

def default_native_presentation(grid, worlds):
    return {'backend':'native' if NATIVE['enabled'] else 'legacy','width':NATIVE['width'],'height':NATIVE['height'],
            'fps':NATIVE['fps'],'color_mode':NATIVE['color'],'neural_gain':NATIVE['neural_gain'],'format':NATIVE['format'],'quality':NATIVE['quality'],
            'camera':[grid/2,grid/2,1.0],'optics':[.68,1.8,.85],
            'optical_style':'flutter','edge_mode':1,'core_scale':2.0,'halo_radius':2.0,'edge_fade':.18,'max_border_radius':2.5,
            'contours':[{'enabled':False,'channels':[0,1,2,15]} for _ in range(worlds)],'contours_fixed':False}

def validate_native_presentation(raw, grid, worlds):
    value=default_native_presentation(grid,worlds)
    if raw is not None:
        if not isinstance(raw,dict) or set(raw)-set(value):raise ValueError('Invalid native presentation settings')
        value.update(raw)
    if value['backend'] not in ('native','legacy'):raise ValueError('Invalid rendering backend')
    if value['backend']=='native' and not NATIVE['enabled']:raise ValueError('Native GPU rendering is disabled in this launcher')
    for key,low,high in (('width',1,4096),('height',1,4096),('fps',1,120),('quality',1,100),('color_mode',0,8)):
        item=value[key]
        if type(item) is not int or not low<=item<=high:raise ValueError(f'Invalid native {key}')
    if type(value['neural_gain']) not in (int,float) or not math.isfinite(value['neural_gain']) or not 1<=value['neural_gain']<=20:raise ValueError('Invalid native neural gain')
    value['neural_gain']=float(value['neural_gain'])
    if value['width']*value['height']*4>128*1024*1024:raise ValueError('Native resolution exceeds 128 MiB per frame')
    if value['format'] not in ('rgba','jpeg',*VIDEO_FORMATS):raise ValueError('Invalid native stream format')
    if value['format'] in VIDEO_FORMATS and value['format'] not in video_capabilities():raise ValueError('Requested hardware encoder unavailable')
    if type(value['contours_fixed']) is not bool:raise ValueError('Invalid native fixed contour setting')
    camera=value['camera'];optics=value['optics']
    if not isinstance(camera,list) or len(camera)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in camera) or not .5<=camera[2]<=250:raise ValueError('Invalid native camera')
    if not isinstance(optics,list) or len(optics)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in optics) or not 0<=optics[0]<=1 or not .05<=optics[1]<=8 or not 0<=optics[2]<=4:raise ValueError('Invalid native optics')
    if value['optical_style'] not in ('flutter','peer'):raise ValueError('Invalid optical style')
    if type(value['edge_mode']) is not int or not 0<=value['edge_mode']<=3:raise ValueError('Invalid edge response')
    for key,low,high in (('core_scale',.5,2),('halo_radius',.2,2),('edge_fade',0,1),('max_border_radius',.5,8)):
        item=value[key]
        if type(item) not in (int,float) or not math.isfinite(item) or not low<=item<=high:raise ValueError(f'Invalid native {key}')
    contours=value['contours']
    if not isinstance(contours,list) or len(contours)!=worlds:raise ValueError('Native contours must have one entry per world')
    for item in contours:
        if not isinstance(item,dict) or set(item)!={'enabled','channels'} or type(item['enabled']) is not bool or not isinstance(item['channels'],list) or len(item['channels'])!=4 or any(type(ch) is not int or not 0<=ch<=16 for ch in item['channels']):raise ValueError('Invalid native contour settings')
    return value

def native_input_format(presentation):
    mode=presentation['format']
    if mode not in VIDEO_FORMATS:return mode
    override=os.environ.get('FLUTTER_GPU_NV12','auto').lower()
    if override=='0':return 'rgba'
    if override=='1':return 'nv12' # explicit diagnostic override
    report=video_report();encoder=report.get('selected',{}).get(mode)
    return 'nv12' if report.get('checks',{}).get(encoder,{}).get('nv12',{}).get('status')=='Qualified' else 'rgba'

def native_engine_args(run,presentation):
    if not NATIVE['enabled'] or presentation['backend']!='native':return []
    args=['--native-observation','--native-run-id',run,'--native-width',str(presentation['width']),'--native-height',str(presentation['height']),
          '--native-fps',str(presentation['fps']),'--native-color',str(presentation['color_mode']),
          '--native-neural-gain',str(presentation['neural_gain']),'--native-format',native_input_format(presentation),'--native-quality',str(presentation['quality'])]
    if NATIVE['supersample']:args.append('--native-supersample')
    return args

def native_control_packet(run,sequence,presentation):
    return {'run':run,'sequence':sequence,'camera':presentation['camera'],'color_mode':presentation['color_mode'],
            'neural_gain':presentation['neural_gain'],'optics':presentation['optics'],'contours':presentation['contours'],'fps':presentation['fps'],
            'width':presentation['width'],'height':presentation['height'],'format':native_input_format(presentation),'quality':presentation['quality'],'contours_fixed':presentation['contours_fixed'],
            **{key:presentation[key] for key in ('optical_style','edge_mode','core_scale','halo_radius','edge_fade','max_border_radius')}}

def validate(raw, found):
    if not isinstance(raw,dict) or set(raw)-set(DEFAULT)-{'cohort_percent','genome_seed','spatial_seed'}: raise ValueError('Unknown configuration field')
    c=DEFAULT|raw
    for k,(typ,lo,hi,_,_) in SCHEMA.items():
        v=c[k]
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi or (typ is int and int(v)!=v):
            raise ValueError(f'{k}: expected {typ.__name__} between {lo} and {hi}')
        c[k]=typ(v)
    if type(c['record_snapshots']) is not bool:raise ValueError('record_snapshots must be boolean')
    for key in ('genome_seed','spatial_seed'):
        if key in c and (type(c[key]) is not int or not 0<=c[key]<=2147483647):raise ValueError('Invalid '+key)
    if c['coarse_diffusion_divisor'] not in (0,*range(4,129)):raise ValueError('Coarse spread divisor must be 0 or at least 4')
    if c['flow_relax_percent'] and c['medium_flow']!=2:raise ValueError('Flow relaxation requires medium density + momentum')
    if (c['food_particles'] or c['predation']) and c['quorum_metabolism'] and c['quorum_eta_percent']>100:raise ValueError('Feeding requires conservative quorum conversion (100%)')
    if c['energy_gated_turnover'] and not c['developmental_lifecycle']:raise ValueError('Energy-gated turnover requires developmental lifecycle')
    if c['corpse_field'] and c['donation']:raise ValueError('Corpse chemistry replaces the reserve plane; disable energy exchange')
    if c['bilateral_sensing'] and (c['sensor_frame']!=3 or not c['polar_signals'] or c['directional_signals']):raise ValueError('Bilateral sensing requires polar gradient motor and isotropic emission')
    if (c['resource_thermostat'] or c['population_pi']) and (not c['native_fields'] or not c['turnover_rate']):raise ValueError('Adaptive feedback requires native fields and regulated turnover')
    if c['independent_steering'] and (c['sensor_frame']!=3 or not c['polar_signals'] or c['affinity'] or c['chemotaxis'] or c['alignment_strength'] or c['directional_signals']):
        raise ValueError('Independent steering requires polar gradient sensors and no legacy motor/port couplings')
    if c['turnover_rate'] and c['immigration_period']:
        raise ValueError('Regulated turnover requires immigration off')
    k=c['genome_groups']
    bank=k and c['controller_mode']==1
    if k>c['initial']:raise ValueError('Each genome needs at least one founder')
    if bank and c['immigration_period']:raise ValueError('Turn off immigration for a frozen bank')
    if 'cohort_percent' in c:
        values=c['cohort_percent']
        if not bank or not isinstance(values,list) or len(values)!=k or any(type(x) is not int or not 1<=x<=100 for x in values) or sum(values)!=100:
            raise ValueError('Custom cohorts require frozen inheritance and one positive integer percentage per cohort totaling 100')
        sizes=[x*c['initial']//100 for x in values]
        for i in sorted(range(k),key=lambda i:-(values[i]*c['initial']%100))[:c['initial']-sum(sizes)]:sizes[i]+=1
        if not min(sizes):raise ValueError('A custom cohort would have no founders')
    if c['target_mode']>=2:
        if not bank or c['perturb']!='weight' or (c['target_mode']==2 and c['slot']>=k):
            raise ValueError('Bank targets require a frozen group and a weight change. Cohort index starts at zero.')
    if c['genome_groups'] and c['founder_mode']:raise ValueError('Choose grouped genomes or legacy clonal initialization, not both')
    if c['medium_flow'] and not (c['native_fields'] and c['sensor_frame']==3 and c['cic']):
        raise ValueError('Medium field memory requires native fields, gradient motor and CIC')
    if c['resource_decay']==1 or (c['sensor_frame']==3 and not c['polar_signals']):raise ValueError('Gradient motor requires polar field; resource lifetime must be 0 or at least 2')
    if c['native_fields'] and c['grid']%8: raise ValueError('Native multiresolution fields require world width divisible by 8')
    if -1<c['mutation_budget']<0: raise ValueError('Mutation budget must be -1 (legacy rate) or nonnegative')
    if c['initial']>c['capacity'] or c['slot']>=c['initial'] or c['delta']==0: raise ValueError('Require initial ≤ capacity, slot < initial, nonzero delta')
    if c['ticks'] and c['intervention_tick']>c['ticks']:raise ValueError('Intervention tick cannot exceed run length')
    h=c['hidden_size'];p=h*(51+h+1)+18*(h+1)
    if c['developmental_controller'] and h>32:raise ValueError('Persistent identity requires H8, H16 or H32')
    if c['experiment_mode']==1 and c['perturb']!='none':raise ValueError('Choose matched A/B/C worlds to apply an intervention')
    if h not in (8,16,32,64) or (c['weight_index']<8576 and c['weight_index']>=p+(17*h+24*(h+1)+832 if c['developmental_controller'] else 0)):raise ValueError('Invalid recurrent size or parameter index for selected controller')
    if c['perturb'] not in ('none','position','weight'): raise ValueError('Invalid perturbation')
    if not isinstance(c['adapters'],str): raise ValueError('Invalid adapters')
    ids=choose_adapters(found,None if c['adapters']=='auto' else c['adapters'])
    return c,ids

def engine_args(engine,c,ids,out):
    args=[engine,'--adapters',','.join(map(str,ids)),'--out',str(out),'--verify-weights','--perturb',c['perturb']]
    for k in SCHEMA: args.extend(['--'+k.replace('_','-'),str(c.get(k,DEFAULT[k]))])
    for key in ('genome_seed','spatial_seed','cohort_percent'):
        if key in c:
            args.extend(['--'+key.replace('_','-'),','.join(map(str,c[key])) if key=='cohort_percent' else str(c[key])])
    return args

class FrameStream:
    """One authenticated loopback producer; bounded latest-only cache, no frame files."""
    def __init__(self):
        self.listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        self.listener.bind(('127.0.0.1',0));self.listener.listen(1);self.listener.settimeout(.2)
        self.port=self.listener.getsockname()[1];self.token=secrets.token_hex(32)
        self.native_listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        self.native_listener.bind(('127.0.0.1',0));self.native_listener.listen(1);self.native_listener.settimeout(.2)
        self.native_port=self.native_listener.getsockname()[1];self.native_conn=None;self.native_error=None
        self.video=VideoHub();self.closed=threading.Event();self.lock=threading.Condition();self.finished=False;self.frames={};self.native_frames={};self.native_received={};self.counter=0;self.received_counts={1:0,2:0,3:0,4:0,6:0};self.received_bytes={1:0,2:0,3:0,4:0,6:0};self.conn=None;self.error=None
        self.thread=threading.Thread(target=self.receive,daemon=True);self.thread.start()
        self.native_thread=threading.Thread(target=self.receive_native,daemon=True);self.native_thread.start()
    @staticmethod
    def exact(conn,n):
        data=bytearray(n);view=memoryview(data);at=0
        while at<n:
            got=conn.recv_into(view[at:]);
            if not got:raise EOFError()
            at+=got
        return data
    def receive(self):
        try:
            while not self.closed.is_set():
                try:conn,_=self.listener.accept();break
                except socket.timeout:continue
            else:return
            self.conn=conn
            with conn:
                conn.settimeout(10)
                if self.exact(conn,64)!=self.token.encode():raise ValueError('Invalid frame producer token')
                conn.settimeout(None)
                while not self.closed.is_set():
                    kind,n=struct.unpack('<BI',self.exact(conn,5))
                    if kind not in (1,2,3,4,6) or not 0<n<=({3:65536,4:24+3*17*128*128*4,6:128*1024*1024}.get(kind,512*1024*1024)):raise ValueError('Invalid frame header')
                    data=self.exact(conn,n)
                    self.cache(kind,data)
        except EOFError:pass
        except (OSError,ValueError) as e:
            if not self.closed.is_set():self.error=str(e)
        finally:
            self.listener.close()
            with self.lock:self.finished=True;self.lock.notify_all()
    def cache(self,kind,data):
        world=self.validate_native_frame(data) if kind==6 else None
        with self.lock:
            # A failed dedicated producer may fall back to the primary connection.
            # Retain modular frame order across the two channels.
            if kind==6 and world in self.native_frames:
                old=struct.unpack_from('<I',self.native_frames[world][1],4)[0]
                seq=struct.unpack_from('<I',data,4)[0]
                if not 0<((seq-old)&0xffffffff)<0x80000000:return
            self.counter+=1;entry=(str(self.counter),data)
            if kind==6:self.native_frames[world]=entry;self.native_received[world]=time.monotonic()
            else:self.frames[kind]=entry
            self.received_counts[kind]+=1;self.received_bytes[kind]+=len(data);self.lock.notify_all()
        if kind==6:self.video.submit(world,data)
    def receive_native(self):
        try:
            while not self.closed.is_set():
                try:conn,_=self.native_listener.accept();break
                except socket.timeout:continue
            else:return
            self.native_conn=conn
            with conn:
                conn.settimeout(10)
                if self.exact(conn,64)!=self.token.encode():raise ValueError('Invalid native producer token')
                conn.settimeout(None)
                while not self.closed.is_set():
                    kind,n=struct.unpack('<BI',self.exact(conn,5))
                    if kind!=6 or not 0<n<=128*1024*1024:raise ValueError('Invalid native transfer header')
                    self.cache(6,self.exact(conn,n))
        except EOFError:pass
        except (OSError,ValueError) as e:
            if not self.closed.is_set():self.native_error=str(e)
        finally:self.native_listener.close()
    @staticmethod
    def validate_native_frame(data):
        if len(data)<46 or data[:4] not in (b'FLN2',b'FLN3'):raise ValueError('Invalid native frame header')
        header=58 if data[:4]==b'FLN3' else 46
        if len(data)<header:raise ValueError('Truncated native frame header')
        if header==58:
            cx,cy,zoom=struct.unpack_from('<fff',data,46)
            if not all(math.isfinite(v) for v in (cx,cy,zoom)) or not .5<=zoom<=250:raise ValueError('Invalid native camera')
        width,height=struct.unpack_from('<HH',data,16)
        fmt,quality=data[20],data[21]
        if not 1<=width<=4096 or not 1<=height<=4096 or fmt not in (0,1,4) or not 1<=quality<=100:
            raise ValueError('Invalid native frame metadata')
        payload_len=len(data)-header
        if fmt==0 and payload_len!=width*height*4:raise ValueError('Invalid native RGBA payload length')
        if fmt==4 and (header!=58 or width%2 or height%2 or payload_len!=width*height*3//2):raise ValueError('Invalid native NV12 payload')
        if fmt==1 and (payload_len<4 or data[header:header+2]!=b'\xff\xd8' or data[-2:]!=b'\xff\xd9'):
            raise ValueError('Invalid native JPEG payload')
        world=struct.unpack_from('<I',data,42)[0]
        if world>2:raise ValueError('Invalid native world index')
        return world
    def get(self,kind,world=None):
        with self.lock:
            return self.native_frames.get(world,(None,None)) if kind==6 else self.frames.get(kind,(None,None))
    def has_native_frame(self):
        with self.lock:return bool(self.native_frames)
    def native_queue_age_ms(self,world):
        with self.lock:
            received=self.native_received.get(world)
            return max(0.0,(time.monotonic()-received)*1000) if received is not None else 0.0
    def stats(self):
        with self.lock:return {"counts":dict(self.received_counts),"payload_bytes":dict(self.received_bytes)}
    def newer(self,kind,after,timeout=.25,world=None):
        # Bounded latest-only long poll. No unbounded queue or frame copies.
        with self.lock:
            def current():
                return self.native_frames.get(world) if kind==6 else self.frames.get(kind)
            self.lock.wait_for(lambda:self.finished or self.closed.is_set() or (current() is not None and current()[0]!=after),timeout)
            return current() or (None,None)
    def close(self):
        # Drain final frames on normal producer exit; interrupt only if needed.
        self.thread.join(3 if self.conn else .5)
        self.native_thread.join(2 if self.native_conn else .25);self.closed.set()
        for conn in (self.conn,self.native_conn):
            if conn:
                try:conn.shutdown(socket.SHUT_RDWR)
                except OSError:pass
        self.listener.close();self.native_listener.close();self.thread.join(2);self.native_thread.join(2);self.video.finish()

class Manager:
    def __init__(self,engine,found,initial,root,videos_dir=None):
        self.engine=engine;self.found=found;self.initial=initial;self.root=root;self.adapter_limits={}
        self.lock=threading.RLock();self.command=threading.Lock();self.thread=None;self.cancel=None
        self.validated=set();self.token=secrets.token_urlsafe(32)
        self.native_viewer_run=None;self.native_viewers={}
        self.state={'phase':'idle','message':'Ready. Start shared development or edit settings.','run':None,'config':None,'selection':None}
        self.out=None;self.log=None;self.stream=None;self.temp_run=None;self.memory_log=bytearray();self.recovery=None
        self.universe_thread=None;self.universe_cancel=None;self.universe_folder=None
        self.universe={"phase":"idle","completed":0,"trials":0,"workers":0,"candidates":[],"message":"Ready"}
        self.videos=VideoManager(self,videos_dir or (root.parent/"videos" if root.name=="runs" else root/"videos"),engine_args,stop_process,ROOT)
    def update(self,**data):
        with self.lock:self.state.update(data)
    def status(self):
        with self.lock:
            d=self.state.copy(); out=self.out; log=self.log; stream=self.stream
        if out and d.get('native_observation'):
            try:backend=(out/'native.backend').read_text(encoding='ascii').strip()
            except OSError:backend=None
            if backend and backend.startswith('native:'):
                d['native_draw']=backend.split(':',1)[1].split(',')
            elif backend=='native':
                d['native_draw']=['direct']*3
            if backend=='legacy':
                d['native_observation']=False;d['native_fallback']=True
                d['native_presentation']=dict(d.get('native_presentation') or {},backend='legacy')
        tag,data=stream.get(1) if stream else (None,None)
        if stream and d.get('native_observation'):
            d['native_input_formats']={i: {0:'RGBA8 CPU staging',1:'CPU JPEG',4:'GPU NV12 staging'}.get(data[20],'Unknown')
                for i in range(3) if (data:=stream.get(6,i)[1]) is not None}
            # Preserve the analytical frame variable below.
            tag,data=stream.get(1)
        d['frame_version']=tag;d['frame_bytes']=len(data) if data is not None else 0
        if d['frame_version'] is None:
            try:
                if out:
                    st=(out/'latest.json').stat();d['frame_version']=str(st.st_mtime_ns);d['frame_bytes']=st.st_size
            except OSError:pass
        d['has_frame']=d['frame_version'] is not None
        _,totals=stream.get(3) if stream else (None,None)
        if totals is not None:
            try:d['telemetry']=json.loads(totals)
            except (ValueError,UnicodeError):pass
        if out and d['phase']=='running':
            if (out/'pause.request').exists():
                d['phase']='paused' if (out/'paused.ack').exists() else 'pausing';d['message']='Paused at committed tick' if d['phase']=='paused' else 'Waiting for tick boundary'
            elif (out/'paused.ack').exists():d['phase']='resuming';d['message']='Resuming simulation'
            if d['phase']=='paused':
                try:d['paused_tick']=int((out/'paused.ack').read_text())
                except (OSError,ValueError):pass

        if d['phase']=='failed':
            with self.lock:d['error_log']=bytes(self.memory_log[-6000:]).decode('utf-8','replace')
            if log:
                try:
                    with log.open('rb') as f:f.seek(max(0,log.stat().st_size-6000));d['error_log']=f.read().decode('utf-8','replace')
                except OSError:pass
        return d
    def pause(self,enabled):
        with self.command:
            with self.lock:
                if self.state['phase']!='running' or not self.out:raise ValueError('No active simulation')
                flag=self.out/'pause.request'
                if enabled:flag.touch()
                else:flag.unlink(missing_ok=True)
        return self.status()
    @staticmethod
    def view_settings(mode):
        modes={'live':(20,0),'observe120':(20,120),'observe60':(20,60),'observe30':(20,30),'fast':(0,0)}
        if isinstance(mode,str):
            if mode in modes:return modes[mode]
            if mode.startswith('custom:') and mode[7:].isascii() and mode[7:].isdigit() and len(mode[7:])<=4:
                rate=int(mode[7:])
                if 1<=rate<=1000:return (20,rate)
        raise ValueError('Unknown view mode')
    def set_view(self,mode,run):
        settings=self.view_settings(mode)
        with self.command:
            with self.lock:
                if not self.out or run!=self.state['run']:raise ValueError('Run changed')
                if self.state['phase'] not in ('starting','validating','running','paused','pausing','resuming'):raise ValueError('No active run')
                dest=self.out/'view.settings';tmp=dest.with_suffix('.tmp')
                tmp.write_text('%d %d'%settings,encoding='ascii')
                for attempt in range(5):
                    try:os.replace(tmp,dest);break
                    except PermissionError:
                        if attempt==4:raise
                        time.sleep(.02)
                self.state['view_mode']=mode
        return self.status()
    def set_native_control(self,raw):
        allowed={'run','camera','color_mode','neural_gain','optics','contours','fps','width','height','format','quality','contours_fixed','optical_style','edge_mode','core_scale','halo_radius','edge_fade','max_border_radius'}
        if not isinstance(raw,dict) or set(raw)-allowed:raise ValueError('Invalid native presentation control')
        run=raw.get('run')
        with self.command:
            with self.lock:
                if not self.out or run!=self.state['run']:raise ValueError('Run changed')
                if not self.state.get('native_observation'):raise ValueError('Native observation is not active')
                if self.state['phase'] not in ('starting','validating','running','paused','pausing','resuming'):raise ValueError('No active run')
                previous=self.state['native_presentation'];merged=previous.copy()
                merged.update({k:v for k,v in raw.items() if k!='run'})
                worlds=len(previous['contours'])
                merged=validate_native_presentation(merged,self.state['config']['grid'],worlds)
                sequence=self.state.get('native_control_sequence',0)+1
                packet=native_control_packet(run,sequence,merged)
                dest=self.out/'native.control';tmp=self.out/'native.control.tmp'
                tmp.write_text(json.dumps(packet,separators=(',',':'),allow_nan=False),encoding='utf-8')
                os.replace(tmp,dest)
                self.state['native_presentation']=merged;self.state['native_control_sequence']=sequence
                if self.stream:self.stream.video.configure(merged['format'],merged['fps'])
        return {'run':run,'sequence':sequence,'accepted':True}
    def request_native_pick(self,raw):
        if not isinstance(raw,dict) or set(raw)!={'run','value'}:raise ValueError('Invalid native pick request')
        value=raw['value']
        if not isinstance(value,str) or len(value)>96:raise ValueError('Invalid native pick coordinates')
        parts=value.split()
        if len(parts)!=4 or any(not item.isascii() or not item.isdigit() for item in parts):raise ValueError('Expected world x y frame-sequence')
        world,x,y,frame_sequence=map(int,parts)
        with self.command:
            with self.lock:
                run=raw['run'];out=self.out;state=self.state
                if not out or run!=state['run']:raise ValueError('Run changed')
                if not state.get('native_observation'):raise ValueError('Native observation is not active')
                if state['phase'] not in ('starting','validating','running','paused','pausing','resuming'):raise ValueError('No active run')
                presentation=state['native_presentation']
                if world>=len(presentation['contours']) or x>=presentation['width'] or y>=presentation['height'] or frame_sequence>0xffffffff:raise ValueError('Pick is outside the current native frame')
                command=out/'native.pick'
                if command.exists():raise ValueError('A native pick is still being processed')
                request_id=state.get('native_pick_sequence',0)+1
                tmp=out/'native.pick.tmp';tmp.write_text(f'{request_id} {world} {x} {y} {frame_sequence}',encoding='ascii');os.replace(tmp,command)
                state['native_pick_sequence']=request_id
        return {'run':run,'request_id':request_id,'accepted':True}
    def set_native_viewer(self,raw):
        if not isinstance(raw,dict) or set(raw)!={'run','viewer','active'}:raise ValueError('Invalid native viewer lease')
        run=raw['run'];viewer=raw['viewer'];active=raw['active']
        if not isinstance(viewer,str) or not re.fullmatch(r'[a-f0-9]{32}',viewer) or type(active) is not bool:
            raise ValueError('Invalid native viewer lease')
        with self.lock:
            if not self.out or run!=self.state['run']:raise ValueError('Run changed')
            if not self.state.get('native_observation'):raise ValueError('Native observation is not active')
            if self.state['phase'] not in ('starting','validating','running','paused','pausing','resuming'):
                raise ValueError('No active run')
            if self.native_viewer_run!=run:
                self.native_viewer_run=run;self.native_viewers.clear()
            now=time.monotonic();cutoff=now-5.0
            self.native_viewers={key:seen for key,seen in self.native_viewers.items() if seen>=cutoff}
            if active:
                if viewer not in self.native_viewers and len(self.native_viewers)>=32:
                    raise ValueError('Too many native viewers')
                self.native_viewers[viewer]=now
            else:self.native_viewers.pop(viewer,None)
            path=self.out/'native.viewer'
            if self.native_viewers:
                now_ms=int(time.time()*1000)
                payload={'run':run,'updated_ms':now_ms,
                         'viewers':[{'id':key,'updated_ms':now_ms-max(0,int((now-seen)*1000))}
                                    for key,seen in self.native_viewers.items()]}
                tmp=path.with_suffix('.viewer.tmp')
                tmp.write_text(json.dumps(payload,separators=(',',':')),encoding='utf-8')
                os.replace(tmp,path)
            else:path.unlink(missing_ok=True)
            return {'run':run,'active':active,'viewers':len(self.native_viewers)}
    def set_field_mask(self,run,mask,simulation=False):
        limit=0x1ffff
        if type(mask) is not int or not 0<=mask<=limit:raise ValueError('Invalid field mask')
        with self.command:
            with self.lock:
                if not self.out or run!=self.state['run']:raise ValueError('Run changed')
                if self.state['phase'] not in ('starting','validating','running'):raise ValueError('No active run')
                c=self.state['config']
                if simulation:
                    if not self.state.get('live_field_control') or self.state['phase']!='running':raise ValueError('Field changes require a single world without snapshots or checkpoints')
                    if c.get('polar_signals') and mask&0x6000!=0x6000:mask&=~0x6000
                key='field_mask' if simulation else 'field_view_mask'
                if self.state.get(key)!=mask:
                    dest=self.out/('fields.control' if simulation else 'fields.view');tmp=dest.with_suffix(dest.suffix+'.tmp')
                    tmp.write_text(str(mask),encoding='ascii')
                    for attempt in range(5):
                        try:os.replace(tmp,dest);break
                        except PermissionError:
                            if attempt==4:raise
                            time.sleep(.02)
                    self.state[key]=mask
                    if simulation:self.state["field_edited"]=True
        return {'run':run,'mask':mask}
    def request_analysis(self,run):
        # One outstanding request, scoped to the current running simulation.
        with self.command:
            with self.lock:
                if not self.out or run!=self.state['run']:raise ValueError('Run changed')
                if self.state['phase']!='running' or (self.out/'pause.request').exists() or (self.out/'paused.ack').exists():raise ValueError('Detailed refresh requires a running simulation')
                (self.out/'analysis.request').touch()
        return {'run':run,'requested':True}
    def universe_status(self):
        with self.lock:return dict(self.universe)
    def checkpoint_path(self,identifier):
        if not isinstance(identifier,str) or len(identifier)>128:raise ValueError('Invalid checkpoint selection')
        parts=identifier.split('/')
        run_id=r'\d{8}-\d{6}-\d{6}'
        if len(parts)==2 and re.fullmatch(run_id,parts[0]) and parts[1]=='world.flcp':
            path=self.root/parts[0]/parts[1]
        elif (len(parts)==4 and parts[0]=='universe' and re.fullmatch(run_id,parts[1])
              and re.fullmatch(r'trial-\d{4}',parts[2]) and parts[3]=='world.flcp'):
            path=self.root/parts[0]/parts[1]/parts[2]/parts[3]
        else:raise ValueError('Checkpoint must be selected from the local checkpoint list')
        resolved=path.resolve(strict=True)
        if self.root.resolve() not in resolved.parents or not resolved.is_file():
            raise ValueError('Checkpoint is outside the local run archive')
        with resolved.open('rb') as f:header=f.read(10)
        if len(header)!=10 or header[:6]!=b'FLCP01':raise ValueError('Checkpoint header is incomplete')
        return resolved,int.from_bytes(header[6:10],'little')
    def checkpoints(self):
        found=[]
        for path in self.root.glob('*/world.flcp'):
            try:
                with path.open('rb') as f:header=f.read(10)
                if len(header)==10 and header[:6]==b'FLCP01':
                    try:config=json.loads((path.parent/'config.json').read_text(encoding='utf-8'))
                    except (OSError,ValueError):config=None
                    found.append({'id':f'{path.parent.name}/world.flcp','run':path.parent.name,
                                  'tick':int.from_bytes(header[6:10],'little'),'bytes':path.stat().st_size,
                                  'source':'run','config':config})
            except OSError:pass
        for path in self.root.glob('universe/*/trial-*/world.flcp'):
            try:
                with path.open('rb') as f:header=f.read(10)
                if len(header)==10 and header[:6]==b'FLCP01':
                    try:config=json.loads((path.parent/'config.json').read_text(encoding='utf-8'))
                    except (OSError,ValueError):config=None
                    found.append({'id':f'universe/{path.parent.parent.name}/{path.parent.name}/world.flcp',
                                  'run':path.parent.parent.name,'trial':int(path.parent.name[6:]),
                                  'tick':int.from_bytes(header[6:10],'little'),'bytes':path.stat().st_size,
                                  'source':'universe','config':config})
            except OSError:pass
        return sorted(found,key=lambda c:(c['run'],c.get('trial',-1)),reverse=True)[:500]
    def universe_searches(self):
        rows=[]
        for manifest_path in sorted((self.root/'universe').glob('*/search.json'),reverse=True):
            try:
                manifest=json.loads(manifest_path.read_text(encoding='utf-8'));folder=manifest_path.parent
                completed=sum(1 for p in folder.glob('trial-*/result.json'))
                rows.append({'run':folder.name,'trials':manifest.get('trials',0),'completed':completed,
                             'checkpoints':bool(manifest.get('checkpoints',False)),
                             'search_seed':manifest.get('search_seed'),'seed_policy':manifest.get('seed_policy'),
                             'exploration':manifest.get('exploration'),'base':manifest.get('base'),
                             'compatible_manifest':all(k in manifest for k in ('engine_sha256','search_sha256','manager_sha256','checkpoints'))})
            except (OSError,ValueError):pass
        return rows[:100]
    def _stop_universe(self):
        if self.universe_thread and self.universe_thread.is_alive():
            self.universe_cancel.set();self.universe_thread.join(12)
            if self.universe_thread.is_alive():raise RuntimeError('Discovery still stopping; try again.')
    def stop_universe(self):
        with self.command:self._stop_universe()
        return self.universe_status()
    def start_universe(self,raw):
        if not isinstance(raw,dict):raise ValueError('Expected search configuration')
        trials=raw.get('trials',12);ticks=raw.get('ticks',20000);search_seed=raw.get('search_seed',701);seed_policy=raw.get('seed_policy','vary');exploration=raw.get('exploration','wide')
        if type(search_seed) is not int or not 0<=search_seed<=2147483647 or seed_policy not in ('vary','fixed') or exploration not in ('wide','focused','genome','both'):raise ValueError('Invalid search seed or exploration mode')
        if type(trials) is not int or not 1<=trials<=1000 or type(ticks) is not int or not 1000<=ticks<=1000000:raise ValueError('Search requires 1–1000 trials and 1,000–1,000,000 ticks per trial')
        checkpoints=raw.get('checkpoints',False);resume_run=raw.get('resume_run')
        if type(checkpoints) is not bool:raise ValueError('checkpoints must be boolean')
        base,ids=validate(raw.get('config',{}),self.found)
        base.update(ticks=ticks,every=max(100,ticks//80),perturb='none',intervention_tick=0,target_mode=0,slot=0)
        # At most one search worker per selected adapter index. Physical adapter aliasing is possible.
        ids=list(dict.fromkeys(ids))
        import hashlib,discover
        manifest=dict(base=base,adapters=ids,trials=trials,search_seed=search_seed,
                      seed_policy=seed_policy,exploration=exploration,checkpoints=checkpoints,
                      novelty_radius=discover.NOVELTY_RADIUS,
                      engine_sha256=hashlib.sha256(Path(self.engine).read_bytes()).hexdigest(),
                      search_sha256=hashlib.sha256(Path(discover.__file__).read_bytes()).hexdigest(),
                      manager_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        previous_trials=0
        if resume_run is not None:
            if not isinstance(resume_run,str) or not re.fullmatch(r'\d{8}-\d{6}-\d{6}',resume_run):
                raise ValueError('Choose a search from the local archive list')
            folder=(self.root/'universe'/resume_run).resolve(strict=True)
            if (self.root/'universe').resolve() not in folder.parents:raise ValueError('Search path is outside the local archive')
            try:previous=json.loads((folder/'search.json').read_text(encoding='utf-8'))
            except (OSError,ValueError) as e:raise ValueError('Search manifest is missing or corrupt') from e
            comparable={k:v for k,v in manifest.items() if k!='trials'}
            saved={k:v for k,v in previous.items() if k!='trials'}
            if not all(k in previous for k in ('engine_sha256','search_sha256','manager_sha256','checkpoints')) or saved!=comparable:
                raise ValueError('Search settings or build identity differ; this archive cannot be continued with the current setup')
            previous_trials=previous.get('trials',0)
            if trials<previous_trials:raise ValueError('Continuation target must be at least the existing planned trial count')
            for i in range(previous_trials):
                trial=folder/f'trial-{i:04d}'
                if trial.exists() and not (trial/'result.json').exists():
                    raise ValueError(f'Trial {i} is incomplete; preserve it outside the search folder before continuing')
        else:
            folder=self.root/'universe'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            folder.mkdir(parents=True,exist_ok=False)
        manifest['trials']=trials
        with self.command:
            self._stop();self._stop_universe()
            (folder/'search.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            self.universe_cancel=threading.Event()
            with self.lock:
                self.universe_folder=folder;self.universe=dict(phase='running',completed=0,trials=trials,workers=len(ids),candidates=[],recent=[],message='Searching independent worlds',run=folder.name)
            self.universe_thread=threading.Thread(target=self.universe_worker,args=(base,ids,trials,folder,self.universe_cancel,search_seed,seed_policy,exploration,checkpoints,previous_trials),daemon=True);self.universe_thread.start()
        return self.universe_status()
    def universe_worker(self,base,ids,trials,folder,cancel,search_seed=701,seed_policy='vary',exploration='wide',checkpoints=False,previous_trials=0):
        import concurrent.futures,random,discover
        rng=random.Random(search_seed);archive={};rows=[];seen=set()
        def update(**data):
            with self.lock:self.universe.update(data)
        def expose():
            discover.write_archive(folder,rows,archive)
            champs=discover.representative_rows(archive)
            def compact(row):
                item={k:row[k] for k in ('id','config','score','population','generation','background_coverage','dense_fraction','void_fraction_4','neighbor_retention_all','max_rim_track_span','search_regime','state_hash','genome_hash','valid','status','error','archive_decision','nearest_distance') if k in row}
                if row.get('checkpoint') and checkpoints:item['checkpoint_id']=f'universe/{folder.name}/trial-{row["id"]:04d}/world.flcp'
                return item
            update(completed=len(rows),candidates=[compact(row) for row in champs],recent=[compact(row) for row in reversed(rows[-24:])],message=f'{len(rows)} / {trials} attempts · {len(archive)} niches · {sum(r["status"]=="failed" for r in rows)} failed')
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
                for offset in range(0,trials,len(ids)):
                    if cancel.is_set():break
                    jobs=[]
                    end=min(trials,offset+len(ids))
                    for j,adapter in enumerate(ids[:end-offset]):
                        i=offset+j;c,parent,label=discover.candidate(base,i,archive,rng,seen,seed_policy,exploration)
                        trial=folder/f'trial-{i:04d}'
                        if i<previous_trials and (trial/'result.json').is_file():
                            row=json.loads((trial/'result.json').read_text(encoding='utf-8'))
                            expected=c|{'adapters':f'{adapter},{adapter},{adapter}'}
                            if row.get('config')!=expected:raise RuntimeError(f'Replayed configuration differs at trial {i}')
                            jobs.append((label,row))
                        elif trial.exists():
                            raise RuntimeError(f'Incomplete trial {i}; preserve its files outside the search folder before retrying')
                        else:
                            jobs.append((label,pool.submit(discover.run_trial,self.engine,folder,i,adapter,c,parent['id'] if parent else None,7200,cancel,checkpoints)))
                    for label,job in jobs:
                        if not isinstance(job,dict):row=job.result()
                        else:row=job
                        row['search_regime']=label;rows.append(row);discover.archive_update(archive,row)
                        (folder/row['path']/'result.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
                    expose()
            update(phase='stopped' if cancel.is_set() else 'completed')
        except Exception as e:update(phase='failed',message=str(e))
    def universe_preview(self,run,idx):
        with self.lock:
            if self.universe.get('run')!=run or not any(c['id']==idx for c in self.universe['candidates']+self.universe.get('recent',[])):return None
            folder=self.universe_folder
        try:return (folder/f'trial-{idx:04d}'/'preview.png').read_bytes()
        except OSError:return None
    def universe_motion(self,run,idx):
        with self.lock:
            if self.universe.get('run')!=run or not any(c['id']==idx for c in self.universe['candidates']+self.universe.get('recent',[])):return None
            folder=self.universe_folder
        try:return (folder/f'trial-{idx:04d}'/'motion.svg').read_bytes()
        except OSError:return None
    def stop(self):
        with self.command:self._stop_universe();self._stop()
    def _stop(self):
        if self.thread and self.thread.is_alive():
            self.cancel.set();self.thread.join(12)
            if self.thread.is_alive():raise RuntimeError('Engine still stopping; try again in a moment.')
    def close(self):
        self.videos.close()
        self.stop()
        if self.temp_run is not None:
            self.temp_run.cleanup();self.temp_run=None
    def start(self,raw):
        if not isinstance(raw,dict):raise ValueError('Expected run configuration')
        view_mode=raw.get('view_mode','observe120')
        view_settings=self.view_settings(view_mode)
        save_checkpoint=raw.get('save_checkpoint',False)
        gpu_profile=raw.get('gpu_profile',False)
        profile_start_tick=raw.get('profile_start_tick',16)
        if type(profile_start_tick) is not int or not 0<=profile_start_tick<=2147483615:raise ValueError('Invalid profile start tick')
        save_diagnostics=raw.get('save_diagnostics',False)
        if type(save_diagnostics) is not bool:raise ValueError('save_diagnostics must be boolean')
        analysis_policy=raw.get('analysis_policy','manual')
        if not isinstance(analysis_policy,str) or analysis_policy not in ('manual','auto','detailed','balanced','sparse'):raise ValueError('Unknown analysis policy')
        if type(gpu_profile) is not bool:raise ValueError('gpu_profile must be boolean')
        resume_id=raw.get('resume_checkpoint')
        if type(save_checkpoint) is not bool:raise ValueError('save_checkpoint must be boolean')
        config={k:v for k,v in raw.items() if k not in ('save_checkpoint','resume_checkpoint','gpu_profile','analysis_policy','profile_start_tick','save_diagnostics','view_mode','native_presentation')}
        c,ids=validate(config,self.found)
        native_presentation=validate_native_presentation(raw.get('native_presentation'),c['grid'],1 if c['experiment_mode']==1 else 3)
        native_enabled=native_presentation['backend']=='native'
        if analysis_policy=='manual' and (c['experiment_mode']!=1 or c['record_snapshots']):analysis_policy='auto'
        analysis_min_ms=0 if c['record_snapshots'] else {'manual':2000,'auto':2000 if c['experiment_mode']==1 else 750,'detailed':750,'balanced':2000,'sparse':5000}[analysis_policy]
        diagnostics=save_diagnostics or gpu_profile
        persistent=c['record_snapshots'] or save_checkpoint or diagnostics
        resume_path=None;resume_tick=None
        if resume_id is not None:
            resume_path,resume_tick=self.checkpoint_path(resume_id)
            if c['ticks'] and c['ticks']<resume_tick:raise ValueError('Run end tick is before the selected checkpoint')
            if c['perturb']!='none' and c['intervention_tick']<resume_tick:
                raise ValueError('Schedule the intervention at or after the selected checkpoint tick')
        with self.command:
            self._stop_universe();self._stop()
            run=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            if self.temp_run is not None:
                self.temp_run.cleanup();self.temp_run=None
            if persistent:
                folder=self.root/run;folder.mkdir(parents=True)
            else:
                self.temp_run=tempfile.TemporaryDirectory(prefix='flutter-run-');folder=Path(self.temp_run.name)
            out=folder/'out';out.mkdir()
            (out/'view.settings').write_text('%d %d'%view_settings,encoding='ascii')
            if native_enabled:
                (out/'native.control').write_text(json.dumps(native_control_packet(run,1,native_presentation),separators=(',',':'),allow_nan=False),encoding='utf-8')
            if persistent:(folder/'presentation.json').write_text(json.dumps(native_presentation,indent=2),encoding='utf-8')
            if persistent:(folder/'config.json').write_text(json.dumps(c|{'resolved_adapters':ids},indent=2),encoding='utf-8')
            recovery={'save_checkpoint':save_checkpoint,'resume_checkpoint':resume_id,
                      'resume_tick':resume_tick,'gpu_profile':gpu_profile,'profile_start_tick':profile_start_tick,'analysis_policy':analysis_policy,'analysis_min_ms':analysis_min_ms,'save_diagnostics':diagnostics,'persistent':persistent}
            if persistent:(folder/'recovery.json').write_text(json.dumps(recovery,indent=2),encoding='utf-8')
            with self.lock:
                self.out=out;self.log=None;self.stream=None;self.memory_log.clear();self.recovery=recovery;self.state={'phase':'starting','message':'Preparing experiment','run':run,'config':c,'selection':ids,'view_mode':view_mode,'gpu_profile':gpu_profile,'profile_start_tick':profile_start_tick,'analysis_policy':analysis_policy,'analysis_min_ms':analysis_min_ms,'save_diagnostics':diagnostics,'persistent':persistent,'live_field_control':c['experiment_mode']==1 and not c['record_snapshots'] and not save_checkpoint and resume_path is None,'field_mask':0x1ffff,'field_view_mask':0,'native_observation':native_enabled,'native_presentation':native_presentation,'native_control_sequence':1 if native_enabled else 0,'native_pick_sequence':0}
                self.native_viewer_run=run;self.native_viewers.clear()
            self.cancel=threading.Event()
            self.thread=threading.Thread(target=self.worker,args=(c,ids,folder,out,self.cancel,resume_path,resume_tick,save_checkpoint,gpu_profile,analysis_min_ms,profile_start_tick,analysis_policy,diagnostics,run,native_presentation),daemon=True);self.thread.start()
        return self.status()
    def execute(self,args,log,cancel,on_frame=None,stream=None):
        # Archive logs only on explicit recording/profiling. Otherwise retain a bounded error tail.
        archive=self.state.get('save_diagnostics',False) or self.state.get('config',{}).get('record_snapshots',False)
        with self.lock:self.log=log if archive else None;self.memory_log.clear()
        from contextlib import nullcontext
        with (log.open('wb') if archive else nullcontext(subprocess.PIPE)) as output:
            env=os.environ.copy()
            for key in ('FLUTTER_ABLATION_CONFIG','FLUTTER_ABLATION_SHADERS','FLUTTER_REFERENCE_PORT'):env.pop(key,None)
            if stream:
                env["FLUTTER_STREAM_TOKEN"]=stream.token
                env["FLUTTER_NATIVE_STREAM_PORT"]=str(stream.native_port)
            proc=subprocess.Popen(args,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,env=env)
            def drain_log():
                if proc.stdout is None:return
                with proc.stdout as pipe:
                    while True:
                        chunk=pipe.read1(8192)
                        if not chunk:break
                        with self.lock:
                            self.memory_log.extend(chunk)
                            if len(self.memory_log)>16384:del self.memory_log[:-16384]
            reader=threading.Thread(target=drain_log,daemon=True) if not archive else None
            if reader:reader.start()
            try:
                announced=False
                while proc.poll() is None:
                    if cancel.wait(.1):
                        if on_frame:
                            (on_frame/'stop.request').touch();(on_frame/'pause.request').unlink(missing_ok=True)
                            try:proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:stop_process(proc)
                        else:stop_process(proc)
                        return None
                    if on_frame and not announced and ((stream and (stream.get(1)[0] is not None or (self.state.get('native_observation') and stream.has_native_frame()))) or (on_frame/'latest.json').is_file()):
                        self.update(phase='running',message='GPU simulation running');announced=True
                return proc.returncode
            finally:
                stop_process(proc)
                if reader:reader.join(2)
    def worker(self,c,ids,folder,out,cancel,resume_path=None,resume_tick=None,save_checkpoint=False,gpu_profile=False,analysis_min_ms=750,profile_start_tick=16,analysis_policy='auto',diagnostics=False,run=None,native_presentation=None):
        try:
            key=tuple(ids)
            # Validate actual ecological configuration as well as the adapter selection.
            key=key+tuple(c[k] for k in list(SCHEMA)[8:] if k not in ('intervention_tick','weight_index','target_mode'))
            if resume_path is not None:
                self.update(phase='validating',message='Verifying checkpoint compatibility and restored twins')
                smoke=folder/'restore-check';smoke.mkdir()
                sc=c|dict(experiment_mode=0,ticks=max(1,resume_tick),every=max(1,resume_tick),perturb='none',intervention_tick=0,target_mode=0,slot=0)
                code=self.execute(engine_args(self.engine,sc,ids,smoke)+['--resume',str(resume_path),'--final-only-files']+([] if diagnostics else ['--no-report-file']),folder/'restore-check.log',cancel)
                frame=read_frame(smoke)
                if cancel.is_set():self.update(phase='stopped',message='Stopped');return
                if code!=0 or not smoke_ok(frame,max(1,resume_tick)):raise RuntimeError('Checkpoint is incompatible with this build or configuration; see error details.')
                if not diagnostics and not c['record_snapshots']:shutil.rmtree(smoke)
            elif key not in self.validated:
                self.update(phase='validating',message=f'Running {SMOKE_TICKS}-tick no-op GPU validation')
                smoke=folder/'smoke';smoke.mkdir()
                sc=c|dict(experiment_mode=0,grid=24,initial=64,capacity=128,slot=0,ticks=SMOKE_TICKS,every=24,perturb='none',intervention_tick=0,target_mode=0)
                sc.pop('cohort_percent',None)
                code=self.execute(engine_args(self.engine,sc,ids,smoke)+['--final-only-files']+([] if diagnostics else ['--no-report-file']),folder/'smoke.log',cancel)
                if cancel.is_set():self.update(phase='stopped',message='Stopped');return
                if code!=0 or not smoke_ok(read_frame(smoke),SMOKE_TICKS):raise RuntimeError('No-op GPU validation failed; experiment not started. See log below.')
                if not diagnostics and not c['record_snapshots']:shutil.rmtree(smoke)
                self.validated.add(key)
            self.update(phase='starting',message='Initializing neural cells')
            args=engine_args(self.engine,c,ids,out)
            args+=native_engine_args(run,native_presentation)
            if gpu_profile:args+=['--gpu-profile','--profile-start-tick',str(profile_start_tick)]
            if c['controller_mode']==1 and c['genome_groups'] and (diagnostics or c['record_snapshots'] or save_checkpoint):
                args+=['--bank-output',str(out/'bank.json')]
            if resume_path is not None:args+=['--resume',str(resume_path)]
            if save_checkpoint:args+=['--checkpoint',str(folder/'world.flcp')]
            if c['record_snapshots']:args+=['--record-snapshots']
            else:args+=['--analysis-min-ms',str(analysis_min_ms)]
            if analysis_policy=='manual':args+=['--analysis-on-demand']
            if not diagnostics:args+=['--no-report-file']
            self.run_stream(args,folder,out,cancel)
        except Exception as e:self.update(phase='failed',message=str(e))
    def run_stream(self,args,folder,out,cancel):
        try:
            stream=FrameStream()
            with self.lock:
                self.stream=stream
                presentation=self.state.get('native_presentation') or {}
                stream.video.configure(presentation.get('format'),presentation.get('fps',120))
            args+=['--stream-port',str(stream.port),'--live-telemetry']
            try:code=self.execute(args,folder/'simulation.log',cancel,out,stream)
            finally:stream.close()
            if cancel.is_set():self.update(phase='stopped',message='Stopped; last sample available for export')
            elif code==0 and (stream.get(1)[0] is not None or (out/'latest.json').is_file()):self.update(phase='completed',message='Experiment complete; restart or choose another preset')
            else:raise RuntimeError(f'Engine exited with code {code}. Last snapshot retained if available.')
        except Exception as e:self.update(phase='failed',message=str(e))

class Handler(BaseHTTPRequestHandler):
    video_stream_slots=threading.BoundedSemaphore(8)
    def log_message(self,*args):pass
    def local(self):
        hosts=(f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        if self.server.server_port==80:hosts+=('127.0.0.1','localhost')
        return self.headers.get('Host','') in hosts
    def reply(self,data,status=200,kind='application/json; charset=utf-8',etag=None,headers=None):
        if isinstance(data,dict) or isinstance(data,list):data=json.dumps(data,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cross-Origin-Resource-Policy','same-origin');
        if etag is not None:self.send_header('ETag',etag)
        for name,value in (headers or {}).items():self.send_header(name,str(value))
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
    def native_video_stream(self,m,q):
        # HTTP/1.0 close-delimited body. Each record is <u32 bytes, f32 queue age ms> + FLN4.
        # Zero length is a heartbeat; UINT32_MAX is clean terminal, UINT32_MAX-1 is error + u32 length + UTF8.
        try:world=int(q.get('world',['0'])[0])
        except (ValueError,TypeError):return self.reply({'error':'Invalid world'},400)
        mode=q.get('mode',[''])[0];after=q.get('after',[''])[0]
        if world not in (0,1,2) or mode not in VIDEO_FORMATS or len(after)>80:return self.reply({'error':'Invalid stream request'},400)
        with m.lock:
            run=m.state['run'];stream=m.stream
            if q.get('run')!=[run] or not m.state.get('native_observation'):return self.reply({'error':'No active native run'},404)
            if m.state.get('native_presentation',{}).get('format')!=mode:return self.reply({'error':'Video not selected'},409)
        if not stream:return self.reply(b'',204)
        if not self.video_stream_slots.acquire(blocking=False):return self.reply({'error':'Too many video streams'},503)
        try:
            self.connection.settimeout(2.0)
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            self.connection.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,128*1024)
            self.send_response(200);self.send_header('Content-Type','application/x-flutter-video');self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cross-Origin-Resource-Policy','same-origin');self.send_header('Connection','close');self.end_headers()
            self.close_connection=True
            # v1 retains its original record framing and connection lifetime.
            # v2 adds send wall time and a pre-subscription flag to media records
            # only. The local browser and server share the host clock.
            timed=q.get('timing')==['2']
            opened=time.perf_counter()
            while timed or time.perf_counter()-opened<30:
                with m.lock:
                    if m.state['run']!=run or m.stream is not stream or m.state.get('native_presentation',{}).get('format')!=mode or m.state.get('phase')=='failed':return
                    terminal=m.state.get('phase') in ('completed','stopped')
                try:entry=stream.video.get(world,after,not terminal,stream.get(6,world)[1],recover=q.get('recover')==['1'])
                except RuntimeError as e:
                    detail=str(e).encode('utf-8')[:4096];self.wfile.write(struct.pack('<III',0xfffffffe,0,len(detail)));self.wfile.write(detail);return
                with m.lock:
                    if m.state['run']!=run or m.stream is not stream or m.state.get('native_presentation',{}).get('format')!=mode:return
                if entry:
                    tag,data,_,at=entry
                    age=max(0,(time.perf_counter()-at)*1000)
                    header=(struct.pack('<IfdB',len(data),age,time.time_ns()/1e6,at<opened)
                            if timed else struct.pack('<If',len(data),age))
                    self.wfile.write(header)
                    self.wfile.write(data);after=tag
                elif terminal:
                    self.wfile.write(struct.pack('<II',0xffffffff,0));return
                else:
                    self.wfile.write(bytes(8));time.sleep(.02)
        except OSError:pass
        finally:self.video_stream_slots.release()
    def do_GET(self):
        if not self.local():return self.reply({'error':'Invalid host'},403)
        m=self.server.manager;u=urlsplit(self.path)
        if u.path in ('/','/index.html'):return self.reply((ROOT/'web'/'index.html').read_bytes(),kind='text/html; charset=utf-8')
        assets={'/videos.js':('videos.js','text/javascript; charset=utf-8'),'/field-view.js':('field-view.js','text/javascript; charset=utf-8'),'/discovery.js':('discovery.js','text/javascript; charset=utf-8'),'/analysis-wire.js':('analysis-wire.js','text/javascript; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/environments.js':('environments.js','text/javascript; charset=utf-8'),'/optics.js':('optics.js','text/javascript; charset=utf-8'),'/morphology.js':('morphology.js','text/javascript; charset=utf-8'),'/native-protocol.js':('native-protocol.js','text/javascript; charset=utf-8'),'/native-runtime.js':('native-runtime.js','text/javascript; charset=utf-8'),'/native-presenter.js':('native-presenter.js','text/javascript; charset=utf-8'),'/native-decode-worker.js':('native-decode-worker.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
        if u.path in assets:
            name,kind=assets[u.path];return self.reply((ROOT/'web'/name).read_bytes(),kind=kind)
        if u.path=='/api/meta':return self.reply({'version':APP_VERSION,'environments':catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in SCHEMA.items()},'presets':[{'name':n,'description':d,'config':DEFAULT|p,'primary':i<len(ACTIVE_PRESETS)} for i,(n,d,p) in enumerate(PRESETS)],'initial':m.initial,'defaults':DEFAULT,'adapters':{i:v[2] for i,v in m.found.items()},'adapter_presets':adapter_presets(m.found),'http_backend':getattr(m,'http_backend','Python HTTP'),'http_info':getattr(m,'http_info',{}),'nv12_policy':os.environ.get('FLUTTER_GPU_NV12','auto'),'compact_requested':os.environ.get('FLUTTER_GPU_COMPACT')=='1','native_stream_timing':2,'token':m.token,'native_available':NATIVE['enabled'],'native_stream_version':1,'native_decode_worker':1,'native_video':video_capabilities() if NATIVE['enabled'] else {},'video_hardware':video_report() if NATIVE['enabled'] else {},'adapter_limits':m.adapter_limits,'auto_adapters':choose_adapters(m.found) if any(v[0] in ('DiscreteGpu','IntegratedGpu','VirtualGpu') and v[1] in ('Vulkan','Dx12','Metal') for v in m.found.values()) else [],'architecture':{'parameters':642,'hidden':8,'supported_hidden':[8,16,32,64],'inputs':51,'outputs':18,'channels':16,'ecological_genes':4}})
        if u.path=='/api/videos':return self.reply(m.videos.status())
        if u.path.startswith('/api/videos/file/'):
            try:path=m.videos.path(u.path.split('/')[-1]);return self.video_file(path)
            except (ValueError,OSError):return self.reply({'error':'Video not found'},404)
        match=re.fullmatch(r'/api/videos/jobs/([a-f0-9]{32})/(style|frame)',u.path)
        if match:
            try:
                ident,kind=match.groups();q=parse_qs(u.query)
                if kind=='style':return self.reply(m.videos.style(ident))
                status,data=m.videos.get(ident,int(q.get('seq',['-1'])[0]),q.get('client',[''])[0]);return self.reply(data,status,kind='application/octet-stream')
            except (ValueError,TypeError):return self.reply(b'',410)
        if u.path=='/api/universe':return self.reply(m.universe_status())
        if u.path=='/api/universe/searches':return self.reply(m.universe_searches())
        if u.path=='/api/checkpoints':return self.reply(m.checkpoints())
        if u.path=='/api/universe/preview':
            q=parse_qs(u.query)
            try:data=m.universe_preview(q['run'][0],int(q['id'][0]))
            except (KeyError,ValueError,IndexError):data=None
            return self.reply(data,kind='image/png') if data is not None else self.reply({'error':'No preview'},404)
        if u.path=='/api/universe/motion':
            q=parse_qs(u.query)
            try:data=m.universe_motion(q['run'][0],int(q['id'][0]))
            except (KeyError,ValueError,IndexError):data=None
            return self.reply(data,kind='image/svg+xml; charset=utf-8') if data is not None else self.reply({'error':'No motion preview'},404)
        if u.path=='/api/status':return self.reply(m.status())
        if u.path=='/api/performance':
            with m.lock:out=m.out;run=m.state['run'];phase=m.state['phase']
            if not out or parse_qs(u.query).get('run')!=[run]:return self.reply({'run':run,'phase':phase,'report':None})
            try:report=json.loads((out/'performance.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):report=None
            return self.reply({'run':run,'phase':phase,'report':report})
        if u.path=='/api/report':
            with m.lock:out=m.out;run=m.state['run'];stream=m.stream;config=m.state.get('config');ids=m.state.get('selection');recovery=m.recovery
            if not out or parse_qs(u.query).get('run')!=[run]:return self.reply({'error':'No current run'},404)
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                for f in (out.parent/'config.json',out.parent/'recovery.json',out.parent/'simulation.log',out.parent/'smoke.log',out.parent/'restore-check.log',out/'latest.json',out/'performance.json',out/'identity.json',out/'genome.json',out/'bank.json',out/'metrics.jsonl',out/'spatial.json'):
                    try:z.writestr(str(f.relative_to(out.parent)),f.read_bytes())
                    except OSError:pass
                if not (out.parent/'config.json').exists() and config is not None:z.writestr('config.json',json.dumps(config|{'resolved_adapters':ids},indent=2))
                if not (out.parent/'recovery.json').exists() and recovery is not None:z.writestr('recovery.json',json.dumps(recovery,indent=2))
                if stream and not (out/'latest.json').exists():
                    _,data=stream.get(1)
                    if data is not None:z.writestr('out/latest.json',analysis_json_payload(data))
            return self.reply(buf.getvalue(),kind='application/zip')
        if u.path=='/api/fields':
            with m.lock:run=m.state['run'];stream=m.stream;mask=m.state.get('field_view_mask',0);mode=m.state.get('view_mode','live')
            q=parse_qs(u.query)
            if q.get('run')!=[run]:return self.reply({'error':'Run changed'},404)
            if not stream or not mask or mode=='fast':return self.reply(b'',204)
            tag,data=stream.newer(4,q.get('after',[''])[0]) if q.get('wait')==['1'] else stream.get(4)
            if data is None or q.get('after')==[tag]:return self.reply(b'',204,etag=tag)
            return self.reply(data,kind='application/octet-stream',etag=tag)
        if u.path=='/api/native/control':
            with m.lock:out=m.out;run=m.state['run'];enabled=m.state.get('native_observation',False)
            q=parse_qs(u.query)
            if not out or q.get('run')!=[run]:return self.reply({'error':'No current run'},404)
            if not enabled:return self.reply({'error':'Native observation is not active'},409)
            try:sequence=int(q.get('sequence',['-1'])[0])
            except (ValueError,TypeError):return self.reply({'error':'Invalid control sequence'},400)
            try:ack=json.loads((out/'native.control.ack').read_text(encoding='utf-8'))
            except (OSError,ValueError,UnicodeError):return self.reply(b'',204)
            if ack.get('run')!=run or ack.get('sequence')!=sequence:return self.reply(b'',204)
            with m.lock:
                if m.state['run']!=run:return self.reply({'error':'Run changed'},404)
            return self.reply(ack)
        if u.path=='/api/native/pick':
            with m.lock:out=m.out;run=m.state['run'];enabled=m.state.get('native_observation',False)
            q=parse_qs(u.query)
            if not out or q.get('run')!=[run]:return self.reply({'error':'No current run'},404)
            if not enabled:return self.reply({'error':'Native observation is not active'},409)
            try:request_id=int(q.get('id',['-1'])[0]);ack=json.loads((out/'native.pick.ack').read_text(encoding='utf-8'))
            except (ValueError,TypeError,OSError,UnicodeError):return self.reply(b'',204)
            if ack.get('request_id')!=request_id:return self.reply(b'',204)
            with m.lock:
                if m.state['run']!=run:return self.reply({'error':'Run changed'},404)
            return self.reply(ack)
        if u.path=='/api/native/stream':return self.native_video_stream(m,parse_qs(u.query))
        if u.path=='/api/native/capture':
            if not secrets.compare_digest(self.headers.get('X-Flutter-Token',''),m.token):return self.reply({'error':'Invalid token'},403)
            q=parse_qs(u.query)
            with m.lock:run=m.state['run'];stream=m.stream;enabled=m.state.get('native_observation',False);mode=m.state.get('native_presentation',{}).get('format')
            if q.get('run')!=[run] or not enabled:return self.reply({'error':'No active native run'},404)
            if mode not in (*VIDEO_FORMATS,'rgba'):return self.reply({'error':'Capture requires hardware-video or raw mode'},409)
            try:world=int(q.get('world',['0'])[0])
            except (ValueError,TypeError):return self.reply({'error':'Invalid world'},400)
            if world not in (0,1,2):return self.reply({'error':'Invalid world'},400)
            if not stream:return self.reply(b'',204)
            tag,data=stream.newer(6,q.get('after',[''])[0],world=world)
            with m.lock:
                if m.state['run']!=run or m.stream is not stream:return self.reply(b'',204)
            if data is not None and data[20]==4:return self.reply({'error':'GPU NV12 staging active. Open ?stream=rgba for exact RGBA reference capture.'},409)
            if data is None or data[20]!=0 or q.get('after')==[tag]:return self.reply(b'',204)
            return self.reply(data,kind='application/octet-stream',etag=tag)
        if u.path=='/api/native':
            with m.lock:out=m.out;run=m.state['run'];stream=m.stream
            q=parse_qs(u.query)
            if not out or q.get('run')!=[run]:return self.reply({'error':'No current run'},404)
            if not m.state.get('native_observation',False):return self.reply(b'',204)
            try:world=int(q.get('world',['0'])[0])
            except (ValueError,TypeError):return self.reply({'error':'Invalid world'},400)
            if world not in (0,1,2):return self.reply({'error':'Invalid world'},400)
            if stream and q.get('video')==['1']:
                mode=m.state.get('native_presentation',{}).get('format')
                if mode not in VIDEO_FORMATS:return self.reply({'error':'Video not selected'},409)
                requested_at=time.perf_counter()
                try:entry=stream.video.get(world,q.get('after',[''])[0],q.get('wait')==['1'],stream.get(6,world)[1],recover=q.get('recover')==['1'])
                except RuntimeError as e:return self.reply({'error':str(e),'stage':'encoder'},409)
                with m.lock:
                    if m.state['run']!=run or m.stream is not stream:return self.reply(b'',204)
                if entry:
                    tag,data,_,at=entry
                    return self.reply(data,kind='application/octet-stream',etag=tag,headers={
                        'X-Frame-Queue-Age-Ms':f'{max(0,(time.perf_counter()-at)*1000):.3f}',
                        'X-Frame-Sent-Ms':str(time.time_ns()/1e6),
                        'X-Frame-Cached':'1' if at<requested_at else '0'})
                return self.reply(b'',204)
            if stream and m.state.get('native_presentation',{}).get('format') in VIDEO_FORMATS and m.state.get('phase') not in ('completed','stopped'):
                return self.reply(b'',204)  # Never send live uncompressed video input to the browser.
            if stream:
                tag,data=stream.newer(6,q.get('after',[''])[0],world=world) if q.get('wait')==['1'] else stream.get(6,world)
                with m.lock:
                    if m.state['run']!=run or m.stream is not stream:return self.reply(b'',204)
                if data is not None:
                    if q.get('after')==[tag]:return self.reply(b'',204,etag=tag)
                    if data[20]==4:
                        if m.state.get('phase') not in ('completed','stopped'):return self.reply(b'',204)
                        try:data=staged_nv12_to_rgba(data)
                        except (OSError,ValueError,subprocess.SubprocessError) as e:return self.reply({'error':str(e)},409)
                    return self.reply(data,kind='application/octet-stream',etag=tag,headers={'X-Frame-Queue-Age-Ms':f'{stream.native_queue_age_ms(world):.3f}'})
            return self.reply(b'',204)
        if u.path=='/api/live':
            with m.lock:out=m.out;run=m.state['run'];mode=m.state.get('view_mode','live');stream=m.stream
            q=parse_qs(u.query)
            if not out or q.get('run')!=[run]:return self.reply({'error':'No current run'},404)
            if mode=='fast':return self.reply(b'',204)
            if stream:
                tag,data=stream.newer(2,q.get('after',[''])[0]) if q.get('wait')==['1'] else stream.get(2)
                with m.lock:
                    if m.state['run']!=run or m.state.get('view_mode')=='fast':return self.reply(b'',204)
                if data is not None:return self.reply(b'',204,etag=tag) if q.get('after')==[tag] else self.reply(data,kind='application/octet-stream',etag=tag)
            try:
                wire=out/'live.bin'
                binary=wire.exists()
                if not binary:wire=out/'live.json'
                with wire.open('rb') as f:
                    tag=str(os.fstat(f.fileno()).st_mtime_ns)
                    if q.get('after')==[tag]:return self.reply(b'',204,etag=tag)
                    data=f.read()
                return self.reply(data,kind='application/octet-stream' if binary else 'application/json; charset=utf-8',etag=tag)
            except OSError:return self.reply(b'',204)
        if u.path=='/api/frame':
            with m.lock:out=m.out;run=m.state['run'];stream=m.stream
            if not out or parse_qs(u.query).get('run')!=[run]:return self.reply({'error':'No current frame'},404)
            q=parse_qs(u.query)
            if stream:
                tag,data=stream.get(1)
                if data is not None:
                    if q.get('after')==[tag]:return self.reply(b'',204,etag=tag)
                    if data[:4]==ANALYSIS_MAGIC and q.get('format')==['binary']:
                        return self.reply(data,kind='application/octet-stream',etag=tag)
                    return self.reply(analysis_json_payload(data),etag=tag)
            try:
                with (out/'latest.json').open('rb') as f:
                    tag=str(os.fstat(f.fileno()).st_mtime_ns)
                    if q.get('after')==[tag]:return self.reply(b'',204,etag=tag)
                    return self.reply(f.read(),etag=tag)
            except OSError:return self.reply({'error':'Awaiting committed snapshot'},404)
        return self.reply({'error':'Not found'},404)
    def video_file(self,path):
        size=path.stat().st_size;start=0;end=size-1;status=200;range_header=self.headers.get('Range')
        if range_header:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',range_header)
            if match and (match[1] or match[2]):
                if not match[1]:start=max(0,size-int(match[2]))
                else:start=int(match[1]);end=min(end,int(match[2])) if match[2] else end
            else:start=size
            if not 0<=start<=end<size:
                self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return
            status=206
        self.send_response(status);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cross-Origin-Resource-Policy','same-origin')
        if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    chunk=f.read(min(remaining,1024*1024))
                    if not chunk:break
                    self.wfile.write(chunk);remaining-=len(chunk)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
    def do_POST(self):
        m=self.server.manager
        if not self.local() or self.headers.get('X-Flutter-Token')!=m.token or self.headers.get('Origin') not in (None,f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
            return self.reply({'error':'Unauthorized local request'},403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            u=urlsplit(self.path);match=re.fullmatch(r'/api/videos/jobs/([a-f0-9]{32})/frame',u.path)
            if match:
                self.close_connection=True
                self.connection.settimeout(30)
                if self.headers.get('Content-Type','').split(';')[0]!='application/octet-stream':raise ValueError('Expected RGBA bytes')
                q=parse_qs(u.query);status=m.videos.upload(match[1],int(q.get('seq',['-1'])[0]),q.get('client',[''])[0],self.rfile,n);return self.reply({'ok':status==200},status)
            if not 0<=n<=(131072 if self.path=='/api/start' else 16384) or self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('Expected bounded JSON')
            raw=json.loads(self.rfile.read(n))
            if u.path=='/api/videos':return self.reply(m.videos.start(raw))
            match=re.fullmatch(r'/api/videos/jobs/([a-f0-9]{32})/(cancel|claim|fail)',u.path)
            if match:return self.reply(m.videos.cancel(match[1]) if match[2]=='cancel' else m.videos.fail(match[1],raw.get('client'),raw.get('error')) if match[2]=='fail' else m.videos.claim(match[1],raw.get('client')))
            if u.path=='/api/videos/delete':return self.reply(m.videos.delete(raw.get('name')))
            if self.path=='/api/universe/start':return self.reply(m.start_universe(raw))
            if self.path=='/api/universe/stop':return self.reply(m.stop_universe())
            if self.path=='/api/fields/view':return self.reply(m.set_field_mask(raw.get('run'),raw.get('mask')))
            if self.path=='/api/fields/control':return self.reply(m.set_field_mask(raw.get('run'),raw.get('mask'),True))
            if self.path=='/api/view':return self.reply(m.set_view(raw.get('mode'),raw.get('run')))
            if u.path=='/api/native/pick':
                try:return self.reply(m.request_native_pick(raw))
                except ValueError as e:return self.reply({'error':str(e)},409 if str(e) in ('Run changed','A native pick is still being processed','Native observation is not active') else 400)
            if u.path=='/api/native/control':
                try:return self.reply(m.set_native_control(raw))
                except ValueError as e:return self.reply({'error':str(e)},409 if str(e) in ('Run changed','No active run','Native observation is not active') else 400)
            if u.path=='/api/native/viewer':
                try:return self.reply(m.set_native_viewer(raw))
                except ValueError as e:return self.reply({'error':str(e)},409 if str(e) in ('Run changed','No active run','Native observation is not active','Too many native viewers') else 400)
            if self.path=='/api/analysis':return self.reply(m.request_analysis(raw.get('run')))
            if self.path=='/api/start':return self.reply(m.start(raw))
            if self.path=='/api/pause':return self.reply(m.pause(True))
            if self.path=='/api/resume':return self.reply(m.pause(False))
            if self.path=='/api/stop':m.stop();return self.reply(m.status())
            return self.reply({'error':'Not found'},404)
        except (ValueError,TypeError,OverflowError) as e:return self.reply({'error':str(e)},400)
        except Exception as e:return self.reply({'error':str(e)},500)

def server_choice(explicit, env):
    if explicit:
        return explicit, 'command line'
    raw = env.get('FLUTTER_RUST_SERVER', '').strip().lower()
    if not raw:
        return 'python', 'default'
    if raw in ('1','true','yes','on','axum','rust'):
        return 'axum', 'FLUTTER_RUST_SERVER'
    if raw in ('0','false','no','off','python','auto'):
        return ('auto' if raw=='auto' else 'python'), 'FLUTTER_RUST_SERVER'
    raise ValueError('Invalid FLUTTER_RUST_SERVER. Use 1, 0 or auto.')

def open_http(engine, port, requested, source):
    if not 0 <= port <= 65535:
        raise ValueError('Port must be in 0..65535')
    edge = fallback = None
    if requested != 'python':
        manager = bind_manager(0)
        try:
            if manager.server_port == port:
                other = bind_manager(0)
                manager.server_close()
                manager = other
            edge = ObservatoryEdge(engine,manager.server_port,port,ROOT/'web')
        except Exception as exc:
            manager.server_close()
            if requested == 'axum':
                raise RuntimeError(f'Axum requested but failed to start ({exc}). Check the port and build, or select Python explicitly.') from exc
            fallback = str(exc) or type(exc).__name__
            print('Axum auto fallback to Python HTTP:',fallback,flush=True)
    if not edge:
        manager = bind_manager(port)
    info = dict(requested=requested,source=source,active='Axum HTTP edge' if edge else 'Python HTTP',
                port=edge.port if edge else manager.server_port, fallback=fallback)
    return manager,edge,info

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',type=Path,required=True);p.add_argument('--adapters',default='auto');p.add_argument('--perturb',default=None,choices=('weight','position','none'));p.add_argument('--port',type=int,default=8000);p.add_argument('--videos-dir',type=Path,default=ROOT/'videos');p.add_argument('--no-browser',action='store_true');p.add_argument('--auto-start',action='store_true');p.add_argument('--legacy-start',action='store_true');p.add_argument('--record-snapshots',action='store_true',default=None)
    native_group=p.add_mutually_exclusive_group()
    native_group.add_argument('--native-observation',dest='native_observation',action='store_true',help='Use FLUTTER native GPU observation backend')
    native_group.add_argument('--legacy-observation',dest='native_observation',action='store_false',help='Use the browser renderer as a compatibility fallback')
    p.set_defaults(native_observation=True)
    http=p.add_mutually_exclusive_group()
    http.add_argument('--server',type=str.lower,choices=('python','axum','auto'),help='HTTP frontend. Auto tries Axum then Python. Explicit Axum fails loudly.')
    http.add_argument('--rust-server',dest='server',action='store_const',const='axum',help='Alias for --server axum')
    p.add_argument('--native-width',type=int,default=1080);p.add_argument('--native-height',type=int,default=1080)
    p.add_argument('--native-fps',type=int,default=120);p.add_argument('--native-color',type=int,default=2);p.add_argument('--native-neural-gain',type=float,default=10.0)
    p.add_argument('--native-format',choices=('jpeg','rgba'),default='jpeg')
    p.add_argument('--native-quality',type=int,default=95);p.add_argument('--native-supersample',action='store_true')
    for k,(typ,_,_,d,_) in SCHEMA.items():p.add_argument('--'+k.replace('_','-'),type=typ,default=None)
    a=p.parse_args();engine=str(a.engine.resolve(strict=True));root=ROOT/'runs';root.mkdir(exist_ok=True)
    try: requested,source=server_choice(a.server,os.environ)
    except ValueError as exc:p.error(str(exc))
    if os.getenv('FLUTTER_GPU_NV12','auto').strip().lower() not in ('auto','1','0'):
        p.error('FLUTTER_GPU_NV12 must be auto, 0 or 1')
    os.environ['FLUTTER_GPU_NV12']=os.getenv('FLUTTER_GPU_NV12','auto').strip().lower()
    if os.getenv('FLUTTER_GPU_COMPACT','0') not in ('0','1'):
        p.error('FLUTTER_GPU_COMPACT must be 0 or 1')
    print(f'HTTP request = {requested} ({source}), port = {a.port}, GPU NV12 = {os.environ["FLUTTER_GPU_NV12"]}, compact = {os.environ.get("FLUTTER_GPU_COMPACT","0")}',flush=True)
    NATIVE.update({'enabled':a.native_observation,'width':a.native_width,'height':a.native_height,
                   'fps':a.native_fps,'color':a.native_color,'neural_gain':a.native_neural_gain,'format':a.native_format,
                   'quality':a.native_quality,'supersample':a.native_supersample})
    listing=subprocess.run([engine,'--limits'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
    print(listing.stdout,flush=True)
    if listing.returncode:raise RuntimeError('GPU enumeration failed')
    found=parse_adapters(listing.stdout)
    initial=(DEFAULT if a.legacy_start else REFERENCE_TEMPLATE).copy()
    if not a.legacy_start and a.seed is None:initial['seed']=secrets.randbits(31)
    initial.update({k:getattr(a,k) for k in DEFAULT if getattr(a,k) is not None})
    if a.intervention_tick is None and (initial['perturb']=='none' or (initial['ticks'] and initial['ticks']<initial['intervention_tick'])):initial['intervention_tick']=0
    validate(initial,found)
    m=Manager(engine,found,initial,root,a.videos_dir)
    m.adapter_limits=parse_adapter_limits(listing.stdout)
    if NATIVE['enabled']:
        adapter=found[choose_adapters(found,None if initial['adapters']=='auto' else initial['adapters'])[0]][2]
        # Only suppress irrelevant probes when every hardware adapter has a known vendor.
        inventory=[adapter_vendor(v[2]) for v in found.values() if v[0] in ('DiscreteGpu','IntegratedGpu','VirtualGpu')]
        detected=set(inventory) if inventory and all(inventory) else None
        video_prefer_vendor(adapter_vendor(adapter) or ('videotoolbox' if sys.platform=='darwin' else None), detected, qualify_nv12=os.environ.get('FLUTTER_GPU_NV12','auto')!='0')
        report=video_report()
        print('Live video:',json.dumps(report if os.environ.get('FLUTTER_VERBOSE')=='1' else {
            'selected':report.get('selected',{}),'checks':{k:v.get('status') for k,v in report.get('checks',{}).items()}
        }),flush=True)
    edge=None;server=None
    try:
        server,edge,m.http_info=open_http(engine,a.port,requested,source)
        server.manager=m
        m.http_backend=m.http_info['active']
        if edge:
            # Exit deliberately if the front end dies. Never leave an unreachable simulation.
            def supervise():
                edge.process.wait()
                server.shutdown()
            threading.Thread(target=supervise,daemon=True).start()
        if edge:print(f'Private manager: 127.0.0.1:{server.server_port}',flush=True)
        url=f'http://127.0.0.1:{edge.port if edge else server.server_port}/'
        print('FLUTTER manager:',url,'(Axum HTTP edge)' if edge else '(Python HTTP)', '\nKeep terminal open; Ctrl+C shuts down all services.',flush=True)
        if a.auto_start:m.start(initial)
        if not a.no_browser:
            try:webbrowser.open(url)
            except Exception:pass
        server.serve_forever()
        if edge:raise RuntimeError(f'Axum exited with code {edge.process.returncode}. Stopping manager.')
    except KeyboardInterrupt:print('\nStopping FLUTTER.',flush=True)
    except (OSError,RuntimeError,ValueError) as exc:
        print(f'FLUTTER: {exc}',file=sys.stderr,flush=True);return 1
    finally:
        if edge:edge.close()
        m.close()
        if server:server.server_close()
    return 0
if __name__=='__main__':
    sys.modules.setdefault('launch',sys.modules[__name__]);sys.exit(main())
