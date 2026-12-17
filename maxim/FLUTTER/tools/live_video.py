"""Bounded low-latency live video bridge. CPU RGBA/NV12 upload is explicit; no GPU interop claim.
AV1 uses IVF framing on a persistent pipe, AVC uses loopback RTP access units.
Only real hardware encoders are selected automatically. Software encoders are test-only.
"""
import collections
import functools
import os
import secrets
import socket
import struct
import subprocess
import threading
import time
from ffmpeg_runtime import ffmpeg_path, runtime, HARDWARE_ENCODERS, platform_encoders, vaapi_devices

MAX_PACKET = 16 * 1024 * 1024
MAX_GOP_BYTES = 24 * 1024 * 1024
MAX_GOP_FRAMES = 32
MAX_INFLIGHT = 3
STALL = 2.0
STARTUP_STALL = 4.0
PROBE_SIZE = (1280, 720)
PROBE_FPS = 60
DEFAULT_POLICY = "fidelity"
POLICIES = ("baseline", DEFAULT_POLICY)
_preferred_vendor = None
_detected_vendors = None
_qualify_nv12 = False
_qualified_vaapi = {}
VIDEO_FORMATS = {'av1': 2, 'h264': 3}
HEADER = 87  # FLN3 (58) + key/epoch/coded index/codec string/input drops (29)


def exact(reader, count):
    data = reader.read(count)
    if len(data) != count:
        # Unbuffered pipes may return short reads, including on Windows.
        chunks = [data]
        remaining = count - len(data)
        while remaining and data:
            data = reader.read(remaining)
            chunks.append(data)
            remaining -= len(data)
        if remaining:
            raise EOFError('Encoder output closed')
        data = b''.join(chunks)
    return data


class Bits:
    def __init__(self, data): self.data, self.pos = data, 0
    def read(self, n):
        if self.pos + n > len(self.data) * 8: raise ValueError('Short AV1 header')
        v = 0
        for _ in range(n):
            v = v * 2 + ((self.data[self.pos // 8] >> (7 - self.pos % 8)) & 1)
            self.pos += 1
        return v
    def uvlc(self):
        n = 0
        while not self.read(1):
            n += 1
            if n >= 32: raise ValueError('Invalid AV1 UVLC')
        return (1 << n) - 1 + self.read(n)


def obu_units(data):
    data = memoryview(data)
    p = 0
    while p < len(data):
        start = p; h = data[p]; p += 1
        if h & 0x81 or not h & 2: raise ValueError('Invalid AV1 OBU header')
        if h & 4: p += 1
        size = 0
        for i in range(8):
            if p >= len(data): raise ValueError('Truncated OBU length')
            b = data[p]; p += 1; size |= (b & 127) << (7 * i)
            if not b & 128: break
        else: raise ValueError('Invalid OBU length')
        if p + size > len(data): raise ValueError('Truncated OBU')
        yield (h >> 3) & 15, data[p:p+size], data[start:p+size]
        p += size


class AV1Headers:
    def __init__(self): self.sequence = None; self.codec = None; self.reduced = False
    def packet(self, data):
        present = False; key = False; found = False
        for typ, payload, unit in obu_units(data):
            if typ == 1:
                bits = Bits(payload); profile = bits.read(3); bits.read(1); self.reduced = bool(bits.read(1))
                if self.reduced:
                    level = bits.read(5); tier = 0
                else:
                    timing = bits.read(1); decoder_model = 0
                    if timing:
                        bits.read(64)
                        if bits.read(1): bits.uvlc()
                        decoder_model = bits.read(1)
                        if decoder_model: bits.read(5+32+5+5)
                    bits.read(1)  # initial_display_delay_present_flag
                    bits.read(5)  # operating_points_cnt_minus_1
                    bits.read(12); level = bits.read(5); tier = bits.read(1) if level > 7 else 0
                if profile != 0 or (level > 23 and level != 31):
                    raise ValueError(f'Unsupported AV1 profile={profile} level={level} tier={tier}')
                self.codec = f'av01.{profile}.{level:02d}{"H" if tier else "M"}.08'
                self.sequence = bytes(unit); present = True
            if typ in (3, 6) and not found:
                found = True
                if self.reduced: key = True
                else:
                    bits = Bits(payload)
                    key = not bits.read(1) and bits.read(2) == 0 and bool(bits.read(1))
        if not found or self.codec is None: raise ValueError('AV1 packet lacks frame/configuration')
        if key and not present: data = self.sequence + data
        return data, key, self.codec


def read_ivf(reader):
    header = exact(reader, 32)
    if header[:4] != b'DKIF' or header[4:8] != b'\0\0\x20\0' or header[8:12] != b'AV01':
        raise ValueError('Unexpected IVF header')
    headers = AV1Headers(); expected = 0
    while True:
        size, timestamp = struct.unpack('<IQ', exact(reader, 12))
        if not 0 < size <= MAX_PACKET or timestamp != expected:
            raise ValueError('Invalid IVF size or nonsequential encoder timestamp')
        expected += 1
        yield headers.packet(exact(reader, size))


class RTPH264:
    """RFC 6184 single NAL, STAP-A and FU-A; abort on loss rather than corrupt a GOP."""
    def __init__(self, fps=None):
        self.fps = fps; self.previous_timestamp = None
        self.seq = self.timestamp = self.ssrc = None
        self.units = []; self.fragment = None; self.size = 0; self.sps = self.pps = None
    def push(self, packet):
        if len(packet) < 13 or packet[0] != 0x80 or packet[1] & 127 != 96: raise ValueError('Unexpected RTP header')
        seq, ts, ssrc = struct.unpack_from('>HII', packet, 2)
        if self.seq is not None and (seq != (self.seq+1)&65535 or ssrc != self.ssrc): raise ValueError('Local RTP packet loss')
        self.seq, self.ssrc = seq, ssrc
        if self.timestamp is not None and ts != self.timestamp: raise ValueError('Unterminated RTP access unit')
        self.timestamp = ts
        payload = packet[12:]; typ = payload[0] & 31; self.size += len(payload)
        if self.size > MAX_PACKET: raise ValueError('Oversized RTP access unit')
        if 1 <= typ <= 23:
            if self.fragment is not None: raise ValueError('Unterminated FU-A')
            self.units.append(payload)
        elif typ == 24:
            if self.fragment is not None: raise ValueError('Unexpected STAP-A')
            p = 1
            while p < len(payload):
                if p+2 > len(payload): raise ValueError('Short STAP-A')
                n = struct.unpack_from('>H', payload, p)[0]; p += 2
                if not n or p+n > len(payload): raise ValueError('Bad STAP-A')
                self.units.append(payload[p:p+n]); p += n
        elif typ == 28:
            if len(payload) < 3: raise ValueError('Short FU-A')
            start, end = payload[1]&128, payload[1]&64
            if start:
                if self.fragment is not None: raise ValueError('Overlapping FU-A')
                self.fragment = bytearray([(payload[0]&224)|(payload[1]&31)])
            elif self.fragment is None: raise ValueError('Orphan FU-A')
            self.fragment.extend(payload[2:])
            if end: self.units.append(bytes(self.fragment)); self.fragment = None
        else: raise ValueError('Unsupported RTP NAL type')
        if not packet[1]&128: return None
        if self.fragment is not None: raise ValueError('Incomplete FU-A')
        if self.fps and self.previous_timestamp is not None and abs(((ts-self.previous_timestamp)&0xffffffff)-90000/self.fps)>1:
            raise ValueError('Nonsequential AVC encoder timestamp')
        self.previous_timestamp = ts
        types = {u[0]&31 for u in self.units}
        for u in self.units:
            if u[0]&31 == 7: self.sps = u
            if u[0]&31 == 8: self.pps = u
        key = 5 in types
        if not self.sps or len(self.sps)<4 or not self.pps or not types.intersection({1,5}): raise ValueError('Missing AVC frame/configuration')
        if key and not {7,8}.issubset(types):
            self.units = [self.sps,self.pps]+[u for u in self.units if u[0]&31 not in (7,8)]
        data = b''.join(b'\0\0\0\1'+u for u in self.units)
        codec = 'avc1.'+self.sps[1:4].hex().upper()
        self.units.clear(); self.timestamp = None; self.size = 0
        return data, key, codec


def rate_policy(encoder, w, h, fps, policy=DEFAULT_POLICY):
    """Quality-first bounded video. CQ scales are codec-specific, not a fidelity guarantee."""
    if policy not in POLICIES: raise ValueError('Unknown encoding policy')
    baseline = min(100_000_000, max(4_000_000, round(w*h*fps*.30)))
    if policy == 'fidelity' and encoder.endswith('_nvenc'):
        peak = min(160_000_000, max(12_000_000, round(w*h*fps*1.20)))
        cq = 18 if encoder.startswith('av1') else 16
        return {'mode':'vbr','cq':cq,'average_bps':0,'peak_bps':peak,'buffer_bits':0}
    # Retain the validated AMF flag set; allow more bits for fine cell detail.
    rate = min(120_000_000, max(8_000_000, round(w*h*fps*.90))) if policy == 'fidelity' and encoder in HARDWARE_ENCODERS else baseline
    return {'mode':'budget' if encoder.endswith('_videotoolbox') else 'cbr','cq':None,'average_bps':rate,'peak_bps':rate,'buffer_bits':max(rate//4,rate//fps*2)}


def command(ffmpeg, encoder, w, h, fps, port=None, policy=DEFAULT_POLICY, chroma="420", input_format="rgba", device=None):
    rate = rate_policy(encoder,w,h,fps,policy)
    software = encoder in ('libaom-av1','libx264')
    family = encoder.rsplit('_',1)[-1]
    if encoder not in HARDWARE_ENCODERS and not software: raise ValueError('Unknown encoder')
    codec = 'av1' if encoder.startswith('av1') or encoder=='libaom-av1' else 'h264'
    if chroma not in ('420','444') or chroma=='444' and encoder not in ('h264_nvenc','libx264'):
        raise ValueError('4:4:4 is an AVC NVENC/libx264 benchmark-only format')
    pix = 'yuv444p' if chroma=='444' else ('yuv420p' if software else 'nv12')
    if input_format not in ('rgba','nv12') or input_format=='nv12' and (w%2 or h%2 or chroma!='420'):
        raise ValueError('Invalid staged video input')
    filter_chain = [f'scale=out_color_matrix=bt709:out_range=tv,format={pix}'] if input_format=='rgba' else ([] if pix=='nv12' else [f'format={pix}'])
    device_args = []
    output_pix = pix
    if family == 'vaapi':
        device = device or _qualified_vaapi.get(encoder) or next(iter(vaapi_devices()),None)
        if not device: raise ValueError('No accessible VAAPI render device')
        device_args = ['-init_hw_device',f'vaapi=flutter:{device}','-filter_hw_device','flutter']
        filter_chain += ['hwupload']
        output_pix = 'vaapi'
    elif family == 'qsv':
        # Explicit hardware implementation prevents a software QSV session from qualifying.
        device_args = ['-init_hw_device','qsv=flutter:hw','-filter_hw_device','flutter']
        filter_chain += ['hwupload=extra_hw_frames=8']
        output_pix = 'qsv'
    filters = ['-vf',','.join(filter_chain)] if filter_chain else []
    args = [ffmpeg,'-hide_banner' ,'-loglevel','error','-nostdin',*device_args,'-f','rawvideo' ,'-pixel_format',input_format,
            '-video_size',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0','-an','-filter_threads','2',
            *filters, '-c:v',encoder,
            '-pix_fmt',output_pix,'-fps_mode','passthrough','-g',str(max(1,fps//4)),'-bf','0','-b:v',str(rate['average_bps']),'-maxrate',str(rate['peak_bps']),
            '-bufsize',str(rate['buffer_bits']),'-colorspace','bt709','-color_primaries','bt709',
            '-color_trc','iec61966-2-1','-color_range','tv']
    if input_format=='nv12': args += ['-chroma_sample_location','center']
    if encoder.endswith('_nvenc'):
        args += ['-preset','p3','-tune','ull','-rc',rate['mode'],'-rc-lookahead','0','-zerolatency','1','-delay','0']
        if rate['cq'] is not None: args += ['-cq',str(rate['cq'])]
    elif encoder.endswith('_amf'):
        args += ['-usage','lowlatency' if codec=='av1' else 'ultralowlatency','-rc','cbr','-preanalysis','false']
    elif family == 'qsv':
        args += ['-preset','veryfast','-async_depth','1','-low_delay_brc','1']
    elif family == 'vaapi':
        args += ['-async_depth','1','-rc_mode','CBR']
    elif family == 'videotoolbox':
        args += ['-realtime','1','-allow_sw','0']
    elif encoder=='libaom-av1': args += ['-cpu-used','8','-lag-in-frames','0','-threads','2']
    elif encoder=='libx264': args += ['-preset','ultrafast','-tune','zerolatency','-threads','2']
    if chroma=='444':args+=['-profile:v','high444p' if encoder=='h264_nvenc' else 'high444']
    if codec=='av1': return args+['-flush_packets','1','-f','ivf','pipe:1']
    return args+['-flags','-global_header','-flush_packets','1','-f','rtp','-rtpflags','skip_rtcp',
                 '-payload_type','96',f'rtp://127.0.0.1:{port}?pkt_size=1400']


def staged_nv12_to_rgba(packet):
    """Terminal-only fallback. Never silently call reconstructed RGB a raw reference."""
    if packet[:4]!=b'FLN3' or packet[20]!=4: return packet
    w,h=struct.unpack_from('<HH',packet,16)
    ff=ffmpeg_path()
    if not ff: raise ValueError('FFmpeg unavailable for final NV12 reconstruction')
    result=subprocess.run([ff,'-v','error','-f','rawvideo','-pixel_format','nv12','-video_size',f'{w}x{h}',
        '-i','pipe:0','-frames:v','1','-filter_threads','1','-vf','scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgba',
        '-threads','1','-f','rawvideo','pipe:1'],input=packet[58:],capture_output=True,check=True,timeout=5).stdout
    if len(result)!=w*h*4: raise ValueError('Invalid terminal RGB reconstruction')
    header=bytearray(packet[:58]);header[20]=0
    return bytes(header)+result


class EncoderSession:
    """One persistent encoder, FIFO metadata for no-B-frame output, independent reader."""
    def __init__(self, ffmpeg, encoder, w, h, fps, output, failed, policy=DEFAULT_POLICY, chroma="420", input_format="rgba", device=None):
        self.encoder, self.key = encoder, (encoder,w,h,fps,input_format)
        self.epoch = secrets.randbits(32); self.index = 0; self.pending = collections.deque(); self.publishing = False
        self.lock = threading.Lock(); self.closed = False; self.output = output; self.failed = failed
        self.sock = None; self.proc = None; self.reader = None; self.stderr_reader = None; self.created = time.perf_counter()
        self.stderr_lines = collections.deque(maxlen=8)
        try:
            if encoder.startswith('h264') or encoder=='libx264':
                self.sock = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
                self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
                self.sock.bind(('127.0.0.1',0)); self.sock.settimeout(.2)
            args = command(ffmpeg,encoder,w,h,fps,self.sock.getsockname()[1] if self.sock else None,policy,chroma,input_format,device)
            self.proc = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL if self.sock else subprocess.PIPE,
                                         stderr=subprocess.PIPE,bufsize=0,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.stderr_reader = threading.Thread(target=self.read_stderr,daemon=True); self.stderr_reader.start()
            self.reader = threading.Thread(target=self.read,daemon=True); self.reader.start()
        except BaseException:
            self.stop(); raise
    def read_stderr(self):
        try:
            while True:
                line = self.proc.stderr.readline(2048)
                if not line: break
                with self.lock: self.stderr_lines.append(line.decode('utf-8','replace').strip())
        except (OSError,ValueError): pass
    def detail(self, message):
        with self.lock: detail = ' | '.join(self.stderr_lines)
        return (message + (' · ' + detail if detail and detail not in message else ''))[:1000]
    def available(self):
        with self.lock: return len(self.pending)<MAX_INFLIGHT and not self.closed
    def draining(self):
        # A dequeued access unit still belongs to the session until its GOP
        # callback returns. Closing it in that interval loses the terminal frame.
        with self.lock: return bool(self.pending or self.publishing)
    def stalled(self):
        with self.lock:
            return bool(self.pending and time.perf_counter()-self.pending[0][1] > (STARTUP_STALL if self.index==0 else STALL))
    def send(self, packet, drops=0):
        _,w,h,_,fmt=self.key
        if len(packet)!=58+w*h*(4 if fmt=='rgba' else 3)//(1 if fmt=='rgba' else 2):
            raise ValueError('Invalid staged frame length')
        if packet[:4]==b'FLN3' and packet[20]!=(4 if fmt=='nv12' else 0):
            raise ValueError('Encoder input format changed')
        with self.lock:
            if self.closed: raise EOFError('Encoder closed')
            self.pending.append((bytes(packet[:58]),time.perf_counter(),drops))
        data = memoryview(packet)[58:]
        while data:
            n = self.proc.stdin.write(data)
            if not n: raise EOFError('Encoder input closed')
            data = data[n:]
    def packets(self):
        if not self.sock: yield from read_ivf(self.proc.stdout); return
        parser = RTPH264(self.key[3])
        while not self.closed:
            try: packet, addr = self.sock.recvfrom(65536)
            except socket.timeout:
                if self.proc.poll() is not None: raise EOFError('AVC encoder exited')
                continue
            if addr[0]!='127.0.0.1': continue
            result = parser.push(packet)
            if result: yield result
    def read(self):
        try:
            for data,key,codec in self.packets():
                with self.lock:
                    if self.closed: return
                    if not self.pending: raise ValueError('Encoder produced unmatched frame')
                    header,started,drops = self.pending.popleft(); self.index += 1; index = self.index; self.publishing = True
                try:
                    if index==1 and not key: raise ValueError('Encoder did not start at a keyframe')
                    self.output(self,header,started,drops,data,key,codec,index)
                finally:
                    with self.lock: self.publishing = False
        except (OSError,ValueError,EOFError) as e:
            if not self.closed: self.failed(self,self.detail(str(e)))
    def stop(self):
        with self.lock:
            if self.closed: return
            self.closed = True; self.pending.clear()
        if self.proc:
            try: self.proc.kill()
            except OSError: pass
            # Reaping and closing handles cannot block the simulation receiver.
            def reap():
                try: self.proc.wait(timeout=2)
                except (OSError,subprocess.TimeoutExpired): pass
                for f in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
                    if f:
                        try: f.close()
                        except OSError: pass
            threading.Thread(target=reap,daemon=True).start()
        if self.sock:
            try: self.sock.close()
            except OSError: pass


def probe_result(ffmpeg, encoder, device=None, input_format="rgba"):
    """Qualify the real bridge at a normal video size, not a thumbnail.
    Require a keyframe before further input or EOF (paused-view operation).
    """
    event = threading.Event(); result = []; errors = []; session = None
    def output(s,h,t,d,data,key,codec,index):
        result.append(codec if key else None); event.set()
    def failed(s,error): errors.append(error); event.set()
    def send(s, raw):
        try: s.send(raw)
        except (OSError,EOFError,ValueError) as e: errors.append(str(e)); event.set()
    try:
        w,h = PROBE_SIZE
        options = {"device":device} if device else {}
        if input_format != "rgba": options["input_format"] = input_format
        session = EncoderSession(ffmpeg,encoder,w,h,PROBE_FPS,output,failed,**options)
        raw = bytes(58) + (b'\x30\x60\x90\xff' * (w*h) if input_format=="rgba" else b'\x60'*(w*h) + b'\x80\x80'*(w*h//4))
        threading.Thread(target=send,args=(session,raw),daemon=True).start()
        event.wait(STARTUP_STALL)
        if result and result[0]: return result[0], None
        # Process/pipe failure may signal before the stderr reader drains the driver error.
        # Bounded join only in the failure path; never stall live streaming.
        if session.stderr_reader: session.stderr_reader.join(.25)
        return None, session.detail(errors[-1] if errors else 'Encoder produced no startup keyframe')
    except (OSError,ValueError) as e: return None, str(e)
    finally:
        if session: session.stop()


def probe(ffmpeg, encoder): return probe_result(ffmpeg,encoder)[0]


def _probe_send(session,raw,event):
    try: session.send(raw)
    except (OSError,EOFError,ValueError): event.set()


def prefer_vendor(vendor, detected=None, qualify_nv12=False):
    """Inventory is a hint; unknown inventory probes all host backends.
    VAAPI may serve multiple vendors. Do not confuse adapter aliases with devices.
    """
    global _preferred_vendor, _detected_vendors, _qualify_nv12
    _detected_vendors = frozenset(detected) if detected else None
    _qualify_nv12 = bool(qualify_nv12)
    _preferred_vendor = vendor if vendor in ('nvenc','amf','qsv','vaapi','videotoolbox') else None
    _qualified_vaapi.clear()
    capability_report.cache_clear()


def probe_status(reason):
    text = (reason or '').lower()
    if 'minimum supported value' in text or 'minimum supported' in text and 'dimension' in text:
        return 'Unsupported probe dimensions'
    if any(x in text for x in ('encoder not found','no nvenc capable devices','no capable devices found',
                               'amf_codec_not_supported','amf_encoder_not_present','no accessible vaapi render device','no va display','no vaapi device','no device available')):
        return 'Hardware codec unavailable'
    if 'failed to find d3d11va adapter by vendor id' in text:
        return 'Hardware codec unavailable'
    if 'createcomponent(' in text and ('error 30' in text or 'error 36' in text):
        return 'Hardware codec unavailable'
    return 'Probe failed'


@functools.lru_cache(maxsize=1)
def capability_report():
    info=runtime(); ffmpeg=info['path']; names=set(info['encoders']); checks={}; selected={}
    supported = platform_encoders()
    order = sorted(supported,key=lambda name: not name.endswith('_'+_preferred_vendor)) if _preferred_vendor else supported
    _qualified_vaapi.clear()
    for encoder in order:
        if not ffmpeg: checks[encoder]={'status':'FFmpeg unavailable'}; continue
        if encoder not in names: checks[encoder]={'status':'Not compiled into FFmpeg'}; continue
        family=encoder.rsplit('_',1)[1]
        if _detected_vendors is not None and family in ('nvenc','amf','qsv') and family not in _detected_vendors:
            checks[encoder]={'status':'Skipped: no matching GPU detected'}; continue
        device = None
        if encoder.endswith('_vaapi'):
            reasons=[]; codec=None
            for candidate in vaapi_devices():
                codec,reason=probe_result(ffmpeg,encoder,candidate)
                if codec:
                    device=candidate; _qualified_vaapi[encoder]=candidate; break
                reasons.append(f'{candidate}: {reason}')
            reason=None if codec else ' | '.join(reasons) or 'No accessible VAAPI render device'
        else:
            codec,reason=probe_result(ffmpeg,encoder)
        checks[encoder]={'status':'Qualified' if codec else probe_status(reason),'codec':codec,'reason':reason}
        if codec:
            if device: checks[encoder]['device']=device
            rate=rate_policy(encoder,*PROBE_SIZE,PROBE_FPS)
            checks[encoder]['rate_control']={'mode':rate['mode'],'cq':rate['cq']}
            family=encoder.split('_')[0]
            if family not in selected:
                selected[family]=encoder
                if _qualify_nv12:
                    nv_codec,nv_reason=probe_result(ffmpeg,encoder,device,input_format='nv12')
                    checks[encoder]['nv12']={'status':'Qualified' if nv_codec else 'RGBA fallback','reason':nv_reason,'codec':nv_codec}
    return {'ffmpeg':ffmpeg,'probe':{'width':PROBE_SIZE[0],'height':PROBE_SIZE[1],'fps':PROBE_FPS},'preferred_vendor':_preferred_vendor,'detected_vendors':sorted(_detected_vendors) if _detected_vendors is not None else None,'policy':DEFAULT_POLICY,'checks':checks,'selected':selected}


def capabilities(): return capability_report()['selected']


class GOP:
    """A bounded, contiguous, latest GOP cache; never return a delta without its chain."""
    def __init__(self): self.frames = collections.deque(); self.bytes = 0
    def clear(self): self.frames.clear(); self.bytes = 0
    def append(self,tag,packet,key,at):
        if key: self.clear()
        if not key and not self.frames: return
        if len(self.frames)>=MAX_GOP_FRAMES or self.bytes+len(packet)>MAX_GOP_BYTES:
            self.clear(); return
        self.frames.append((tag,packet,key,at)); self.bytes += len(packet)
    def next(self,after):
        if not self.frames: return None
        for i,item in enumerate(self.frames):
            if item[0]==after: return self.frames[i+1] if i+1<len(self.frames) else None
        return self.frames[0]


class VideoWorld:
    def __init__(self,ffmpeg,encoder):
        self.ffmpeg,self.encoder=ffmpeg,encoder; self.cv=threading.Condition(); self.gop=GOP()
        self.pending=None; self.session=None; self.drops=0; self.error=None; self.closed=False; self.finishing=False
        self.last_raw=None; self.last_output_raw=None; self.last_seen=time.perf_counter(); self.started=time.perf_counter(); self.in_use=False
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def submit(self,packet,fps):
        with self.cv:
            if self.closed or self.finishing or self.error: return
            seq=struct.unpack_from('<I',packet,4)[0]
            if self.last_raw is not None and not 0 < ((seq-self.last_raw)&0xffffffff) < 0x80000000: return
            self.last_raw=seq
            if self.pending: self.drops+=1
            self.pending=(packet,fps); self.cv.notify_all()
    def fail(self,session,error):
        with self.cv:
            if self.session is not session or self.closed: return
            self.error=error; self.pending=None; self.cv.notify_all()
        session.stop()
    def output(self,session,header,started,drops,data,key,codec,index):
        with self.cv:
            if session is not self.session or self.closed or self.error: return
            packet=bytearray(header); packet[:4]=b'FLN4'; packet[20]=2 if codec.startswith('av01') else 3
            struct.pack_into('<f',packet,34,(time.perf_counter()-started)*1000)
            packet.extend(struct.pack('<BII16sI',key,session.epoch,index,codec.encode('ascii'),drops))
            packet.extend(data)
            self.gop.append(f'v{session.epoch}:{index}',packet,key,time.perf_counter())
            if not self.gop.frames:
                self.error='Encoder exceeded bounded GOP; keyframe cadence/size unsupported'
            self.last_output_raw=struct.unpack_from('<I',header,4)[0]; self.cv.notify_all()
    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.closed or self.error or (self.pending is not None and (self.session is None or self.session.available())),.02)
                if self.closed or self.error: break
                s=self.session
                if s and s.stalled(): self.error=s.detail('Hardware encoder output stalled'); self.cv.notify_all(); break
                if not self.pending or (s and not s.available()): continue
                packet,fps=self.pending; self.pending=None; self.in_use=True; drops=self.drops
            w,h=struct.unpack_from('<HH',packet,16); input_format='nv12' if packet[20]==4 else 'rgba'; spec=(self.encoder,w,h,fps,input_format)
            try:
                if w%2 or h%2: raise ValueError('Video requires even dimensions')
                if s is None or s.key!=spec:
                    if s: s.stop()
                    with self.cv:
                        self.gop.clear(); self.session=None
                        if self.closed: break
                    s=EncoderSession(self.ffmpeg,self.encoder,w,h,fps,self.output,self.fail,input_format=input_format)
                    with self.cv:
                        if self.closed: s.stop(); break
                        self.session=s
                s.send(packet,drops)
            except (OSError,ValueError,EOFError) as e:
                with self.cv:
                    if not self.closed: self.error=str(e); self.cv.notify_all()
                break
            finally:
                with self.cv: self.in_use=False; self.cv.notify_all()
        if self.session: self.session.stop()
    def get(self,after,wait):
        with self.cv:
            self.last_seen=time.perf_counter()
            def ready(): return self.error or self.closed or self.gop.next(after) is not None or (self.session and self.session.stalled())
            if wait: self.cv.wait_for(ready,.25)
            if self.session and self.session.stalled() and not self.closed:
                self.error=self.session.detail('Hardware encoder output stalled'); self.session.stop(); self.cv.notify_all()
            if self.error: raise RuntimeError(self.error)
            return self.gop.next(after)
    def finish(self):
        deadline=time.perf_counter()+.8
        with self.cv:
            self.finishing=True
            while not self.error and time.perf_counter()<deadline and (self.pending or self.in_use or (self.session and self.session.draining())):
                self.cv.wait(.02)
        self.stop(keep=True)
    def stop(self,keep=False):
        with self.cv:
            self.closed=True; self.pending=None
            if not keep: self.gop.clear()
            s=self.session; self.cv.notify_all()
        if s: s.stop()


class VideoHub:
    def __init__(self): self.lock=threading.Lock(); self.mode=None; self.fps=60; self.worlds={}; self.finished=False; self.restart_at={}
    def configure(self,mode,fps):
        mode=mode if mode in VIDEO_FORMATS else None
        with self.lock:
            if mode!=self.mode:
                for world in self.worlds.values(): world.stop()
                self.worlds.clear(); self.restart_at.clear(); self.mode=mode
            self.fps=fps
    def submit(self,world,packet):
        if packet[:4]!=b'FLN3' or packet[20] not in (0,4): return
        with self.lock:
            worker=self.worlds.get(world)
            if worker:
                if time.perf_counter()-worker.last_seen>3 and not self.finished:
                    worker.stop(); self.worlds.pop(world)
                else: worker.submit(packet,self.fps)
    def get(self,world,after,wait,raw,recover=False):
        with self.lock:
            if not self.mode: raise RuntimeError('Video is not active')
            worker=self.worlds.get(world)
            # A client may request a single clean session after an explicit encoder
            # error. Never reset a healthy session; bound restarts per world and mode.
            now=time.perf_counter()
            if recover and not after and not self.finished and worker and worker.error and now-self.restart_at.get(world,-float('inf'))>=15:
                worker.stop();self.worlds.pop(world);self.restart_at[world]=now;worker=None
            if worker is None:
                encoder=capabilities().get(self.mode)
                if not encoder or self.finished: raise RuntimeError('Hardware video unavailable')
                worker=self.worlds[world]=VideoWorld(ffmpeg_path(),encoder)
            if raw and raw[:4]==b'FLN3' and raw[20] in (0,4) and not self.finished: worker.submit(raw,self.fps)
        result=worker.get(after,wait)
        if result is None and self.finished and worker.closed and raw and worker.last_output_raw!=struct.unpack_from('<I',raw,4)[0]:
            raise RuntimeError('Final video frame unavailable, request staged terminal image')
        return result
    def finish(self):
        with self.lock: self.finished=True; workers=list(self.worlds.values())
        # Stop all sessions concurrently so three worlds don't triple shutdown delay.
        threads=[threading.Thread(target=w.finish,daemon=True) for w in workers]
        for t in threads:t.start()
        for t in threads:t.join(1)
