"""Ordered recording protocol, queue, real H.264 encoder and HTTP route tests.
The producer is deliberately synthetic; native simulation validation is separate.
"""
import io,json,math,os,socket,struct,subprocess,sys,tempfile,threading,time,unittest,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from videos import VideoFeed,Mp4Encoder,plain_name,validate_request
import launch
from urllib.request import Request,urlopen
from urllib.error import HTTPError

def packet(tick,mask=0,grid=32,worlds=1):
    p=bytearray(b'FLV3'+struct.pack('<III',tick,grid,worlds))
    for i in range(worlds):
        p.extend(struct.pack('<I',24))
        for k in range(24):
            x=(grid*.5+math.cos(k*2.39)*(k%8+1)+tick*.04)%grid;y=(grid*.5+math.sin(k*2.39)*(k%8+1))%grid
            p.extend(struct.pack('<IIIffffIIIfI8f4I',1,0,k%2,x,y,.1,.02,3800,tick,1,0.,k,*([.2]*8),0x10503060,0x10605040,0x20403060,0x10503060))
    field=bytearray()
    if mask:
        field.extend(b'FLF1'+struct.pack('<IIIII',tick,grid,grid,worlds,mask))
        for _ in range(worlds):
            for k in range(16):
                if mask&(1<<k):
                    for y in range(grid):
                        for x in range(grid):field.extend(struct.pack('<f',math.sin(x*.35+tick*.02)*math.cos(y*.25)*(.4 if k>=2 else 1200)))
    return b'FLR1'+struct.pack('<I',len(p))+p+field

def mock():
    def arg(k,default=None):return sys.argv[sys.argv.index(k)+1] if k in sys.argv else default
    port=int(arg('--stream-port'));frames=int(arg('--video-frames'));every=int(arg('--video-every'));mask=int(arg('--video-fields',0));start=0
    if arg('--resume'):start=struct.unpack('<I',Path(arg('--resume')).read_bytes()[6:10])[0]
    with socket.create_connection(('127.0.0.1',port)) as s:
        s.sendall(os.environ['FLUTTER_STREAM_TOKEN'].encode())
        for k in range(frames):
            data=packet(start+k*every,mask,worlds=len(arg('--adapters','0').split(',')));s.sendall(struct.pack('<BI',5,len(data))+data)

if '--mock-video' in sys.argv:mock();sys.exit()

REQUEST={'width':256,'height':256,'fps':10,'seconds':1,'ticks_per_frame':4,'world':0,'from':'start','quality':'master','follow':'off','client':'test-renderer','style':{'camera':{'x':.5,'y':.5,'z':1},'appearance':{'field':'off'},'signals':[]},'preset_name':'Test'}

def wait_for(fn,seconds=12):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        v=fn()
        if v:return v
        time.sleep(.025)
    raise AssertionError('Timed out')

def mock_args(engine,c,ids,out):
    return [sys.executable,str(Path(__file__).resolve()),'--mock-video',*launch.engine_args(engine,c,ids,out)[1:]]

def setup_manager(tmp):
    root=Path(tmp)/'runs';root.mkdir();out=root/'run'/'out';out.mkdir(parents=True)
    cfg=launch.REFERENCE_TEMPLATE.copy();cfg.update(grid=32,initial=24,capacity=32,experiment_mode=1,perturb='none',intervention_tick=0,ticks=0,record_snapshots=False)
    m=launch.Manager('mock-engine',{0:('DiscreteGpu','Vulkan','Mock GPU')},cfg,root,Path(tmp)/'videos');m.videos.engine_args=mock_args
    m.out=out;m.state.update(phase='running',run='test',config=cfg,selection=[0],live_field_control=True,field_mask=0x1ffff,view_mode='observe120');m.recovery={}
    server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);server.manager=m;thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();return m,server,thread

def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(path)]))['streams'][0]

class Checks(unittest.TestCase):
    def test_validation(self):
        self.assertTrue(plain_name('Test_s42_t0-99_1080p60.mp4'))
        for bad in ['../x.mp4','a/b.mp4','a\\b.mp4','C:x.mp4','.x.mp4','a.json','a.mp4/','a%2fb.mp4','']:
            self.assertFalse(plain_name(bad),bad)
        self.assertEqual(validate_request(REQUEST)['frames'],10)
        for key,bad in [('width',255),('width',257),('height',3842),('fps',61),('fps',True),('seconds',601),('ticks_per_frame',0),('world',3),('from','future'),('quality','lossless')]:
            with self.assertRaises(ValueError):validate_request(REQUEST|{key:bad})
    def test_order_and_backpressure(self):
        feed=VideoFeed(73,4,10)
        def producer():
            with socket.create_connection(('127.0.0.1',feed.port)) as s:
                s.sendall(feed.token.encode())
                for k in range(10):
                    d=packet(73+k*4,4);s.sendall(struct.pack('<BI',5,len(d))+d)
        t=threading.Thread(target=producer);t.start()
        try:
            wait_for(lambda:feed.received==8);time.sleep(.1);self.assertEqual(feed.received,8)
            for k in range(10):
                d=feed.get(k);self.assertIsNotNone(d);self.assertEqual(struct.unpack_from('<I',d,12)[0],73+4*k);feed.release(k)
            wait_for(lambda:feed.finished);self.assertIsNone(feed.error);self.assertEqual(feed.released,10)
        finally:feed.close();t.join()
    def test_reject_wrong_tick(self):
        feed=VideoFeed(0,1,1)
        try:
            with socket.create_connection(('127.0.0.1',feed.port)) as s:
                d=packet(8);s.sendall(feed.token.encode()+struct.pack('<BI',5,len(d))+d)
            wait_for(lambda:feed.finished);self.assertIn('Unexpected video frame tick',feed.error)
        finally:feed.close()
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg/ffprobe unavailable')
    def test_http_real_encoder_queue_and_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            m,server,thread=setup_manager(tmp);url=f'http://127.0.0.1:{server.server_port}'
            def req(path,body=None,token=True,headers=None):
                h=dict(headers or {});data=None
                if body is not None:
                    data=body if isinstance(body,bytes) else json.dumps(body).encode();h['Content-Type']='application/octet-stream' if isinstance(body,bytes) else 'application/json'
                    if token:h['X-Flutter-Token']=m.token
                with urlopen(Request(url+path,data=data,headers=h),timeout=15) as r:return r.status,r.read(),dict(r.headers)
            def state():return json.loads(req('/api/videos')[1])
            def get_id():return state()['jobs'][-1]['id']
            def render(ident,start):
                job=wait_for(lambda:next((x for x in state()['jobs'] if x['id']==ident and x['state']=='rendering'),None));self.assertEqual(job['start_tick'],start)
                base='/api/videos/jobs/'+ident;style=json.loads(req(base+'/style')[1]);self.assertEqual(style['start_tick'],start)
                # Blocks of two colors test orientation and BT.709 without fine chroma edges.
                top=bytes([200,40,70,255])*256*128;bottom=bytes([30,140,210,255])*256*128;rgba=top+bottom
                for k in range(10):
                    path=base+'/frame?seq='+str(k)+'&client=test-renderer';st,data,_=req(path);self.assertEqual(st,200);self.assertEqual(struct.unpack_from('<I',data,12)[0],start+4*k)
                    if k==0:
                        with self.assertRaises(HTTPError) as err:req(path,rgba,token=False)
                        self.assertEqual(err.exception.code,403)
                        with self.assertRaises(HTTPError) as err:req(path,rgba[:-4])
                        self.assertEqual(err.exception.code,400)
                    self.assertEqual(req(path,rgba)[0],200)
                    if k==0:
                        with self.assertRaises(HTTPError) as err:req(path,rgba)
                        self.assertEqual(err.exception.code,409)
                return rgba
            try:
                req('/api/videos',REQUEST|{'run':'test'});a=get_id()
                # Mock the engine's mid-run capture acknowledgement; native test is separate.
                def capture():
                    request=m.out/'checkpoint.request';wait_for(request.exists);ident=request.read_text();request.unlink();(m.out/f'capture-{ident}.flcp').write_bytes(b'FLCP01'+struct.pack('<I',73));(m.out/f'capture-{ident}.done').write_text('{"tick":73}')
                cap=threading.Thread(target=capture);cap.start();req('/api/videos',REQUEST|{'run':'test','from':'now','preset_name':'Now'});cap.join();b=get_id();self.assertNotEqual(a,b);self.assertEqual(next(x for x in state()['jobs'] if x['id']==b)['state'],'queued')
                rgba=render(a,0);wait_for(lambda:len(state()['videos'])==1);render(b,73);videos=wait_for(lambda:state()['videos'] if len(state()['videos'])==2 else None)
                for v in videos:
                    path=m.videos.path(v['name']);s=probe(path);self.assertEqual(int(s['nb_read_frames']),10);self.assertEqual(s['codec_name'],'h264');self.assertEqual((s['color_space'],s['color_primaries'],s['color_transfer'],s['color_range']),('bt709','bt709','bt709','tv'));self.assertAlmostEqual(float(s['duration']),1.0,places=2);self.assertEqual(v['info']['end_tick']-v['info']['start_tick'],36)
                    decoded=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-frames:v','1','-f','rawvideo','-pix_fmt','rgba','-']);mae=sum(abs(a-b) for a,b in zip(decoded,rgba))/len(rgba);self.assertLess(mae,2);print('Real H.264 frames:',s['nb_read_frames'],'mean RGBA error:',round(mae,3))
                    st,data,h=req('/api/videos/file/'+v['name'],headers={'Range':'bytes=0-63'});self.assertEqual(st,206);self.assertEqual(data,path.read_bytes()[:64]);req('/api/videos/delete',{'name':v['name']});self.assertFalse(path.exists())
                req('/api/videos',REQUEST|{'run':'test','seconds':10});ident=get_id();wait_for(lambda:next((j for j in state()['jobs'] if j['id']==ident and j['state']=='rendering'),None));req('/api/videos/jobs/'+ident+'/cancel',{});wait_for(lambda:not state()['jobs']);wait_for(lambda:not list(m.videos.dir.glob('.tmp-*')));self.assertFalse(state()['videos']);self.assertEqual(m.state['phase'],'running')
            finally:m.close();server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main(verbosity=2)
