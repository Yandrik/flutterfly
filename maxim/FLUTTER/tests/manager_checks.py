"""Tests real HTTP manager, lifecycle, presets and validation with a MOCK engine.
No GPU is used. This is not a WGSL/Rust execution test.
"""
import json, os, sys, tempfile, threading, time, unittest, io, zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'tools'))
import launch

MOCK=Path(__file__).resolve()
FOUND={0:('DiscreteGpu','Vulkan','0: Mock discrete Vulkan'),1:('DiscreteGpu','Vulkan','1: Mock second GPU'),2:('Cpu','Vulkan','2: Mock CPU')}

def mock_engine():
    a=sys.argv[2:];a.remove('--verify-weights');record='--record-snapshots' in a
    native='--native-observation' in a
    if native:a.remove('--native-observation')
    if record:a.remove('--record-snapshots')
    profile='--gpu-profile' in a
    if profile:a.remove('--gpu-profile')
    manual='--analysis-on-demand' in a;no_report='--no-report-file' in a
    for flag in ('--analysis-on-demand','--no-report-file','--final-only-files','--live-telemetry'):
        if flag in a:a.remove(flag)
    c=dict(zip(a[::2],a[1::2]));n=int(c['--grid']);ticks=int(c['--ticks']);out=Path(c['--out']);pop=int(c['--initial'])
    if ticks==17:print('deliberate mock failure',flush=True);return 9
    import socket,struct
    sock=socket.create_connection(('127.0.0.1',int(c['--stream-port']))) if '--stream-port' in c else None
    if sock:sock.sendall(os.environ['FLUTTER_STREAM_TOKEN'].encode())
    def frame(t):
        points=[dict(x=1.1,y=2.2,vx=.02,vy=-.03,energy=2048,founder=0,slot=0,born=0,age=t,generation=0,actions=[0]*18,hidden=[0]*64)]
        w=dict(population=pop,total_energy=pop*2048,field_energy=4096,points=points,density=[0]*(n*n),resources=[800]*(n*n),reserve=[0]*(n*n),reserve_energy=0,signals=[[0]*(n*n) for _ in range(13)],generations=0,lineages=pop,births=0,deaths=0,mean_age=t,mean_generation=0,adapter='MOCK',state_hash='0')
        d=dict(model='MOCK',tick=t,grid=n,seed=int(c['--seed']),elapsed_seconds=1,wall_ticks_per_second=100,control_matches_twin=True,genomes_match_at_final=True,density_distance=0,resource_distance=0,intervention=dict(kind=c['--perturb'],slot=0,before=0,after=.001),worlds=[w|{'name':x} for x in ['A — control','B — perturbation','C — no-op twin']])
        payload=json.dumps(d).encode()
        if sock and not native:sock.sendall(struct.pack('<BI',1,len(payload))+payload)
        if not sock or record:
            tmp=out/'latest.tmp';tmp.write_bytes(payload);os.replace(tmp,out/'latest.json')
    def telemetry(t):
        if not sock:return
        worlds=[dict(population=pop,births=t,deaths=t,immigrants=0,total_energy=pop*2048,field_energy=4096,reserve_energy=0,corpse_units=0,mean_generation=0,mean_age=t)]*(1 if c.get('--experiment-mode')=='1' else 3)
        payload=json.dumps(dict(tick=t,worlds=worlds)).encode();sock.sendall(struct.pack('<BI',3,len(payload))+payload)
    frame(0);telemetry(0)
    if sock and native:
        packet=bytearray(50);packet[:4]=b'FLN2'
        struct.pack_into('<IIIHHBBffffII',packet,4,1,0,0,1,1,0,85,float('nan'),0.1,0.2,0.3,0,0)
        sock.sendall(struct.pack('<BI',6,len(packet))+packet)
    if ticks==launch.SMOKE_TICKS or 0<ticks<500:
        frame(ticks)
        if not no_report:(out/'performance.json').write_text(json.dumps({'ticks':ticks,'gpu_profile':[{'profile':{'requested':profile}}]}))
        return 0
    for t in range(1,1000):
        time.sleep(.05)
        telemetry(t)
        view=out/'fields.view'
        if sock and view.exists():
            mask=int(view.read_text());nview=min(n,128)
            if mask:
                packet=struct.pack('<4s5I',b'FLF1',t,n,nview,1 if c.get('--experiment-mode')=='1' else 3,mask)+bytes(nview*nview*mask.bit_count()*4*(1 if c.get('--experiment-mode')=='1' else 3))
                sock.sendall(struct.pack('<BI',4,len(packet))+packet)
        request=out/'analysis.request'
        # The manual policy's mock keeps the initial committed detail until a request,
        # pause or stop. Existing matched-world tests retain periodic detail.
        if not manual or request.exists() or (out/'pause.request').exists() or (out/'stop.request').exists():frame(t)
        if (out/'stop.request').exists():return 0
        flag=out/'pause.request';ack=out/'paused.ack'
        if flag.exists():
            ack.write_text(str(t))
            while flag.exists():time.sleep(.02)
            ack.unlink(missing_ok=True)
    return 0

class NativePresentationTests(unittest.TestCase):
    def setUp(self):
        self.native=launch.NATIVE.copy()
        self.tmp=tempfile.TemporaryDirectory()
        launch.NATIVE.update(enabled=True,width=960,height=540,fps=30,color=0,neural_gain=10.0,format='jpeg',quality=85,supersample=False)
    def tearDown(self):
        launch.NATIVE.clear();launch.NATIVE.update(self.native)
        self.tmp.cleanup()
    def test_run_scoped_controls_pick_and_native_frame_isolation(self):
        import struct
        presentation=launch.validate_native_presentation(None,32,3)
        self.assertEqual(presentation['neural_gain'],10.0)
        args=launch.native_engine_args('run-a',presentation)
        self.assertIn('--native-neural-gain',args)
        self.assertIn('10.0',args)
        manager=launch.Manager.__new__(launch.Manager)
        manager.stream=None
        manager.command=threading.Lock();manager.lock=threading.RLock();manager.out=Path(self.tmp.name)
        manager.state={'phase':'paused','run':'run-a','config':{'grid':32},'native_observation':True,
                       'native_presentation':presentation,'native_control_sequence':1,'native_pick_sequence':0}
        response=manager.set_native_control({'run':'run-a','neural_gain':12.4,'format':'rgba','width':1280,'height':720,'contours_fixed':True,'max_border_radius':1.7})
        self.assertEqual(response['sequence'],2)
        packet=json.loads((manager.out/'native.control').read_text())
        self.assertEqual((packet['run'],packet['sequence'],packet['neural_gain'],packet['format'],packet['width'],packet['contours_fixed']),('run-a',2,12.4,'rgba',1280,True))
        self.assertEqual(packet['max_border_radius'],1.7)
        for invalid in (0.49,8.1,float('nan'),True):
            with self.assertRaises(ValueError):manager.set_native_control({'run':'run-a','max_border_radius':invalid})
        with self.assertRaises(ValueError):manager.set_native_control({'run':'run-a','neural_gain':float('nan')})
        with self.assertRaises(ValueError):manager.set_native_control({'run':'stale','fps':30})
        pick=manager.request_native_pick({'run':'run-a','value':'2 1279 719 4294967295'})
        self.assertEqual(pick['request_id'],1)
        self.assertEqual((manager.out/'native.pick').read_text(),'1 2 1279 719 4294967295')
        with self.assertRaisesRegex(ValueError,'still being processed'):manager.request_native_pick({'run':'run-a','value':'2 1 1 1'})
        with self.assertRaises(ValueError):manager.request_native_pick({'run':'run-a','value':'0 1280 0 1'})
        def rgba(world,seq):
            packet=bytearray(46+2*1*4);packet[:4]=b'FLN2';struct.pack_into('<I',packet,4,seq)
            struct.pack_into('<HH',packet,16,2,1);packet[20]=0;packet[21]=85;struct.pack_into('<I',packet,42,world)
            return bytes(packet)
        a,b=rgba(0,10),rgba(2,11)
        self.assertEqual(launch.FrameStream.validate_native_frame(a),0)
        self.assertEqual(launch.FrameStream.validate_native_frame(b),2)
        cache=launch.FrameStream.__new__(launch.FrameStream);cache.lock=threading.Condition();cache.native_frames={0:('1',a),2:('2',b)}
        self.assertEqual(cache.get(6,0)[1],a);self.assertEqual(cache.get(6,2)[1],b)
        with self.assertRaises(ValueError):launch.FrameStream.validate_native_frame(a[:-1])
        bad=bytearray(a);bad[0]=0
        with self.assertRaises(ValueError):launch.FrameStream.validate_native_frame(bytes(bad))


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.m=launch.Manager(str(MOCK),FOUND,launch.DEFAULT,Path(self.tmp.name));self.server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);self.server.manager=self.m;self.url=f'http://127.0.0.1:{self.server.server_port}';self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start();orig=launch.engine_args;self.patcher=patch.object(launch,'engine_args',lambda *a:[sys.executable,str(MOCK),'--mock-engine',*orig(*a)[1:]]);self.patcher.start()
    def tearDown(self):
        self.m.close();self.server.shutdown();self.server.server_close();self.thread.join();self.patcher.stop();self.tmp.cleanup()
    def req(self,path,body=None,token=True,headers=None):
        h=dict(headers or {});data=None
        if body is not None:
            data=json.dumps(body).encode();h['Content-Type']='application/json'
            if token:h['X-Flutter-Token']=self.m.token
        with urlopen(Request(self.url+path,data=data,headers=h),timeout=10) as r:return json.loads(r.read())
    def until(self,phase):
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            d=self.req('/api/status')
            if d['phase']==phase:return d
            if d['phase']=='failed' and phase!='failed':self.fail(d)
            time.sleep(.05)
        self.fail(f'timed out waiting for {phase}: {self.m.status()}')
    def test_pure_exploration_and_explicit_persistence(self):
        c=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,ticks=10000,every=50,experiment_mode=1,perturb='none')
        a=self.req('/api/start',c);d=self.until('running');r=a['run'];temp=self.m.out.parent
        self.assertEqual(d['analysis_policy'],'manual');self.assertFalse(d['persistent']);self.assertFalse(d['save_diagnostics'])
        self.assertFalse((Path(self.tmp.name)/r).exists());self.assertFalse((temp/'simulation.log').exists());self.assertFalse((temp/'config.json').exists())
        t=self.req('/api/frame?run='+r)['tick'];time.sleep(.2);self.assertEqual(self.req('/api/frame?run='+r)['tick'],t)
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            live=self.req('/api/status').get('telemetry')
            if live and live['tick']>t:break
            time.sleep(.05)
        self.assertGreater(live['tick'],t);self.assertGreater(live['worlds'][0]['births'],0);self.assertEqual(live['worlds'][0]['deaths'],live['worlds'][0]['births'])
        self.req('/api/analysis',{'run':r});time.sleep(.2);self.assertGreater(self.req('/api/frame?run='+r)['tick'],t)
        self.req('/api/stop',{});self.until('stopped');self.assertIsNone(self.req('/api/performance?run='+r)['report']);self.assertFalse((self.m.out/'performance.json').exists())
        with urlopen(self.url+'/api/report?run='+r) as resp:
            with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                self.assertIn('out/latest.json',z.namelist());self.assertIn('config.json',z.namelist());self.assertNotIn('simulation.log',z.namelist());self.assertEqual(json.loads(z.read('config.json'))['grid'],24)
        a=self.req('/api/start',c|{'ticks':200,'save_diagnostics':True});d=self.until('completed')
        self.assertFalse(temp.exists());self.assertTrue(d['persistent']);self.assertTrue((Path(self.tmp.name)/a['run']/'simulation.log').exists());self.assertIsNotNone(self.req('/api/performance?run='+a['run'])['report'])
        with self.assertRaises(HTTPError):self.req('/api/start',c|{'save_diagnostics':'yes'})
    def test_runtime_field_controls(self):
        import struct
        c=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,ticks=10000,every=50,experiment_mode=1,perturb='none',polar_signals=1)
        a=self.req('/api/start',c);d=self.until('running');r=a['run']
        self.assertTrue(d['live_field_control']);self.assertEqual(d['field_mask'],0x1ffff)
        self.assertEqual(self.req('/api/fields/control',{'run':r,'mask':0x1ffff^0x2000})['mask'],0x1ffff^0x6000)
        self.assertEqual((self.m.out/'fields.control').read_text(),str(0x1ffff^0x6000))
        self.req('/api/fields/view',{'run':r,'mask':5})
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            with urlopen(self.url+'/api/fields?run='+r) as response:
                if response.status==200:
                    packet=response.read();tag=response.headers['ETag'];break
            time.sleep(.05)
        else:self.fail('No field packet')
        magic,tick,grid,n,count,mask=struct.unpack('<4s5I',packet[:24]);self.assertEqual((magic,grid,n,count,mask),(b'FLF1',24,24,1,5));self.assertEqual(len(packet),24+24*24*8)
        self.assertEqual(self.req('/api/fields/view',{'run':r,'mask':65536})['mask'],65536)
        self.req('/api/fields/view',{'run':r,'mask':0})
        with urlopen(self.url+'/api/fields?run='+r) as response:self.assertEqual(response.status,204)
        for path,body in [('/api/fields/control',{'run':r,'mask':-1}),('/api/fields/view',{'run':'old','mask':1}),('/api/fields/view',{'run':r,'mask':131072})]:
            with self.assertRaises(HTTPError):self.req(path,body)
        self.req('/api/pause',{});self.until('paused');self.req('/api/fields/control',{'run':r,'mask':0});self.assertEqual(self.req('/api/status')['field_mask'],0)
        self.req('/api/stop',{});self.until('stopped')
    def test_native_phase_and_viewer_leases(self):
        previous=launch.NATIVE.copy();launch.NATIVE['enabled']=True
        try:
            c=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,ticks=10000,every=50,experiment_mode=1,perturb='none')
            a=self.req('/api/start',c|{'native_presentation':{'backend':'native','width':64,'height':64,'format':'rgba'}})
            d=self.until('running');run=a['run']
            self.assertFalse(d['has_frame'],'native imagery must not masquerade as a scientific detail frame')
            with urlopen(self.url+'/api/native?run='+run+'&world=0') as response:
                packet=response.read()
            self.assertEqual(packet[:4],b'FLN2')
            first='a'*32;second='b'*32
            post=lambda viewer,active:self.req('/api/native/viewer',{'run':run,'viewer':viewer,'active':active})
            self.assertEqual(post(first,True)['viewers'],1)
            self.assertEqual(post(second,True)['viewers'],2)
            lease=json.loads((self.m.out/'native.viewer').read_text())
            self.assertEqual(lease['run'],run);self.assertEqual(len(lease['viewers']),2)
            self.assertEqual(post(first,False)['viewers'],1)
            self.assertTrue((self.m.out/'native.viewer').is_file(),'one viewer closing must not release another viewer')
            self.assertEqual(post(second,False)['viewers'],0)
            self.assertFalse((self.m.out/'native.viewer').exists())
            with self.assertRaises(HTTPError):post('bad',True)
            with self.assertRaises(HTTPError):post(first,1)
            self.req('/api/stop',{});self.until('stopped')
        finally:launch.NATIVE.clear();launch.NATIVE.update(previous)
    def test_latest_only_long_poll(self):
        import socket,struct
        stream=launch.FrameStream()
        try:
            with socket.create_connection(('127.0.0.1',stream.port)) as conn:
                conn.sendall(stream.token.encode())
                def send(data):conn.sendall(struct.pack('<BI',2,len(data))+data)
                send(b'one');tag,data=stream.newer(2,'');self.assertEqual(data,b'one')
                result=[];t=threading.Thread(target=lambda:result.append(stream.newer(2,tag,1)));t.start();time.sleep(.03);self.assertTrue(t.is_alive())
                send(b'two');t.join(1);self.assertFalse(t.is_alive());self.assertEqual(result[0][1],b'two');self.assertNotEqual(result[0][0],tag)
                start=time.monotonic();self.assertEqual(stream.newer(2,result[0][0],.02),result[0]);self.assertGreaterEqual(time.monotonic()-start,.01)
                send(b'three');self.assertEqual(stream.newer(2,result[0][0])[1],b'three')
        finally:stream.close()
    def test_performance_report(self):
        c=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,ticks=20,every=20,gpu_profile=True)
        self.req('/api/start',c);d=self.until('completed')
        self.assertTrue(d['gpu_profile']);self.assertNotIn('gpu_profile',d['config'])
        r=self.req('/api/performance?run='+d['run']);self.assertTrue(r['report']['gpu_profile'][0]['profile']['requested'])
        self.assertIsNone(self.req('/api/performance?run=not-current')['report'])
        with self.assertRaises(HTTPError):self.req('/api/start',c|{'gpu_profile':'yes'})

    def test_observation_policy_and_manual_refresh(self):
        c=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,ticks=10000,every=50,experiment_mode=1,analysis_policy='sparse',gpu_profile=True,profile_start_tick=5000)
        a=self.req('/api/start',c);d=self.until('running');r=a['run'];out=Path(self.tmp.name)/r/'out'
        self.assertEqual(d['analysis_min_ms'],5000);self.assertEqual(d['profile_start_tick'],5000)
        self.assertNotIn('analysis_policy',d['config']);self.assertNotIn('profile_start_tick',d['config'])
        self.assertTrue(self.req('/api/analysis',{'run':r})['requested']);self.assertTrue((out/'analysis.request').exists())
        with self.assertRaises(HTTPError):self.req('/api/analysis',{'run':'old'})
        self.req('/api/pause',{});self.until('paused')
        with self.assertRaises(HTTPError):self.req('/api/analysis',{'run':r})
        self.req('/api/stop',{});self.until('stopped')
        for bad in ({'analysis_policy':'unknown'},{'profile_start_tick':-1},{'profile_start_tick':True}):
            with self.assertRaises(HTTPError):self.req('/api/start',c|bad)
        self.req('/api/start',c|{'ticks':200,'analysis_policy':'auto','gpu_profile':False});d=self.until('completed');self.assertEqual(d['analysis_min_ms'],2000)
        with urlopen(self.url+'/api/frame?run='+d['run']) as resp:tag=resp.headers['ETag'];self.assertGreater(len(resp.read()),0)
        with urlopen(self.url+'/api/frame?run='+d['run']+'&after='+tag) as resp:self.assertEqual(resp.status,204)
        self.req('/api/start',c|{'ticks':200,'record_snapshots':True,'gpu_profile':False});d=self.until('completed');self.assertEqual(d['analysis_min_ms'],0)

    def test_presets_and_validation(self):
        m=self.req('/api/meta');self.assertEqual(len(m['presets']),len(launch.PRESETS));self.assertEqual(m['version'],launch.APP_VERSION)
        for asset in ('/app.js','/optics.js','/morphology.js','/style.css'):
            with urlopen(self.url+asset) as res:self.assertEqual(res.status,200);self.assertGreater(len(res.read()),100)
        for p in m['presets']:launch.validate(p['config'],FOUND)
        for bad in ({'initial':8193},{'basal':0},{'mutation_rate':.5},{'adapters':'2,2,2'},{'unknown':0},{'grid':32.5},{'delta':0},{'affinity':201},{'reach':0},{'intervention_tick':100001},{'weight_index':8594},{'target_mode':2}):
            with self.assertRaises(HTTPError) as e:self.req('/api/start',bad)
            self.assertEqual(e.exception.code,400)
        with self.assertRaises(HTTPError) as e:self.req('/api/start',{},token=False)
        self.assertEqual(e.exception.code,403)
        with self.assertRaises(HTTPError) as e:self.req('/api/status',headers={'Host':'example.com'})
        self.assertEqual(e.exception.code,403)
        with self.assertRaises(HTTPError) as e:self.req('/src/main.rs')
        self.assertEqual(e.exception.code,404)
    def test_unlimited_and_universe(self):
        import discover
        a=self.req('/api/start',dict(grid=16,initial=8,capacity=32,ticks=0,every=50,intervention_tick=2000,hidden_size=16,weight_index=8576));self.until('running')
        self.req('/api/pause',{});self.until('paused');self.req('/api/stop',{});self.until('stopped')
        self.assertTrue((self.m.out/'stop.request').exists())
        def fake(engine,folder,index,adapter,config,parent,timeout,cancel,checkpoint=False):
            trial=folder/f'trial-{index:04d}';trial.mkdir();(trial/'preview.png').write_bytes(b'PNG fixture')
            return dict(id=index,adapter=adapter,parent=parent,path=trial.name,config=config,valid=True,status='complete',score=.5+index*.1,descriptor=[index%8,1],population=30,generation=4,ticks_per_second=100,background_coverage=.4,dense_fraction=.3)
        with patch.object(discover,'run_trial',fake):
            self.req('/api/universe/start',dict(config=launch.TEMPLATE|{'adapters':'0,1,1'},trials=3,ticks=1000))
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                d=self.req('/api/universe')
                if d['phase']!='running':break
                time.sleep(.05)
            self.assertEqual(d['phase'],'completed',d);self.assertEqual(d['workers'],2);self.assertEqual(d['completed'],3);self.assertEqual(len(d['candidates']),3)
            with urlopen(self.url+'/api/universe/preview?run='+d['run']+'&id=0') as res:self.assertEqual(res.read(),b'PNG fixture')
            self.assertTrue((Path(self.tmp.name)/'universe'/d['run']/'atlas.html').is_file())
        self.req('/api/universe/stop',{})
    def test_pause_resume_report(self):
        c=dict(grid=16,initial=8,capacity=32,ticks=10000,every=50,intervention_tick=400,weight_index=8576,target_mode=1)
        a=self.req('/api/start',c);r=a['run'];self.until('running')
        self.req('/api/pause',{});self.until('paused')
        t=self.req('/api/frame?run='+r)['tick'];time.sleep(.2);self.assertEqual(self.req('/api/frame?run='+r)['tick'],t)
        live=self.req('/api/status')['telemetry'];self.assertGreaterEqual(live['tick'],t);self.assertGreater(live['worlds'][0]['births'],0);self.assertEqual(live['worlds'][0]['deaths'],live['worlds'][0]['births'])
        with urlopen(self.url+'/api/report?run='+r) as resp:
            z=zipfile.ZipFile(io.BytesIO(resp.read()));self.assertIsNone(z.testzip());self.assertIn('out/latest.json',z.namelist());self.assertEqual(json.loads(z.read('config.json'))['intervention_tick'],400)
        self.req('/api/resume',{});self.until('running');time.sleep(.2);self.assertGreater(self.req('/api/frame?run='+r)['tick'],t)
        self.req('/api/stop',{});self.until('stopped')
    def test_live_stream_and_speed(self):
        a=self.req('/api/start',dict(grid=16,initial=8,capacity=32,ticks=10000,every=50));r=a['run'];self.until('running')
        out=self.m.out;self.assertEqual((out/'view.settings').read_text(),'20 120')
        with urlopen(self.url+'/api/live?run='+r) as res:self.assertEqual(res.status,204)
        live={'tick':12,'grid':16,'worlds':[[[0,0,0,1,2,.01,.02,2048,12,0,0]]]*3}
        (out/'live.json').write_text(json.dumps(live))
        with urlopen(self.url+'/api/live?run='+r) as res:
            tag=res.headers['ETag'];self.assertEqual(json.loads(res.read()),live)
        with urlopen(self.url+'/api/live?run='+r+'&after='+tag) as res:self.assertEqual(res.status,204)
        import struct
        binary=b'FLV1'+struct.pack('<III',12,16,3)+struct.pack('<I',0)*3
        (out/'live.bin').write_bytes(binary)
        with urlopen(self.url+'/api/live?run='+r) as res:
            self.assertEqual(res.headers['Content-Type'],'application/octet-stream');self.assertEqual(res.read(),binary);binary_tag=res.headers['ETag']
        with urlopen(self.url+'/api/live?run='+r+'&after='+binary_tag) as res:self.assertEqual(res.status,204)
        self.assertEqual(self.req('/api/view',{'run':r,'mode':'observe60'})['view_mode'],'observe60');self.assertEqual((out/'view.settings').read_text(),'20 60')
        self.req('/api/pause',{});self.until('paused')
        self.assertEqual(self.req('/api/view',{'run':r,'mode':'custom:130'})['view_mode'],'custom:130');self.assertEqual((out/'view.settings').read_text(),'20 130')
        self.req('/api/resume',{});self.until('running')
        self.req('/api/view',{'run':r,'mode':'fast'});self.assertEqual((out/'view.settings').read_text(),'0 0')
        with urlopen(self.url+'/api/live?run='+r) as res:self.assertEqual(res.status,204)
        for body in ({'run':'stale','mode':'live'},{'run':r,'mode':'invalid'},{'run':r,'mode':'custom:0'},{'run':r,'mode':'custom:1001'},{'run':r,'mode':'custom:1.5'}):
            with self.assertRaises(HTTPError) as e:self.req('/api/view',body)
            self.assertEqual(e.exception.code,400)
        self.req('/api/stop',{});self.until('stopped')
    def test_recording_opt_in(self):
        a=self.req('/api/start',dict(grid=16,initial=8,capacity=32,ticks=200,every=50,record_snapshots=True));d=self.until('completed');self.assertTrue((Path(self.tmp.name)/a['run']/'out'/'latest.json').exists());self.assertEqual(self.req('/api/frame?run='+d['run'])['tick'],200)
    def test_restart_stop_complete_failure(self):
        c=dict(grid=16,initial=8,capacity=32,ticks=10000,every=50)
        a=self.req('/api/start',c);r1=a['run'];self.until('running');self.assertEqual(self.req('/api/frame?run='+r1)['model'],'MOCK')
        b=self.req('/api/start',c|{'supply':50});r2=b['run'];self.assertNotEqual(r1,r2);self.until('running')
        self.assertFalse((Path(self.tmp.name)/r1/'out'/'latest.json').exists())
        with self.assertRaises(HTTPError) as e:self.req('/api/frame?run='+r1)
        self.assertEqual(e.exception.code,404)
        self.req('/api/stop',{});self.until('stopped');self.assertTrue(self.req('/api/status')['has_frame'])
        self.req('/api/start',c|{'ticks':200});d=self.until('completed');self.assertEqual(self.req('/api/frame?run='+d['run'])['tick'],200)
        self.req('/api/start',c|{'ticks':17});d=self.until('failed');self.assertIn('deliberate mock failure',d['error_log'])
        self.assertFalse(d['has_frame'])

if __name__=='__main__':
    if '--mock-engine' in sys.argv:sys.exit(mock_engine())
    unittest.main(verbosity=2)
