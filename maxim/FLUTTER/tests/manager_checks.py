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
    if record:a.remove('--record-snapshots')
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
        if sock:sock.sendall(struct.pack('<BI',1,len(payload))+payload)
        if not sock or record:
            tmp=out/'latest.tmp';tmp.write_bytes(payload);os.replace(tmp,out/'latest.json')
    frame(0)
    if ticks==launch.SMOKE_TICKS or 0<ticks<500:frame(ticks);return 0
    for t in range(1,1000):
        time.sleep(.05);frame(t)
        if (out/'stop.request').exists():return 0
        flag=out/'pause.request';ack=out/'paused.ack'
        if flag.exists():
            ack.write_text(str(t))
            while flag.exists():time.sleep(.02)
            ack.unlink(missing_ok=True)
    return 0

class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.m=launch.Manager(str(MOCK),FOUND,launch.DEFAULT,Path(self.tmp.name));self.server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);self.server.manager=self.m;self.url=f'http://127.0.0.1:{self.server.server_port}';self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start();orig=launch.engine_args;self.patcher=patch.object(launch,'engine_args',lambda *a:[sys.executable,str(MOCK),'--mock-engine',*orig(*a)[1:]]);self.patcher.start()
    def tearDown(self):
        self.m.stop();self.server.shutdown();self.server.server_close();self.thread.join();self.patcher.stop();self.tmp.cleanup()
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
    def test_presets_and_validation(self):
        m=self.req('/api/meta');self.assertEqual(len(m['presets']),len(launch.PRESETS));self.assertEqual(m['version'],'0.21.0')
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
        self.assertTrue((Path(self.tmp.name)/a['run']/'out'/'stop.request').exists())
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
        with urlopen(self.url+'/api/report?run='+r) as resp:
            z=zipfile.ZipFile(io.BytesIO(resp.read()));self.assertIsNone(z.testzip());self.assertIn('out/latest.json',z.namelist());self.assertEqual(json.loads(z.read('config.json'))['intervention_tick'],400)
        self.req('/api/resume',{});self.until('running');time.sleep(.2);self.assertGreater(self.req('/api/frame?run='+r)['tick'],t)
        self.req('/api/stop',{});self.until('stopped')
    def test_live_stream_and_speed(self):
        a=self.req('/api/start',dict(grid=16,initial=8,capacity=32,ticks=10000,every=50));r=a['run'];self.until('running')
        out=Path(self.tmp.name)/r/'out';self.assertEqual((out/'view.settings').read_text(),'20 0')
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
        self.req('/api/view',{'run':r,'mode':'fast'});self.assertEqual((out/'view.settings').read_text(),'0 0')
        with urlopen(self.url+'/api/live?run='+r) as res:self.assertEqual(res.status,204)
        for body in ({'run':'stale','mode':'live'},{'run':r,'mode':'invalid'}):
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
