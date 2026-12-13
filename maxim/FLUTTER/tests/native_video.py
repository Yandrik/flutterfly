"""Native GPU acceptance: exact ordered frames and non-mutating mid-run capture.
Run with the newly compiled engine. No native results are bundled by this test.
"""
import argparse,os,struct,subprocess,sys,tempfile,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch,analysis_wire
from videos import VideoFeed

def wait_for(fn,proc,timeout=60):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        result=fn()
        if result:return result
        if proc.poll() is not None:raise RuntimeError('Engine stopped before acceptance condition')
        time.sleep(.025)
    raise RuntimeError('Native acceptance timeout')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--engine',type=Path,required=True);parser.add_argument('--adapter',type=int,default=0);a=parser.parse_args();exe=str(a.engine.resolve(strict=True))
    cfg=launch.REFERENCE_TEMPLATE|dict(grid=24,initial=64,capacity=128,experiment_mode=1,perturb='none',intervention_tick=0,ticks=96,every=24,record_snapshots=False)
    with tempfile.TemporaryDirectory(prefix='flutter-video-native-') as tmp:
        root=Path(tmp);capture_path=None;captured_tick=None;signatures=[]
        for capture in (False,True):
            out=root/('capture' if capture else 'control');out.mkdir();(out/'view.settings').write_text('20 30');feed=launch.FrameStream();cmd=launch.engine_args(exe,cfg,[a.adapter],out)+['--stream-port',str(feed.port),'--analysis-on-demand','--hash-genomes','--no-report-file'];log=(root/(out.name+'.log')).open('wb');proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ|{'FLUTTER_STREAM_TOKEN':feed.token})
            try:
                if capture:
                    wait_for(lambda:feed.get(2)[1] and struct.unpack_from('<I',feed.get(2)[1],4)[0]>=8,proc);(out/'pause.request').touch();wait_for((out/'paused.ack').exists,proc);captured_tick=int((out/'paused.ack').read_text());ident='a'*32;(out/'checkpoint.request').write_text(ident);ack=out/f'capture-{ident}.done';wait_for(ack.exists,proc);assert json.loads(ack.read_text())=={'tick':captured_tick};capture_path=out/f'capture-{ident}.flcp';assert capture_path.exists();(out/'pause.request').unlink()
                if proc.wait(timeout=120):raise RuntimeError('Live engine failed')
                feed.close();f=analysis_wire.decode(feed.get(1)[1]);assert f['tick']==96;w=f['worlds'][0];signatures.append([w[k] for k in ('state_hash','population','births','deaths','immigrants')]+[f['final_genome_hash']])
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                feed.close();log.close()
            assert signatures[-1][-1]
        assert signatures[0]==signatures[1],signatures
        def record(name,start,count,resume=None):
            out=root/name;out.mkdir();(out/'view.settings').write_text('0 0');feed=VideoFeed(start,1,count);cmd=launch.engine_args(exe,cfg|{'ticks':0},[a.adapter],out)+['--video-every','1','--video-frames',str(count),'--video-fields','5','--video-runtime-fields','1','--stream-port',str(feed.port),'--analysis-on-demand','--no-report-file']
            if resume:cmd+=['--resume',str(resume)]
            log=(root/(name+'.log')).open('wb');proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ|{'FLUTTER_STREAM_TOKEN':feed.token});result=[]
            try:
                for seq in range(count):
                    data=wait_for(lambda:feed.get(seq,.1),proc);assert struct.unpack_from('<I',data,12)[0]==start+seq;result.append(bytes(data));feed.release(seq)
                assert proc.wait(timeout=60)==0;assert feed.received==count and not feed.error
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                feed.close();log.close()
            return result
        first=record('first',0,97);second=record('second',0,97);assert first==second
        resumed=record('resume',captured_tick,97-captured_tick,capture_path);assert resumed==first[captured_tick:]
        print(json.dumps({'exact_recording_replay':True,'exact_resume_frames':True,'capture_does_not_change_final_state':True,'captured_tick':captured_tick,'frames':97,'signature':signatures[0]},indent=2))
if __name__=='__main__':main()
