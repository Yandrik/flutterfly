"""Real loopback HTTP, FFmpeg, JS parser and presentation control. No GPU claim."""
import shutil, subprocess, tempfile, threading, time, unittest
from pathlib import Path
from unittest.mock import patch
from live_video_checks import frame, wait_for, ROOT
import launch, live_video as v


class Foundation67(unittest.TestCase):
    def test_server(self):
        choose=launch.server_choice
        self.assertEqual(choose(None,{}),('python','default'))
        for value in ('1',' YES ','True','axum'):
            self.assertEqual(choose(None,{'FLUTTER_RUST_SERVER':value})[0],'axum')
            self.assertEqual(choose('python',{'FLUTTER_RUST_SERVER':value})[0],'python')
        with self.assertRaises(ValueError):choose(None,{'FLUTTER_RUST_SERVER':'enabled?'})
        with patch.object(launch,'ObservatoryEdge',side_effect=RuntimeError('fixture')):
            with self.assertRaisesRegex(RuntimeError,'Axum requested'):
                launch.open_http('unused',0,'axum','command line')
            server,edge,info=launch.open_http('unused',0,'auto','command line')
            try:
                self.assertIsNone(edge)
                self.assertEqual(info['active'],'Python HTTP')
                self.assertEqual(info['port'],server.server_port)
                self.assertEqual(info['fallback'],'fixture')
            finally:server.server_close()
        with patch.object(launch,'ObservatoryEdge') as edge:
            edge.return_value.port=8090
            server,obj,info=launch.open_http('unused',8090,'axum','command line')
            try:
                self.assertEqual(info['active'],'Axum HTTP edge')
                self.assertNotEqual(server.server_port,8090)
                self.assertEqual(obj.port,info['port'])
            finally:server.server_close()

    def test_final_callback(self):
        if not v.ffmpeg_path() or not v.probe(v.ffmpeg_path(),'libx264'):self.skipTest('libx264 unavailable')
        w=v.VideoWorld(v.ffmpeg_path(),'libx264')
        entered,release=threading.Event(),threading.Event()
        output=w.output
        def slow(*args):
            entered.set();release.wait(1);output(*args)
        w.output=slow
        try:
            w.submit(frame(1),60);self.assertTrue(entered.wait(5))
            t=threading.Thread(target=w.finish);t.start()
            time.sleep(.05);self.assertTrue(t.is_alive())
            release.set();t.join(2);self.assertEqual(w.last_output_raw,1)
        finally:release.set();w.stop()

    def test_timed_http(self):
        if not shutil.which('node') or not v.ffmpeg_path():self.skipTest('Node 18+ and FFmpeg required')
        for mode,enc in [('h264','libx264'),('av1','libaom-av1')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td, patch.object(v,'capabilities',return_value={mode:enc}):
                if not v.probe(v.ffmpeg_path(),enc):self.skipTest(enc+' unavailable')
                m=launch.Manager('unused',{},launch.DEFAULT,Path(td));m.out=Path(td)
                stream=m.stream=launch.FrameStream();stream.video.configure(mode,60)
                m.state.update(phase='running',run='test',native_observation=True,native_presentation={'format':mode})
                server=launch.bind_manager(0);server.manager=m
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                client=None
                try:
                    stream.cache(6,frame(1))
                    stream.video.get(0,'',True,stream.get(6,0)[1])
                    w=stream.video.worlds[0]
                    wait_for(lambda:w.last_output_raw==1)
                    stream.cache(6,frame(2));wait_for(lambda:w.last_output_raw==2)
                    with w.cv:
                        for i,(tag,data,key,at) in enumerate(w.gop.frames):
                            w.gop.frames[i]=(tag,data,key,at-53)
                        seen=w.last_seen
                    client=subprocess.Popen(['node',str(ROOT/'tests/stream67_checks.js'),f'http://127.0.0.1:{server.server_port}',mode])
                    wait_for(lambda:w.last_seen>seen)
                    for seq in range(3,9):
                        stream.cache(6,frame(seq));wait_for(lambda:w.last_output_raw==seq)
                    stream.video.finish();m.update(phase='completed')
                    self.assertEqual(client.wait(timeout=10),0)
                finally:
                    if client and client.poll() is None:client.kill();client.wait()
                    stream.close();server.shutdown();server.server_close();thread.join(2)

if __name__=='__main__':unittest.main()
