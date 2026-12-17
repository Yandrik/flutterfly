"""Real software-codec staged-input tests; GPU shader test is in native/nv12.rs."""
import os, struct, tempfile, threading, unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from live_video_checks import frame,wait_for
import live_video as v,launch


def nv12_frame(seq,w=130,h=96):
    p=bytearray(frame(seq,w,h)[:58]);p[20]=4
    # Red/green/blue limited-range BT.709 bars, width 2 mod 4 (wire has no padding).
    colors=[(63,102,240),(173,42,26),(32,240,118)]
    samples=[colors[(x//2)%3] for x in range(w)]
    p.extend(bytes(y for y,_,_ in samples)*h)
    p.extend(bytes(q for _,u,c in samples[::2] for q in (u,c))*(h//2))
    return bytes(p)

class Checks(unittest.TestCase):
    def test_opt_in_and_fallback(self):
        with patch.dict(os.environ,{'FLUTTER_GPU_NV12':'1'}):
            for mode,expected in [('h264','nv12'),('av1','nv12'),('jpeg','jpeg'),('rgba','rgba')]:
                p=launch.default_native_presentation(128,1)|{'format':mode}
                self.assertEqual(launch.native_control_packet('r',1,p)['format'],expected)
        with patch.dict(os.environ,{'FLUTTER_GPU_NV12':'0'}):
            self.assertEqual(launch.native_input_format({'format':'h264'}),'rgba')
        args=v.command('ffmpeg','h264_nvenc',1526,1080,60,12345,input_format='nv12')
        self.assertEqual(args[args.index('-pixel_format')+1],'nv12');self.assertNotIn('-vf',args)
        with self.assertRaises(ValueError):v.command('ffmpeg','h264_nvenc',1525,1080,60,12345,input_format='nv12')
    def test_wire_and_terminal_reconstruction(self):
        p=nv12_frame(1);self.assertEqual(launch.FrameStream.validate_native_frame(p),0)
        self.assertEqual(len(p)-58,130*96*3//2)
        for bad in (p[:-1],p+b'0',p[:16]+struct.pack('<H',129)+p[18:]):
            with self.assertRaises(ValueError):launch.FrameStream.validate_native_frame(bad)
        if not v.ffmpeg_path():self.skipTest('FFmpeg unavailable')
        raw=v.staged_nv12_to_rgba(p);self.assertEqual(launch.FrameStream.validate_native_frame(raw),0)
        self.assertEqual(raw[20],0);self.assertEqual(raw[4:20],p[4:20]);self.assertEqual(len(raw),58+130*96*4)
    def test_real_codec_input_changes(self):
        ff=v.ffmpeg_path()
        if not ff:self.skipTest('FFmpeg unavailable')
        for codec in ('libx264','libaom-av1'):
            with self.subTest(codec=codec):
                if not v.probe(ff,codec):self.skipTest('Software encoder unavailable')
                world=v.VideoWorld(ff,codec)
                try:
                    world.submit(nv12_frame(1),60);first=wait_for(lambda:world.get('',False));self.assertTrue(first[2]);self.assertEqual(world.session.key[-1],'nv12')
                    world.submit(nv12_frame(2),60);second=wait_for(lambda:world.get(first[0],False));self.assertEqual(struct.unpack_from('<I',second[1],4)[0],2)
                    world.submit(frame(3,130,96),60);third=wait_for(lambda:world.get(second[0],False));self.assertTrue(third[2]);self.assertEqual(world.session.key[-1],'rgba');self.assertNotEqual(second[0].split(':')[0],third[0].split(':')[0])
                finally:world.stop()
    def test_capture_never_mislabels_nv12(self):
        with tempfile.TemporaryDirectory() as td:
            m=launch.Manager('unused',{},launch.DEFAULT,Path(td));m.out=Path(td);stream=m.stream=launch.FrameStream();m.state.update(phase='running',run='test',native_observation=True,native_presentation={'format':'h264'})
            server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);server.manager=m;th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
            try:
                stream.cache(6,nv12_frame(1));self.assertEqual(m.status()['native_input_formats'][0],'GPU NV12 staging')
                base=f'http://127.0.0.1:{server.server_port}';cap=base+'/api/native/capture?run=test&world=0'
                with self.assertRaises(HTTPError) as err:urlopen(Request(cap,headers={'X-Flutter-Token':m.token}),timeout=5)
                self.assertEqual(err.exception.code,409)
                with urlopen(base+'/api/native?run=test&world=0',timeout=5) as r:self.assertEqual(r.status,204)
                m.state['phase']='completed'
                if v.ffmpeg_path():
                    with urlopen(base+'/api/native?run=test&world=0',timeout=5) as r:self.assertEqual(r.read()[20],0)
            finally:stream.close();server.shutdown();server.server_close();th.join(2)
if __name__=='__main__':unittest.main()
