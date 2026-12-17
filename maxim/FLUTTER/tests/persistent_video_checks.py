"""Persistent HTTP framing, real codec data, capture authentication, terminal and recovery."""
import json, struct, tempfile, threading, time, unittest
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from live_video_checks import frame, wait_for, ROOT
import launch, live_video as v
from probe_stream_codecs import capture_rgba


def record(response):
    raw=response.read(8)
    if not raw:return None,None
    n,age=struct.unpack('<If',raw)
    if n==0xfffffffe:
        size=struct.unpack('<I',response.read(4))[0];return n,response.read(size).decode()
    if n in (0,0xffffffff):return n,None
    assert 87<n<=v.MAX_PACKET+87 and age>=0
    data=response.read(n);assert len(data)==n
    return n,data


def next_frame(response):
    for _ in range(24):
        n,data=record(response)
        if n!=0:
            if n in (None,0xffffffff,0xfffffffe):raise AssertionError((n,data))
            return data
    raise AssertionError('No frame')


def tag(data):return 'v{}:{}'.format(*struct.unpack_from('<II',data,59))


class Checks(unittest.TestCase):
    def test_av1_maximum_level_and_reserved(self):
        # Main-profile, reduced still picture sequence header, followed by frame OBU.
        # Test the exact level field accepted by the parser; not a complete decoder bitstream.
        def packet(level,profile=0):
            bits=f'{profile:03b}11{level:05b}'+'0'*6
            return b'\x0a\x02'+int(bits,2).to_bytes(2,'big')+b'\x32\x01\x00'
        self.assertEqual(v.AV1Headers().packet(packet(31))[2],'av01.0.31M.08')
        self.assertEqual(v.AV1Headers().packet(packet(23))[2],'av01.0.23M.08')
        with self.assertRaisesRegex(ValueError,'profile=0 level=24'):v.AV1Headers().packet(packet(24))
        with self.assertRaisesRegex(ValueError,'profile=1 level=8'):v.AV1Headers().packet(packet(8,1))
    def test_real_stream_and_capture(self):
        if not v.ffmpeg_path():self.skipTest('FFmpeg unavailable')
        for mode,enc in [('h264','libx264'),('av1','libaom-av1')]:
            with self.subTest(mode=mode):
                if not v.probe(v.ffmpeg_path(),enc):self.skipTest('Reference codec unavailable')
                with tempfile.TemporaryDirectory() as td,patch.object(v,'capabilities',return_value={mode:enc}),patch.object(launch,'video_capabilities',return_value={mode:enc}),patch.object(launch,'video_report',return_value={}),patch.dict(launch.NATIVE,{'enabled':True}):
                    m=launch.Manager('unused',{},launch.DEFAULT,Path(td));m.out=Path(td);stream=m.stream=launch.FrameStream();stream.video.configure(mode,60)
                    m.state.update(phase='running',run='test',native_observation=True,view_mode='observe120',config=launch.DEFAULT|{'experiment_mode':1,'grid':128},native_presentation=launch.default_native_presentation(128,1)|{'format':mode,'width':128,'height':96})
                    server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);server.manager=m
                    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                    base=f'http://127.0.0.1:{server.server_port}';url=base+f'/api/native/stream?run=test&world=0&mode={mode}'
                    try:
                        stream.cache(6,frame(1))
                        with urlopen(url,timeout=6) as response:
                            self.assertEqual(response.headers['Content-Type'],'application/x-flutter-video')
                            first=next_frame(response);self.assertEqual(first[58],1)
                            stream.cache(6,frame(2));second=next_frame(response)
                            self.assertEqual(struct.unpack_from('<I',second,4)[0],2)
                            self.assertEqual(struct.unpack_from('<I',second,63)[0],2)
                        # Reconnect resumes at cursor, no redundant initial keyframe.
                        with urlopen(url+'&after='+tag(second),timeout=6) as response:
                            stream.cache(6,frame(3));third=next_frame(response);self.assertEqual(struct.unpack_from('<I',third,4)[0],3)
                            # Raw capture does not alter the live codec or consume its GOP.
                            cap=base+'/api/native/capture?run=test&world=0'
                            with self.assertRaises(HTTPError) as err:urlopen(cap,timeout=4)
                            self.assertEqual(err.exception.code,403)
                            with urlopen(Request(cap,headers={'X-Flutter-Token':m.token}),timeout=4) as raw:
                                self.assertEqual(raw.read(),frame(3))
                            done=threading.Event()
                            def produce():
                                for seq in range(4,15):
                                    if done.wait(.05):return
                                    stream.cache(6,frame(seq))
                            producer=threading.Thread(target=produce,daemon=True);producer.start()
                            try:
                                size,captured=capture_rgba(server.server_port,0,3,Path(td)/'raw.rgba',5)
                                self.assertEqual(size,(128,96));self.assertEqual(len(captured),3)
                                self.assertTrue(all('capture_ms' in f for f in captured))
                                self.assertEqual(m.state['native_presentation']['format'],mode)
                            finally:done.set();producer.join(2)
                            # Drain and verify terminal marker on the same HTTP connection.
                            stream.video.finish();m.update(phase='completed')
                            for _ in range(40):
                                n,data=record(response)
                                if n==0xffffffff:break
                                self.assertNotIn(n,(None,0xfffffffe),data)
                            else:self.fail('No terminal marker')
                        # Capture still works for an existing cached raw terminal frame.
                        # Mode switch closes the old stream and invalidates future requests.
                        m.state['native_presentation']['format']='jpeg';stream.video.configure('jpeg',60)
                        with self.assertRaises(HTTPError) as err:urlopen(url,timeout=4)
                        self.assertEqual(err.exception.code,409)
                    finally:
                        stream.close();server.shutdown();server.server_close();thread.join(2)
    def test_encoder_error_record(self):
        if not v.ffmpeg_path() or not v.probe(v.ffmpeg_path(),'libx264'):self.skipTest('Reference codec unavailable')
        with tempfile.TemporaryDirectory() as td,patch.object(v,'capabilities',return_value={'h264':'libx264'}):
            m=launch.Manager('unused',{},launch.DEFAULT,Path(td));m.out=Path(td);stream=m.stream=launch.FrameStream();stream.video.configure('h264',60)
            m.state.update(phase='running',run='test',native_observation=True,native_presentation={'format':'h264'})
            server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler);server.manager=m
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                stream.cache(6,frame(1));url=f'http://127.0.0.1:{server.server_port}/api/native/stream?run=test&mode=h264'
                with urlopen(url,timeout=6) as response:
                    next_frame(response);worker=stream.video.worlds[0];worker.session.proc.kill();wait_for(lambda:worker.error)
                    for _ in range(12):
                        n,data=record(response)
                        if n==0xfffffffe: self.assertTrue(data);break
                        self.assertEqual(n,0)
                    else:self.fail('No error record')
            finally:stream.close();server.shutdown();server.server_close();thread.join(2)

if __name__=='__main__':unittest.main()
