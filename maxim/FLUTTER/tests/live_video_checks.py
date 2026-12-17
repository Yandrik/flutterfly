"""Real FFmpeg software test encoders exercise the production transport; no hardware claim."""
import collections
import math
from pathlib import Path
import socket
import struct
import sys
import threading
import time
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import live_video as v
import launch


def frame(seq,w=128,h=96,world=0):
    p=bytearray(58+w*h*4);p[:4]=b'FLN3'
    struct.pack_into('<IIIHHBBffffIIfff',p,4,seq,seq*2,seq*2,w,h,0,95,.4,.2,3,0,0,world,32+seq/10,32,1)
    # Real high-frequency structure, not just uniform frames.
    for y in range(h):
        row=bytes([((x+seq)*7)%256 if i==0 else (y*3)%256 if i==1 else 64 if i==2 else 255 for x in range(w) for i in range(4)])
        p[58+y*w*4:58+(y+1)*w*4]=row
    return p


def wait_for(fn,timeout=5):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        result=fn()
        if result:return result
        time.sleep(.01)
    raise AssertionError('Timed out')


class Checks(unittest.TestCase):
    def test_gop(self):
        g=v.GOP();g.append('a',b'1',True,0);g.append('b',b'2',False,0)
        self.assertEqual(g.next('')[0],'a');self.assertEqual(g.next('a')[0],'b');self.assertIsNone(g.next('b'))
        g.append('c',b'3',True,0);self.assertEqual(g.next('a')[0],'c')
        for i in range(v.MAX_GOP_FRAMES):g.append(str(i),b'x',False,0)
        self.assertIsNone(g.next(''));self.assertEqual(g.bytes,0)
    def test_rtp_loss(self):
        r=v.RTPH264()
        def pkt(seq,typ):return b'\x80\x60'+struct.pack('>HII',seq,0,17)+bytes([typ,0])
        r.push(pkt(4,7));self.assertRaisesRegex(ValueError,'loss',r.push,pkt(6,8))
    def test_two_sockets(self):
        stream=launch.FrameStream();a=socket.create_connection(('127.0.0.1',stream.port));b=socket.create_connection(('127.0.0.1',stream.native_port))
        try:
            for s in (a,b):s.sendall(stream.token.encode())
            f=frame(12);b.sendall(struct.pack('<BI',6,len(f))+f)
            wait_for(lambda:stream.has_native_frame());old=frame(11);a.sendall(struct.pack('<BI',6,len(old))+old)
            telemetry=b'{"tick":24}';a.sendall(struct.pack('<BI',3,len(telemetry))+telemetry)
            wait_for(lambda:stream.get(3)[1]);self.assertEqual(struct.unpack_from('<I',stream.get(6,0)[1],4)[0],12)
            self.assertEqual(stream.stats()['counts'][6],1)
        finally:a.close();b.close();stream.close()
    def test_live_both_codecs(self):
        ff=v.ffmpeg_path()
        if not ff:self.skipTest('FFmpeg not installed')
        for mode,encoder in [('av1','libaom-av1'),('h264','libx264')]:
            with self.subTest(mode=mode):
                if not v.probe(ff,encoder):self.skipTest('Software test encoder not available')
                worker=v.VideoWorld(ff,encoder)
                try:
                    # One paused frame must be emitted before further input or EOF.
                    f=frame(1);worker.submit(f,60);a=wait_for(lambda:worker.get('',False))
                    p=a[1];self.assertEqual(p[:4],b'FLN4');self.assertEqual(p[20],v.VIDEO_FORMATS[mode]);self.assertEqual(p[58],1)
                    self.assertEqual(p[4:20],f[4:20]);self.assertEqual(p[42:58],f[42:58]);self.assertGreater(len(p),v.HEADER)
                    self.assertEqual(struct.unpack_from('<I',p,63)[0],1)
                    tag=a[0];epoch=struct.unpack_from('<I',p,59)[0]
                    for i in range(2,20):
                        worker.submit(frame(i),60);b=wait_for(lambda:worker.get(tag,False));tag=b[0];self.assertEqual(struct.unpack_from('<I',b[1],4)[0],i)
                    # A disconnected client receives a key, not the latest delta.
                    newest=worker.get('invalid',False);self.assertEqual(newest[1][58],1);self.assertGreater(struct.unpack_from('<I',newest[1],4)[0],1)
                    worker.submit(frame(20,160,96),60);resized=wait_for(lambda: (item if (item:=worker.get(tag,False)) and struct.unpack_from('<I',item[1],59)[0]!=epoch else None))
                    self.assertEqual(resized[1][58],1);self.assertEqual(struct.unpack_from('<HH',resized[1],16),(160,96))
                    self.assertEqual(struct.unpack_from('<I',resized[1],4)[0],20)
                    worker.finish();self.assertIsNotNone(worker.get('',False))
                finally:worker.stop()
    def test_hub_switch_and_failure(self):
        if not v.ffmpeg_path() or not v.probe(v.ffmpeg_path(),'libaom-av1'):self.skipTest('FFmpeg libaom missing')
        with patch.object(v,'capabilities',return_value={'av1':'libaom-av1'}):
            hub=v.VideoHub();hub.configure('av1',60)
            a=wait_for(lambda:hub.get(0,'',False,frame(1)))
            worker=hub.worlds[0];worker.session.proc.kill()
            wait_for(lambda:worker.error)
            with self.assertRaises(RuntimeError):hub.get(0,a[0],False,None)
            hub.configure('jpeg',60);self.assertFalse(hub.worlds);hub.finish()

if __name__=='__main__':unittest.main()
