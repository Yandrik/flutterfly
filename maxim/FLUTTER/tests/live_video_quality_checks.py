"""Rate-policy and color-detail metric tests. Hardware validation is local only."""
import pathlib
import sys
import tempfile
import unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import live_video as v
from benchmark_live_video import colored_detail_metrics, trial
from live_video_checks import frame

class QualityChecks(unittest.TestCase):
    def test_nvenc_quality_policy(self):
        for enc,cq in [('av1_nvenc',18),('h264_nvenc',16)]:
            args=v.command('ffmpeg',enc,1526,1080,60,12345)
            opt=lambda k:args[args.index(k)+1]
            self.assertEqual(opt('-rc'),'vbr');self.assertEqual(opt('-cq'),str(cq))
            self.assertEqual(opt('-b:v'),'0');self.assertEqual(opt('-maxrate'),'118661760')
            self.assertEqual(opt('-rc-lookahead'),'0');self.assertEqual(opt('-bf'),'0')
            self.assertEqual(opt('-pix_fmt'),'nv12');self.assertEqual(opt('-bufsize'),'0')
            baseline=v.command('ffmpeg',enc,1526,1080,60,12345,'baseline')
            self.assertEqual(baseline[baseline.index('-rc')+1],'cbr');self.assertNotIn('-cq',baseline)
            self.assertEqual(baseline[baseline.index('-b:v')+1],'29665440')
        self.assertEqual(v.rate_policy('av1_nvenc',4096,4096,60)['peak_bps'],160_000_000)
    def test_amf_compatibility(self):
        for enc in ('av1_amf','h264_amf'):
            args=v.command('ffmpeg',enc,1526,1080,60,12345)
            self.assertEqual(args[args.index('-rc')+1],'cbr');self.assertNotIn('-cq',args)
            self.assertEqual(args[args.index('-b:v')+1],'88996320')
    def test_benchmark_only_444(self):
        args=v.command('ffmpeg','h264_nvenc',1526,1080,60,12345,chroma='444')
        self.assertEqual(args[args.index('-pix_fmt')+1],'yuv444p')
        self.assertEqual(args[args.index('-profile:v')+1],'high444p')
        with self.assertRaises(ValueError):v.command('ffmpeg','av1_nvenc',1526,1080,60,chroma='444')
        ff=v.ffmpeg_path()
        if not ff or not v.probe(ff,'libx264'):self.skipTest('software AVC unavailable')
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'src.rgba';p.write_bytes(b''.join(frame(i)[58:] for i in range(1,4)))
            result=trial(ff,'libx264',p,128,96,60,3,td,chroma='444')
            self.assertEqual(result['decoded_frames'],3);self.assertEqual(result['chroma'],'4:4:4')
            self.assertTrue(result['codec'].startswith('avc1.F4'),result)
    def test_detail_metric(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td);a=p/'ref';b=p/'got';a.write_bytes(bytes([200,50,100,255])*52)
            b.write_bytes(a.read_bytes());same=colored_detail_metrics(a,b,52,1,1)
            self.assertEqual(same,dict(colored_samples=4,colored_rgb_psnr_db='inf',colored_chroma_mae=0.0))
            b.write_bytes(bytes([150,50,100,255])*52);different=colored_detail_metrics(a,b,52,1,1)
            self.assertEqual(different['colored_samples'],4);self.assertEqual(different['colored_chroma_mae'],25)
            self.assertGreater(different['colored_rgb_psnr_db'],0)
            a.write_bytes(bytes([12,12,12,255])*52)
            self.assertIsNone(colored_detail_metrics(a,b,52,1,1)['colored_rgb_psnr_db'])
    def test_real_software_reference_benchmark(self):
        ff=v.ffmpeg_path()
        if not ff:self.skipTest('FFmpeg missing')
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'src.rgba';p.write_bytes(b''.join(frame(i)[58:] for i in range(1,4)))
            for enc in ('libaom-av1','libx264'):
                if not v.probe(ff,enc):self.skipTest('software encoder unavailable')
                result=trial(ff,enc,p,128,96,60,3,td)
                self.assertEqual(result['decoded_frames'],3);self.assertGreater(result['colored_samples'],0)
                self.assertGreater(result['payload_mbps'],0);self.assertIsInstance(result['rgb_ssim'],float)
if __name__=='__main__':unittest.main()
