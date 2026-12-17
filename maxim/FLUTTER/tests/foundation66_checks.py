"""Foundation capability and recovery contracts. No native GPU required."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from live_video_checks import frame, wait_for
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import launch
import live_video as v


class Foundation66(unittest.TestCase):
    def tearDown(self):v.prefer_vendor(None)

    def test_known_inventory_and_nv12_qualification(self):
        names=('h264_nvenc','av1_nvenc','h264_amf','h264_qsv')
        v.prefer_vendor('nvenc',{'nvenc','amf'},qualify_nv12=True)
        def probe(ffmpeg,encoder,device=None,input_format='rgba'):
            if encoder.endswith('amf'):return None,'Encoder not found'
            if encoder=='av1_nvenc' and input_format=='nv12':return None,'NV12 unsupported'
            return ('avc1.640029' if encoder.startswith('h264') else 'av01.0.31M.08'),None
        with patch.object(v,'platform_encoders',return_value=names),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':names}),patch.object(v,'probe_result',side_effect=probe) as p:
            report=v.capability_report()
            self.assertEqual(report['checks']['h264_qsv']['status'],'Skipped: no matching GPU detected')
            self.assertEqual(report['checks']['h264_nvenc']['nv12']['status'],'Qualified')
            self.assertEqual(report['checks']['av1_nvenc']['nv12']['status'],'RGBA fallback')
            self.assertNotIn('h264_qsv',[c.args[1] for c in p.call_args_list])
            with patch.dict(os.environ,{'FLUTTER_GPU_NV12':'auto'}):
                self.assertEqual(launch.native_input_format({'format':'h264'}),'nv12')
                self.assertEqual(launch.native_input_format({'format':'av1'}),'rgba')
                self.assertEqual(launch.native_input_format({'format':'jpeg'}),'jpeg')
            with patch.dict(os.environ,{'FLUTTER_GPU_NV12':'0'}):
                self.assertEqual(launch.native_input_format({'format':'h264'}),'rgba')

    def test_adapter_aliases_and_unbounded_limits(self):
        def row(i,backend,kind='DiscreteGpu'):
            return f'{i} AdapterInfo {{ name: "Two identical GPUs", vendor: 4318, device: 1, device_type: {kind}, backend: {backend} }} binding=2147483647 buffer=18446744073709551615 storage_buffers=16 timestamps=true'
        listing='\n'.join([row(0,'Vulkan'),row(1,'Vulkan'),row(2,'Dx12'),row(3,'Dx12','Cpu')])
        found=launch.parse_adapters(listing);presets=launch.adapter_presets(found)
        self.assertEqual(list(presets),[0,1,2]);self.assertNotEqual(presets[0],presets[1]);self.assertIn('Dx12',presets[2])
        self.assertEqual(launch.adapter_vendor(found[0][2]),'nvenc')
        self.assertEqual(launch.parse_adapter_limits(listing)[0]['buffer'],None)
        self.assertEqual(launch.choose_adapters(found,'0,1,2'),[0,1,2])

    def test_strict_public_port(self):
        first=launch.bind_manager(0)
        try:
            with self.assertRaisesRegex(RuntimeError,'already in use'):launch.bind_manager(first.server_port)
        finally:first.server_close()

    def test_actual_encoder_recovery_and_cooldown(self):
        ffmpeg=v.ffmpeg_path()
        if not ffmpeg or not v.probe(ffmpeg,'libx264'):self.skipTest('Software reference encoder unavailable')
        with patch.object(v,'capabilities',return_value={'h264':'libx264'}):
            hub=v.VideoHub();hub.configure('h264',60)
            try:
                first=wait_for(lambda:hub.get(0,'',False,frame(1)));old=hub.worlds[0]
                hub.get(0,'',False,frame(1),recover=True);self.assertIs(hub.worlds[0],old)
                old.session.proc.kill();wait_for(lambda:old.error)
                with self.assertRaises(RuntimeError):hub.get(0,'',False,None)
                recovered=wait_for(lambda:hub.get(0,'',False,frame(2),recover=True));new=hub.worlds[0]
                self.assertIsNot(new,old);self.assertEqual(recovered[1][58],1);self.assertNotEqual(first[0],recovered[0])
                new.session.proc.kill();wait_for(lambda:new.error)
                with self.assertRaises(RuntimeError):hub.get(0,'',False,frame(3),recover=True)
                self.assertIs(hub.worlds[0],new)
            finally:hub.configure('jpeg',60);hub.finish()

    def test_real_nv12_encoder_probe(self):
        ffmpeg=v.ffmpeg_path()
        if not ffmpeg:self.skipTest('FFmpeg unavailable')
        for encoder in ('libx264','libaom-av1'):
            if not v.probe(ffmpeg,encoder):self.skipTest(f'{encoder} unavailable')
            with self.subTest(encoder=encoder):
                codec,reason=v.probe_result(ffmpeg,encoder,input_format='nv12');self.assertTrue(codec,reason)

if __name__=='__main__':unittest.main()
