"""Provisioning discovery and truthful capability metadata (no GPU required)."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import ffmpeg_runtime as f
import live_video as v
import launch

class Checks(unittest.TestCase):
    def tearDown(self):
        f.runtime.cache_clear();v.prefer_vendor(None)
    def test_prefers_compiled_hardware_build_and_caches(self):
        with patch.object(f,'platform_encoders',return_value=('av1_nvenc',)),patch.object(f,'candidates',return_value=iter(['essential','full'])),patch.object(f,'inspect',side_effect=[{'path':'essential','encoders':[]},{'path':'full','encoders':['av1_nvenc']}]) as inspect:
            f.runtime.cache_clear();self.assertEqual(f.ffmpeg_path(),'full');self.assertEqual(f.ffmpeg_path(),'full');self.assertEqual(inspect.call_count,2)
    def test_explicit_override_is_authoritative(self):
        with patch.dict(os.environ,{'FLUTTER_FFMPEG':'explicit.exe'}),patch.object(f.shutil,'which',return_value='other.exe'):
            self.assertEqual(list(f.candidates()),['explicit.exe'])
    def test_missing_ffmpeg(self):
        with patch.object(v,'runtime',return_value={'path':None,'encoders':[]}):
            v.capability_report.cache_clear();report=v.capability_report();self.assertFalse(report['selected']);self.assertTrue(all(c['status']=='FFmpeg unavailable' for c in report['checks'].values()))
    def test_compiled_is_not_qualified(self):
        with patch.object(v,'platform_encoders',return_value=('av1_nvenc','h264_nvenc','av1_amf','h264_amf')),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':['av1_nvenc','h264_nvenc','av1_amf']}),patch.object(v,'probe_result',side_effect=[(None,'driver rejected'),('avc1.640033',None),('av01.0.08M.08',None)]):
            v.capability_report.cache_clear();report=v.capability_report();self.assertEqual(report['selected'],{'h264':'h264_nvenc','av1':'av1_amf'});self.assertEqual(report['checks']['av1_nvenc']['reason'],'driver rejected');self.assertEqual(report['checks']['h264_amf']['status'],'Not compiled into FFmpeg')
    def test_probe_size_and_first_keyframe(self):
        class Session:
            stderr_reader=None
            def __init__(self, ffmpeg, encoder, w, h, fps, output, failed):
                self.w,self.h=w,h;self.output=output
                assert (w,h,fps)==(1280,720,60), 'Do not qualify at thumbnail resolution'
            def send(self, raw):
                assert len(raw)==58+self.w*self.h*4
                self.output(self,None,0,0,b'key',True,'av01.0.08M.08',1)
            def stop(self): pass
        with patch.object(v,'EncoderSession',Session):
            self.assertEqual(v.probe_result('ffmpeg','av1_nvenc'),('av01.0.08M.08',None))
    def test_failure_categories(self):
        self.assertEqual(v.probe_status('Frame Dimension less than the minimum supported value.'),'Unsupported probe dimensions')
        self.assertEqual(v.probe_status('CreateComponent(AMFVideoEncoderHW_AV1) failed with error 30'),'Hardware codec unavailable')
        self.assertEqual(v.probe_status('Encoder not found'),'Hardware codec unavailable')
        self.assertEqual(v.probe_status('Encoder produced no startup keyframe'),'Probe failed')
    def test_initial_vendor_preference_keeps_cross_vendor_fallback(self):
        v.prefer_vendor('amf')
        with patch.object(v,'platform_encoders',return_value=('av1_nvenc','h264_nvenc','av1_amf','h264_amf')),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':('av1_nvenc','h264_nvenc','av1_amf','h264_amf')}),patch.object(v,'probe_result',side_effect=[('av01.0.08M.08',None),(None,'Encoder not found'),('av01.0.08M.08',None),('avc1.640033',None)]) as probe:
            report=v.capability_report()
            self.assertEqual(report['selected'],{'av1':'av1_amf','h264':'h264_nvenc'})
            self.assertEqual(report['probe'],{'width':1280,'height':720,'fps':60})
            self.assertEqual([c.args[1] for c in probe.call_args_list],['av1_amf','h264_amf','av1_nvenc','h264_nvenc'])
    def test_gpu_limits_and_legacy_enumeration(self):
        info='AdapterInfo { name: "GPU", device_type: DiscreteGpu, backend: Vulkan }'
        line='2 '+info+' binding=134217728 buffer=1073741824 storage_buffers=16 timestamps=true'
        self.assertEqual(launch.parse_adapters(line),launch.parse_adapters('2: '+info))
        self.assertEqual(launch.parse_adapter_limits(line)[2],dict(name='GPU',backend='Vulkan',binding=134217728,buffer=1073741824,storage_buffers=16,timestamps=True))
        self.assertEqual(launch.choose_adapters(launch.parse_adapters(line)),[2]*3)

if __name__=='__main__':unittest.main()
