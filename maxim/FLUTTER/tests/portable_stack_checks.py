"""Host selection and media backend contracts. No actual GPU needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import ffmpeg_runtime as f
import live_video as v
import start

class PortableChecks(unittest.TestCase):
    def tearDown(self):
        v.prefer_vendor(None)

    def test_platform_matrix(self):
        self.assertIn('h264_qsv',f.platform_encoders('win32'))
        self.assertNotIn('h264_vaapi',f.platform_encoders('win32'))
        self.assertIn('av1_vaapi',f.platform_encoders('linux'))
        self.assertEqual(f.platform_encoders('darwin'),('h264_videotoolbox',))

    def test_native_cargo_paths(self):
        with tempfile.TemporaryDirectory() as td:
            for host in ('x86_64-unknown-linux-gnu','aarch64-apple-darwin','x86_64-pc-windows-msvc'):
                with self.subTest(host=host):
                    def fake(args,**kw):
                        self.assertEqual(kw['cwd'],ROOT)
                        return f'host: {host}\n' if args[0]=='rustc' else json.dumps({'target_directory':td})
                    target,engine=start.cargo_paths(run=fake)
                    self.assertEqual(target,host)
                    self.assertEqual(engine,Path(td)/host/'release'/('flutter-wgpu.exe' if 'windows' in host else 'flutter-wgpu'))

    def test_native_build_and_forward(self):
        with tempfile.TemporaryDirectory() as td:
            engine=Path(td)/'flutter-wgpu';engine.touch()
            host='aarch64-apple-darwin'
            with patch.object(start,'prepare_lock'),patch.object(start,'cargo_paths',return_value=(host,engine)),patch.object(start.shutil,'which',side_effect=lambda x:x),patch.object(start.subprocess,'run') as run,patch.object(start.subprocess,'call',return_value=7) as call:
                self.assertEqual(start.main(['--no-provision','--port','8082','--no-browser']),7)
                self.assertEqual(run.call_args.args[0],('cargo','build','--locked','--release','--workspace','--bins','--target',host))
                self.assertEqual(call.call_args.args[0][-4:],[str(engine),'--port','8082','--no-browser'])

    def test_backend_arguments(self):
        def command(name,format='rgba',device=None):return v.command('ffmpeg',name,1280,720,60,1234,input_format=format,device=device)
        for fmt in ('rgba','nv12'):
            for name in ('av1_qsv','h264_qsv','av1_vaapi','h264_vaapi','h264_videotoolbox'):
                with self.subTest(name=name,fmt=fmt):
                    a=command(name,fmt,'/dev/dri/renderD129')
                    def arg(key):return a[a.index(key)+1]
                    self.assertEqual(arg('-pixel_format'),fmt)
                    self.assertEqual(arg('-bf'),'0')
                    if name.endswith('qsv'):
                        self.assertEqual(arg('-init_hw_device'),'qsv=flutter:hw')
                        self.assertEqual(arg('-pix_fmt'),'qsv');self.assertIn('hwupload',arg('-vf'));self.assertEqual(arg('-async_depth'),'1')
                    elif name.endswith('vaapi'):
                        self.assertEqual(arg('-init_hw_device'),'vaapi=flutter:/dev/dri/renderD129')
                        self.assertEqual(arg('-pix_fmt'),'vaapi');self.assertIn('hwupload',arg('-vf'))
                    else:
                        self.assertEqual(arg('-allow_sw'),'0');self.assertEqual(arg('-realtime'),'1')
                    self.assertEqual(a[-2] if name.startswith('av1') else a[-4],'ivf' if name.startswith('av1') else 'skip_rtcp')

    def test_vaapi_probe_and_selected_device(self):
        names=('h264_vaapi',)
        with patch.object(v,'platform_encoders',return_value=names),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':names}),patch.object(v,'vaapi_devices',return_value=('/dev/dri/renderD128','/dev/dri/renderD129')),patch.object(v,'probe_result',side_effect=[(None,'bad driver'),('avc1.640029',None)]) as probe:
            report=v.capability_report()
            self.assertEqual(report['selected'],{'h264':'h264_vaapi'})
            self.assertEqual(report['checks']['h264_vaapi']['device'],'/dev/dri/renderD129')
            self.assertEqual(probe.call_count,2)
            self.assertIn('vaapi=flutter:/dev/dri/renderD129',v.command('ffmpeg','h264_vaapi',1280,720,60,1234))

    def test_no_vaapi_device_never_qualifies(self):
        with patch.object(v,'platform_encoders',return_value=('h264_vaapi',)),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':['h264_vaapi']}),patch.object(v,'vaapi_devices',return_value=()),patch.object(v,'probe_result') as probe:
            report=v.capability_report();self.assertFalse(report['selected']);probe.assert_not_called()
            self.assertEqual(report['checks']['h264_vaapi']['status'],'Hardware codec unavailable')

    def test_mac_only_real_qualified_encoder(self):
        with patch.object(v,'platform_encoders',return_value=('h264_videotoolbox',)),patch.object(v,'runtime',return_value={'path':'ffmpeg','encoders':['h264_videotoolbox','h264_nvenc']}),patch.object(v,'probe_result',return_value=('avc1.640029',None)):
            self.assertEqual(v.capabilities(),{'h264':'h264_videotoolbox'})

if __name__=='__main__':unittest.main()
