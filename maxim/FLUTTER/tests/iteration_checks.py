"""Portable tests for generated ABI mappings and campaign orchestration (mock process)."""
import json, random, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import kernel_lab as lab, kernel_campaign as campaign, report_compare

class Iteration(unittest.TestCase):
    def test_tiles(self):
        # Same integer permutation as the generated Rust and WGSL, including short tails.
        rng=random.Random(42)
        for width in (32,64):
            for slots in (1,31,32,33,63,64,65,257):
                for stride in (1,7,2910):
                    def index(i):
                        slot,gene=divmod(i,stride);first=slot//width*width;lanes=min(width,slots-first)
                        return first*stride+gene*lanes+slot-first
                    n=slots*stride;source=list(range(n));tiled=[None]*n
                    for i in source:tiled[index(i)]=i
                    self.assertTrue(all(tiled[index(i)]==i for i in source))
                    for _ in range(5):
                        lo=rng.randrange(n);hi=rng.randrange(lo+1,n+1);first=lo//stride//width*width;end=min(((hi-1)//stride//width+1)*width,slots)
                        raw=tiled[first*stride:end*stride]
                        self.assertEqual([raw[index(i)-first*stride] for i in range(lo,hi)],source[lo:hi])
    def test_dispatch_and_host(self):
        shader=(ROOT/'src/sim.wgsl').read_text();host=(ROOT/'src/engine.rs').read_text()
        for w in (32,128):
            v=f'propose-wg{w}';s=lab.generate(shader,v);h=lab.host_variant(host,v)
            self.assertEqual(s.replace(f'@compute @workgroup_size({w})\nfn propose(','@compute @workgroup_size(64)\nfn propose('),shader)
            self.assertIn(f'if PHASES[i] == "propose" {{ {w} }} else {{ WORKGROUP }}',h)
            for n in (1,31,32,33,63,64,65,25000,999999): self.assertTrue(n<=((n+w-1)//w)*w<n+w)
        for w in (32,64):
            v=f'genome-tile{w}';h=lab.host_variant(host,v);s=lab.generate(shader,v)
            self.assertEqual(h.count('let index=physical_weight_index(logical);'),4);self.assertIn('if BANK_SIZE>0u {return logical;}',s);self.assertIn(f'const GENOME_TILE: usize = {w};',h)
            self.assertIn('self.read_genome_raw',h);self.assertIn('self.write_genome_raw',h)
    def test_reports(self):
        folder=ROOT/'docs/evidence/v028';a=json.loads((folder/'v026.json').read_text());b=json.loads((folder/'v027.json').read_text());r=report_compare.compare(a,b)
        self.assertFalse(r['latency_definition_matches']);self.assertAlmostEqual(r['candidate']['live_hz'],14.4808577);self.assertAlmostEqual(r['candidate']['profiles'][0]['propose_fraction'],.70385568);self.assertGreater(r['relative_change_percent']['stream_mb_s'],40)
    def test_campaign_failure_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/'engine';exe.write_bytes(b'engine');cfg=root/'config.json';cfg.write_text('{}');output=root/'campaign'
            def fake(cmd,log):
                if 'kernel_lab.py' in str(cmd[1]):
                    v=cmd[cmd.index('--variant')+1]
                    if v=='wrap' and not (root/'retried').exists():return 101
                    folder=Path(cmd[cmd.index('--output')+1]);folder.mkdir();e=folder/'candidate';e.write_bytes(b'candidate');(folder/'manifest.json').write_text(json.dumps({'executable':str(e)}));return 0
                if str(cmd[cmd.index('--output')+1]).endswith('-smoke'):return 0
                folder=Path(cmd[cmd.index('--output')+1]);folder.mkdir();(folder/'summary.json').write_text(json.dumps({'groups':{'candidate-1/headless':{'eligible_for_further_validation':True}},'checkpoint_validation':{'candidate-1':{'match_baseline':True}}}));return 0
            with patch.object(campaign,'run',side_effect=fake),patch.object(campaign.subprocess,'check_output',return_value='mock compiler version'),patch.object(sys,'argv',['campaign','--config',str(cfg),'--engine',str(exe),'--output',str(output),'--variants','wrap,stencil']):self.assertEqual(campaign.main(),2)
            m=json.loads((output/'campaign.json').read_text());self.assertEqual(m['variants']['wrap']['status'],'build_failed');self.assertEqual(m['variants']['stencil']['status'],'matched_passed');self.assertEqual(m['candidate_order'],['stencil'])

            (root/'retried').touch()
            with patch.object(campaign,'run',side_effect=fake),patch.object(campaign.subprocess,'check_output',return_value='mock compiler version'),patch.object(sys,'argv',['campaign','--config',str(cfg),'--engine',str(exe),'--output',str(output),'--variants','wrap,stencil','--resume']):
                self.assertEqual(campaign.main(),0)
                data=json.loads((output/'campaign.json').read_text())
                self.assertEqual(data['variants']['stencil']['attempts'],1)
                self.assertEqual(data['variants']['wrap']['attempts'],2)
                cfg.write_text('{"seed":5}')
                with self.assertRaises(SystemExit):campaign.main()
if __name__=='__main__':unittest.main(verbosity=2)
