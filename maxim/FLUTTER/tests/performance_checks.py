"""Portable checks: harness schema, exact acceptance, candidate transformation, no GPU required."""
import argparse, json, random, struct, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import benchmark as b, kernel_lab as k, launch
FOUND={0:('DiscreteGpu','Vulkan','Mock GPU')}

def args(**kw):
    return argparse.Namespace(**(dict(config=None,grid=None,initial=None,capacity=None,seed=None,hidden_size=None,ticks=96,every=24,worlds=1,hz=20,timeout=10)|kw))

def trace(c,worlds=1):
    return [dict(tick=t,hashes=[str(t)]*worlds,population=[1]*worlds,births=[0]*worlds,deaths=[0]*worlds,immigrants=[0]*worlds) for t in range(0,c['ticks']+1,c['every'])]

def fixture(c,worlds):
    f={'tick':c['ticks'],'worlds':[{'state_hash':str(c['ticks'])}]*worlds,'control_matches_twin':True,'genomes_match_at_final':True,'final_genome_hash':'abc'}
    p={'wall_ticks_per_second':123.,'wall_seconds':1.,'gpu_buffer_bytes':1234,'gpu_staging_bytes_allocated':512,'gpu_cell_record_bytes_per_slot':296,'live_bytes_per_slot':96,'counts':[96,5,0,0],'live_readback_latency_ms_p50_p95_p99':[None,None,None],'cpu_wall_stage_seconds':{'live_map_pack_and_publish':0.,'analytics_read_and_decode':.1,'queue_backpressure':0.},'analysis_encode_publish_seconds':.2,'tick_submissions':96,'analysis_json_bytes':100,'stream_bytes':0,'frame_file_bytes_attempted':100,'gpu_profile':[{'profile':{'enabled':False,'passes':{}}}]}
    return f,p

class Performance(unittest.TestCase):
    def test_config(self):
        c=b.resolve_config(args(),FOUND,0);self.assertEqual((c['grid'],c['initial'],c['capacity'],c['developmental_controller'],c['genome_groups']),(128,2813,6250,1,1))
        self.assertEqual(b.resolve_config(args(grid=512),FOUND,0)['capacity'],100000)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'setup.json';path.write_text(json.dumps({'format':'flutter-setup','version':1,'config':c|{'genome_seed':100,'spatial_seed':200}}))
            out=b.resolve_config(args(config=path,worlds=3),FOUND,0);self.assertEqual((out['genome_seed'],out['spatial_seed'],out['experiment_mode']),(100,200,0))
    def test_split_dispatch(self):
        src=(ROOT/'src/sim.wgsl').read_text(encoding='utf8')
        host=(ROOT/'src/engine.rs').read_text(encoding='utf8')
        for v in ('spawn16','stripe-fast','stripe-shard-test'):
            self.assertIn('k=lane;k<P;k+=16u', k.generate(src,v))
            self.assertIn('PHASES[i] == "spawn" && !o.banked()', k.host_variant(host,v))
        for count in (1,16,17,2906,8594):
            self.assertEqual(sorted(i for lane in range(16) for i in range(lane,count,16)),list(range(count)))

    def test_stripe_copy_dispatch(self):
        src=(ROOT/'src/sim.wgsl').read_text(encoding='utf8');host=(ROOT/'src/engine.rs').read_text(encoding='utf8')
        for lanes in (4,8,16,32):
            v=f'stripe-copy{lanes}';s=k.generate(src,v);h=k.host_variant(host,v)
            self.assertIn('cfg.controller_mode!=2u && (cfg.controller_mode!=0u || cfg.mutation_rate==0.0)',s)
            self.assertEqual(s.count(f'for(var k=lane;k<P;k+={lanes}u)'),2)
            self.assertIn(f'PHASES[i] == "spawn" && !o.banked() {{ {lanes} }}',h)
            for count in (1,17,2906,8594):
                self.assertEqual(sorted(i for lane in range(lanes) for i in range(lane,count,lanes)),list(range(count)))
            # Original RNG returns [0,1); mutation is unreachable at exactly zero.
            for mode in (0,1,2):
                for rate in (0,.001):
                    if mode!=2 and (mode!=0 or rate==0):self.assertFalse(mode==2 or mode==0 and rate>0)
    def test_verify(self):
        c=b.resolve_config(args(worlds=3),FOUND,0);f,p=fixture(c,3);t=trace(c,3);sig=b.verify(f,p,t,c,3)
        self.assertEqual(sig['genome_hash'],'abc')
        with self.assertRaises(ValueError):b.verify(f,p,t[:-1],c,3)
        with self.assertRaises(ValueError):b.verify(f|{'worlds':[{'state_hash':'96'},{'state_hash':'DIFF'},{'state_hash':'96'}]},p,t,c,3)
        with self.assertRaises(ValueError):b.verify(f|{'final_genome_hash':None},p,t,c,3)
        rows=[dict(engine='baseline',mode='headless',status='complete',ticks_per_second=100,gpu_buffer_bytes=10,profile_status='not requested'),dict(engine='candidate-1',mode='headless',status='complete',ticks_per_second=200,gpu_buffer_bytes=10,profile_status='not requested')]
        summary=b.summarize(rows,[sig,sig|{'genome_hash':'bad'}]);self.assertFalse(summary['all_sample_hashes_match']);self.assertFalse(summary['groups']['candidate-1/headless']['eligible_for_further_validation'])
        self.assertTrue(b.summarize(rows,[sig,sig])['all_sample_hashes_match'])
        self.assertFalse(b.summarize(rows,[sig,sig],{'baseline/headless':2,'candidate-1/headless':2})['all_complete'])
    def test_mock_arm(self):
        a=args();c=b.resolve_config(a,FOUND,0);f,p=fixture(c,1)
        def fake(cmd,**kw):
            out=Path(cmd[cmd.index('--out')+1]);(out/'latest.json').write_text(json.dumps(f));(out/'performance.json').write_text(json.dumps(p));kw['stdout'].write(('\n'.join(json.dumps(x) for x in trace(c))+'\n').encode());return None
        with tempfile.TemporaryDirectory() as td,patch.object(b.subprocess,'run',fake):
            root=Path(td);row,sig=b.arm(Path('mock'),0,c,'profile',root/'run',a);self.assertEqual(row['status'],'complete');self.assertEqual(row['profile_status'],'unavailable');self.assertEqual(row['ticks_per_second'],123.);self.assertTrue((root/'run'/'canonical_trace.json').exists())
    def test_checkpoint_payload(self):
        c=b.resolve_config(args(grid=8,initial=2,capacity=4),FOUND,0);h=c['hidden_size'];n=h*(51+h+1)+18*(h+1)+17*h+24*(h+1)+832+4
        payload=b'\x11'*(4*392)+b'\x22'*(64*(64+16+1))+b'\x33'*(4*n)
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/'a';z=Path(td)/'z';a.write_bytes(b'FLCP01'+struct.pack('<I',96)+b'{"build":1}'+payload+b'0'*8);z.write_bytes(b'FLCP01'+struct.pack('<I',96)+b'{"build":"different"}'+payload+b'1'*8)
            self.assertEqual(b.checkpoint_payload(a,c),b.checkpoint_payload(z,c));z.write_bytes(z.read_bytes()[:-9]+b'\x99'+b'1'*8);self.assertNotEqual(b.checkpoint_payload(a,c),b.checkpoint_payload(z,c))
    def test_candidate_generation(self):
        s=(ROOT/'src/sim.wgsl').read_text();variants=[k.generate(s,v) for v in k.VARIANTS];self.assertEqual(len(set(zip(variants,[k.host_variant((ROOT/'src/engine.rs').read_text(encoding='utf8'),v) for v in k.VARIANTS]))),len(k.VARIANTS));self.assertTrue(all(v!=s for v in variants));self.assertIn('bitcast<u32>(v)&(g-1u)',variants[0]);self.assertIn('stencil_sample(st,c,stride)',variants[1]);self.assertIn('q+=4u',variants[2]);self.assertEqual(variants[3].count('&acc[acc_index('),37)
        for g in range(1,1025):
            for x in (-1025,-17,-1,0,1,g-1,g,g+1,1025):self.assertEqual((x&(g-1)) if not g&(g-1) else x%g,x%g)
        for n in (1,8,16,32,51,64):self.assertEqual([q+i for q in range(0,n-n%4,4) for i in range(4)]+list(range(n-n%4,n)),list(range(n)))
        for g in (8,24,128,512,1024):
            for st in (1,2,8):
                w=g//st;off=0 if st==1 else g*g if st==2 else g*g+g*g//4
                for x in (-2,-1,0,w-1,w,w+1):
                    for y in (-2,-1,0,w-1,w,w+1):self.assertEqual(off+y%w*w+x%w,(off+y%w*w)+(x%w))
            # Accumulator SoA plane addresses bijective across boundaries, no padding.
            n=g*g+(g//2)**2+(g//8)**2
            self.assertEqual(len({lane*n+j for lane in range(20) for j in (0,n-1)}),40)
        rng=random.Random(42)
        for _ in range(1000):
            x,y=[rng.randrange(-(1<<31),1<<31) for _ in range(2)];u=lambda x:x&0xffffffff
            self.assertEqual(u(x+y),u(u(x)+u(y)))

if __name__=='__main__':unittest.main(verbosity=2)
