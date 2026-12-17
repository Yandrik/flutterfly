"""Generate and optionally build isolated GPU optimization candidates. Never edit src/ in place."""
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VARIANTS=('wrap','stencil','unroll','acc-soa','combined','state-cache','neural-hot','propose-wg32','propose-wg128','identity-unroll','genome-tile32','genome-tile64')

import kernel_transforms as transforms
from proposal_variants import EXPERIMENTS
VARIANTS += tuple(EXPERIMENTS)

def generate(s, variant):
    return EXPERIMENTS[variant][0](s) if variant in EXPERIMENTS else transforms.generate(s,variant)

def host_variant(s, variant):
    return EXPERIMENTS[variant][1](s) if variant in EXPERIMENTS else transforms.host_variant(s,variant)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--output',type=Path);p.add_argument('--build',action='store_true');p.add_argument('--target',default='x86_64-pc-windows-msvc' if os.name=='nt' else None);p.add_argument('--cargo',default='cargo');p.add_argument('--target-dir',type=Path,help='Optional shared Cargo cache (sequential builds only)');a=p.parse_args()
    root=(a.output or ROOT/'kernel-candidates'/a.variant).resolve()
    if root==ROOT or root in ROOT.parents or root.is_relative_to(ROOT/'src'):p.error('Candidate must be separate from production source')
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'crates',root/'crates');shutil.copytree(ROOT/'src',root/'src');shutil.copytree(ROOT/'.cargo',root/'.cargo');shutil.copy2(ROOT/'Cargo.toml',root);shutil.copy2(ROOT/'Cargo.lock',root);shutil.copy2(ROOT/'rust-toolchain.toml',root)
    original=(ROOT/'src/sim.wgsl').read_bytes();candidate=generate(original.decode('utf-8').replace('\r\n','\n'),a.variant)
    candidate += '\n// FLUTTER_KERNEL_CANDIDATE\n'
    (root/'src/sim.wgsl').write_bytes(candidate.encode('utf-8'))
    host=root/'src/engine.rs'
    original_host=host.read_text(encoding='utf8')
    generated_host=host_variant(original_host,a.variant)
    if generated_host!=original_host:
        host.write_bytes(generated_host.encode('utf8'))
    manifest={'variant':a.variant,'baseline_shader_sha256':hashlib.sha256(original).hexdigest(),'candidate_shader_sha256':hashlib.sha256(candidate.encode()).hexdigest(),'host_sha256':hashlib.sha256(host.read_bytes()).hexdigest(),'status':'generated, native validation pending'}
    manifest['sources']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [root/'Cargo.toml',root/'Cargo.lock',*sorted((root/'src').rglob('*')),*sorted((root/'crates').rglob('*'))] if p.is_file()}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if a.build:
        from foundation_lock import prepare
        prepare((a.cargo,), root)
        target_dir=(a.target_dir.resolve() if a.target_dir else root/'target');opts=['--locked','--release','--target-dir',str(target_dir)]+(['--target',a.target] if a.target else [])
        manifest['commands']=[]
        for task in ('test','build'):
            manifest['commands'].append([a.cargo,task,*opts])
            (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
            with (root/f'{task}.log').open('wb') as f:subprocess.run([a.cargo,task,*opts],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
        name='flutter-wgpu.exe' if os.name=='nt' else 'flutter-wgpu'
        built=target_dir/(a.target or '')/'release'/name
        executable=root/'target'/(a.target or '')/'release'/name
        if built!=executable:executable.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(built,executable)
        manifest.update(status='native build/tests passed; GPU equivalence and performance pending',executable=str(executable),executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest());(root/'manifest.json').write_text(json.dumps(manifest,indent=2));print(executable)
    else:print(root)
if __name__=='__main__':main()
