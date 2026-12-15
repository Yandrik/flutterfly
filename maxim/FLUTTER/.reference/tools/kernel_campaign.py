"""Sequential, restartable FLUTTER candidate trials. Never promotes a build."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import kernel_lab

ROOT = kernel_lab.ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd, log):
    args = list(map(str, cmd))
    print(subprocess.list2cmdline(args), flush=True)
    with log.open('wb') as f:
        return subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode


def fingerprint(cargo):
    files = [ROOT/'Cargo.toml',ROOT/'Cargo.lock',*sorted((ROOT/'src').rglob('*')),
             *sorted((ROOT/'tools').glob('*.py'))]
    def version(command):
        try:
            return subprocess.check_output(command,text=True,stderr=subprocess.STDOUT).strip()
        except (OSError,subprocess.CalledProcessError):
            return None
    return dict(files={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()},
                cargo=version([cargo,'-Vv']),rust=version(['rustc','-Vv']),python=sys.version,
                flags={k:v for k,v in os.environ.items() if k.startswith(('RUSTFLAGS','CARGO_PROFILE_','CARGO_TARGET_','CARGO_ENCODED_RUSTFLAGS','RUSTUP_TOOLCHAIN'))})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    default='x86_64-pc-windows-msvc/release/flutter-wgpu.exe' if os.name=='nt' else 'release/flutter-wgpu'
    p.add_argument('--engine',type=Path,default=ROOT/'target'/default)
    p.add_argument('--variants',default='genome-tile32,stencil,propose-wg32')
    p.add_argument('--adapter',default='auto')
    p.add_argument('--ticks',type=int,default=2000)
    p.add_argument('--every',type=int,default=200)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--smoke-ticks',type=int,default=128)
    p.add_argument('--profile-start',type=int,default=16)
    p.add_argument('--worlds',type=int,choices=(1,3),default=1)
    p.add_argument('--output',type=Path)
    p.add_argument('--cargo',default='cargo')
    p.add_argument('--cargo-cache',type=Path,help='Dedicated sequential lab Cargo target directory, outside production target')
    p.add_argument('--resume',action='store_true',help='Retry failed/interrupted variants in --output')
    p.add_argument('--compact-verified',action='store_true')
    a=p.parse_args()
    variants=a.variants.split(',')
    if len(set(variants))!=len(variants) or set(variants)-set(kernel_lab.VARIANTS):
        p.error('Unknown or repeated variant')
    if not (2<=a.smoke_ticks<=a.ticks and 0<a.every<=a.ticks and 1<=a.repeat<=20 and 0<=a.profile_start<=a.ticks-32):
        p.error('Invalid timing options')
    engine=a.engine.resolve(strict=True)
    config=a.config.resolve(strict=True)
    root=(a.output or ROOT/'campaigns'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    cache=(a.cargo_cache or root/'cargo-cache').resolve()
    if cache==ROOT or cache in ROOT.parents or any(cache.is_relative_to(ROOT/d) for d in ('src','target','tools','web','tests')):
        p.error('Use a dedicated Cargo cache outside production directories')
    path=root/'campaign.json'
    inputs=dict(engine_sha256=sha(engine),config_sha256=sha(config),build=fingerprint(a.cargo),
                options={k:v for k,v in vars(a).items() if k not in ('output','resume','config','engine','cargo_cache')})
    if a.resume:
        if not path.is_file():
            p.error('Use --output with an existing campaign')
        manifest=json.loads(path.read_text(encoding='utf8'))
        if inputs!=manifest['inputs'] or sha(root/'setup.json')!=inputs['config_sha256']:
            p.error('Campaign inputs changed, use a fresh output directory')
    else:
        root.mkdir(parents=True,exist_ok=False)
        (root/'setup.json').write_bytes(config.read_bytes())
        manifest=dict(inputs=inputs,variants={},candidate_order=[],commands=[])
    manifest['status']='running'

    def save():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(manifest,indent=2),encoding='utf8')
        tmp.replace(path)

    def invoke(cmd,log):
        entry=dict(argv=list(map(str,cmd)),log=log.name)
        manifest['commands'].append(entry)
        save()
        start=time.monotonic()
        rc=run(cmd,log)
        entry.update(exit_code=rc,elapsed=time.monotonic()-start)
        save()
        return rc

    base=[sys.executable,ROOT/'tools/benchmark.py','--engine',engine,'--config',root/'setup.json',
          '--adapter',a.adapter,'--worlds',a.worlds,'--checkpoint-check']
    if a.compact_verified:
        base.append('--compact-verified')
    save()
    for v in variants:
        info=manifest['variants'].setdefault(v,dict(attempts=0))
        try:
            exe=Path(info.get('executable',''))
            cached=bool(inputs['build']['cargo'] and inputs['build']['rust']) and exe.is_file() and sha(exe)==info.get('sha256')
            if cached and info.get('status')=='matched_passed':
                continue
            info.pop('error',None)
            info.pop('exit_code',None)
            info['attempts']+=1
            tag=v if info['attempts']==1 else f"{v}-{info['attempts']}"
            folder=root/tag
            if not cached:
                info['status']='building'
                rc=invoke([sys.executable,ROOT/'tools/kernel_lab.py','--variant',v,'--output',folder,
                           '--build','--cargo',a.cargo,'--target-dir',cache],root/(tag+'-build.log'))
                if rc:
                    info.update(status='build_failed',exit_code=rc)
                    continue
                m=json.loads((folder/'manifest.json').read_text())
                exe=Path(m['executable'])
                digest=sha(exe)
                if digest!=m.get('executable_sha256',digest):
                    raise ValueError('Executable changed after build')
                info.update(executable=str(exe),sha256=digest)
            info['status']='screening'
            cmd=base+['--candidate',exe]
            rc=invoke(cmd+['--ticks',a.smoke_ticks,'--every',min(32,a.smoke_ticks),'--repeat',1,
                           '--warmup',0,'--modes','headless','--output',root/(tag+'-smoke')],root/(tag+'-smoke.log'))
            if rc:
                info.update(status='smoke_failed',exit_code=rc)
                continue
            if v not in manifest['candidate_order']:
                manifest['candidate_order'].append(v)
            info['status']='matching'
            matched=root/(tag+'-matched')
            rc=invoke(cmd+['--ticks',a.ticks,'--every',a.every,'--repeat',a.repeat,
                           '--modes','headless,profile','--profile-start',a.profile_start,
                           '--output',matched],root/(tag+'-matched.log'))
            info.update(status='matched_failed',exit_code=rc,results=matched.name)
            if not rc:
                s=json.loads((matched/'summary.json').read_text())
                group=s['groups']['candidate-1/headless']
                check=s['checkpoint_validation']['candidate-1']
                ok=group['eligible_for_further_validation'] and check['match_baseline']
                info.update(headless=group,checkpoint=check,status='matched_passed' if ok else 'matched_requires_review')
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
            info.update(status='error',error=str(e))
        finally:
            save()
    passed=sum(i['status']=='matched_passed' for i in manifest['variants'].values())
    manifest['status']='complete' if passed==len(variants) else 'partial' if passed else 'failed'
    save()
    print('Campaign:',root)
    return 0 if passed==len(variants) else 2


if __name__=='__main__':
    raise SystemExit(main())
