"""Fork one trusted Universe trial at its stored final tick on the original adapter."""
import argparse
import json
import subprocess
from pathlib import Path

import launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--delta', type=float, default=.01)
    parser.add_argument('--noop', action='store_true')
    parser.add_argument('--engine', type=Path, default=launch.ROOT/'target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe')
    args = parser.parse_args()
    trial = args.trial.resolve()
    row = json.loads((trial/'result.json').read_text(encoding='utf-8'))
    checkpoint = trial/'world.flcp'
    if args.steps < 1 or row['status'] != 'complete' or not checkpoint.is_file():
        parser.error('Need positive steps and a completed --checkpoints trial')
    start = row['config']['ticks']
    engine = str(args.engine.resolve(strict=True))
    listing = subprocess.check_output([engine, '--list-adapters'], text=True)
    config, adapters = launch.validate(row['config'] | dict(
        ticks=start+args.steps, every=1, target_mode=1, intervention_tick=start,
        delta=args.delta, perturb='none' if args.noop else 'weight',
        weight_index=8576), launch.parse_adapters(listing))
    out = args.output.resolve()
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(config, indent=2))
    command = launch.engine_args(engine, config, adapters, out)
    with (out/'simulation.log').open('wb') as log:
        subprocess.run(command+['--resume', str(checkpoint), '--hash-genomes',
                               '--final-only-files'], stdout=log, check=True)
    frame = launch.read_frame(out)
    if not launch.smoke_ok(frame, config['ticks']):
        raise RuntimeError('A/C verification failed')
    print(json.dumps({key:frame[key] for key in ('intervention','trace','control_matches_twin',
                                                 'genomes_match_at_final')}, indent=2))


if __name__ == '__main__':
    main()
