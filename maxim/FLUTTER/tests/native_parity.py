"""Native sim-server vs FLUTTER sim-core bridge, same Vulkan index, complete state hashes."""
from pathlib import Path
import json, hashlib, struct, subprocess, tempfile, shutil

ROOT=Path(__file__).resolve().parents[1]
PEER=ROOT/'target/peer/debug/sim-server.exe'
BRIDGE=PEER.with_name('flutter-reference.exe')

def check(root):
    report={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [PEER,BRIDGE]}
    for grid in (64,128,256,512):
        source=json.loads((ROOT/'web/reference/peer-512.json').read_text())
        config=source|dict(grid_size=grid,initial_pop=round(10000*(grid/512)**2),
            max_cells=round(80000*(grid/512)**2),target_pop=int(45000*(grid/512)**2+.5))
        if grid==128:config=json.loads((ROOT/'web/reference/peer-128.json').read_text())
        case=root/str(grid)
        native,bridge,resume=[case/key for key in ['native','adapter','resume']]
        for folder in [native,bridge,resume]:folder.mkdir(parents=True)
        cfg=case/'config.json'
        cfg.write_text(json.dumps(config))
        subprocess.run([PEER,'run','--preset',cfg,'--ticks','128','--eval-interval','64',
            '--out-dir',native,'--save-checkpoint','--export-genome',native/'genome.json'],check=True,stdout=subprocess.DEVNULL)
        checkpoint=next(native.glob('*.flf'))
        with checkpoint.open('rb') as f:
            assert f.read(4)==b'FLF1'
            meta=json.loads(f.read(struct.unpack('<I',f.read(4))[0]))
        shutil.copyfile(native/'genome.json',bridge/'input.json')
        shutil.copyfile(checkpoint,resume/'resume.flf')
        def run(folder):
            subprocess.run([BRIDGE,cfg,folder,'256','64','0'],check=True)
            return list(map(json.loads,(folder/'metrics.jsonl').read_text().splitlines()))
        rows=run(bridge)
        continued=run(resume)
        identity=json.loads((bridge/'identity.json').read_text())
        assert identity['shader']==meta['compute_shader_hash']
        assert identity['genome']==meta['genome_hash']
        assert rows[2]['hash']==meta['state_hash']
        assert [r['hash'] for r in rows[2:]]==[r['hash'] for r in continued]
        assert json.loads((native/'genome.json').read_text())==json.loads((bridge/'genome.json').read_text())
        report[grid]=dict(native=meta,adapter=rows,restored=continued,device=identity['adapter'])
    return report

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'target') as tmp:
        print(json.dumps(check(Path(tmp)),indent=2))
