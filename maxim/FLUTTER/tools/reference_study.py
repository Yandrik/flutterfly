"""Paired sim-core experiments. All edits are confined to disposable study inputs."""
import json, os, shutil, subprocess, argparse
from prepare_reference import ROOT, REV

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--ticks",type=int,default=30000)
    args=parser.parse_args()
    work=ROOT/"studies"/args.name
    work.mkdir(parents=True)
    shaders=work/"static"
    shutil.copytree(ROOT/"target"/REV/"yannik/crates/sim-core/shaders",shaders)
    source=shaders/"cell_sense_rnn.wgsl"
    lines=source.read_text(encoding="utf8").splitlines()
    writes=[line for line in lines if line.strip().startswith(("cell.traits.x =","cell.traits.y ="))]
    assert len(writes)==2
    source.write_bytes(("\n".join(line for line in lines if line not in writes)+"\n").encode())
    baseline=json.loads((ROOT/"web/reference/peer-128.json").read_text())
    exe=ROOT/"target/peer/debug/flutter-reference.exe"
    for seed in (42,43,101,102):
        for arm,patch in {"native":{},"static_traits":{},"no_density":{"lenia_strength":0},
                          "no_pressure":{"crowd_repulsion":0},"neither":{"crowd_repulsion":0,"lenia_strength":0},
                          "starvation":{"turnover_rate":0},"fixed_base":{"thermostat_gamma":0}}.items():
            out=work/f"{seed}-{arm}"
            out.mkdir()
            cfg=out/"config.json"
            cfg.write_text(json.dumps(baseline|dict(seed=seed)|patch))
            env=os.environ.copy()
            env.pop("FLUTTER_ABLATION_SHADERS",None)
            env.pop("FLUTTER_ABLATION_CONFIG",None)
            if patch:
                changed=out/"ablation.json"
                changed.write_text(cfg.read_text())
                cfg.write_text(json.dumps(baseline|dict(seed=seed)))
                env["FLUTTER_ABLATION_CONFIG"]=str(changed)
            if arm=="static_traits":env["FLUTTER_ABLATION_SHADERS"]=str(shaders)
            if arm!="native":shutil.copyfile(work/f"{seed}-native/genome.json",out/"input.json")
            subprocess.run([exe,cfg,out,str(args.ticks),"1000","0"],env=env,check=True)
            rows=list(map(json.loads,(out/"metrics.jsonl").read_text().splitlines()))
            identity=json.loads((out/"identity.json").read_text())
            if arm=="native": control=rows[0]["hash"],identity["genome"]
            assert control==(rows[0]["hash"],identity["genome"])
            record=dict(seed=seed,arm=arm,patch=patch,shader=identity["shader"],genome=identity["genome"],
                        trajectory=rows,**json.loads((out/"spatial.json").read_text()))
            with (work/"study.jsonl").open("a") as f:print(json.dumps(record),file=f)
            print(seed,arm,rows[-1]["population"],flush=True)
if __name__=="__main__":main()
