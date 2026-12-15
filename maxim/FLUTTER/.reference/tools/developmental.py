"""Typed boundary for native developmental runs. The adapter owns all physics."""
import json, math, os, re, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EXE=ROOT/"target/peer/debug"/("flutter-reference.exe" if os.name=="nt" else "flutter-reference")
RECIPES=("peer-128","peer-512","peer-128-fixed-ambient")

def validate(raw):
    if not EXE.is_file():
        raise ValueError("Build the pinned reference with Start-FLUTTER.cmd in the shared checkout")
    if set(raw)-{"model","recipe","ticks","every","seed","genome","save_checkpoint"}:
        raise ValueError("Unsupported developmental setting")
    recipe=raw.get("recipe")
    if recipe not in RECIPES:
        raise ValueError("Unknown native recipe")
    cfg=json.loads((ROOT/"web/reference"/(recipe+".json")).read_text())
    for key,lo in (("ticks",0),("every",1),("seed",0)):
        if type(raw.get(key)) is not int or not lo<=raw[key]<=2147483647:
            raise ValueError("Invalid native "+key)
    genome=raw.get("genome")
    if genome is not None:
        if (not isinstance(genome,dict) or genome.get("format_version")!=1 or
            genome.get("rnn_hidden")!=16 or genome.get("rnn_fan_in")!=16 or
            not isinstance(genome.get("weights"),list) or len(genome["weights"])!=1208 or
            not all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=3.4e38 for v in genome["weights"])):
            raise ValueError("Expected a native WorldGenome v1 with dense H16 and 1208 finite FP32 weights")
    if type(raw.get("save_checkpoint",False)) is not bool:
        raise ValueError("Invalid checkpoint flag")
    cfg["seed"]=raw["seed"]
    return cfg

def saved_runs(root):
    for file in root.glob("*/out/world.flf"):
        try:
            if not re.fullmatch(r"\d{8}-\d{6}-\d{6}",file.parents[1].name):continue
            if root.resolve() not in file.resolve().parents:continue
            with file.open("rb") as stream:
                if stream.read(4)!=b"FLF1":continue
                size=int.from_bytes(stream.read(4),"little")
                if not 0<size<=65536:continue
                meta=json.loads(stream.read(size))
            config=json.loads((file.parents[1]/"config.json").read_text(encoding="utf8"))
            yield dict(run=file.parents[1].name,tick=meta["tick"],recipe=config["recipe"],
                       seed=meta["seed"],hash=meta["genome_hash"])
        except (ValueError,KeyError,OSError):continue

def resolve(root,run,config):
    item=next((v for v in saved_runs(root) if v["run"]==run),None)
    if not item:raise ValueError("Choose a saved native run")
    if config.get("genome") is not None or any(config[k]!=item[k] for k in ("recipe","seed")):
        raise ValueError("Continue with the saved recipe, seed and genome")
    if config["ticks"] and config["ticks"]<=item["tick"]:
        raise ValueError("End tick must exceed the saved tick")
    return root/run/"out/world.flf",item["tick"]

def command(raw,out,resume=None):
    cfg=validate(raw)
    path=out/"native.json"
    path.write_text(json.dumps(cfg,indent=2))
    if resume is not None:
        shutil.copyfile(resume,out/"resume.flf")
    if raw.get("genome") is not None:
        (out/"input.json").write_text(json.dumps(raw["genome"]))
    if raw.get("save_checkpoint"):
        (out/"save.request").touch()
    return [str(EXE),str(path),str(out),str(raw["ticks"]),str(raw["every"]),"0"]
