"""Materialize immutable LF Git blobs for native shader specialization on Windows."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "cb3da3b3f79be24d49d949da92ba81cbe825b712"

def prepare():
    dest = ROOT / "target" / REV
    for peer in ("yannik","yannik_singlecell"):
        data = subprocess.check_output(["git","-C",str(ROOT.parents[1]),"ls-tree","-r",REV,peer+"/crates",peer+"/Cargo.toml",peer+"/Cargo.lock"])
        for line in data.decode().splitlines():
            mode, kind, oid, name = line.split(maxsplit=3)
            assert kind == "blob" and mode.startswith("100") and ".." not in Path(name).parts
            path = dest / name
            path.parent.mkdir(parents=True,exist_ok=True)
            blob = subprocess.check_output(["git","-C",str(ROOT),"cat-file","blob",oid])
            if not path.exists() or path.read_bytes()!=blob:
                path.write_bytes(blob)

if __name__ == "__main__":
    prepare()
