"""Paired old/new fixture. Set first argument to an unchanged v0.20 executable."""
import subprocess,sys,tempfile,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tools'))
from engine_runtime import default_engine
engines=[Path(sys.argv[1]).resolve(),default_engine()]
rows=[]
with tempfile.TemporaryDirectory(dir=root/'target') as tmp:
    for rep in range(4):
        for i in ([0,1] if rep%2==0 else [1,0]):
            out=Path(tmp)/f'{rep}-{i}'
            out.mkdir()
            (out/'view.settings').write_text('0 0')
            subprocess.run([engines[i],'--adapters','0','--grid','128','--initial','625','--capacity','5000',
               '--seed','42','--hidden-size','8','--controller-mode','1','--genome-groups','4','--ticks','1000',
               '--every','1000','--perturb','none','--hash-genomes','--gpu-profile','--out',out],
               stdout=subprocess.DEVNULL,check=True)
            f=json.loads((out/'latest.json').read_text())
            p=json.loads((out/'performance.json').read_text())
            w=f['worlds'][0]
            # Evaluate the mechanical and neural projection without changed lineage/record IDs.
            for pt in w['points']:
                if i: assert pt['cohort']==pt['founder']%4==pt['genome_index']
                pt['founder']%=4
                pt.pop('cohort',None)
                pt.pop('genome_index',None)
            data=[w[k] for k in ['points','density','resources','reserve','signals']]
            if not rows:ref=data
            assert ref==data
            rows.append(dict(version=['v0.20','bank'][i],repeat=rep,population=w['population'],births=w['births'],
                projection=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),performance=p))
print(json.dumps(rows,indent=2))
