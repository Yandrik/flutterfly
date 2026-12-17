"""Real native GPU regression suite. Run after the locked native release build."""
import json, subprocess, tempfile, sys, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from engine_runtime import default_engine
EXE=default_engine()

def main(root):
    rows={}
    def run(name,*args,k=4,end=256,mode=1,perturb="none",seed=42,triple=True):
        out=root/name
        cmd=[EXE,'--adapters','0,0,0' if triple else '0','--initial','157','--grid','64',
             '--capacity','1250','--hidden-size','8','--genome-groups',str(k),'--controller-mode',str(mode),
             '--ticks',str(end),'--every',str(end),'--out',out,'--hash-genomes','--verify-weights','--seed',str(seed),
             '--perturb',perturb,'--ambient','32','--uptake','64','--checkpoint',root/(name+'.flcp'),*args]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        f=json.loads((out/'latest.json').read_text())
        p=json.loads((out/'performance.json').read_text())
        if triple:
            assert f['control_matches_twin'] and f['genomes_match_at_final']
            if perturb=='none':assert f['worlds'][0]==(f['worlds'][1]|{'name':f['worlds'][0]['name']})
        w=f['worlds'][0]
        rows[name]=dict(seed=seed,k=k,mode=mode,state=w['state_hash'],weights=f['final_genome_hash'],
            population=w['population'],births=w['births'],deaths=w['deaths'],ac=f['control_matches_twin'],
            bytes=p['canonical_genome_bytes_per_world'],device_entries=p['device_genome_entries'],
            tps=p['wall_ticks_per_second'],intervention=f['intervention'])
        assert p['genome_entries']==(k if k and mode==1 else 1250)
        if mode==1 and k:
            assert all(pt['genome_index']==pt['cohort']==pt['founder']%k for pt in w['points'])
        return f
    bank=root/'bank.json'
    whole=run('direct','--bank-output',bank)
    mid=run('middle',end=128)
    restored=run('restored','--resume',root/'middle.flcp')
    imported=run('imported','--bank-input',bank,'--genome-seed','777')
    assert whole['founding_bank_hashes']==[entry['hash'] for entry in json.loads(bank.read_text())['entries']]
    assert whole['worlds']==restored['worlds']==imported['worlds']
    assert (root/'direct.flcp').read_bytes()==(root/'restored.flcp').read_bytes()
    assert whole['final_genome_hash']==mid['final_genome_hash']
    assert whole['worlds'][0]['births']>0
    assert len({tuple(x['hidden']) for x in whole['worlds'][0]['points'] if x['cohort']==0})>1
    custom=root/'custom.json'
    run('custom','--cohort-percent','10,20,30,40','--bank-output',custom)
    assert json.loads(custom.read_text())['sizes']==[16,31,47,63]
    for scope in (0,2,3):
        f=run('scope'+str(scope),'--target-mode',str(scope),'--slot','1','--weight-index','8576','--delta','0.1',perturb='weight')
        assert f['intervention']['status']=='applied' and f['trace']['ab_genomes_equal_final'] is False
        assert len(f['intervention']['bank_changes'])=={0:0,2:1,3:4}[scope]
        b=f['worlds'][1]['points']
        if scope==0:assert all(pt['founder']==1 for pt in b if pt['genome_index']==4)
        assert whole['worlds'][0]==f['worlds'][0]
    for seed in (42,43,101,102):
        for mode in (0,1):
            for k in (0,1,2,4,8):
                run(f"{seed}-{mode}-{k}",k=k,mode=mode,seed=seed,triple=False)
    result=dict(binary=hashlib.sha256(EXE.read_bytes()).hexdigest(),rows=rows)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=ROOT/'target') as tmp:main(Path(tmp))
