import json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from config import LEGACY_REFERENCE_TEMPLATE as REFERENCE_TEMPLATE, REFERENCE_SINGLE, ARCHIVED_PRESETS as PRESETS,TEMPLATE
from launch import validate
import study
FOUND={0:('DiscreteGpu','Vulkan','Fixture')}
class ReferenceChecks(unittest.TestCase):
    def test_native(self):
        a=json.loads((ROOT/'docs/archive/peer-configs/peer-512.json').read_text());b=json.loads((ROOT/'docs/archive/peer-configs/peer-128.json').read_text())
        self.assertEqual(len(a),73)
        self.assertEqual((a['preset_name'],a['num_oases'],a['ambient_energy'],a['turnover_rate'],a['rnn_hidden'],a['init_mode']),('clonal_butterfly_512',0,.006,.012,16,'clonal'))
        self.assertEqual((a['initial_pop'],a['target_pop'],a['max_cells']),(10000,45000,80000))
        for k in a:
            if k not in ('preset_name','grid_size','initial_pop','target_pop','max_cells'):self.assertEqual(a[k],b[k])
        self.assertEqual((b['grid_size'],b['initial_pop'],b['target_pop'],b['max_cells']),(128,625,2813,5000))
    def test_mapped(self):
        for n,d,p in PRESETS[:3]:validate(p,FOUND)
        self.assertEqual((REFERENCE_TEMPLATE['supply'],REFERENCE_TEMPLATE['ambient'],REFERENCE_TEMPLATE['resource_decay'],REFERENCE_TEMPLATE['uptake'],REFERENCE_TEMPLATE['hidden_size']),(0,6,125,49,16))
        self.assertEqual((REFERENCE_SINGLE['genome_groups'],REFERENCE_SINGLE['controller_mode'],REFERENCE_SINGLE['immigration_period']),(1,1,0))
        changed={k for k in REFERENCE_SINGLE if REFERENCE_SINGLE[k]!=PRESETS[2][2][k]}
        self.assertEqual(changed,{'niche_strength','pressure'})
        self.assertEqual(TEMPLATE['supply'],120)
        arms=study.arms(42,30000,200,reference=True)
        baseline=arms[0][1]
        self.assertEqual(len(arms),6)
        for name,c in arms:
            validate(c,FOUND)
            self.assertEqual({k:c[k] for k in ('seed','grid','initial','capacity','genome_groups','controller_mode','supply','ambient','resource_decay','basal','uptake')},{k:baseline[k] for k in ('seed','grid','initial','capacity','genome_groups','controller_mode','supply','ambient','resource_decay','basal','uptake')})
if __name__=='__main__':unittest.main(verbosity=2)
