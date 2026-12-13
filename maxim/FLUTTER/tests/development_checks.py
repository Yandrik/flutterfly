"""Portable configuration and algebra checks; NOT native simulation results."""
import sys,unittest,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import launch,study
from config import DEVELOPMENT_TEMPLATE, ACTIVE_PRESETS, DEFAULT
FOUND={0:('DiscreteGpu','Vulkan','Mock GPU')}
class DevelopmentChecks(unittest.TestCase):
 def test_defaults(self):
  c=DEVELOPMENT_TEMPLATE
  self.assertEqual((c['grid'],c['initial'],c['capacity'],c['turnover_target']),(128,2813,6250,60))
  self.assertEqual((c['genome_groups'],c['controller_mode'],c['experiment_mode'],c['identity_enabled']),(1,1,1,1))
  self.assertEqual((c['niche_strength'],c['affinity'],c['alignment_strength'],c['chemotaxis']),(0,0,0,0))
  for name,_,cfg in ACTIVE_PRESETS:launch.validate(cfg,FOUND)
  for cfg in [DEFAULT,DEVELOPMENT_TEMPLATE]:
   c,ids=launch.validate(cfg,FOUND);args=launch.engine_args('engine',c,ids,'out')
   self.assertEqual(args[args.index('--experiment-mode')+1],str(c['experiment_mode']))
  self.assertEqual(launch.validate({'grid':64},FOUND)[0]['developmental_controller'],0)
 def test_ablation(self):
  arms=study.arms(42,30000,200,development=True);self.assertEqual(len(arms),6)
  for _,c in arms:launch.validate(c,FOUND)
  a,b=arms[0][1],arms[1][1];self.assertEqual({k for k in a if a[k]!=b[k]},{'identity_enabled'})
  self.assertEqual(b['identity_enabled'],0)
 def test_algebra(self):
  for e in range(5121):
   half=e//2;self.assertEqual((e-half)+half,e);self.assertLessEqual(e*65//100,e)
  for e in range(4097):self.assertLessEqual(int(97*e/(e+307.2)),97)
  for z in (-1,-.8,0,.8,1):
   self.assertNotEqual(math.tanh((1+.35*z)*.6+.35*z),math.tanh(.6)) if z else self.assertEqual(math.tanh((1+.35*z)*.6+.35*z),math.tanh(.6))
  self.assertEqual([h*(51+h+1)+18*(h+1)+17*h+24*(h+1)+832 for h in (8,16,32)],[1826, 2906, 5450])
if __name__=='__main__':unittest.main(verbosity=2)
