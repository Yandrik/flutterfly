"""Portable checks restored from the v0.16 source archive plus environment checks.
Native cargo tests and real GPU validation remain separate. No third-party packages.
"""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES=('arithmetic_checks.py','field_force_checks.py','ecology_checks.py','discovery_checks.py','morphology_study_checks.py','continuous_field_checks.py','release10_checks.py','release11_checks.py','release12_checks.py','checkpoint_checks.py','release14_checks.py','release16_checks.py','environment_checks.py','reference20_checks.py','development_checks.py','performance_checks.py','iteration_checks.py','analysis_wire_checks.py','ecology031_checks.py','ecology033_checks.py','feeding_checks.py')
for name in NAMES:subprocess.run([sys.executable,str(ROOT/'tests'/name)],cwd=ROOT,check=True)
print('All portable validation checks passed.')
